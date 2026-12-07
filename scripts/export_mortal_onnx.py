#!/usr/bin/env python3
"""把 Mortal 的 .pth 导出成 C 侧可直接用的单输入/单输出 ONNX。

C 侧约定（见 src/ort.h）：输入 `obs` = float32 [N, obs_h, 34]，输出 `q_values` =
float32 [N, 46]。DQN 原本做 `v + a - mean(a[ mask ])` 并给非候选位置填 -inf；
argmax 对「减去同一个常数」不敏感，因此导出 `v + a`（不做 mask 归一化），
掩码筛选交给 C 侧完成。

用法：
    python3 scripts/export_mortal_onnx.py --pth mortal.pth --out mortal.onnx
    python3 scripts/export_mortal_onnx.py --pth <ckpt> --version 4 --conv-channels 192 --num-blocks 40
    # 没有权重时先自检整条链路（随机初始化）：
    python3 scripts/export_mortal_onnx.py --random-init --out build/rand.onnx \
        --test-dir build/onnx_selftest

.pth 的两种常见结构：
    {'mortal': <Brain state_dict>, 'current_dqn': <DQN state_dict>, ...}
    {'model':  <合并的 state_dict>}   # 只含 brain+dqn 的兼容格式
"""

import argparse
import os
import sys

import numpy as np
import torch


def add_repo_paths():
    repo = os.environ.get("MORTAL_REPO") or os.environ.get("MORTAL_SRC", "")
    sys.path.insert(0, os.path.join(repo, "mortal"))
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "target", "release"))


def build(version, conv_channels, num_blocks, is_oracle=False):
    from model import Brain, DQN

    brain = Brain(
        conv_channels=conv_channels,
        num_blocks=num_blocks,
        is_oracle=is_oracle,
        version=version,
    )
    dqn = DQN(version=version)
    return brain, dqn


def load_weights(brain, dqn, pth, device="cpu"):
    state = torch.load(pth, map_location=device, weights_only=True)
    if "mortal" in state and "current_dqn" in state:
        brain.load_state_dict(state["mortal"])
        dqn.load_state_dict(state["current_dqn"])
    elif "model" in state:
        sd = state["model"]
        brain.load_state_dict(
            {k[len("brain."):]: v for k, v in sd.items() if k.startswith("brain.")}
        )
        dqn.load_state_dict(
            {k[len("dqn."):]: v for k, v in sd.items() if k.startswith("dqn.")}
        )
    else:
        raise SystemExit(f"无法识别的 .pth 结构，顶层键：{sorted(state)}")
    return state


class Wrapper(torch.nn.Module):
    """Brain + DQN 的 argmax 等价形式：只输出 v + a。"""

    def __init__(self, brain, dqn, version):
        super().__init__()
        self.brain = brain
        self.dqn = dqn
        self.version = version

    def forward(self, obs):
        phi = self.brain(obs)
        if self.version == 1:
            phi = phi[0]  # (mu, logsig) -> 确定性推理取均值
        if self.version == 4:
            v, a = self.dqn.net(phi).split((1, 46), dim=-1)
        else:
            v = self.dqn.v_head(phi)
            a = self.dqn.a_head(phi)
        return v + a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pth", default=None, help="Mortal 的 .pth（含 mortal/current_dqn）")
    ap.add_argument("--out", required=True, help="输出 onnx 路径")
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--conv-channels", type=int, default=192)
    ap.add_argument("--num-blocks", type=int, default=40)
    ap.add_argument("--is-oracle", action="store_true")
    ap.add_argument("--random-init", action="store_true",
                    help="不读 .pth，随机初始化（用于链路自检）")
    ap.add_argument("--test-dir", default=None,
                    help="写 obs.bin / expected.bin 到该目录，供 tools/ort_test 对拍")
    args = ap.parse_args()

    add_repo_paths()
    from libriichi.consts import obs_shape

    version = args.version
    if version is None and args.pth is not None:
        try:
            meta = torch.load(args.pth, map_location="cpu", weights_only=True)
        except Exception:
            meta = {}
        version = meta.get("config", {}).get("control", {}).get("version")
    if version is None:
        version = 4

    obs_h = obs_shape(version)[0] + (217 if args.is_oracle and version >= 2 else 0)
    brain, dqn = build(version, args.conv_channels, args.num_blocks, args.is_oracle)
    if not args.random_init:
        if args.pth is None:
            raise SystemExit("需要 --pth，或显式传 --random-init")
        load_weights(brain, dqn, args.pth)
    brain.eval()
    dqn.eval()
    model = Wrapper(brain, dqn, version).eval()

    n = 2
    dummy = torch.randn(n, obs_h, 34)
    with torch.no_grad():
        q = model(dummy).numpy().astype(np.float32)

    torch.onnx.export(
        model,
        (dummy,),
        args.out,
        input_names=["obs"],
        output_names=["q_values"],
        dynamic_axes={"obs": {0: "batch"}, "q_values": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"exported {args.out}: version={version} obs_h={obs_h} "
          f"conv_channels={args.conv_channels} num_blocks={args.num_blocks}")

    # 用 onnxruntime 复核一遍导出图与 PyTorch 一致
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        got = sess.run(["q_values"], {"obs": dummy.numpy().astype(np.float32)})[0]
        print(f"onnxruntime check: max_abs_diff={np.abs(got - q).max():.3e}")
    except ImportError:
        print("(onnxruntime 未安装，跳过复核)")

    if args.test_dir:
        os.makedirs(args.test_dir, exist_ok=True)
        dummy.numpy().astype(np.float32).tofile(os.path.join(args.test_dir, "obs.bin"))
        q.tofile(os.path.join(args.test_dir, "expected.bin"))
        print(f"wrote {args.test_dir}/obs.bin ({n}x{obs_h}x34), expected.bin ({n}x46)")


if __name__ == "__main__":
    main()
