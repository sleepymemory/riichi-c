"""把蒸馏得到的 TransformerQ 导出成 C 引擎能吃的 ONNX。

输入：obs [N, obs_h, 34] float32
输出：q_values [N, 46] float32（未加 mask；C 的 selfplay 在 argmax 时按 mask 过滤）

用法：
  python3 -m train.export_onnx --ckpt build/distill_v3/final.pt --out build/models/student_v3.onnx
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.data import OBS_H  # noqa: E402
from train.model import TransformerQ  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    version = int(ck.get("version", 3))
    obs_h = OBS_H[version]
    model = TransformerQ(
        obs_h=obs_h,
        d=cfg.get("d", 192),
        heads=cfg.get("heads", 4),
        layers=cfg.get("layers", 6),
        ff=cfg.get("ff", 768),
    )
    model.load_state_dict(ck["model"])
    model.eval()

    dummy = torch.randn(1, obs_h, 34)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        a.out,
        input_names=["obs"],
        output_names=["q_values"],
        dynamic_axes={"obs": {0: "batch"}, "q_values": {0: "batch"}},
        opset_version=a.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"exported {a.out} obs_h={obs_h} params={model.n_params()/1e6:.3f}M")

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
        x = np.random.randn(3, obs_h, 34).astype(np.float32)
        y = sess.run(None, {"obs": x})[0]
        with torch.no_grad():
            yt = model(torch.from_numpy(x)).numpy()
        print("onnx check max_abs_diff", float(np.abs(y - yt).max()))
    except Exception as e:  # onnxruntime 不是必需
        print("skip onnxruntime check:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
