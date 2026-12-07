#!/usr/bin/env python3
"""生成一个玩具 ONNX 模型 + 对应输入/期望输出，用于 M5 的 C 侧对拍。

模型约定与 src/ort.h 一致：输入 [N, 1012, 34] f32，输出 [N, 46] f32。
真实 Mortal 权重的导出见 README「ONNX 导出」一节。
"""
import sys

import numpy as np
import torch
import torch.nn as nn


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(34, 64)
        self.fc2 = nn.Linear(64, 46)

    def forward(self, obs):
        x = obs.mean(dim=1)  # [N,34]
        return self.fc2(torch.relu(self.fc1(x)))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "build/toy.onnx"
    n = 3
    obs_h = int(sys.argv[2]) if len(sys.argv) > 2 else 1012
    torch.manual_seed(7)
    m = Toy().eval()
    obs = torch.randn(n, obs_h, 34)
    with torch.no_grad():
        q = m(obs).numpy().astype(np.float32)
    torch.onnx.export(
        m, (obs,), out,
        input_names=["obs"], output_names=["q_values"],
        dynamic_axes={"obs": {0: "N"}, "q_values": {0: "N"}},
        opset_version=17, dynamo=False,
    )
    obs.numpy().astype(np.float32).tofile("build/toy_obs.bin")
    q.tofile("build/toy_q.bin")
    print(f"wrote {out}, build/toy_obs.bin, build/toy_q.bin (n={n}, obs_h={obs_h})")


if __name__ == "__main__":
    main()
