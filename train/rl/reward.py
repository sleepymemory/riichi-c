"""GRP 势函数 reward：和 Mortal 教师 q 同量纲。

教师 q 学的不是原始点数，而是
    q_target = kyoku_reward
    kyoku_reward[k] = E[顺位点 | 第 k+1 局开始] - E[顺位点 | 第 k 局开始]
其中期望顺位由冻结的 GRP 给出（pts = config.env.pts，默认 [6,4,2,0]）。

本模块用 `build/models/grp.onnx` 复算这个势函数：
输入特征每局一行 `[grand_kyoku, honba, kyotaku, s0, s1, s2, s3]`，
scores 除以 1e4（25000 -> 2.5），grand_kyoku: E1=0, S4=7, W4=11。
GRP 对每个前缀单独推理，输出 24 个名次排列 logits，聚合成 4x4 的
（player, rank）概率矩阵。
"""

from __future__ import annotations

import gzip
import json
import os
from typing import List, Sequence, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
DEFAULT_GRP = os.path.join(_ROOT, "build", "models", "grp.onnx")

BAKAZE_IDX = {"E": 0, "S": 1, "W": 2, "N": 3}
PTS = np.asarray([6.0, 4.0, 2.0, 0.0], dtype=np.float64)


def _perms() -> np.ndarray:
    from itertools import permutations
    return np.asarray(list(permutations(range(4))), dtype=np.int64)  # (24,4)


class GRPReward:
    def __init__(self, model_path: str = DEFAULT_GRP, pts: Sequence[float] = PTS):
        import onnxruntime as ort

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"GRP 模型不存在: {model_path}（从 hhim8826/mortal3-b40c192 下载 grp.onnx）"
            )
        self.sess = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.pts = np.asarray(pts, dtype=np.float64)
        self.perms = _perms()

    # ---- 单局特征 -------------------------------------------------------
    @staticmethod
    def parse_kyoku_rows(path: str) -> Tuple[np.ndarray, List[int]]:
        """从 mjai 日志取每局开始时的特征行和最终分数。"""
        rows: List[List[float]] = []
        scores = [25000, 25000, 25000, 25000]
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if '"start_kyoku"' in line:
                    ev = json.loads(line)
                    if ev.get("type") != "start_kyoku":
                        continue
                    grand = BAKAZE_IDX[ev["bakaze"]] * 4 + int(ev["kyoku"]) - 1
                    rows.append(
                        [
                            float(grand),
                            float(ev["honba"]),
                            float(ev["kyotaku"]),
                            *[float(s) / 1e4 for s in ev["scores"]],
                        ]
                    )
                    scores = [int(s) for s in ev["scores"]]
                elif ('"hora"' in line or '"ryukyoku"' in line) and '"deltas"' in line:
                    ev = json.loads(line)
                    deltas = ev.get("deltas")
                    if deltas:
                        scores = [scores[i] + int(deltas[i]) for i in range(4)]
        if not rows:
            return np.zeros((0, 7), dtype=np.float32), scores
        return np.asarray(rows, dtype=np.float32), scores

    # ---- GRP 推理 -------------------------------------------------------
    def _matrix_at(self, feature: np.ndarray) -> np.ndarray:
        """feature [k,7] -> (4,4) 名次概率矩阵。"""
        logits = self.sess.run(
            None, {self.input_name: feature[None, :, :].astype(np.float32)}
        )[0][0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        matrix = np.zeros((4, 4), dtype=np.float64)
        for p in range(4):
            for r in range(4):
                matrix[p, r] = probs[self.perms[:, p] == r].sum()
        return matrix

    def potentials(self, features: np.ndarray, final_scores: Sequence[int]) -> np.ndarray:
        """返回 (T+1,4)：第 k 局开始时的期望顺位点，末行是终局确定值。"""
        T = len(features)
        out = np.zeros((T + 1, 4), dtype=np.float64)
        for k in range(T):
            out[k] = self._matrix_at(features[: k + 1]) @ self.pts
        order = sorted(range(4), key=lambda i: (-final_scores[i], i))
        for rank, seat in enumerate(order):
            out[T, seat] = self.pts[rank]
        return out

    def rewards_for_path(self, path: str) -> np.ndarray:
        """返回 (T,4)：每局每位玩家的势函数差。"""
        features, final_scores = self.parse_kyoku_rows(path)
        if len(features) == 0:
            return np.zeros((0, 4), dtype=np.float64)
        pot = self.potentials(features, final_scores)
        return pot[1:] - pot[:-1]


def main() -> int:
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--grp", default=DEFAULT_GRP)
    args = ap.parse_args()

    names = sorted(n for n in os.listdir(args.logs) if n.endswith(".json.gz"))
    rc = GRPReward(args.grp)
    all_r = []
    t0 = time.time()
    for n in names[: args.games]:
        r = rc.rewards_for_path(os.path.join(args.logs, n))
        print(os.path.basename(n), "kyoku=", len(r), "reward_std=", round(float(r.std()), 3))
        all_r.append(r.reshape(-1))
    arr = np.concatenate(all_r) if all_r else np.zeros(1)
    print(
        f"games={min(args.games, len(names))} n={arr.size} time={time.time()-t0:.2f}s "
        f"mean={arr.mean():.3f} std={arr.std():.3f} "
        f"min={arr.min():.2f} max={arr.max():.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
