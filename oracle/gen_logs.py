#!/usr/bin/env python3
"""用 arena 跑随机策略 self-play，产出 mjai 对局日志（golden 载体）。

策略：均匀随机，但把 60% 的概率偏向「特殊动作」（立直/吃碰杠/和/九种九牌/pass），
以便覆盖 branch-heavy 分支。种子固定 → 可复现。

用法:
  python3 gen_logs.py --out DIR [--seeds 8] [--start-nonce 0] [--start-key 0]
"""
import argparse
import os
import sys

import numpy as np

MORTAL_SRC = os.environ.get("MORTAL_SRC", "")

if not MORTAL_SRC or not os.path.isdir(os.path.join(MORTAL_SRC, "libriichi")):
    raise SystemExit(
        "MORTAL_SRC is not set to a Mortal checkout; "
        "export MORTAL_SRC=/path/to/Mortal (see README)"
    )
sys.path.insert(0, os.path.join(MORTAL_SRC, "target", "release"))
import libriichi  # noqa: E402

SPECIAL_FROM = 37  # 37=立直, 38-40=吃, 41=碰, 42=杠, 43=和, 44=九种九牌, 45=pass
HORA = 43
KYUUSHU = 44
PASS = 45


class MixedRandomEngine:
    """满足 MortalBatchAgent 契约的最小随机引擎。"""

    engine_type = "mortal"
    name = "mixed-random"
    is_oracle = False
    version = 4
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, seed: int, special_p: float = 0.6) -> None:
        self.rng = np.random.default_rng(seed)
        self.special_p = special_p

    def react_batch(self, obs, masks, invisible_obs):
        actions, q_values, masks_out, is_greedy = [], [], [], []
        for mask in masks:
            m = np.asarray(mask, dtype=bool)
            idxs = np.flatnonzero(m)
            # 排除九种九牌（会让大部分牌局直接流局，覆盖度差）
            if len(idxs) > 1:
                idxs = idxs[idxs != KYUUSHU]
            if HORA in idxs:            # 能和就和
                a = HORA
            else:
                calls = idxs[(idxs >= SPECIAL_FROM) & (idxs != PASS)]
                discards = idxs[idxs < SPECIAL_FROM]
                if len(calls) and self.rng.random() < 0.5:
                    a = int(calls[self.rng.integers(len(calls))])
                elif len(discards):
                    a = int(discards[self.rng.integers(len(discards))])
                elif PASS in idxs:
                    a = PASS
                elif len(idxs):
                    a = int(idxs[self.rng.integers(len(idxs))])
                else:
                    a = 0
            actions.append(a)
            masks_out.append([bool(x) for x in m])
            q_values.append([0.0] * libriichi.consts.ACTION_SPACE)
            is_greedy.append(True)
        return actions, q_values, masks_out, is_greedy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=8, help="seed 个数，每个 seed 出 4 局")
    ap.add_argument("--start-nonce", type=int, default=0)
    ap.add_argument("--start-key", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    arena = libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=args.out)
    challenger = MixedRandomEngine(args.start_nonce * 1_000_003 + 17)
    champion = MixedRandomEngine(args.start_key * 1_000_033 + 91)
    rankings = arena.py_vs_py(
        challenger, champion, (args.start_nonce, args.start_key), args.seeds
    )
    print("rankings", rankings, "games", args.seeds * 4)
    return 0


if __name__ == "__main__":
    sys.exit(main())
