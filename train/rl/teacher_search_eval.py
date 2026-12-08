"""用“教师本身”当 q/V 的 1-ply 搜索评测：搜索座位 vs 3 个教师贪心。

目的：判断 1-ply 搜索在“价值完全准确”（直接读教师 q）时是否值得。
若这样都赢不了贪心，就说明搜索路线在当前模型/数据下不成立，而不是
学生 V 蒸馏误差的问题。

用法：
  python3 -m train.rl.teacher_search_eval --teacher build/models/mortal_v3.pth \
      --games 12 --depth 8 --max-cands 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

import numpy as np
import torch

from .game import Game, RP_ARENA_END
from .search import Lookahead

from ..data import OBS_H
from ..distill import load_teacher, teacher_q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--nonce", type=int, default=95000)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--max-cands", type=int, default=4)
    ap.add_argument("--no-live", action="store_true", help="叶子价值只取 q，不加实时分数差")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda")
    brain, dqn, tn, _ = load_teacher(args.teacher, args.version, device)
    print(f"teacher params={tn/1e6:.2f}M", flush=True)
    obs_h = OBS_H[args.version]

    def q_fn(obs_list: List[np.ndarray]) -> np.ndarray:
        obs = torch.from_numpy(np.stack(obs_list).astype(np.float32)).to(device)
        mask = torch.ones(len(obs_list), 46, dtype=torch.bool, device=device)
        with torch.no_grad():
            q = teacher_q(brain, dqn, obs, mask)
        return q.float().cpu().numpy()

    la = Lookahead(q_fn, depth=args.depth, max_cands=args.max_cands, live_score=not args.no_live)

    ranks = []
    details = []
    t0 = time.time()
    for i in range(args.games):
        seat = i % 4
        g = Game(args.version)
        g.start(args.nonce, i)
        try:
            while not g.ended():
                st, decs = g.poll()
                if st == RP_ARENA_END:
                    g.commit([])
                    continue
                q = q_fn([g.obs(d) for d in decs])
                greedy = [
                    int(np.argmax(np.where(g.mask(d), q[j], -np.inf)))
                    for j, d in enumerate(decs)
                ]
                choice = None
                for j, d in enumerate(decs):
                    if d.seat == seat and 0 <= greedy[j] <= 36:
                        choice = la.choose(g, decs, seat, q[j])
                        break
                acts = []
                for j, d in enumerate(decs):
                    a = choice if (d.seat == seat and choice is not None) else greedy[j]
                    acts.append((d.seat, a, -1))
                g.commit(acts)
            g.commit([])
            sc = g.scores()
        finally:
            g.close()
        order = sorted(range(4), key=lambda k: (-int(sc[k]), k))
        r = order.index(seat)
        ranks.append(r)
        details.append({"game": i, "seat": seat, "scores": sc.tolist(), "rank": r})
        print(
            f"[{i+1}/{args.games}] seat={seat} rank={r} scores={sc.tolist()} "
            f"avg_rank={np.mean(ranks):.3f} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
    res = {"games": args.games, "avg_rank": float(np.mean(ranks)),
           "rank_counts": [int(np.sum(np.array(ranks) == k)) for k in range(4)],
           "elapsed": time.time() - t0, "details": details}
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
