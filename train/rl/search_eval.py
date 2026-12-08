"""1-ply lookahead 自对弈评测：搜索座位 vs 贪心座位（同一个学生模型）。

用法：
    python3 -m train.rl.search_eval --model build/rl_run3/student_best.pt \
        --games 40 --depth 12 --max-cands 8

对照：--no-search 用同一批 seed 跑纯贪心。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Optional

import numpy as np
import torch

from .game import Game, RP_ARENA_END
from .policy import load_policy, q_values
from .search import Lookahead, ScoreLookahead
from .search_v import ValueLookahead

from ..model import TransformerQ


def make_q_fn(model, device: str):
    def q_fn(obs_list: List[np.ndarray]) -> np.ndarray:
        batch = np.stack(obs_list).astype(np.float32)
        return q_values(model, batch, device)

    return q_fn


def make_v_fn(path: str, threads: int = 4):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    def v_fn(obs_list: List[np.ndarray]) -> np.ndarray:
        x = np.stack(obs_list).astype(np.float32)
        return sess.run(None, {iname: x})[0].reshape(-1).astype(np.float64)

    return v_fn


def run_game(
    model,
    device: str,
    version: int,
    nonce: int,
    key: int,
    search_seat: int,
    use_search: bool,
    depth: int,
    max_cands: int,
    value: str = "q",
    v_fn=None,
) -> np.ndarray:
    g = Game(version)
    g.start(nonce, key)
    q_fn = make_q_fn(model, device)
    if use_search:
        if value == "score":
            la = ScoreLookahead(q_fn, max_cands=max_cands)
        elif value == "v":
            if v_fn is None:
                raise SystemExit("--value v 需要 --value-model")
            la = ValueLookahead(q_fn, v_fn, max_cands=max_cands, max_depth=depth)
        else:
            la = Lookahead(q_fn, depth=depth, max_cands=max_cands)
    else:
        la = None
    try:
        while not g.ended():
            st, decs = g.poll()
            if st == RP_ARENA_END:
                g.commit([])
                continue
            obs = [g.obs(d) for d in decs]
            q = q_fn(obs)
            greedy = [
                int(np.argmax(np.where(g.mask(d), q[i], -np.inf)))
                for i, d in enumerate(decs)
            ]
            choice = None
            if use_search:
                for i, d in enumerate(decs):
                    # 只在「贪心本来就是普通打牌」时才做搜索；否则会把
                    # 立直/自摸和牌等动作覆盖成打牌。
                    if d.seat == search_seat and 0 <= greedy[i] <= 36:
                        choice = la.choose(g, decs, search_seat, q[i])
                        break
            acts = []
            for i, d in enumerate(decs):
                if use_search and d.seat == search_seat and choice is not None:
                    a = choice
                else:
                    a = greedy[i]
                acts.append((d.seat, a, -1))
            g.commit(acts)
        # 终局可能由 poll 里的 tobi/30000 条件直接置 ended，此时还没写
        # final_scores；commit 空动作会触发 g_finalize（幂等）。
        g.commit([])
        return g.scores()
    finally:
        g.close()


def rank_of(scores: np.ndarray, seat: int) -> int:
    order = sorted(range(4), key=lambda i: (-int(scores[i]), i))
    return order.index(seat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--nonce", type=int, default=90000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--max-cands", type=int, default=8)
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--value", choices=["q", "score", "v"], default="q")
    ap.add_argument("--value-model", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, info = load_policy(args.model, args.device)
    version = int(info["version"])
    v_fn = make_v_fn(args.value_model) if args.value_model else None
    t0 = time.time()
    ranks = []
    details = []
    for i in range(args.start, args.start + args.games):
        seat = i % 4
        print(f"game {i} start", flush=True)
        sc = run_game(
            model,
            args.device,
            version,
            args.nonce,
            i,
            seat,
            not args.no_search,
            args.depth,
            args.max_cands,
            args.value,
            v_fn,
        )
        r = rank_of(sc, seat)
        ranks.append(r)
        details.append({"game": i, "seat": seat, "scores": sc.tolist(), "rank": r})
        if (i + 1) % 5 == 0:
            print(
                f"[{i+1}/{args.games}] avg_rank={np.mean(ranks):.3f} "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
    res = {
        "model": args.model,
        "search": not args.no_search,
        "games": args.games,
        "depth": args.depth,
        "max_cands": args.max_cands,
        "avg_rank": float(np.mean(ranks)),
        "rank_counts": [int(np.sum(np.array(ranks) == k)) for k in range(4)],
        "elapsed": time.time() - t0,
        "details": details,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
