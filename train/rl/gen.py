"""用当前策略跑 C 引擎自对弈，生成 mjai 日志（训练数据）。

示例：
    python3 -m train.rl.gen --model build/distill_big5/final.pt \
        --out build/rl_logs/iter1 --games 4096 --n-games 128 --temperature 1.0

每个 chunk 内部并行 128 局（session 锁步），chunk 结束后换种子继续，
直到生成够 --games 局。日志按 mjai 格式落盘，供 `train.rl.data_rl` 回放。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.rl.policy import kan_tiles, load_policy, masked_actions, q_values  # noqa: E402
from train.rl.vec_env import VecEnv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="日志目录")
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--n-games", type=int, default=128)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--gzip-level", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model, meta = load_policy(args.model, device=args.device)
    if int(meta["version"]) != args.version:
        raise SystemExit(f"模型 version={meta['version']} 与 --version={args.version} 不一致")
    rng = np.random.default_rng(args.seed)

    done_games = 0
    chunk = 0
    t0 = time.time()
    total_dec = 0
    while done_games < args.games:
        n = min(args.n_games, args.games - done_games)
        with VecEnv(n, version=args.version, refill=False,
                    gzip_level=args.gzip_level) as env:
            tpl = os.path.join(args.out, f"g{chunk}_%d.json.gz")
            env.start(nonce_base=chunk * 1_000_000 + args.seed, key_base=0,
                      log_template=tpl)
            rounds = 0
            while True:
                batch = env.poll()
                if batch is None:
                    break
                q = q_values(model, batch.obs, args.device)
                acts = masked_actions(q, batch.mask, temperature=args.temperature,
                                      greedy=args.greedy, rng=rng)
                kan = np.full(len(batch), -1, dtype=np.int32)
                if batch.kan_obs is not None and len(batch.kan_slots):
                    kt = kan_tiles(model, batch.kan_obs, batch.kan_mask,
                                   device=args.device, greedy=args.greedy, rng=rng)
                    kan[batch.kan_slots] = kt
                env.commit(acts, kan)
                total_dec += len(batch)
                rounds += 1
                if args.max_rounds and rounds >= args.max_rounds:
                    break
            done_games += n
            chunk += 1
            el = time.time() - t0
            print(f"chunk={chunk} games={done_games} rounds={rounds} "
                  f"decisions={total_dec} {done_games/el:.2f} 局/s "
                  f"{total_dec/el:.0f} 决策/s", flush=True)
    print("done", done_games, "games in", f"{time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
