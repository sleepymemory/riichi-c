"""把 mjai 日志回放成训练样本（流式，不落盘 obs）。

为什么不在线存 obs：v3 一条 obs 是 934*34*4B ≈ 127KB，100 万决策就是 127GB。
日志只有 ~12KB/局，回放 + 编码一条只要 ~2µs，所以在 DataLoader worker 里
边回放边喂给 GPU 更划算。

一个样本 = 某个决策点上某个座位的 (obs, mask, seat, rank_target)。
决策点判定与 oracle/dump_vectors.py 一致：应用完事件后，若该座位
last_cans 有任意一个 can_* 为真，就编码一次。
"""

from __future__ import annotations

import gzip
import json
import os
import random
import sys
import time
from typing import Iterator, List, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

MORTAL_SRC = os.environ.get("MORTAL_SRC", "")

if not MORTAL_SRC or not os.path.isdir(os.path.join(MORTAL_SRC, "libriichi")):
    raise SystemExit(
        "MORTAL_SRC is not set to a Mortal checkout; "
        "export MORTAL_SRC=/path/to/Mortal (see README)"
    )
_LIBRIICHI_DIR = os.path.join(MORTAL_SRC, "target", "release")
if _LIBRIICHI_DIR not in sys.path:
    sys.path.insert(0, _LIBRIICHI_DIR)

import libriichi  # noqa: E402

OBS_H = {1: 938, 2: 942, 3: 934, 4: 1012}
ACTION_SPACE = 46

CANS_FIELDS = (
    "can_discard", "can_chi_low", "can_chi_mid", "can_chi_high", "can_pon",
    "can_daiminkan", "can_kakan", "can_ankan", "can_riichi",
    "can_tsumo_agari", "can_ron_agari", "can_ryukyoku",
)


def cans_active(c) -> bool:
    return any(getattr(c, f) for f in CANS_FIELDS)


def read_events(path: str) -> List[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def final_ranks(events: Sequence[dict]) -> List[int]:
    """返回 seat -> rank(0 最好)；按分数稳定排序（并列保持座位序）。"""
    scores = [25000] * 4
    for ev in events:
        t = ev.get("type")
        if t == "end_game":
            s = ev.get("scores")
            if s and len(s) == 4:
                scores = [int(x) for x in s]
        elif t in ("hora", "ryukyoku"):
            d = ev.get("deltas")
            if d and len(d) == 4:
                scores = [a + int(x) for a, x in zip(scores, d)]
    order = sorted(range(4), key=lambda s: -scores[s])
    ranks = [0] * 4
    for r, s in enumerate(order):
        ranks[s] = r
    return ranks


def replay_file(path: str, version: int, filter_rank: int = 3,
                rank_weights: Sequence[float] | None = None) -> Iterator[dict]:
    events = read_events(path)
    ranks = final_ranks(events)
    name = os.path.basename(path)
    ps = [libriichi.state.PlayerState(s) for s in range(4)]
    for i, ev in enumerate(events):
        t = ev.get("type")
        if t in ("start_game", "end_game"):
            continue
        line = json.dumps(ev, separators=(",", ":"))
        for s in range(4):
            ps[s].update(line)
        for s in range(4):
            if ranks[s] > filter_rank:
                continue
            cans = ps[s].last_cans
            if not cans_active(cans):
                continue
            obs, mask = ps[s].encode_obs(version, False)
            yield {
                "obs": np.array(obs, dtype=np.float32, copy=True),
                "mask": np.array(mask, dtype=bool, copy=True),
                "seat": s,
                "rank": ranks[s],
                "weight": float(rank_weights[ranks[s]]) if rank_weights else 1.0,
                "game": name,
                "ev": i,
            }


class ReplayDataset(IterableDataset):
    def __init__(
        self,
        paths: Sequence[str],
        version: int = 3,
        seed: int = 0,
        shuffle_files: bool = True,
        buffer: int = 4096,
        limit_games: int | None = None,
        rank_weights: Sequence[float] | None = None,
        filter_rank: int = 3,
    ):
        super().__init__()
        self.paths = list(paths)
        self.version = version
        self.seed = seed
        self.shuffle_files = shuffle_files
        self.buffer = buffer
        self.limit_games = limit_games
        self.rank_weights = rank_weights
        self.filter_rank = filter_rank
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        info = get_worker_info()
        files = list(self.paths)
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle_files:
            rng.shuffle(files)
        if info is not None:
            files = files[info.id::info.num_workers]
        if self.limit_games is not None:
            files = files[: self.limit_games]

        buf: List[dict] = []
        for path in files:
            for sample in replay_file(path, self.version, self.filter_rank, self.rank_weights):
                if self.buffer <= 1:
                    yield sample
                    continue
                buf.append(sample)
                if len(buf) >= self.buffer:
                    j = rng.randrange(len(buf))
                    buf[j], buf[-1] = buf[-1], buf[j]
                    yield buf.pop()
        if self.buffer > 1:
            rng.shuffle(buf)
            yield from buf


def probe(log_dir: str, version: int, games: int = 3) -> None:
    names = sorted(n for n in os.listdir(log_dir) if n.endswith(".json.gz"))
    t0 = time.time()
    n = 0
    ev = 0
    for name in names[:games]:
        for sample in replay_file(os.path.join(log_dir, name), version):
            n += 1
            ev += 1
    dt = time.time() - t0
    print(f"games={min(games, len(names))} samples={n} samples/game={n/max(1,min(games,len(names))):.0f} "
          f"time={dt:.2f}s games/s={min(games,len(names))/dt:.1f}")
    if n:
        s = next(iter(replay_file(os.path.join(log_dir, names[0]), version)))
        print("obs", s["obs"].shape, s["obs"].dtype, "mask sum", int(s["mask"].sum()),
              "rank", s["rank"])


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--games", type=int, default=3)
    a = ap.parse_args()
    probe(a.logs, a.version, a.games)
