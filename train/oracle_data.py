"""带特权信息（oracle）的日志回放数据集。

和 train/data.py 的区别：这里用 libriichi.dataset.GameplayLoader(oracle=True,
trust_seed=True)，它除了公开观测 (obs) 之外还会产出 invisible_obs——对手手牌、
牌山等只有模拟器才知道的信息（217×34，对齐上游 board.rs:682 encode_oracle_obs）。

trust_seed=True 时用日志里的 start_game.seed 重建牌山，所以同一份日志的
oracle 观测是确定且可复现的。

每条样本：
    obs      (934, 34) float32   公开观测（与学生推理时一致）
    inv      (217, 34) float32   特权观测（只在训练/蒸馏时可用）
    mask     (46,)    bool
    action   int                  日志里实际发生的动作（用于 CE）
    seat     int                  该样本视角的座位
"""

from __future__ import annotations

import os
import random
import sys
from typing import Iterator, List, Sequence

import numpy as np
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


class OracleReplayDataset(IterableDataset):
    def __init__(
        self,
        paths: Sequence[str],
        version: int = 3,
        seed: int = 0,
        buffer: int = 512,
        limit_games: int | None = None,
    ):
        super().__init__()
        self.paths = list(paths)
        if limit_games:
            self.paths = self.paths[:limit_games]
        self.version = version
        self.seed = seed
        self.buffer = buffer
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[dict]:
        import libriichi  # 延迟导入，让 worker 各自加载

        loader = libriichi.dataset.GameplayLoader(
            self.version, oracle=True, trust_seed=True
        )
        info = get_worker_info()
        files = list(self.paths)
        random.Random(self.seed + self.epoch + (info.id if info else 0)).shuffle(files)
        if info is not None:
            files = files[info.id :: info.num_workers]

        rng = random.Random(self.seed * 7919 + self.epoch + (info.id if info else 0))
        buf: List[dict] = []

        def flush_all():
            while buf:
                i = rng.randrange(len(buf))
                buf[i], buf[-1] = buf[-1], buf[i]
                yield buf.pop()

        for path in files:
            try:
                games = loader.load_gz_log_files([path])[0]
            except Exception as e:  # 损坏日志直接跳过，不让训练崩
                print(f"[oracle_data] skip {path}: {e}", file=sys.stderr)
                continue
            for g in games:
                obs = g.take_obs()
                inv = g.take_invisible_obs()
                acts = g.take_actions()
                masks = g.take_masks()
                seat = int(g.take_player_id())
                n = min(len(obs), len(inv), len(acts), len(masks))
                for i in range(n):
                    buf.append(
                        {
                            "obs": np.asarray(obs[i], dtype=np.float32),
                            "inv": np.asarray(inv[i], dtype=np.float32),
                            "mask": np.asarray(masks[i], dtype=bool),
                            "action": int(acts[i]),
                            "seat": seat,
                        }
                    )
                    if len(buf) >= self.buffer:
                        j = rng.randrange(len(buf))
                        buf[j], buf[-1] = buf[-1], buf[j]
                        yield buf.pop()
        yield from flush_all()
