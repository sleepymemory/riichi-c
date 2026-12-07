"""向量环境封装：把 bind.Session 的决策转成 numpy 批量，并提供 commit。

一个 worker 进程一实例；不要在多个进程间共享。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .bind import (
    RP_ACTION_SPACE,
    Decision,
    Session,
    kan_obs_view,
    mask_view,
    obs_view,
)


@dataclass
class Batch:
    obs: np.ndarray            # [N, H, 34] float32（已复制，跨轮安全）
    mask: np.ndarray           # [N, 46] bool
    game: np.ndarray           # [N] int32
    seat: np.ndarray           # [N] int32
    last_self_tsumo: np.ndarray
    shanten: np.ndarray
    at_furiten: np.ndarray
    cans: np.ndarray           # [N, 13] uint8
    kan_slots: np.ndarray      # 需要做杠选择的决策在 batch 内的下标
    kan_obs: Optional[np.ndarray] = None   # [n_kan, H, 34]
    kan_mask: Optional[np.ndarray] = None  # [n_kan, 46] bool
    _n: int = 0

    def __len__(self) -> int:
        return self._n


class VecEnv:
    def __init__(
        self,
        n_games: int,
        version: int = 3,
        refill: bool = True,
        names: Sequence[str] = ("rl0", "rl1", "rl2", "rl3"),
        gzip_level: int = 1,
        need_obs: bool = True,
        so_path: Optional[str] = None,
    ):
        self.version = version
        self.obs_h = {1: 938, 2: 942, 3: 934, 4: 1012}[version]
        self.session = Session(
            n_games,
            version=version,
            refill=refill,
            names=names,
            gzip_level=gzip_level,
            need_obs=need_obs,
            so_path=so_path,
        )
        self._decisions: List[Decision] = []

    def start(self, nonce_base: int = 0, key_base: int = 0,
              log_template: Optional[str] = None) -> None:
        self.session.start(nonce_base, key_base, log_template)

    def poll(self) -> Optional[Batch]:
        decs = self.session.poll()
        if not decs:
            return None
        self._decisions = decs
        n = len(decs)
        obs = np.empty((n, self.obs_h, 34), dtype=np.float32)
        mask = np.empty((n, RP_ACTION_SPACE), dtype=bool)
        game = np.empty(n, dtype=np.int32)
        seat = np.empty(n, dtype=np.int32)
        lst = np.empty(n, dtype=np.int32)
        shanten = np.empty(n, dtype=np.int32)
        furiten = np.empty(n, dtype=np.int32)
        cans = np.empty((n, 13), dtype=np.uint8)
        kan_slots = []
        kan_rows = []
        kan_masks = []
        for i, d in enumerate(decs):
            obs[i] = obs_view(d, self.obs_h)
            mask[i] = mask_view(d).astype(bool)
            game[i] = self.session.game_of(i)
            seat[i] = d.seat
            lst[i] = d.last_self_tsumo
            shanten[i] = d.shanten
            furiten[i] = d.at_furiten
            cans[i] = np.frombuffer(bytes(d.cans), dtype=np.uint8)
            if d.kan_obs:
                kan_slots.append(i)
                kan_rows.append(np.array(kan_obs_view(d, self.obs_h), copy=True))
                kan_masks.append(np.ctypeslib.as_array(d.kan_mask, shape=(46,)).copy())
        kan_obs = np.stack(kan_rows) if kan_rows else None
        kan_mask = np.stack(kan_masks).astype(bool) if kan_masks else None
        return Batch(
            obs=obs, mask=mask, game=game, seat=seat,
            last_self_tsumo=lst, shanten=shanten, at_furiten=furiten,
            cans=cans, kan_slots=np.asarray(kan_slots, dtype=np.int32),
            kan_obs=kan_obs, kan_mask=kan_mask, _n=n,
        )

    def commit(self, actions: np.ndarray, kan_tiles: Optional[np.ndarray] = None) -> None:
        """actions: [N] 0..45；kan_tiles: [N] 仅对需要杠选择的决策有效（其余 -1）。"""
        acts = []
        for i, d in enumerate(self._decisions):
            kt = int(kan_tiles[i]) if kan_tiles is not None else -1
            acts.append((self.session.game_of(i), d.seat, int(actions[i]), kt))
        self.session.commit(acts)

    def done(self) -> bool:
        return self.session.done()

    def finished(self) -> int:
        return self.session.finished()

    def results(self) -> np.ndarray:
        return self.session.results()

    def close(self) -> None:
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
