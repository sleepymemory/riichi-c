"""单局 ctypes 绑定（搜索用）。

`bind.py` 包的是 N 局锁步 session；搜索需要在某个决策点把整局状态分叉，
所以这里直接包 `src/arena.c` 的单局接口，并提供 `clone()`。

注意：`Decision.obs/mask` 指向该局内部缓冲，**该局下一次 poll 后失效**。
搜索时要把观测复制出来再批量推理。
"""

from __future__ import annotations

import ctypes
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .bind import (
    Action,
    Decision,
    RP_ACTION_SPACE,
    RP_ERR_NAMES,
    RP_OBS_H,
    default_so,
    mask_view,
    obs_view,
)

RP_ARENA_IN_GAME = 0
RP_ARENA_END = 1
RP_ARENA_ERROR = -1


class Game:
    """一局比赛。`g` 是 C 侧 rp_game*。"""

    _lib = None

    def __init__(
        self,
        version: int = 3,
        names: Sequence[str] = ("s0", "s1", "s2", "s3"),
        need_obs: bool = True,
        so_path: Optional[str] = None,
    ):
        self.lib = self._load(so_path)
        self.version = version
        self.obs_h = RP_OBS_H[version]
        self._err = ctypes.create_string_buffer(256)
        nm = (ctypes.c_char * 32 * 4)()
        for i in range(4):
            raw = (names[i] if i < len(names) else f"s{i}").encode()[:31]
            nm[i].value = raw
        self.g = self.lib.rp_game_new(nm, version, self._err, 256)
        if not self.g:
            raise RuntimeError(
                f"rp_game_new failed: {self._err.value.decode(errors='replace')}"
            )
        self.lib.rp_game_set_need_obs(self.g, 1 if need_obs else 0)

    # -- ctypes ------------------------------------------------------
    @classmethod
    def _load(cls, so_path: Optional[str] = None):
        if cls._lib is not None and so_path is None:
            return cls._lib
        lib = ctypes.CDLL(so_path or default_so())
        lib.rp_game_new.argtypes = [
            ctypes.POINTER(ctypes.c_char * 32),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.rp_game_new.restype = ctypes.c_void_p
        lib.rp_game_free.argtypes = [ctypes.c_void_p]
        lib.rp_game_clone.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.rp_game_clone.restype = ctypes.c_int
        lib.rp_game_set_need_obs.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rp_game_start.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.rp_game_start.restype = ctypes.c_int
        lib.rp_game_poll.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Decision),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.rp_game_poll.restype = ctypes.c_int
        lib.rp_game_commit_actions.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Action),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.rp_game_commit_actions.restype = ctypes.c_int
        lib.rp_game_kyoku.argtypes = [ctypes.c_void_p]
        lib.rp_game_kyoku.restype = ctypes.c_int
        lib.rp_game_ended.argtypes = [ctypes.c_void_p]
        lib.rp_game_ended.restype = ctypes.c_int
        lib.rp_game_scores.argtypes = [ctypes.c_void_p]
        lib.rp_game_scores.restype = ctypes.POINTER(ctypes.c_int32)
        lib.rp_game_live_scores.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.rp_game_live_scores.restype = None
        if so_path is None:
            cls._lib = lib
        return lib

    # -- 接口 --------------------------------------------------------
    def start(self, nonce: int, key: int, log_path: Optional[str] = None) -> None:
        rc = self.lib.rp_game_start(
            self.g,
            ctypes.c_uint64(nonce),
            ctypes.c_uint64(key),
            log_path.encode() if log_path else None,
            self._err,
            256,
        )
        if rc < 0:
            raise RuntimeError(self._msg("rp_game_start", rc))

    def poll(self) -> Tuple[int, List[Decision]]:
        arr = (Decision * 4)()
        n = ctypes.c_int(0)
        rc = self.lib.rp_game_poll(self.g, arr, ctypes.byref(n), self._err, 256)
        if rc == RP_ARENA_ERROR:
            raise RuntimeError(self._msg("rp_game_poll", -1))
        return rc, [arr[i] for i in range(n.value)]

    def commit(self, acts: Sequence[Tuple[int, int, int]]) -> None:
        """acts: [(seat, action, kan_tile), ...]"""
        arr = (Action * len(acts))()
        for i, (seat, action, kan) in enumerate(acts):
            arr[i].game = 0
            arr[i].seat = int(seat)
            arr[i].action = int(action)
            arr[i].kan_tile = int(kan)
        rc = self.lib.rp_game_commit_actions(self.g, arr, len(acts), self._err, 256)
        if rc < 0:
            raise RuntimeError(self._msg("rp_game_commit_actions", rc))

    def clone(self) -> "Game":
        out = ctypes.c_void_p()
        rc = self.lib.rp_game_clone(self.g, ctypes.byref(out), self._err, 256)
        if rc < 0:
            raise RuntimeError(self._msg("rp_game_clone", rc))
        obj = object.__new__(Game)
        obj.lib = self.lib
        obj.version = self.version
        obj.obs_h = self.obs_h
        obj._err = ctypes.create_string_buffer(256)
        obj.g = out
        return obj

    def kyoku(self) -> int:
        return int(self.lib.rp_game_kyoku(self.g))

    def ended(self) -> bool:
        return bool(self.lib.rp_game_ended(self.g))

    def scores(self) -> np.ndarray:
        p = self.lib.rp_game_scores(self.g)
        return np.ctypeslib.as_array(p, shape=(4,)).copy()

    def live_scores(self) -> np.ndarray:
        buf = (ctypes.c_int32 * 4)()
        self.lib.rp_game_live_scores(self.g, buf)
        return np.frombuffer(buf, dtype=np.int32).copy()

    def close(self) -> None:
        if getattr(self, "g", None):
            self.lib.rp_game_free(self.g)
            self.g = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _msg(self, what: str, rc: int) -> str:
        return f"{what}: {RP_ERR_NAMES.get(rc, rc)}: {self._err.value.decode(errors='replace')}"

    # -- 观测 --------------------------------------------------------
    def obs(self, d: Decision) -> np.ndarray:
        return obs_view(d, self.obs_h).copy()

    def mask(self, d: Decision) -> np.ndarray:
        return mask_view(d).copy()


def play_greedy(game: Game, q_fn, seat_policy, max_rounds: int = 20000) -> np.ndarray:
    """跑完一局：每个决策点用 q_fn(obs_list)->q 贪心，返回终局分数。

    seat_policy: dict seat -> None（贪心）或 callable(game, dec, decs, q)。
    """
    while not game.ended():
        status, decs = game.poll()
        if status == RP_ARENA_END:
            game.commit([])
            continue
        obs = [game.obs(d) for d in decs]
        q = q_fn(obs)
        acts = []
        for i, d in enumerate(decs):
            m = game.mask(d)
            a = int(np.argmax(np.where(m, q[i], -np.inf)))
            acts.append((d.seat, a, -1))
        game.commit(acts)
        max_rounds -= 1
        if max_rounds <= 0:
            raise RuntimeError("play_greedy: too many rounds")
    return game.scores()
