"""librp.so 的 ctypes 绑定：向量化对局 session（RL 采样用）。

和 `python/mortal_c.py`（单座位 PlayerState 回放）互补：这里包的是
`src/session.c` 的 N 局锁步接口，一次 poll 拿到一批决策，批量推理后
一次 commit 写回。

约定：
- `Decision.obs` 是 numpy 视图，指向 C 内部缓冲，**下次 poll/commit 后失效**；
  需要跨轮保存时调用 `Decision.copy_obs()`。
- 同一个 session 不是线程安全的；每个 worker 进程各自 new 一个。
- `log_template` 里的 `%d` 会展开成局序号；传 None 则不写日志。
"""

from __future__ import annotations

import ctypes
import os
from typing import Iterable, List, Optional, Sequence

import numpy as np

RP_ACTION_SPACE = 46
RP_OBS_W = 34
RP_MAX_GAMES = 256
RP_OBS_H = {1: 938, 2: 942, 3: 934, 4: 1012}

RP_ERR_NAMES = {
    0: "RP_OK",
    -1: "RP_ERR_INVALID_ARG",
    -2: "RP_ERR_STATE",
    -3: "RP_ERR_OOM",
    -4: "RP_ERR_PARSE",
    -5: "RP_ERR_UNSUPPORTED",
    -6: "RP_ERR_IO",
    -7: "RP_ERR_INTERNAL",
}

_CANS_FIELDS = [
    "can_discard",
    "can_chi_low",
    "can_chi_mid",
    "can_chi_high",
    "can_pon",
    "can_daiminkan",
    "can_kakan",
    "can_ankan",
    "can_riichi",
    "can_tsumo_agari",
    "can_ron_agari",
    "can_ryukyoku",
]


class Cans(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint8) for name in _CANS_FIELDS] + [
        ("target_actor", ctypes.c_uint8)
    ]


class Action(ctypes.Structure):
    _fields_ = [
        ("game", ctypes.c_int),
        ("seat", ctypes.c_int),
        ("action", ctypes.c_int),
        ("kan_tile", ctypes.c_int),
    ]


class Decision(ctypes.Structure):
    _fields_ = [
        ("seat", ctypes.c_int),
        ("obs", ctypes.POINTER(ctypes.c_float)),
        ("mask", ctypes.POINTER(ctypes.c_uint8)),
        ("kan_obs", ctypes.POINTER(ctypes.c_float)),
        ("kan_mask", ctypes.POINTER(ctypes.c_uint8)),
        ("last_self_tsumo", ctypes.c_int),
        ("shanten", ctypes.c_int),
        ("at_furiten", ctypes.c_int),
        ("cans", Cans),
        ("last_kawa_tile", ctypes.c_int),
        ("akas_in_hand", ctypes.c_uint8 * 3),
        ("ankan", ctypes.c_uint8 * 4),
        ("n_ankan", ctypes.c_int),
        ("kakan", ctypes.c_uint8 * 4),
        ("n_kakan", ctypes.c_int),
    ]


def default_so() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    cand = [
        os.environ.get("MORTAL_C_SO"),
        os.path.join(here, "..", "..", "build", "librp.so"),
        "/home/process/dsh_Workspace/projects/game/mortal-c/build/librp.so",
    ]
    for p in cand:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("找不到 librp.so：先 `make lib`，或设置 MORTAL_C_SO")


def _check(lib, ctx, rc: int, what: str) -> None:
    if rc < 0:
        err = lib.rp_last_error(ctx)
        msg = err.decode(errors="replace") if err else ""
        raise RuntimeError(f"{what}: {RP_ERR_NAMES.get(rc, rc)}: {msg}")


class Session:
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
        if not 1 <= n_games <= RP_MAX_GAMES:
            raise ValueError(f"n_games 必须在 1..{RP_MAX_GAMES}")
        self.version = version
        self.obs_h = RP_OBS_H[version]
        self.lib = ctypes.CDLL(so_path or default_so())
        self._bind()
        nm = (ctypes.c_char * 32 * 4)()
        for i in range(4):
            raw = (names[i] if i < len(names) else f"rl{i}").encode()[:31]
            nm[i].value = raw
        err = ctypes.create_string_buffer(256)
        self.ctx = ctypes.c_void_p()
        self._session = self.lib.rp_session_new(
            n_games, version, 1 if refill else 0, nm, err, 256
        )
        if not self._session:
            raise RuntimeError(f"rp_session_new failed: {err.value.decode(errors='replace')}")
        self.lib.rp_session_set_gzip_level(self._session, gzip_level)
        self.lib.rp_session_set_need_obs(self._session, 1 if need_obs else 0)
        self.n_games = n_games
        self._err = err
        self._started = False

    def _bind(self) -> None:
        lib = self.lib
        lib.rp_last_error.argtypes = [ctypes.c_void_p]
        lib.rp_last_error.restype = ctypes.c_char_p
        lib.rp_session_new.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_char * 32),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.rp_session_new.restype = ctypes.c_void_p
        lib.rp_session_free.argtypes = [ctypes.c_void_p]
        lib.rp_session_set_need_obs.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rp_session_set_gzip_level.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rp_session_start.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.rp_session_start.restype = ctypes.c_int
        lib.rp_session_poll.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.rp_session_poll.restype = ctypes.c_int
        lib.rp_session_decisions.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.rp_session_decisions.restype = ctypes.POINTER(Decision)
        lib.rp_session_game_of.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rp_session_game_of.restype = ctypes.c_int
        lib.rp_session_commit.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(Action), ctypes.c_int,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.rp_session_commit.restype = ctypes.c_int
        lib.rp_session_done.argtypes = [ctypes.c_void_p]
        lib.rp_session_done.restype = ctypes.c_int
        lib.rp_session_finished.argtypes = [ctypes.c_void_p]
        lib.rp_session_finished.restype = ctypes.c_int
        lib.rp_session_result.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)
        ]
        lib.rp_session_result.restype = ctypes.c_int
        lib.rp_session_clear_results.argtypes = [ctypes.c_void_p]

    # -- 生命周期 -----------------------------------------------------
    def start(self, nonce_base: int = 0, key_base: int = 0,
              log_template: Optional[str] = None) -> None:
        self._check(self.lib.rp_session_start(
            self._session, nonce_base, key_base,
            log_template.encode() if log_template else None, self._err, 256,
        ), "rp_session_start")
        self._started = True

    def close(self) -> None:
        if getattr(self, "_session", None):
            self.lib.rp_session_free(self._session)
            self._session = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _check(self, rc: int, what: str) -> None:
        if rc < 0:
            msg = self._err.value.decode(errors="replace")
            raise RuntimeError(f"{what}: {RP_ERR_NAMES.get(rc, rc)}: {msg}")

    # -- 采样 ---------------------------------------------------------
    def poll(self) -> List[Decision]:
        """推进到下一批决策点，返回本轮所有可行动座位的决策。"""
        n = self.lib.rp_session_poll(self._session, self._err, 256)
        if n < 0:
            raise RuntimeError(f"rp_session_poll: {self._err.value.decode(errors='replace')}")
        cnt = ctypes.c_int(0)
        ptr = self.lib.rp_session_decisions(self._session, ctypes.byref(cnt))
        if cnt.value != n:
            raise RuntimeError(f"决策数不一致: {n} vs {cnt.value}")
        return [ptr[i] for i in range(n)]

    def game_of(self, idx: int) -> int:
        return self.lib.rp_session_game_of(self._session, idx)

    def commit(self, actions: Iterable[Sequence[int]]) -> None:
        """actions: [(game, seat, action, kan_tile), ...]，与上一轮 poll 一一对应。"""
        acts = list(actions)
        arr = (Action * len(acts))()
        for i, a in enumerate(acts):
            if len(a) == 2:
                game, seat = a  # 不允许：占位防止误用
                raise ValueError("actions 每项必须是 (game, seat, action, kan_tile)")
            arr[i].game = int(a[0])
            arr[i].seat = int(a[1])
            arr[i].action = int(a[2])
            arr[i].kan_tile = int(a[3]) if len(a) > 3 else -1
        self._check(self.lib.rp_session_commit(
            self._session, arr, len(acts), self._err, 256), "rp_session_commit")

    def done(self) -> bool:
        return bool(self.lib.rp_session_done(self._session))

    def finished(self) -> int:
        return self.lib.rp_session_finished(self._session)

    def results(self) -> np.ndarray:
        n = self.finished()
        out = np.zeros((n, 4), dtype=np.int32)
        for i in range(n):
            buf = (ctypes.c_int32 * 4)()
            rc = self.lib.rp_session_result(self._session, i, buf)
            if rc == 0:
                out[i] = np.frombuffer(buf, dtype=np.int32)
        return out

    def clear_results(self) -> None:
        self.lib.rp_session_clear_results(self._session)


def obs_view(dec: Decision, obs_h: int) -> np.ndarray:
    """Decision.obs 的 [obs_h,34] float32 视图（不复制）。"""
    return np.ctypeslib.as_array(dec.obs, shape=(obs_h, RP_OBS_W))


def mask_view(dec: Decision) -> np.ndarray:
    return np.ctypeslib.as_array(dec.mask, shape=(RP_ACTION_SPACE,))


def kan_obs_view(dec: Decision, obs_h: int) -> np.ndarray:
    return np.ctypeslib.as_array(dec.kan_obs, shape=(obs_h, RP_OBS_W))


if __name__ == "__main__":
    # 最小自检：跑 2 局 tsumogiri（can_discard 就打最后摸的牌），打印结果
    import sys

    with Session(2, version=3) as s:
        s.start(nonce_base=0, key_base=0, log_template=None)
        rounds = 0
        while rounds < 3000:
            decs = s.poll()
            if not decs:
                break
            acts = []
            for i, d in enumerate(decs):
                m = mask_view(d)
                a = int(np.flatnonzero(m[:37])[0]) if m[:37].any() else 45
                acts.append((s.game_of(i), d.seat, a, -1))
            s.commit(acts)
            rounds += 1
        print("rounds", rounds, "results", s.results().tolist())
