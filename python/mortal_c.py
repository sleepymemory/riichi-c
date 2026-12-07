"""mortal-c 的 Python ctypes 回接。

用途：不想用 Rust `libriichi` 绑定、又想在 Python 里访问 C 环境（A/B 对照、
渐进替换）时，直接加载 `build/librp.so`。

示例：
    from mortal_c import MortalC
    env = MortalC(version=4)
    with env.player(seat=0) as ps:
        cans = ps.update('{"type":"start_game",...}')
        obs, mask = ps.encode_obs()
"""

from __future__ import annotations

import ctypes
import os
from typing import Iterable, List, Sequence

import numpy as np

RP_OBS_W = 34
RP_ACTION_SPACE = 46
RP_WALL_LEN = 136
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


class Config(ctypes.Structure):
    _fields_ = [("obs_version", ctypes.c_uint32), ("flags", ctypes.c_uint32)]


def _default_so():
    here = os.path.dirname(os.path.abspath(__file__))
    cand = [
        os.environ.get("MORTAL_C_SO"),
        os.path.join(here, "..", "build", "librp.so"),
        "/home/process/dsh_Workspace/projects/game/mortal-c/build/librp.so",
    ]
    for p in cand:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(
        "找不到 librp.so：先 `make lib`，或用 MORTAL_C_SO 指定路径"
    )


class PlayerState:
    """单个座位的 PlayerState；由 MortalC.player() 创建，别手动构造。"""

    def __init__(self, env: "MortalC", seat: int):
        self._env = env
        self._lib = env.lib
        self._ps = ctypes.c_void_p()
        rc = self._lib.rp_ps_new(env.ctx, ctypes.c_uint8(seat), ctypes.byref(self._ps))
        env._check(rc, "rp_ps_new")
        self.seat = seat

    # -- 生命周期 -----------------------------------------------------
    def close(self):
        if self._ps:
            self._lib.rp_ps_free(self._ps)
            self._ps = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    # -- 事件 ---------------------------------------------------------
    def update(self, mjai_json: str | bytes) -> Cans:
        line = mjai_json.encode() if isinstance(mjai_json, str) else mjai_json
        cans = Cans()
        rc = self._lib.rp_ps_update(self._ps, line, ctypes.byref(cans))
        self._env._check(rc, "rp_ps_update")
        return cans

    def encode_obs(self, at_kan_select: bool = False):
        obs = np.zeros((self._env.obs_h, RP_OBS_W), dtype=np.float32)
        mask = np.zeros(RP_ACTION_SPACE, dtype=np.uint8)
        rc = self._lib.rp_ps_encode_obs(
            self._ps,
            ctypes.c_int(1 if at_kan_select else 0),
            obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        self._env._check(rc, "rp_ps_encode_obs")
        return obs, mask.astype(bool)


class MortalC:
    """一个 ctx 对应一组串行调用的 PlayerState（不要跨线程共享 ctx）。"""

    def __init__(self, so_path: str | None = None, version: int = 4):
        self.lib = ctypes.CDLL(so_path or _default_so())
        self._bind()
        self.version = version
        self.ctx = ctypes.c_void_p()
        cfg = Config(obs_version=version, flags=0)
        self._check(self.lib.rp_init(ctypes.byref(self.ctx), ctypes.byref(cfg)), "rp_init")
        h = ctypes.c_uint32()
        w = ctypes.c_uint32()
        if self.lib.rp_obs_shape(version, ctypes.byref(h), ctypes.byref(w)) == 0:
            self.close()
            raise ValueError(f"非法观测版本 {version}")
        self.obs_h, self.obs_w = h.value, w.value
        if self.obs_w != RP_OBS_W:
            self.close()
            raise RuntimeError(f"obs_w={self.obs_w} != {RP_OBS_W}")

    def _bind(self):
        lib = self.lib
        u32 = ctypes.c_uint32
        lib.rp_abi_version.restype = u32
        lib.rp_version_string.restype = ctypes.c_char_p
        lib.rp_obs_shape.argtypes = [u32, ctypes.POINTER(u32), ctypes.POINTER(u32)]
        lib.rp_obs_shape.restype = u32
        lib.rp_init.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(Config)]
        lib.rp_init.restype = ctypes.c_int
        lib.rp_free.argtypes = [ctypes.c_void_p]
        lib.rp_last_error.argtypes = [ctypes.c_void_p]
        lib.rp_last_error.restype = ctypes.c_char_p
        lib.rp_deal_from_seed.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.rp_deal_from_seed.restype = ctypes.c_int
        lib.rp_ps_new.argtypes = [ctypes.c_void_p, ctypes.c_uint8,
                                  ctypes.POINTER(ctypes.c_void_p)]
        lib.rp_ps_new.restype = ctypes.c_int
        lib.rp_ps_free.argtypes = [ctypes.c_void_p]
        lib.rp_ps_update.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                     ctypes.POINTER(Cans)]
        lib.rp_ps_update.restype = ctypes.c_int
        lib.rp_ps_update_n.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                       ctypes.c_char_p, ctypes.POINTER(Cans)]
        lib.rp_ps_update_n.restype = ctypes.c_int
        lib.rp_ps_encode_obs.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.rp_ps_encode_obs.restype = ctypes.c_int

    # -- 工具 ---------------------------------------------------------
    def _check(self, rc: int, what: str):
        if rc < 0:
            err = self.lib.rp_last_error(self.ctx)
            msg = err.decode(errors="replace") if err else ""
            raise RuntimeError(f"{what}: {RP_ERR_NAMES.get(rc, rc)}: {msg}")

    def player(self, seat: int) -> PlayerState:
        return PlayerState(self, seat)

    def deal_from_seed(self, nonce: int, key: int, kyoku: int, honba: int) -> np.ndarray:
        wall = np.zeros(RP_WALL_LEN, dtype=np.uint8)
        rc = self.lib.rp_deal_from_seed(
            ctypes.c_uint64(nonce), ctypes.c_uint64(key),
            ctypes.c_uint8(kyoku), ctypes.c_uint8(honba),
            wall.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        self._check(rc, "rp_deal_from_seed")
        return wall

    def update_batch(self, ps: Sequence[PlayerState], mjai_json: str) -> List[Cans]:
        """一次解析、多座位应用（同 ctx）。"""
        arr = (ctypes.c_void_p * len(ps))(*[p._ps for p in ps])
        cans = (Cans * len(ps))()
        rc = self.lib.rp_ps_update_n(arr, len(ps), mjai_json.encode(),
                                     cans if ps else None)
        self._check(rc, "rp_ps_update_n")
        return list(cans)

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.rp_free(self.ctx)
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


def replay(path: str, version: int = 4) -> Iterable[tuple]:
    """把一行行 mjai JSONL 喂给 4 个座位，逐步 yield (line_no, cans[4])。"""
    env = MortalC(version=version)
    players = [env.player(i) for i in range(4)]
    try:
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.rstrip("\n")
                if not line:
                    continue
                yield i, env.update_batch(players, line)
    finally:
        for p in players:
            p.close()
        env.close()
