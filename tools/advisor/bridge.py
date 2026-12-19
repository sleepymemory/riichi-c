"""ctypes 桥：state.json ↔ rp_snapshot ↔ obs 向量。

依赖 build/librp.so（make 产物）。用作：
- embed.py：把标注后的 state.json 编码成 obs.npy / mask.npy；
- roundtrip_test.py：在真实牌谱上做 快照→重建→再编码 的对拍。
"""
from __future__ import annotations

import ctypes as C
import json
from pathlib import Path

from tools.advisor.schema import AKA_BASE, KIND_INDEX, KINDS, norm_tile

AKA_ID = {"5mr": 34, "5pr": 35, "5sr": 36}
BAKAZE = {"E": 27, "S": 28, "W": 29, "N": 30}


def tile_id(t: str) -> int:
    t = norm_tile(t)
    if t in AKA_ID:
        return AKA_ID[t]
    return KIND_INDEX[t]


def tile_str(i: int) -> str:
    if i >= 34:
        return ("5mr", "5pr", "5sr")[i - 34]
    return KINDS[i]


class Cans(C.Structure):
    _fields_ = [(n, C.c_uint8) for n in (
        "can_discard", "can_chi_low", "can_chi_mid", "can_chi_high", "can_pon",
        "can_daiminkan", "can_kakan", "can_ankan", "can_riichi", "can_tsumo_agari",
        "can_ron_agari", "can_ryukyoku", "target_actor")]


class SnapKawa(C.Structure):
    _fields_ = [("tile", C.c_uint8), ("tsumogiri", C.c_uint8), ("riichi", C.c_uint8),
                ("called", C.c_uint8), ("consumed", C.c_uint8 * 2), ("kan_len", C.c_uint8),
                ("kan", C.c_uint8 * 4)]


class SnapMeld(C.Structure):
    _fields_ = [("type", C.c_uint8), ("from_", C.c_uint8), ("len", C.c_uint8),
                ("tiles", C.c_uint8 * 4)]


class Snapshot(C.Structure):
    _fields_ = [
        ("bakaze", C.c_uint8), ("jikaze", C.c_uint8), ("kyoku", C.c_uint8),
        ("honba", C.c_uint8), ("kyotaku", C.c_uint8),
        ("scores", C.c_int32 * 4),
        ("hand", C.c_uint8 * 34), ("hand_aka", C.c_uint8 * 3),
        ("n_melds", C.c_uint8 * 4), ("melds", SnapMeld * 16),
        ("n_kawa", C.c_uint8 * 4), ("kawa", SnapKawa * 160),
        ("dora", C.c_uint8 * 5), ("n_dora", C.c_uint8),
        ("ura", C.c_uint8 * 5), ("n_ura", C.c_uint8),
        ("wall_left", C.c_uint8), ("phase", C.c_uint8),
        ("last_tsumo", C.c_uint8), ("last_discard", C.c_uint8),
        ("last_discard_seat", C.c_uint8), ("riichi", C.c_uint8 * 4),
        ("riichi_accepted", C.c_uint8 * 4), ("doras_seen", C.c_uint8),
        ("keep_discards", C.c_uint8 * 34), ("next_discards", C.c_uint8 * 34),
        ("ippatsu", C.c_uint8),
    ]


class Config(C.Structure):
    _fields_ = [("obs_version", C.c_uint32), ("flags", C.c_uint32)]


class Engine:
    def __init__(self, so_path: str, obs_version: int = 4):
        self.lib = C.CDLL(so_path)
        lib = self.lib
        lib.rp_init.argtypes = [C.POINTER(C.c_void_p), C.POINTER(Config)]
        lib.rp_init.restype = C.c_int
        lib.rp_free.argtypes = [C.c_void_p]
        lib.rp_ps_new.argtypes = [C.c_void_p, C.c_uint8, C.POINTER(C.c_void_p)]
        lib.rp_ps_new.restype = C.c_int
        lib.rp_ps_free.argtypes = [C.c_void_p]
        lib.rp_ps_update.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(Cans)]
        lib.rp_ps_update.restype = C.c_int
        lib.rp_ps_encode.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_float), C.POINTER(C.c_uint8)]
        lib.rp_ps_encode.restype = C.c_int
        lib.rp_ps_from_snapshot.argtypes = [C.c_void_p, C.POINTER(Snapshot), C.POINTER(Cans)]
        lib.rp_ps_from_snapshot.restype = C.c_int
        lib.rp_ps_to_snapshot.argtypes = [C.c_void_p, C.POINTER(Snapshot)]
        lib.rp_ps_to_snapshot.restype = C.c_int
        lib.rp_obs_shape.argtypes = [C.c_uint32, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
        lib.rp_obs_shape.restype = C.c_uint32
        lib.rp_last_error.argtypes = [C.c_void_p]
        lib.rp_last_error.restype = C.c_char_p
        self.obs_version = obs_version
        self.ctx = C.c_void_p()
        cfg = Config(obs_version, 0)
        rc = lib.rp_init(C.byref(self.ctx), C.byref(cfg))
        if rc != 0:
            raise RuntimeError(f"rp_init: {rc}")
        h, w = C.c_uint32(), C.c_uint32()
        lib.rp_obs_shape(obs_version, C.byref(h), C.byref(w))
        self.obs_h, self.obs_w = h.value, w.value

    def close(self):
        if self.ctx:
            self.lib.rp_free(self.ctx)
            self.ctx = C.c_void_p()

    def new_ps(self, seat: int = 0) -> C.c_void_p:
        out = C.c_void_p()
        rc = self.lib.rp_ps_new(self.ctx, seat, C.byref(out))
        if rc != 0:
            raise RuntimeError(f"rp_ps_new: {rc}")
        return out

    def err(self) -> str:
        return (self.lib.rp_last_error(self.ctx) or b"").decode("utf-8", "replace")

    def update(self, ps, line: bytes) -> Cans:
        cans = Cans()
        rc = self.lib.rp_ps_update(ps, line, C.byref(cans))
        if rc != 0:
            raise RuntimeError(f"update rc={rc}: {self.err()}")
        return cans


def snapshot_from_state(st: dict) -> Snapshot:
    s = Snapshot()
    s.bakaze = BAKAZE[st.get("bakaze", "E")]
    s.jikaze = BAKAZE[st.get("jikaze", "E")]
    s.kyoku = int(st.get("kyoku", 1))
    s.honba = int(st.get("honba", 0))
    s.kyotaku = int(st.get("kyotaku", 0))
    for i, v in enumerate(st.get("scores", [25000] * 4)):
        s.scores[i] = int(v)

    for t in st.get("hand", []):
        tid = tile_id(t)
        if tid >= 34:
            k = tid - 34
            s.hand_aka[k] += 1
            s.hand[(4, 13, 22)[k]] += 1  # 赤5m=4, 赤5p=13, 赤5s=22
        else:
            s.hand[tid] += 1

    for p, melds in enumerate(st.get("melds", [])):
        rp_ = p
        for m in melds:
            idx = s.n_melds[rp_]
            if idx >= 4:
                break
            sm = s.melds[rp_ * 4 + idx]
            types = {"chi": 0, "pon": 1, "daiminkan": 2, "ankan": 3, "kakan": 4,
                     # 识别器只给出泛化类型；四张同牌先按暗杠编码，避免缺键直接崩。
                     "kan": 3}
            sm.type = types[m.get("type", "pon")]
            sm.from_ = int(m.get("from", -1)) & 0xFF
            sm.len = len(m["tiles"])
            for k, t in enumerate(m["tiles"]):
                sm.tiles[k] = tile_id(t)
            s.n_melds[rp_] = idx + 1

    for p, river in enumerate(st.get("rivers", [])):
        rp_ = p
        for i, r in enumerate(river):
            if i >= 40:
                break
            sk = s.kawa[rp_ * 40 + i]
            if isinstance(r, dict):
                sk.tile = tile_id(r["tile"])
                sk.tsumogiri = int(bool(r.get("tsumo", False)))
            else:
                sk.tile = tile_id(r)
                sk.tsumogiri = 0
                sk.riichi = 0
            if isinstance(r, dict):
                sk.riichi = int(bool(r.get("riichi", False)))
        s.n_kawa[rp_] = min(len(river), 40)

    for i, t in enumerate(st.get("dora", [])):
        s.dora[i] = tile_id(t)
        s.n_dora = i + 1
    for i, t in enumerate(st.get("ura", [])):
        s.ura[i] = tile_id(t)
        s.n_ura = i + 1

    s.wall_left = int(st.get("wall_left", 70))
    s.phase = int(st.get("phase", 0))
    s.last_tsumo = 0xFF if st.get("last_tsumo") in (None, "") else tile_id(st["last_tsumo"])
    s.last_discard = 0xFF if st.get("last_discard") in (None, "") else tile_id(st["last_discard"])
    seat = st.get("last_discard_seat")
    s.last_discard_seat = 0xFF if seat is None else int(seat)
    for p, v in enumerate(st.get("riichi", [False] * 4)):
        s.riichi[p] = int(bool(v))
    s.ippatsu = int(bool(st.get("ippatsu", False)))
    return s


def _validate(st):
    """防御：快照不合法时直接抛错，避免 C 侧越界（曾因脏状态 segfault）。"""
    hand = st.get("hand") or []
    melds = st.get("melds") or [[] for _ in range(4)]
    me = int(st.get("me", 0))
    # 杠按 3 张计：11 张手牌 + 大明杠(4) 合法
    _tot = len(hand) + 3 * len(melds[me])
    if _tot not in (13, 14):
        raise ValueError("hand+meld total=%d me=%d hand=%d mymelds=%d allmelds=%s" %
                         (_tot, me, len(hand), len(melds[me]), [len(x) for x in melds]))
    from collections import Counter
    for t, n in Counter(hand).items():
        if n > 4:
            raise ValueError("tile %s x%d" % (t, n))
    for m in melds:
        for x in m:
            if len(x["tiles"]) not in (3, 4):
                raise ValueError("meld len %d" % len(x["tiles"]))
    if len(st.get("dora") or []) > 5 or len(st.get("ura") or []) > 5:
        raise ValueError("dora count")
    if len(st.get("scores") or []) != 4:
        raise ValueError("scores")


def encode_state(eng: Engine, st: dict):
    """state dict → (obs bytes, mask bytes, cans)。"""
    _validate(st)
    snap = snapshot_from_state(st)
    ps = eng.new_ps(0)
    try:
        cans = Cans()
        rc = eng.lib.rp_ps_from_snapshot(ps, C.byref(snap), C.byref(cans))
        if rc != 0:
            raise RuntimeError(f"from_snapshot rc={rc}: {eng.err()}")
        at_kan = 1 if int(st.get("phase", 0)) == 2 else 0
        n = eng.obs_h * eng.obs_w
        buf = (C.c_float * n)()
        mask = (C.c_uint8 * 46)()
        rc = eng.lib.rp_ps_encode(ps, at_kan, buf, mask)
        if rc != 0:
            raise RuntimeError(f"encode rc={rc}: {eng.err()}")
        import numpy as np
        obs = np.ctypeslib.as_array(buf).reshape(eng.obs_h, eng.obs_w).copy()
        return obs, bytes(mask), cans
    finally:
        eng.lib.rp_ps_free(ps)


def main(argv=None):
    import argparse
    import numpy as np
    ap = argparse.ArgumentParser(description="state.json → obs.npy / mask.npy")
    ap.add_argument("--so", default=str(Path(__file__).resolve().parents[2] / "build" / "librp.so"))
    ap.add_argument("--version", type=int, default=4)
    ap.add_argument("json_path", nargs="+")
    args = ap.parse_args(argv)
    eng = Engine(args.so, args.version)
    for p in args.json_path:
        st = json.loads(Path(p).read_text(encoding="utf-8"))
        obs, mask, cans = encode_state(eng, st)
        out = Path(p).with_suffix(".npy")
        np.save(out, obs)
        Path(p).with_suffix(".mask.bin").write_bytes(mask)
        print(f"{p} → {out} {obs.shape} mask={mask.hex()}")


if __name__ == "__main__":
    main()
