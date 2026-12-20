#!/usr/bin/env python3
"""我们的学生模型（ONNX）作为 mjai-reviewer 引擎。

协议：stdin 每行一个 mjai 事件；stdout 每行一个 JSON。
- 决策点：{"type":"none","meta":{"mask_bits":N,"q_values":[...],"shanten":k,"at_furiten":false}}
- 非决策点：{"type":"none","meta":{"mask_bits":0}}

用法（由 mjai-reviewer 调用）：
  MORTAL_REVIEW_MODE=1 ./student_engine.py <player_id>
"""
from __future__ import annotations

import json
import os
import sys
import faulthandler
faulthandler.enable()
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.advisor import bridge, model_state, suggest  # noqa: E402

WINDS = {"E": "E", "S": "S", "W": "W", "N": "N"}
TILES = [bridge.tile_str(i) for i in range(34)] + ["5mr", "5pr", "5sr"]
TILE_INDEX = {t: i for i, t in enumerate(TILES)}


def tile_id(t: str) -> int:
    return TILE_INDEX.get(t, 34)


def hand_counts(hand: list[str]) -> list[int]:
    c = [0] * 34
    for t in hand:
        i = tile_id(t)
        if i >= 34:
            c[4 if i == 34 else 13 if i == 35 else 22] += 1
        else:
            c[i] += 1
    return c


def shanten_std(counts: list[int], melds: int) -> int:
    best = 8
    cnt = list(counts)

    def rec(i: int, m: int, t: int, p: int) -> None:
        nonlocal best
        while i < 34 and cnt[i] == 0:
            i += 1
        if i == 34:
            mm = melds + m
            tt = min(t, 4 - mm) if mm < 4 else 0
            s = 8 - 2 * mm - tt - (1 if p else 0)
            if s < best:
                best = s
            return
        if cnt[i] >= 3:
            cnt[i] -= 3
            rec(i, m + 1, t, p)
            cnt[i] += 3
        if i < 27 and i % 9 <= 6 and cnt[i + 1] and cnt[i + 2]:
            cnt[i] -= 1; cnt[i + 1] -= 1; cnt[i + 2] -= 1
            rec(i, m + 1, t, p)
            cnt[i] += 1; cnt[i + 1] += 1; cnt[i + 2] += 1
        if cnt[i] >= 2 and not p:
            cnt[i] -= 2
            rec(i, m, t, 1)
            cnt[i] += 2
        if cnt[i] >= 2:
            cnt[i] -= 2
            rec(i, m, t + 1, p)
            cnt[i] += 2
        if i < 27 and i % 9 <= 7 and cnt[i + 1]:
            cnt[i] -= 1; cnt[i + 1] -= 1
            rec(i, m, t + 1, p)
            cnt[i] += 1; cnt[i + 1] += 1
        if i < 27 and i % 9 <= 6 and cnt[i + 2]:
            cnt[i] -= 1; cnt[i + 2] -= 1
            rec(i, m, t + 1, p)
            cnt[i] += 1; cnt[i + 2] += 1
        cnt[i] -= 1
        rec(i, m, t, p)
        cnt[i] += 1

    rec(0, 0, 0, 0)
    return best


def _alt5(t: str) -> str | None:
    m = {"5m": "5mr", "5mr": "5m", "5p": "5pr", "5pr": "5p", "5s": "5sr", "5sr": "5s"}
    return m.get(t)


def take_from_hand(hand: list, tile: str) -> bool:
    """从手牌移除一张；赤五/普通五视为同一种。"""
    if tile in hand:
        hand.remove(tile)
        return True
    a = _alt5(tile)
    if a and a in hand:
        hand.remove(a)
        return True
    return False


class Tracker:
    def __init__(self, me: int):
        self.me = me
        self.st: dict | None = None
        self.riichi = [False] * 4
        self.scores = [25000] * 4
        self.kyotaku = 0
        self.phase = 0
        self.turn = "idle"

    def start_kyoku(self, ev: dict) -> None:
        oya = int(ev.get("oya", 0))
        bakaze = ev.get("bakaze", "E")
        rel = (self.me - oya) % 4
        raw_scores = [int(x) for x in ev.get("scores", [25000] * 4)]
        scores = [raw_scores[(self.me + i) % 4] for i in range(4)]
        self.st = {
            "bakaze": bakaze,
            "jikaze": "ESWN"[rel],
            "kyoku": int(ev.get("kyoku", 1)),
            "honba": int(ev.get("honba", 0)),
            "kyotaku": int(ev.get("kyotaku", 0)),
            "scores": scores,
            "hand": list((ev.get("tehais") or [[]] * 4)[self.me]),
            "melds": [[], [], [], []],
            "rivers": [[], [], [], []],
            "dora": [ev.get("dora_marker")] if ev.get("dora_marker") else [],
            "ura": [],
            "wall_left": 70,
            "phase": 0,
            "last_tsumo": None,
            "last_discard": None,
            "last_discard_seat": None,
            "riichi": [False] * 4,
            "ippatsu": False,
        }
        self.riichi = [False] * 4
        self.scores = list(self.st["scores"])
        self.kyotaku = self.st["kyotaku"]
        self.phase = 0
        self.turn = "idle"

    def update(self, ev: dict) -> dict | None:
        t = ev.get("type")
        if t == "start_kyoku":
            self.start_kyoku(ev)
            return self.st
        if t == "start_game" or self.st is None:
            return self.st
        st = self.st
        me = self.me
        if t == "tsumo":
            a = int(ev.get("actor", 0)); arel = (a - me) % 4; p = ev.get("pai")
            st["wall_left"] = max(0, st["wall_left"] - 1)
            if arel == 0:
                st["hand"].append(p); st["last_tsumo"] = p
                self.turn = "myturn"
            else:
                self.turn = "idle"
            st["phase"] = 0
        elif t == "dahai":
            a = int(ev.get("actor", 0)); arel = (a - me) % 4; p = ev.get("pai")
            tsumo = bool(ev.get("tsumogiri"))
            if arel == 0:
                take_from_hand(st["hand"], p)
            st["last_discard"] = p; st["last_discard_seat"] = arel
            st["rivers"][arel].append({"tile": p, "tsumo": tsumo, "riichi": self.riichi[arel]})
            st["phase"] = 3 if arel != 0 else 0
            self.turn = "call" if arel != 0 else "idle"
        elif t in ("chi", "pon", "daiminkan"):
            a = int(ev.get("actor", 0)); arel = (a - me) % 4; pai = ev.get("pai")
            consumed = list(ev.get("consumed") or [])
            typ = {"chi": "chi", "pon": "pon", "daiminkan": "daiminkan"}[t]
            target = int(ev.get("target", -1))
            st["melds"][arel].append({"type": typ, "tiles": [pai] + consumed,
                                      "from": (target - me) % 4 if target >= 0 else -1})
            if arel == 0:
                if t == "daiminkan":
                    for _ in range(3):
                        take_from_hand(st["hand"], pai)
                else:
                    for c in consumed:
                        take_from_hand(st["hand"], c)
                if t == "daiminkan":
                    st["wall_left"] = max(0, st["wall_left"] - 1)
                # 大明杠后等补摸（tsumo）再做决策；吃/碰后直接出牌
                self.turn = "idle" if t == "daiminkan" else "myturn"
            else:
                self.turn = "idle"
            st["phase"] = 0
        elif t == "ankan":
            a = int(ev.get("actor", 0)); arel = (a - me) % 4
            # mjai 的 ankan 事件常只有 consumed，没有 pai 字段。
            pai = ev.get("pai") or ((ev.get("consumed") or [None])[0])
            if not pai:
                return st
            st["melds"][arel].append({"type": "ankan", "tiles": [pai] * 4, "from": -1})
            if arel == 0:
                for _ in range(4):
                    take_from_hand(st["hand"], pai)
                st["wall_left"] = max(0, st["wall_left"] - 1)
                self.turn = "idle"
            else:
                self.turn = "idle"
            st["phase"] = 0
        elif t == "kakan":
            a = int(ev.get("actor", 0)); arel = (a - me) % 4; pai = ev.get("pai")
            for m in st["melds"][arel]:
                if m["type"] == "pon" and m["tiles"] and m["tiles"][0] == pai:
                    m["type"] = "kakan"; m["tiles"].append(pai); break
            if arel == 0:
                take_from_hand(st["hand"], pai)
                st["wall_left"] = max(0, st["wall_left"] - 1)
            self.turn = "idle"
            st["phase"] = 0
        elif t == "reach":
            a = int(ev.get("actor", 0)); arel = (a - me) % 4
            self.riichi[arel] = True
            self.scores[arel] -= 1000
            st["riichi"] = list(self.riichi)
            st["scores"] = list(self.scores)
            st["phase"] = 0
            # reach 之后还要选择立直宣言牌；libriichi 在 reach 后仍置 can_discard。
            self.turn = "myturn" if arel == 0 else "idle"
        elif t == "reach_accepted":
            a = int(ev.get("actor", 0))
            self.kyotaku += 1000
            st["kyotaku"] = self.kyotaku
        elif t == "dora":
            if ev.get("dora_marker"):
                st["dora"] = list(st["dora"]) + [ev["dora_marker"]]
        elif t in ("hora", "ryukyoku"):
            self.turn = "idle"
            st["over"] = True
        return st


def _tile_of(label: int) -> str:
    if label < 34:
        return bridge.tile_str(label)
    return ("5mr", "5pr", "5sr")[label - 34]


def _base_tile(t: str) -> str:
    return {"5mr": "5m", "5pr": "5p", "5sr": "5s"}.get(t, t)


def _red_tile_if_held(t: str, hand: list[str]) -> str:
    """杠的 pai 若是五万/筒/索且手里有赤五，按 Mortal 的习惯用赤牌。"""
    red = {"5m": "5mr", "5p": "5pr", "5s": "5sr"}.get(_base_tile(t))
    return red if red and red in hand else _base_tile(t)


def label_event(label: int, me: int, st: dict, model=None,
                kan_tile: str | None = None) -> dict | None:
    """把 mask label 变成 mjai 动作事件（供 mjai-reviewer 比较）。

    st 内部座位是相对 0=自家；mjai 动作事件需要绝对 actor/target。
    ``model`` 是同一时刻的 libriichi 状态，用于区分 mask 42 的 daiminkan、
    ankan、kakan（libriichi 的 46 维动作空间里三者共用 42）。
    """
    if label == 45:
        return {"type": "none"}
    if label <= 36:
        t = _tile_of(label)
        return {"type": "dahai", "actor": me, "pai": t,
                "tsumogiri": st.get("last_tsumo") == t}
    if label == 37:
        return {"type": "reach", "actor": me}
    if label in (38, 39, 40):
        return None  # 吃的三种形状暂不推断，退化为 none
    rel = st.get("last_discard_seat")
    target = None if rel is None else (me + int(rel)) % 4
    if label == 41:
        t = st.get("last_discard")
        return {"type": "pon", "actor": me, "pai": t, "target": target,
                "consumed": [t, t]}
    if label == 42:
        # libriichi 的 mask[42] 同时表示大明杠/暗杠/加杠。优先用 libriichi 的
        # 候选把学生实际选到的杠类型还原出来；否则 mjai-reviewer 会把这个
        # 动作当成 Ankan，遇到真实 Kakan 时无法匹配。
        if model is not None:
            cans = model.ps.last_cans
            kakan = list(model.ps.kakan_candidates()) if getattr(cans, "can_kakan", False) else []
            ankan = list(model.ps.ankan_candidates()) if getattr(cans, "can_ankan", False) else []
            if kakan or ankan:
                tile = _base_tile(kan_tile) if kan_tile else (kakan or ankan)[0]
                if tile in kakan:
                    pai = _red_tile_if_held(tile, st.get("hand") or [])
                    return {"type": "kakan", "actor": me, "pai": pai,
                            "consumed": [tile, tile, tile]}
                if tile in ankan:
                    return {"type": "ankan", "actor": me, "consumed": [tile] * 4}
                # kan_select 没有给出具体牌时，退回到第一个候选
                if kakan:
                    pai = _red_tile_if_held(kakan[0], st.get("hand") or [])
                    return {"type": "kakan", "actor": me, "pai": pai,
                            "consumed": [kakan[0]] * 3}
                return {"type": "ankan", "actor": me, "consumed": [ankan[0]] * 4}
        t = st.get("last_discard")
        if t and (st["hand"].count(t) >= 3 or
                  sum(1 for c in st["hand"] if _base_tile(c) == _base_tile(t)) >= 3):
            return {"type": "daiminkan", "actor": me, "pai": t,
                    "target": target, "consumed": [t, t, t]}
        return None
    if label == 43:
        if st.get("last_tsumo") and len(st["hand"]) % 3 == 2:
            return {"type": "hora", "actor": me, "target": me, "pai": st["last_tsumo"]}
        return {"type": "hora", "actor": me, "target": target,
                "pai": st.get("last_discard")}
    if label == 44:
        return {"type": "ryukyoku", "actor": me}
    return None


def main() -> int:
    me = int(sys.argv[-1]) if len(sys.argv) > 1 else 0
    model = None
    sess = None
    tr = Tracker(me)
    out = sys.stdout
    n_kyoku = 0
    kyoku_rows: list[list[float]] = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if os.environ.get("SE_DUMP"):
            with open("/tmp/se_in.log", "a") as f:
                f.write(line + "\n")
        # 模型状态与 Tracker 并行维护：同一份 mjai 事件喂给 libriichi，
        # 输入特征与训练完全一致；Tracker 只负责给 label_event 提供牌河等展示信息。
        if ev.get("type") == "start_kyoku":
            model = model_state.ModelState(me)
        if model is not None:
            model.update(ev)
        st = tr.update(ev)
        if os.environ.get("SE_TRACE") and ev.get("type") in ("chi", "pon", "daiminkan", "ankan", "kakan", "dahai", "tsumo"):
            print("TRACE %s actor=%s me=%s handlen=%d melds=%s" % (ev.get("type"), ev.get("actor"), me,
                  len(st.get("hand") or []), [len(x) for x in st.get("melds", [])]),
                  file=sys.stderr, flush=True)
        ev_out = None
        meta = {"mask_bits": 0}
        if (model is not None and st is not None and tr.turn != "idle"
                and ev.get("type") not in ("start_game", "end_game", "end_kyoku")):
            try:
                if sess is None:
                    sess = suggest.load_session()
                if os.environ.get("SE_DUMP"):
                    with open("/tmp/se_state.json", "w") as f:
                        json.dump(st, f, ensure_ascii=False)
                import numpy as np

                obs, mask = model.encode()
                bits = 0
                for i, v in enumerate(mask):
                    if v:
                        bits |= 1 << i
                if tr.turn == "call" and not any(mask[38:45]):
                    bits = 0
                if bits.bit_count() > 1:
                    q = sess.run(None, {sess.get_inputs()[0].name: obs[None]})[0][0]
                    if not np.isfinite(q).all():
                        print("NAN at", json.dumps(ev, ensure_ascii=False), "hand", st["hand"],
                              "dora", st["dora"], "melds", st["melds"][0], "nanobs", int(np.isnan(obs).sum()),
                              file=sys.stderr, flush=True)
                    legal = [i for i in range(46) if mask[i]]
                    qs = [float(q[i]) if np.isfinite(q[i]) else 0.0 for i in legal]
                    best = max(legal, key=lambda i: q[i])
                    # mjai-reviewer 用 mask[42] 匹配真实杠动作时，暗杠/加杠需要
                    # meta.kan_select 里的具体牌（Daiminkan 的 label 为 None）。
                    # 这与 Mortal 的 agent 行为一致：存在 ankan/kakan 候选时附带
                    # 一次 at_kan_select 编码及对应 q 值。
                    kan_meta = None
                    kan_tile = None
                    cans = model.ps.last_cans
                    need_kan_select = bool(
                        getattr(cans, "can_ankan", False) or getattr(cans, "can_kakan", False))
                    if need_kan_select:
                        obs_k, mask_k = model.encode(True)
                        kan_bits = 0
                        for i, v in enumerate(mask_k):
                            if v:
                                kan_bits |= 1 << i
                        kan_legal = [i for i in range(46) if mask_k[i]]
                        if kan_legal:
                            qk = sess.run(None, {sess.get_inputs()[0].name: obs_k[None]})[0][0]
                            kan_qs = [float(qk[i]) if np.isfinite(qk[i]) else 0.0
                                      for i in kan_legal]
                            kan_meta = {"mask_bits": kan_bits, "q_values": kan_qs}
                            if best == 42:
                                tiles = [i for i in kan_legal if i < 34]
                                if tiles:
                                    kan_tile = _tile_of(max(tiles, key=lambda i: qk[i]))
                    ev_out = label_event(best, me, st, model=model, kan_tile=kan_tile)
                    if best in (43, 44):
                        tr.turn = "idle"
                    cnt = hand_counts(st["hand"])
                    sh = max(0, shanten_std(cnt, len(st["melds"][0])))  # -1(和了) 按听牌算
                    meta = {"mask_bits": bits, "q_values": qs, "shanten": sh,
                            "at_furiten": False}
                    if kan_meta is not None:
                        meta["kan_select"] = kan_meta
            except Exception as e:  # noqa: BLE001
                print(f"student_engine: {e}", file=sys.stderr, flush=True)
                if os.environ.get("SE_DUMP"):
                    print("  ev=%s\n  hand=%s\n  melds=%s" % (json.dumps(ev, ensure_ascii=False)[:160],
                          st.get("hand"), st.get("melds")), file=sys.stderr, flush=True)
        if ev.get("type") == "start_kyoku":
            n_kyoku += 1
            try:
                _g = {"E": 0, "S": 4, "W": 8, "N": 12}.get(str(ev.get("bakaze")), 0)
                _g += int(ev.get("kyoku", 1)) - 1
                _sc = [float(x) / 25000.0 for x in (ev.get("scores") or [25000] * 4)]
                kyoku_rows.append([_g, int(ev.get("honba", 0)), int(ev.get("kyotaku", 0)),
                                   int(ev.get("oya", _g % 4))] + _sc)
            except Exception:
                pass
        if ev_out is None:
            ev_out = {"type": "none"}
        if meta.get("mask_bits", 0) > 1:
            ev_out["meta"] = meta
        out.write(json.dumps(ev_out) + "\n")
        out.flush()
        if os.environ.get("SE_DUMP"):
            with open("/tmp/se_out.log", "a") as f:
                f.write(json.dumps(ev_out, ensure_ascii=False) + "\n")
    uniform = [[0.25, 0.25, 0.25, 0.25] for _ in range(4)]
    phis = None
    grp_path = os.environ.get("SE_GRP") or str(ROOT / "build" / "models" / "grp8a.pth")
    if kyoku_rows and os.path.exists(grp_path):
        try:
            import torch
            from tools.advisor.train_grp import GRP
            ck = torch.load(grp_path, map_location="cpu")
            m = GRP(ck.get("hidden", 64), ck.get("layers", 2), ck.get("inp", 8)); m.load_state_dict(ck["state_dict"]); m.eval()
            phis = []
            with torch.no_grad():
                for k in range(1, len(kyoku_rows) + 1):
                    x = torch.tensor([kyoku_rows[:k]], dtype=torch.float32)
                    mat = m.matrix(m(x, torch.tensor([k])))[0]
                    phis.append(mat.tolist())
        except Exception as e:  # noqa: BLE001
            print(f"GRP failed: {e}", file=sys.stderr, flush=True)
            phis = None
    if not phis:
        phis = [uniform for _ in range(max(1, n_kyoku))]
    out.write(json.dumps({"model_tag": "riichi_dagger_v4", "phi_matrix": phis}) + "\n")
    out.flush()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        # mjai-reviewer 读完最后一行后可能先关闭 stdin；这里仍在写结尾的
        # model_tag 时就会触发 BrokenPipe。这是正常收尾，不应让外层误以为
        # 学生引擎失败而回退到 Mortal。
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except OSError:
            pass
        sys.exit(0)
