"""OCR/Tracker 状态 → libriichi 事件 → 与训练一致的 obs/mask。

训练（``train/data.py``）用 Mortal 的 libriichi 增量 PlayerState；复盘与
悬浮窗此前用 C bridge，特征并不等价。这里把实时 OCR 的可见状态重建为
mjai 事件流：

* 开局从无牌河、无副露的状态开始；
* 中途接入且没有副露/立直/Kan 时，用可见牌河合成一段无鸣牌历史；
* 之后每帧根据手牌/牌河/副露/宝牌/立直变化增量补发事件。

无法从单帧可靠恢复的历史（例如已经鸣牌的中途局面、对手是否摸切）会在
``warnings`` 中说明。调用方在 ``ready`` 为假时应显示等待，而不是继续用
旧编码器给出看似正常、实际 OOD 的建议。
"""
from __future__ import annotations

import copy
from collections import Counter
from typing import Any

import numpy as np

from tools.advisor.model_state import ModelState

SIDES = ("self", "right", "top", "left")
AKA = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}
JIKAZE_IDX = {"E": 0, "S": 1, "W": 2, "N": 3}
TILE_NAMES = (
    [f"{n}m" for n in range(1, 10)]
    + [f"{n}p" for n in range(1, 10)]
    + [f"{n}s" for n in range(1, 10)]
    + list("ESWNPFC")
)


class LiveModelError(RuntimeError):
    """实时状态无法安全地映射成 libriichi 事件。"""


def base(tile: str) -> str:
    return AKA.get(str(tile), str(tile))


def _fifth_tile_error(exc: BaseException) -> bool:
    return "attempt to witness the fifth" in str(exc)


def _river_tiles(seq) -> list[str]:
    out = []
    for r in seq or []:
        if isinstance(r, dict):
            out.append(str(r.get("tile", "")))
        else:
            out.append(str(r))
    return out


def _meld_group(m) -> tuple[str, tuple[str, ...]]:
    if isinstance(m, dict):
        kind = str(m.get("type") or "")
        tiles = tuple(str(t) for t in (m.get("tiles") or []))
    else:
        kind = ""
        tiles = tuple(str(t) for t in (m or []))
    return kind, tiles


def _meld_list(seq) -> list[tuple[str, tuple[str, ...]]]:
    return [_meld_group(m) for m in (seq or [])]


def _snapshot(st: dict[str, Any]) -> dict[str, Any]:
    """只保留重建事件需要的字段，避免持有 Tracker 的可变 state。"""
    rivers = [_river_tiles(st.get("rivers", [None] * 4)[i]) if i < len(st.get("rivers") or []) else []
              for i in range(4)]
    melds = [_meld_list((st.get("melds") or [None] * 4)[i]) if i < len(st.get("melds") or []) else []
             for i in range(4)]
    return {
        "bakaze": st.get("bakaze"),
        "jikaze": st.get("jikaze"),
        "kyoku": st.get("kyoku"),
        "honba": st.get("honba"),
        "kyotaku": st.get("kyotaku"),
        "wall_left": st.get("wall_left"),
        "scores": list(st.get("scores") or []),
        "dora": list(st.get("dora") or []),
        "riichi": list(st.get("riichi") or [False] * 4),
        "riichi_accepted": list(st.get("riichi_accepted") or [False] * 4),
        "hand": list(st.get("hand") or []),
        "rivers": rivers,
        "melds": melds,
        "last_tsumo": st.get("last_tsumo"),
        "hand_drawn": st.get("hand_drawn"),
        "last_discard": st.get("last_discard"),
        "last_discard_seat": st.get("last_discard_seat"),
    }


def _ps_counts(ps) -> Counter:
    return Counter({TILE_NAMES[i]: int(n) for i, n in enumerate(ps.tehai) if n})


def _need_counts(hand: list[str], prev: list[str], consumed: list[str]) -> Counter:
    """当前手牌 + 被消耗牌 - 上一手牌 = 这期间摸到的牌。"""
    return (Counter(base(t) for t in hand)
            + Counter(base(t) for t in consumed)
            - Counter(base(t) for t in prev))


def _is_red(tile: str) -> bool:
    return str(tile) != base(tile)


def _red_count(tiles) -> int:
    return sum(1 for t in (tiles or []) if _is_red(str(t)))


def _pick_actual(base_name: str, candidates, want_red: bool | None = None) -> str:
    for t in candidates or []:
        if base(t) == base_name and (want_red is None or _is_red(t) == want_red):
            return str(t)
    for t in candidates or []:
        if base(t) == base_name:
            return str(t)
    return base_name


# 局 key 单帧抖动保护：bakaze/kyoku/honba 连续 2 帧一致才认作换局。
ROUND_KEY_CONFIRM_FRAMES = 2


class LiveModel:
    """把 ``live.Tracker`` 的状态同步到 libriichi PlayerState。"""

    def __init__(self, me: int = 0, version: int = 4):
        self.me = int(me)
        self.version = int(version)
        self.model: ModelState | None = None
        self.events: list[dict[str, Any]] = []
        self.prev: dict[str, Any] | None = None
        self.round_key: tuple | None = None
        self.ready = False
        self.error: str | None = None
        self.warnings: list[str] = []
        self._riichi_done = [False] * 4
        self._riichi_pending = {}
        self._no_draw = [False] * 4
        self._pending_key: tuple | None = None
        self._pending_key_n = 0

    # --------------------------------------------------------------- lifecycle
    def reset(self) -> None:
        self.model = None
        self.events = []
        self.prev = None
        self.ready = False
        self.error = None
        self.warnings = []
        self._riichi_done = [False] * 4
        self._riichi_pending = {}
        self._no_draw = [False] * 4
        self._pending_key = None
        self._pending_key_n = 0

    def _emit(self, model: ModelState | None, events: list[dict[str, Any]],
              event: dict[str, Any]) -> ModelState:
        if model is None:
            model = ModelState(self.me, self.version)
        model.update(event)
        events.append(event)
        return model

    def _round_key_of(self, st: dict[str, Any]):
        return (st.get("bakaze"), st.get("kyoku"), st.get("honba"))

    @staticmethod
    def _empty_round(st: dict[str, Any]) -> bool:
        return (not st.get("hand")
                and all(not _river_tiles(x) for x in (st.get("rivers") or []))
                and all(not (x or []) for x in (st.get("melds") or [])))

    def _changed(self, st: dict[str, Any], cur: dict[str, Any]) -> bool:
        old = self.prev or {}
        if cur["hand"] != old.get("hand"):
            return True
        if cur["rivers"] != old.get("rivers"):
            return True
        if cur["melds"] != old.get("melds"):
            return True
        if cur["riichi"] != old.get("riichi"):
            return True
        if cur["dora"] != old.get("dora"):
            return True
        return False

    # ------------------------------------------------------------------- sync
    def sync(self, st: dict[str, Any]) -> bool:
        """同步一帧 Tracker 状态；成功返回 True。

        单帧 OCR 误读造成的矛盾事件不能丢掉已经建好的模型：增量同步失败时
        把事件流、模型和内部状态回滚到本帧之前，保留上一帧已同步的状态，
        下一帧继续尝试（下一帧开头会清掉 ``error``）。因此失败帧返回 False
        且 ``error`` 非空，但 ``ready`` 仍可为 True，调用方可继续用上一帧的
        模型给出建议。
        """
        self.error = None
        if not st:
            return self.ready
        try:
            key = self._round_key_of(st)
            if self.model is not None and self._empty_round(st):
                # 牌桌清空（局间/结果画面）：立即复位，不等 key 确认。
                self.reset()
            elif self.model is not None and key != self.round_key:
                # 单帧 OCR 把 bakaze/kyoku 误读成相邻局时不能立刻 reset——
                # 否则本局中途重建失败，模型会卡到下一局（g3 f04409–f04418）。
                if key == self._pending_key:
                    self._pending_key_n += 1
                else:
                    self._pending_key, self._pending_key_n = key, 1
                if self._pending_key_n < ROUND_KEY_CONFIRM_FRAMES:
                    self.error = (f"round key change pending ({self._pending_key_n}/"
                                  f"{ROUND_KEY_CONFIRM_FRAMES}): {self.round_key} -> {key}")
                    return False
                self.reset()
            else:
                self._pending_key = None
                self._pending_key_n = 0
            if self.model is None or not self.ready:
                self.round_key = key
                if self._try_start(st):
                    self.prev = _snapshot(st)
                    self.ready = True
                    return True
                return False

            cur = _snapshot(st)
            if self._changed(st, cur):
                saved_events = copy.deepcopy(self.events)
                saved_no_draw = list(self._no_draw)
                saved_riichi_done = list(self._riichi_done)
                saved_riichi_pending = dict(self._riichi_pending)
                saved_warnings = list(self.warnings)
                try:
                    self._sync_incremental(st, cur)
                    self._check_hand(cur)
                except Exception:
                    self.events = saved_events
                    self.model = self._replay(self.events)
                    self._no_draw = saved_no_draw
                    self._riichi_done = saved_riichi_done
                    self._riichi_pending = saved_riichi_pending
                    self.warnings = saved_warnings
                    self.ready = True
                    raise
            self.prev = cur
            return True
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            if self.model is None or not self.ready:
                # 还没建好模型（开局/换局重建失败）：仍然清空，等下一帧重试。
                self.reset()
                self.round_key = self._round_key_of(st)
            self.error = err
            return False

    def encode(self):
        if not self.ready or self.model is None:
            raise LiveModelError(self.error or "live model is not synchronized yet")
        obs, mask = self.model.encode()
        self._fix_rank(obs)
        return obs, mask

    def encode_with(self, extra_events):
        """在事件流末尾追加事件重放后编码（不修改当前模型）。

        用于“模型首选立直，想显示宣言舍牌”：追加 reach 事件后，libriichi 的
        弃牌 mask 才限制为宣言舍牌候选。任何非法追加由调用方捕获。
        """
        if self.model is None:
            raise LiveModelError(self.error or "live model is not synchronized yet")
        ms = ModelState(self.me, self.version)
        for ev in self.events:
            ms.update(ev)
        for ev in extra_events:
            ms.update(ev)
        obs, mask = ms.encode()
        self._fix_rank(obs)
        return obs, mask

    def _fix_rank(self, obs):
        """按训练时 libriichi 的绝对座位顺序计算并列名次。

        实时只知自家相对座位和当前 `kyoku/jikaze`。牌谱中座位 0 是第一局
        的庄家，之后逐局轮转，所以 ``oya_abs = (kyoku - 1) % 4``、``self_abs = (oya_abs + jikaze) % 4``。
        libriichi 的 ``get_rank`` 会把相对分数旋转回绝对座位后稳定排序；直接用
        ``player_id=0`` 编码时并列名次会按相对座位排，与训练输入不同。
        """
        st = self.prev or {}
        try:
            kyoku = int(st.get("kyoku") or 1)
            wind = JIKAZE_IDX[st.get("jikaze")]
            scores_rel = [int(x) for x in st.get("scores") or []]
        except (KeyError, TypeError, ValueError):
            return
        if len(scores_rel) != 4:
            return
        oya_abs = (kyoku - 1) % 4
        self_abs = (oya_abs + wind) % 4
        abs_scores = [0] * 4
        for rel, score in enumerate(scores_rel):
            abs_scores[(self_abs + rel) % 4] = score
        order = sorted(range(4), key=lambda i: -abs_scores[i])
        rank = order.index(self_abs)
        obs[15:19] = 0.0
        obs[15 + rank] = 1.0

    # ---------------------------------------------------------------- start-up
    def _try_start(self, st: dict[str, Any]) -> bool:
        # Tracker 的 OCR 两帧确认状态：首次入桌时牌河/副露可能晚一两帧才
        # 写进 state；必须等候选全部落定后再启动，否则会把历史弃牌当新弃牌。
        if not st.get("settled", True):
            return False
        if not (st.get("jikaze") in JIKAZE_IDX and st.get("bakaze") in JIKAZE_IDX):
            return False
        hand = list(st.get("hand") or [])
        if len(hand) not in (13, 14):
            return False
        if any(st.get("melds") or []):
            return False
        if any(st.get("riichi") or []):
            return False
        if not st.get("dora"):
            return False
        if len(st.get("scores") or []) != 4:
            return False
        rivers = [_river_tiles(x) for x in (st.get("rivers") or [])]
        if len(rivers) != 4:
            return False
        if self._clean_start(st, hand, rivers):
            return True
        if self._synthetic_start(st, hand, rivers):
            return True
        return False

    def _start_event(self, st: dict[str, Any], hand13: list[str]) -> dict[str, Any]:
        idx = JIKAZE_IDX[st["jikaze"]]
        oya = (4 - idx) % 4
        return {
            "type": "start_kyoku",
            "bakaze": st["bakaze"],
            "dora_marker": st["dora"][0],
            "kyoku": st.get("kyoku") or 1,
            "honba": st.get("honba") or 0,
            "kyotaku": st.get("kyotaku") or 0,
            "scores": [int(x) for x in st["scores"]],
            "tehais": [list(hand13) if p == 0 else ["?"] * 13 for p in range(4)],
            "oya": oya,
        }, oya

    def _drawn_for_start(self, st: dict[str, Any], hand: list[str]) -> str:
        for cand in (st.get("hand_drawn"), st.get("last_tsumo")):
            if cand and base(str(cand)) in {base(t) for t in hand} and str(cand) in hand:
                return str(cand)
        return hand[-1]

    def _clean_start(self, st, hand, rivers) -> bool:
        if any(rivers):
            return False
        drawn = None
        if len(hand) == 14:
            # 庄家开局直接 14 张；非庄家 14 张而没有牌河通常是 Tracker 还没
            # 接受庄家的第一张弃牌，等它出现后走 synthetic 初始化。
            if st.get("jikaze") != "E":
                return False
            drawn = self._drawn_for_start(st, hand)
        hand13 = list(hand)
        if drawn is not None:
            hand13.remove(drawn)
        if len(hand13) != 13:
            return False
        start, _ = self._start_event(st, hand13)
        events: list[dict[str, Any]] = []
        model = self._emit(None, events, start)
        if drawn is not None:
            model = self._emit(model, events, {"type": "tsumo", "actor": 0, "pai": drawn})
        self.model, self.events = model, events
        self._riichi_done = [False] * 4
        self._riichi_pending = {}
        self._no_draw = [False] * 4
        return True

    def _synthetic_start(self, st, hand, rivers) -> bool:
        if len(st.get("dora") or []) != 1:
            return False
        if not any(rivers):
            return False
        drawn = None
        if len(hand) == 14:
            drawn = self._drawn_for_start(st, hand)
        hand13 = list(hand)
        if drawn is not None:
            hand13.remove(drawn)
        if len(hand13) != 13:
            return False
        start, oya = self._start_event(st, hand13)
        events: list[dict[str, Any]] = []
        model = self._emit(None, events, start)
        order = [(oya + k) % 4 for k in range(4)]
        max_len = max(len(x) for x in rivers)
        for i in range(max_len):
            for p in order:
                if len(rivers[p]) <= i:
                    continue
                tile = rivers[p][i]
                if p == 0:
                    model = self._emit(model, events,
                                       {"type": "tsumo", "actor": 0, "pai": tile})
                    model = self._emit(model, events,
                                       {"type": "dahai", "actor": 0, "pai": tile,
                                        "tsumogiri": True})
                else:
                    model = self._emit(model, events,
                                       {"type": "tsumo", "actor": p, "pai": "?"})
                    model = self._emit(model, events,
                                       {"type": "dahai", "actor": p, "pai": tile,
                                        "tsumogiri": False})
        if drawn is not None:
            model = self._emit(model, events, {"type": "tsumo", "actor": 0, "pai": drawn})
        self.model, self.events = model, events
        self._riichi_done = [False] * 4
        self._no_draw = [False] * 4
        self.warnings.append("mid-hand synthetic start without calls/riichi/kan")
        return True

    # -------------------------------------------------------------- incremental
    def _sync_incremental(self, st: dict[str, Any], cur: dict[str, Any]) -> None:
        old = self.prev or {}
        model = self.model
        events = self.events
        assert model is not None
        prev_hand = list(old.get("hand") or [])
        cur_hand = list(cur["hand"])
        old_dora = list(old.get("dora") or [])
        cur_dora = list(cur.get("dora") or [])
        # 新局第一张宝牌指示牌只可能因局切换而改变。若 start_kyoku 用了
        # 上一局尚未刷新的旧读数（新局第一帧 OCR 滞后），同长度的 dora
        # 变化不会走下面的“追加”分支，模型会一直把旧指示牌当作已见牌，
        # 导致真实牌被误判为第五张（2027-01-01 21:29 加杠 8m 事故）。
        # 在应用本帧任何新副露/牌河之前先修正起手事件并整段重放，保证
        # 后续事件的 witness 计数基于正确的宝牌指示牌。
        if old_dora and cur_dora and cur_dora[0] != old_dora[0]:
            for e in events:
                if e.get("type") == "start_kyoku":
                    e["dora_marker"] = cur_dora[0]
                    break
            else:
                raise LiveModelError("dora marker changed but start_kyoku is missing")
            model = self._replay(events)
            self.warnings.append(
                f"corrected stale start dora {old_dora[0]} -> {cur_dora[0]}")
        # 先处理新副露；若是自家在吃/碰/暗杠/加杠，可能要先补一张摸牌。
        model = self._process_melds(st, old, cur, prev_hand, cur_hand, model)
        # 新宝牌（从 Kan 产生）。在弃牌/岭上摸牌之前发，确保弃牌的 dora 标记正确。
        for marker in cur_dora[len(old_dora):]:
            model = self._emit(model, events, {"type": "dora", "dora_marker": marker})
        # 新牌河；按巡目/座位顺序处理，通常每次只有一张。自摸后立刻弃牌
        # （两帧之间）的情况在这里反推摸牌。
        model = self._process_rivers(st, old, cur, model, events)
        # 牌河之后仍有一张未弃的自家摸牌：普通摸牌或岭上牌。
        model = self._sync_self_draw(st, cur, model, events, allow_discard=True)
        self.model, self.events = model, events
        # 立直：需要把 Reach 插到宣言牌之前；事后重建事件序列。
        self._sync_riichi(st, cur)

    def _process_melds(self, st, old, cur, prev_hand, cur_hand, model=None):
        if model is None:
            model = self.model
        events = self.events
        assert model is not None
        for p in range(4):
            old_m = old.get("melds", [[], [], [], []])[p]
            new_m = cur["melds"][p]
            if len(new_m) < len(old_m):
                raise LiveModelError(f"meld count shrank for {SIDES[p]}")
            used_new: set[int] = set()
            matched_old: set[int] = set()
            # 1) 加杠：旧 pon 3 张 -> 新 4 张同牌。不能按列表下标比较，
            #    否则新副露插到前面时旧副露会被误当成新副露重发。
            for oi, (ok, ot) in enumerate(old_m):
                if len(ot) != 3 or len({base(x) for x in ot}) != 1:
                    continue
                ob = base(ot[0])
                for ni, (nk, nt) in enumerate(new_m):
                    if ni in used_new:
                        continue
                    if (len(nt) != 4 or len({base(x) for x in nt}) != 1
                            or base(nt[0]) != ob):
                        continue
                    added = nt[0]
                    diff = Counter(base(x) for x in nt) - Counter(base(x) for x in ot)
                    if diff:
                        added = next(t for t in nt if base(t) in diff)
                    saved_events = copy.deepcopy(events)
                    saved_no_draw = list(self._no_draw)
                    try:
                        if p == 0:
                            model = self._maybe_self_draw_before_meld(
                                st, prev_hand, cur_hand, [added], model, events)
                        model = self._emit(model, events,
                                           {"type": "kakan", "actor": p, "pai": added,
                                            "consumed": list(ot)})
                    except (LiveModelError, RuntimeError) as exc:
                        # 加杠升级若是 OCR 误读（例如把碰读成 4 张导致第 5
                        # 张同牌），不能把整局模型打断：回滚事件并保留原副露，
                        # 等后续 OCR 恢复；不能像普通新副露那样留到下一帧
                        # 再抛错，否则会一直卡在 out-of-sync。
                        events[:] = saved_events
                        model = self._replay(events)
                        self._no_draw = saved_no_draw
                        self.warnings.append(
                            f"ignored unverifiable kakan for {SIDES[p]}: {exc}")
                        used_new.add(ni)
                        matched_old.add(oi)
                        break
                    self._no_draw[p] = False
                    used_new.add(ni)
                    matched_old.add(oi)
                    break
            # 2) 已存在的副露：按种类 + 牌多重集匹配身份，允许列表顺序变化。
            for oi, (ok, ot) in enumerate(old_m):
                if oi in matched_old:
                    continue
                for ni, (nk, nt) in enumerate(new_m):
                    if ni in used_new:
                        continue
                    if len(nt) != len(ot):
                        continue
                    if Counter(base(x) for x in ot) != Counter(base(x) for x in nt):
                        continue
                    if ok and nk and ok != nk:
                        continue
                    used_new.add(ni)
                    matched_old.add(oi)
                    break
            if len(matched_old) != len(old_m):
                missing = [old_m[oi] for oi in range(len(old_m)) if oi not in matched_old]
                raise LiveModelError(f"unmatched old meld for {SIDES[p]}: {missing}")
            # 3) 真正新增的副露。对手的副露若无法映射（找不到被鸣弃牌、
            #    第 5 张同牌等 OCR 误读），跳过这一副露并保留模型，不能
            #    让一次错识别把整局模型重置掉。
            for ni, (kind, tiles) in enumerate(new_m):
                if ni in used_new:
                    continue
                if p == 0:
                    model = self._process_new_meld(
                        st, cur, p, kind, list(tiles), prev_hand, cur_hand, model, events)
                    continue
                saved_events = copy.deepcopy(events)
                saved_no_draw = list(self._no_draw)
                try:
                    model = self._process_new_meld(
                        st, cur, p, kind, list(tiles), prev_hand, cur_hand, model, events)
                except (LiveModelError, RuntimeError) as exc:
                    events[:] = saved_events
                    model = self._replay(events)
                    self._no_draw = saved_no_draw
                    self.warnings.append(
                        f"ignored unverifiable meld for {SIDES[p]}: {exc}")
        return model

    def _ps_red_count(self, model=None) -> int:
        m = model or self.model
        assert m is not None
        return sum(1 for x in m.ps.akas_in_hand if x)

    def _draw_actual(self, base_name: str, candidates, red_delta: int) -> str:
        """选真实摸到的牌；赤牌颜色必须由前后手牌差确定。

        OCR 只看到当前手牌和打出的牌，若 5 和赤 5 同时在手里，按牌种猜可能
        猜错，导致 libriichi 手牌中赤牌数量与真实不符（红五打牌 mask 不同）。
        """
        if red_delta not in (0, 1):
            raise LiveModelError(f"red-five delta is {red_delta} for draw {base_name}")
        want_red = bool(red_delta) if base_name in ("5m", "5p", "5s") else None
        return _pick_actual(base_name, candidates, want_red)

    def _maybe_self_draw_before_meld(self, st, prev_hand, cur_hand, consumed,
                                     model, events):
        need = _need_counts(cur_hand, prev_hand, consumed)
        n = sum(need.values())
        if n == 0:
            return model
        if n != 1 or any(v < 0 for v in need.values()):
            raise LiveModelError(f"self meld hand delta is not one draw: {dict(need)}")
        xb = next(k for k, v in need.items() if v)
        candidates = cur_hand + consumed
        red_delta = (_red_count(candidates) - self._ps_red_count(model))
        x = self._draw_actual(xb, candidates, red_delta)
        model = self._emit(model, events, {"type": "tsumo", "actor": 0, "pai": x})
        return model

    def _called_tile(self, st, cur, actor, target, meld_tiles):
        bases = {base(t) for t in meld_tiles}
        river = cur["rivers"][target]
        # Tracker 的 last_discard 在鸣牌后仍优先指向被鸣的那张；但 OCR 提交
        # 有延迟，last_discard 可能已经变成之后的弃牌，所以还要扫描牌河。
        if st.get("last_discard_seat") == target and st.get("last_discard"):
            last = str(st["last_discard"])
            if base(last) in bases:
                return last
        # 牌河只增不减，被鸣的牌留在 target 的河里且同牌可能有重复。优先
        # 最近一张同牌；若副露里含赤牌，则取河里的那张赤牌（颜色必须精确）。
        matches = [t for t in reversed(river) if base(t) in bases]
        for tile in matches:
            if tile in meld_tiles:
                return tile
        if matches:
            return matches[0]
        raise LiveModelError(
            f"cannot determine called tile for {SIDES[actor]} from {SIDES[target]}: "
            f"meld={list(meld_tiles)} river_tail={list(reversed(river))[:5]}")

    def _consumed_for_self(self, prev_hand, meld_tiles, called):
        """从上一手牌中选出真实的 consumed 牌（含赤牌），保持手牌计数。"""
        rest = list(meld_tiles)
        if called is not None:
            try:
                rest.remove(called)
            except ValueError:
                for i, t in enumerate(rest):
                    if base(t) == base(called):
                        rest.pop(i)
                        break
                else:
                    raise LiveModelError(f"called {called} not in meld {meld_tiles}")
        avail = list(prev_hand)
        out = []
        for want in rest:
            chosen = None
            for i, t in enumerate(avail):
                if t == want:
                    chosen = avail.pop(i)
                    break
            if chosen is None:
                for i, t in enumerate(avail):
                    if base(t) == base(want):
                        chosen = avail.pop(i)
                        break
            if chosen is None:
                chosen = want
            out.append(chosen)
        return out

    def _find_call_target(self, st, cur, actor, kind, tiles):
        if kind == "chi":
            return (actor + 3) % 4
        bases = {base(t) for t in tiles}
        seat = st.get("last_discard_seat")
        candidates = []
        if seat in (0, 1, 2, 3) and seat != actor:
            candidates.append(int(seat))
        for p in range(4):
            if p != actor and p not in candidates:
                candidates.append(p)
        for target in candidates:
            river = cur["rivers"][target]
            if river and base(river[-1]) in bases:
                return target
            if (target == seat and st.get("last_discard")
                    and base(str(st["last_discard"])) in bases):
                return target
        # 弃牌到鸣牌的 OCR 提交常晚一两帧：被鸣的牌可能不是该家河里的最后
        # 一张，但牌河保留完整历史，所以再全程找一遍再认为无法确定。
        for target in candidates:
            if any(base(t) in bases for t in reversed(cur["rivers"][target])):
                return target
        if candidates:
            return candidates[0]
        raise LiveModelError(f"cannot find target for {SIDES[actor]} {kind}")

    def _take_call_events(self, actor, target, events):
        """OCR 发现自家中途鸣牌常晚于自己随后打出的牌。

        例：实际上先 chi 左家的 7m、再打出 2m，但 OCR 先看到 self 河里的
        2m（甚至误判成摸切），两帧后才识别出 chi。若事件流中在 target 的
        被鸣弃牌之后只剩下 self 的 tsumo/dahai，把它们整体移到鸣牌之后。
        返回被移除的 self 事件列表；不满足条件时返回 None。
        """
        if actor != 0 or not events:
            return None
        if events[-1].get("type") != "dahai" or int(events[-1].get("actor", -1)) != 0:
            return None
        ti = None
        for i in range(len(events) - 2, -1, -1):
            e = events[i]
            if e.get("type") == "dahai" and int(e.get("actor", -1)) == target:
                ti = i
                break
        if ti is None:
            return None
        tail = events[ti + 1:]
        # 允许 self 的一次摸牌（可能只是错误推断的摸切）+ 最后一张弃牌。
        if len(tail) == 1 and tail[0].get("type") == "dahai":
            pass
        elif (len(tail) == 2 and tail[0].get("type") == "tsumo"
              and int(tail[0].get("actor", -1)) == 0):
            pass
        else:
            return None
        if any(int(e.get("actor", -1)) != 0
               for e in tail if e.get("type") != "dora"):
            return None
        del events[ti + 1:]
        return tail

    def _process_new_meld(self, st, cur, actor, kind, tiles, prev_hand, cur_hand,
                          model, events):
        if not tiles:
            raise LiveModelError("empty meld")
        all_same = len({base(t) for t in tiles}) == 1
        if kind == "ankan" or (kind == "" and len(tiles) == 4 and all_same):
            # 暗杠：四张全部进入副露；若自家在暗杠前摸了牌，先补 tsumo。
            consumed = list(tiles)
            if actor == 0:
                model = self._maybe_self_draw_before_meld(
                    st, prev_hand, cur_hand, consumed, model, events)
            model = self._emit(model, events,
                               {"type": "ankan", "actor": actor,
                                "consumed": consumed[:4]})
            self._no_draw[actor] = False
            return model
        if kind == "kan" or (len(tiles) == 4 and all_same):
            kind = "daiminkan"
        if kind == "chi":
            target = (actor + 3) % 4
            pai = self._called_tile(st, cur, actor, target, tiles)
            consumed = (self._consumed_for_self(prev_hand, tiles, pai)
                        if actor == 0 else _remove_one(tiles, pai))
            tail = self._take_call_events(actor, target, events)
            if tail is not None:
                model = self._replay(events)
            model = self._emit(model, events,
                               {"type": "chi", "actor": actor, "target": target,
                                "pai": pai, "consumed": consumed})
            if tail is not None:
                # 吃/碰后没有摸牌；最后那张是鸣牌后的弃牌，必为手切。
                discard = dict(tail[-1])
                discard["tsumogiri"] = False
                model = self._emit(model, events, discard)
            self._no_draw[actor] = actor != 0
            return model
        if kind in ("pon", "daiminkan") or len(tiles) == 3:
            kind = "pon" if kind in ("", None) else kind
            target = self._find_call_target(st, cur, actor, kind, tiles)
            pai = self._called_tile(st, cur, actor, target, tiles)
            consumed = (self._consumed_for_self(prev_hand, tiles, pai)
                        if actor == 0 else _remove_one(tiles, pai))
            tail = self._take_call_events(actor, target, events)
            if tail is not None:
                model = self._replay(events)
            model = self._emit(model, events,
                               {"type": kind, "actor": actor, "target": target,
                                "pai": pai, "consumed": consumed})
            if tail is not None:
                if kind == "daiminkan":
                    # 大明杠后还有岭上摸牌与弃牌，保留原来的摸牌事件。
                    for e in tail:
                        model = self._emit(model, events, dict(e))
                else:
                    discard = dict(tail[-1])
                    discard["tsumogiri"] = False
                    model = self._emit(model, events, discard)
            # 吃/碰后必须直接弃牌；大明杠后要先摸岭上牌。
            self._no_draw[actor] = (actor != 0 and kind in ("chi", "pon"))
            return model
        raise LiveModelError(f"unsupported meld {kind} {tiles}")

    def _replace_self_draw(self, events, missing: str, replacement: str) -> bool:
        """把最近一次自家摸到 missing 的记录改成 replacement（OCR 单张误读自愈）。"""
        for e in reversed(events):
            if (e.get("type") == "tsumo" and int(e.get("actor", -1)) == 0
                    and base(str(e.get("pai"))) == missing):
                e["pai"] = replacement
                return True
        for e in events:
            if e.get("type") == "start_kyoku":
                row = (e.get("tehais") or [[]])[0]
                for i, t in enumerate(row):
                    if base(str(t)) == missing:
                        row[i] = replacement
                        return True
                return False
        return False

    def _repair_self_need(self, events, model, before):
        """OCR 单张牌面误读导致手牌多一张、缺一张时的自愈。

        before 为弃牌前应有的手牌（当前手牌 + 本帧新弃牌）。若它比模型手牌
        多出 1~2 张且正好缺 1 张（例如把 3s 读成 5p，同时多了一张摸牌 C），
        就找到历史里最近一次「摸到缺牌」的记录改成多出的某张并重放；这样
        模型手牌会与 OCR 对齐，而不是因换牌抛错重置整局。返回 (model, need)
        或 None（无法唯一修复就返回 None，由调用方报错）。
        """
        before_counts = Counter(base(t) for t in before)
        have = _ps_counts(model.ps)
        pos_c = before_counts - have
        neg_c = have - before_counts
        if sum(neg_c.values()) != 1 or len(neg_c) != 1:
            return None
        if not (1 <= sum(pos_c.values()) <= 2):
            return None
        if any(v != 1 for v in pos_c.values()):
            return None
        pos = sorted(pos_c)
        missing = next(iter(neg_c))
        for extra in pos:
            replacement = next((t for t in before if base(t) == extra), extra)
            cand = [dict(e) for e in events]
            if not self._replace_self_draw(cand, missing, replacement):
                continue
            try:
                m = self._replay(cand)
            except Exception:  # noqa: BLE001
                continue
            new_need = before_counts - _ps_counts(m.ps)
            if all(v >= 0 for v in new_need.values()) and sum(new_need.values()) <= 1:
                events[:] = cand
                self.warnings.append(f"corrected self OCR tile {missing}->{extra}")
                return m, new_need
        return None

    def _self_draw_delta(self, cur, model) -> tuple[Counter, list[str]]:
        hand = list(cur["hand"])
        need = (Counter(base(t) for t in hand) - _ps_counts(model.ps))
        return need, hand

    def _sync_self_draw(self, st, cur, model, events, allow_discard: bool):
        need, hand = self._self_draw_delta(cur, model)
        have = _ps_counts(model.ps)
        want = Counter(base(t) for t in hand)
        if have - want:
            fixed = self._repair_self_need(events, model, hand)
            if fixed is None:
                raise LiveModelError(
                    f"self hand delta: {dict(want - have)} "
                    f"(missing {dict(have - want)})")
            model, need = fixed
        n = sum(need.values())
        if n == 0:
            return model
        if n != 1:
            raise LiveModelError(f"self hand delta: {dict(need)}")
        # 手牌比模型多一张，说明这期间有一次自家摸牌（普通/岭上）。
        xb = next(k for k, v in need.items() if v)
        red_delta = _red_count(hand) - self._ps_red_count(model)
        x = self._draw_actual(xb, hand, red_delta)
        model = self._emit(model, events, {"type": "tsumo", "actor": 0, "pai": x})
        return model

    def _process_rivers(self, st, old, cur, model, events):
        order = self._turn_order(st)
        entries = []
        for p in range(4):
            old_r = old.get("rivers", [[], [], [], []])[p]
            new_r = cur["rivers"][p]
            if len(new_r) < len(old_r):
                raise LiveModelError(f"river shrank for {SIDES[p]}")
            for i, tile in enumerate(new_r[len(old_r):], start=len(old_r)):
                entries.append((i, order.get(p, p), p, tile))
        entries.sort()
        # 不同玩家的牌河提交可能晚一两帧。若上一帧已经把自家摸牌加入
        # 事件流（等自家弃牌），而这一帧才提交对手的弃牌，真实顺序应该是
        # 对手动作在前、自家摸牌在后；否则模型会拿到「自家摸牌后对手又摸打」
        # 的非法顺序，mask 全零。先暂存尾部自家 tsumo，等对手事件发完再补回。
        deferred_tsumo = self._take_deferred_self_tsumo(events)
        if deferred_tsumo is not None:
            model = self._replay(events)
        for idx, _ord, p, tile in entries:
            if p == 0:
                pending_self_tsumo = deferred_tsumo
                deferred_tsumo = None
                before_len = len(events)
                try:
                    # 用牌数判断是否还缺一张摸牌，而不是 last_cans.can_discard：
                    # 杠后的 Dora、对手动作等 announce 事件会把 last_cans 清零，
                    # 但自家仍持有刚摸的牌，下一步是直接弃牌而不是再摸一张。
                    hand = list(cur["hand"])
                    before = hand + [tile]
                    have = _ps_counts(model.ps)
                    want = Counter(base(t) for t in before)
                    need = want - have
                    if have - want:
                        fixed = self._repair_self_need(events, model, before)
                        if fixed is None:
                            raise LiveModelError(
                                f"self river hand delta is {dict(need)} "
                                f"(missing {dict(have - want)}) before {tile}")
                        model, need = fixed
                    n = sum(need.values())
                    if n == 1:
                        xb = next(k for k, v in need.items() if v)
                        red_delta = _red_count(before) - self._ps_red_count(model)
                        x = self._draw_actual(xb, before, red_delta)
                        model = self._emit(model, events,
                                           {"type": "tsumo", "actor": 0, "pai": x})
                    elif n != 0:
                        raise LiveModelError(f"self river hand delta is {dict(need)} before {tile}")
                    ts = (model.ps.last_self_tsumo == tile)
                    model = self._emit(model, events,
                                       {"type": "dahai", "actor": 0, "pai": tile,
                                        "tsumogiri": bool(ts)})
                except RuntimeError as exc:
                    # 自家牌河也可能被 OCR 提交成第 5 张同牌；丢掉这一条
                    # 坏弃牌（包括它前面的推断摸牌），保留其余事件。
                    if not _fifth_tile_error(exc):
                        raise
                    del events[before_len:]
                    model = self._replay(events)
                    deferred_tsumo = pending_self_tsumo
                    self.warnings.append(
                        f"ignored duplicate river tile {tile} for {SIDES[p]}")
            else:
                was_no_draw = self._no_draw[p]
                before_len = len(events)
                if not was_no_draw:
                    model = self._emit(model, events,
                                       {"type": "tsumo", "actor": p, "pai": "?"})
                self._no_draw[p] = False
                try:
                    model = self._emit(model, events,
                                       {"type": "dahai", "actor": p, "pai": tile,
                                        "tsumogiri": False})
                except RuntimeError as exc:
                    # 对手牌河偶尔被 OCR 提交成第 5 张同牌（标签误读）；模型
                    # 无法见证这种牌，但也不能因此整局停掉建议。p 的弃牌和
                    # 为它补的摸牌一起跳过，从已成功的事件流重建模型后继续。
                    if not _fifth_tile_error(exc):
                        raise
                    del events[before_len:]
                    model = self._replay(events)
                    self._no_draw[p] = was_no_draw
                    self.warnings.append(
                        f"ignored duplicate river tile {tile} for {SIDES[p]}")
        if deferred_tsumo is not None:
            model = self._emit(model, events, deferred_tsumo)
        return model

    @staticmethod
    def _take_deferred_self_tsumo(events):
        """若事件流末尾是尚未弃牌的自家摸牌，取出它并返回。"""
        for i in range(len(events) - 1, -1, -1):
            e = events[i]
            if e.get("type") == "dora":
                continue
            if e.get("type") == "tsumo" and int(e.get("actor", -1)) == 0:
                ev = events.pop(i)
                return ev
            return None
        return None

    def _turn_order(self, st):
        idx = JIKAZE_IDX.get(st.get("jikaze"))
        if idx is None:
            return {p: p for p in range(4)}
        oya = (4 - idx) % 4
        return {p: (p - oya) % 4 for p in range(4)}

    # ------------------------------------------------------------------ riichi
    def _sync_riichi(self, st, cur):
        for p in range(4):
            if not cur["riichi"][p] or self._riichi_done[p]:
                continue
            rivers = cur["rivers"][p]
            decl_len = self._riichi_pending.get(p)
            if decl_len is None:
                provided = None
                try:
                    provided = (st.get("riichi_decl_len") or [None] * 4)[p]
                except Exception:  # noqa: BLE001
                    provided = None
                if provided is not None and int(provided) > 0:
                    # Tracker 在确认立直时记录了宣言牌在牌河里的序号（分数
                    # 稳定要等几帧，事件流最后一条 dahai 往往已经不是立直
                    # 者；旧启发式会误等下一张弃牌）。有明确序号就按它插入
                    # reach。
                    decl_len = int(provided)
                else:
                    # 宣言牌是否已经发成事件：若事件流最后一条就是该玩家
                    # 的 dahai，这张河牌就是宣言牌，立即插入 reach；否则
                    # （Tracker 先看到立直标记/扣分、牌河晚一两帧才提交）
                    # 等下一张 p 的牌河出现后再把 reach 插在它之前；不能先
                    # 插在旧弃牌前，否则下一帧宣言牌会变成顺序错乱的第二
                    # 次摸打。
                    last = None
                    for e in reversed(self.events):
                        if e.get("type") != "dora":
                            last = e
                            break
                    if (last is not None and last.get("type") == "dahai"
                            and int(last.get("actor", -1)) == p):
                        decl_len = len(rivers)
                    else:
                        decl_len = len(rivers) + 1
                self._riichi_pending[p] = decl_len
            if len(rivers) < decl_len:
                continue
            # 第 decl_len 张河牌对应 p 的第 decl_len 个 dahai 事件。
            idx = None
            seen = 0
            for i, e in enumerate(self.events):
                if e.get("type") == "dahai" and int(e.get("actor", -1)) == p:
                    seen += 1
                    if seen == decl_len:
                        idx = i
                        break
            if idx is None:
                continue
            events = list(self.events)
            events.insert(idx, {"type": "reach", "actor": p})
            events.insert(idx + 2, {"type": "reach_accepted", "actor": p})
            self.model = self._replay(events)
            self.events = events
            self._riichi_done[p] = True
            self._riichi_pending.pop(p, None)

    def _replay(self, events):
        model = ModelState(self.me, self.version)
        for e in events:
            model.update(e)
        return model

    def _check_hand(self, cur):
        assert self.model is not None
        got = Counter(base(t) for t in cur["hand"])
        want = _ps_counts(self.model.ps)
        if got != want:
            raise LiveModelError(
                f"self hand mismatch after sync: ocr={dict(got)} model={dict(want)}")


def _remove_one(tiles: list[str], called: str) -> list[str]:
    out = list(tiles)
    try:
        out.remove(called)
    except ValueError:
        for i, t in enumerate(out):
            if base(t) == base(called):
                out.pop(i)
                break
        else:
            raise LiveModelError(f"called {called} not in meld {tiles}")
    return out
