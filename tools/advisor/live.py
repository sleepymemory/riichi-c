"""帧序列 → 状态 →（可选）建议：实时视觉流水线。

设计（2026-12-14）：
- 视觉：截图 → 归一化 2586×1511 → 各区域识别（手牌/牌河/副露/宝牌/分数/局况）
- 时态：牌面只增不减；新一局在「四家牌河同时清空」时重置
- 状态：打包成实时可见状态 dict → LiveModel 重建 libriichi 事件流 → 建议

用法：
  # 离线端到端校验（需要牌谱真值）
  PYTHONPATH=. python3 -m tools.advisor.live --session data/sessions/ms2200 \
      --paipu data/paipu/xxx.json --me 1 --offset 12.0 --stride 8

  # 实时
  PYTHONPATH=. python3 -m tools.advisor.live --window "" --interval 0.5 --suggest
"""
from __future__ import annotations

import argparse
import bisect
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from tools.advisor.ocr import layout as L
from tools.advisor.recognize import Recognizer

SIDES = ("self", "right", "top", "left")
AKA = {"5mr", "5pr", "5sr"}
# 牌河 OCR 的平均置信度低于阈值时，通常是在「碰/吃/杠」大动画期间
# 把人物、按钮或牌背读成了牌面。此时宁可这一帧不更新牌河，也不能
# 把假牌写进 state（曾把对家动画读成 9s,6p,F,6p,C，导致第五张 6p）。
RIVER_CONF_MIN = 0.72
# 场风/局数变化必须连续两帧一致才接受：单帧把「東4局」读成「東1局」会触发
# 换局清空手牌/牌河/副露，带副露的中局又无法重建，模型会卡到下一局。
ROUND_CHANGE_CONFIRM_FRAMES = 2
# 分数向量连续这么多帧不变才视为稳定。OCR 会把自家分数多读 1000（+1000
# 闪烁）；旧逻辑用相邻两帧 -1000 找立直，会在真实立直者 -1000 后的下一帧
# 把自家回落误判成立直（2027-01-02 19:37/19:40）。稳定窗口取 3 帧：单帧
# 闪烁被丢弃，而真正 -1000 后的正确向量稳定 3 帧即可触发（约 0.6–0.9s）。
SCORE_STABLE_FRAMES = 3


def base(t: str) -> str:
    return {"5mr": "5m", "5pr": "5p", "5sr": "5s"}.get(t, t)


def _river_tail(cur: list[str], new: list[str]) -> list[str]:
    """当前 OCR 牌河 new 中尚未写入 state 的后缀。

    被鸣走的牌会从 raw 牌河消失，state 仍保留历史；OCR 也可能偶尔漏读中间
    几张。先把 raw 按顺序匹配到 cur（子序列），第一个匹配不上的牌以及其后
    的内容才是真正的新弃牌。只看长度/公共前缀会在 raw 变短时把旧牌重复
    追加（曾导致自己牌河里出现五张 7m）。
    """
    j = 0
    for i, tile in enumerate(new):
        b = base(tile)
        while j < len(cur) and base(cur[j]) != b:
            j += 1
        if j == len(cur):
            return list(new[i:])
        j += 1
    return []


def _drop_tile(tiles: list[str], tile: str) -> list[str] | None:
    """从手牌副本中移除一张牌；先精确匹配，再按基础牌面（赤五）匹配。"""
    out = list(tiles)
    for i, t in enumerate(out):
        if t == tile:
            return out[:i] + out[i + 1:]
    for i, t in enumerate(out):
        if base(t) == base(tile):
            return out[:i] + out[i + 1:]
    return None

class Tracker:
    """单局视觉状态机。每帧调用 update()，返回 LiveModel 可同步的可见状态 dict。"""

    def __init__(self, hand_model=None, tile_model=None):
        self.rec = Recognizer(hand_model, tile_model=tile_model)
        self.state = None
        self.last_result = None
        self.last_discard_ts = None
        self._river_candidate = {}
        self._meld_candidate = {}
        self._hand_candidate = None
        self._pending_drop = None
        # 宝牌指示牌必须连续两帧一致才采纳；新局清空后要等配牌结束
        # （手牌 13/14 张）才接受候选，避免沿用上一局尚未刷新的读数。
        self._dora_candidate = None
        self._dora_round_pending = False
        # 牌河按固定槽位保存：槽位号是身份，牌面标签只是读数。OCR 压缩返回
        # 的牌名列表会丢掉空槽/漏检槽，牌河换行或同一槽位标签抖动时，不能
        # 再用列表子序列去推断新弃牌（曾把整条 raw 重复追加，导致第五张 N）。
        self._river_slot_map = {s: {} for s in SIDES}
        self._river_slot_candidate = {}
        # phase 只保留作展示/兼容；实时模型由 LiveModel → libriichi 决定合法动作。
        self._after_call = False
        # 立直检测用稳定的分数向量基线（见 _update_scores）。
        self._score_candidate = None
        self._score_candidate_n = 0
        self._score_stable = None
        # 换局（场风/局数/本场变化）候选与连续帧数，防止单帧误读触发换局清空。
        self._round_candidate = None
        self._round_candidate_n = 0

    @staticmethod
    def _norm_melds(melds):
        """副露只保留模型需要的字段；OCR 的 confidence 每帧抖动，不能参与状态比较。"""
        out = []
        for m in melds or []:
            item = {"type": m.get("type"), "tiles": sorted(m.get("tiles") or [])}
            if m.get("from") is not None:
                item["from"] = m["from"]
            out.append(item)
        return out

    @staticmethod
    def _melds_compatible(old, new):
        """已提交的副露只能保留或由 pon 升级成 4 张同牌（加杠）。

        OCR 在鸣牌动画里会把已经成立的副露短暂/持续读成另一组牌；如果把
        这种「同数量改写」提交进 state，LiveModel 已经发过旧副露事件，无法
        撤回，会报 unmatched old meld。这里只允许 LiveModel 也能接受的变化
        （列表可重排、补上真正的新副露、pon→4 张同牌），其余先不提交。
        """
        unused = list(range(len(new)))
        for om in old:
            ot = [base(t) for t in (om.get("tiles") or [])]
            ok = om.get("type") or ""
            found = None
            for i in unused:
                nm = new[i]
                nt = [base(t) for t in (nm.get("tiles") or [])]
                nk = nm.get("type") or ""
                if (Counter(ot) == Counter(nt)
                        and not (ok and nk and ok != nk)):
                    found = i
                    break
                if (len(ot) == 3 and len(nt) == 4
                        and len(set(ot)) == 1 and len(set(nt)) == 1
                        and ot[0] == nt[0]):
                    found = i
                    break
            if found is None:
                return False
            unused.remove(found)
        return True

    @staticmethod
    def _unmatched_new_melds(old, new):
        """返回 old 中找不到对应的新副露；None 表示某条旧副露无法保留。

        与 LiveModel._process_melds 的身份匹配保持一致：旧副露可按同类型+同
        牌面多重集匹配（列表可重排），或由 3 张同牌升级成 4 张同牌（加杠）。
        只用于判断「哪些副露是真正新增的」。
        """
        unused = list(range(len(new)))
        for om in old:
            ot = [base(t) for t in (om.get("tiles") or [])]
            ok = om.get("type") or ""
            found = None
            for i in unused:
                nm = new[i]
                nt = [base(t) for t in (nm.get("tiles") or [])]
                nk = nm.get("type") or ""
                if (Counter(ot) == Counter(nt)
                        and not (ok and nk and ok != nk)):
                    found = i
                    break
                if (len(ot) == 3 and len(nt) == 4
                        and len(set(ot)) == 1 and len(set(nt)) == 1
                        and ot[0] == nt[0]):
                    found = i
                    break
            if found is None:
                return None
            unused.remove(found)
        return [new[i] for i in unused]

    @classmethod
    def _self_melds_verifiable(cls, st, old, new, raw_rivers=None):
        """自家新副露能否确定被鸣的那张牌（只看可见牌河历史，不猜赤牌）。

        LiveModel 处理自家新副露时不像对手那样容错：找不到被鸣牌会抛
        ``cannot determine called tile for self ...`` 并整局重置。OCR 在鸣牌
        动画里可能误检自家副露（旧日志 f03630 即如此），所以把副露提交和
        手牌减张卡在确定性条件上：吃从左边、碰/明杠从其他家，被鸣牌必须
        已经出现在对应牌河。首次卡牌尚未 settled 时，允许用本帧 raw 牌河
        作为起手中局/初始副露的可见历史（此时 state 还没有牌河可比）；settled
        之后只看已提交的 state（若对手牌河同帧才到，自家副露最多多等一帧）。
        暗杠、加杠不消耗牌河弃牌，始终通过。
        """
        added = cls._unmatched_new_melds(old, new)
        if added is None:
            return False
        rivers_all = st.get("rivers", [[], [], [], []])
        for meld in added:
            kind = meld.get("type") or ""
            tiles = [base(t) for t in (meld.get("tiles") or [])]
            if not tiles:
                return False
            if (kind == "ankan"
                    or (kind == "" and len(tiles) == 4 and len(set(tiles)) == 1)):
                continue
            if kind == "chi":
                targets = (3,)
            elif (kind in ("pon", "kan", "daiminkan")
                  or len(tiles) == 3
                  or (len(tiles) == 4 and len(set(tiles)) == 1)):
                targets = (1, 2, 3)
            else:
                return False
            bases = set(tiles)
            rivers = [rivers_all[t] for t in targets]
            if raw_rivers is not None:
                rivers += [raw_rivers.get(SIDES[t]) or [] for t in targets]
            if not any(base(t) in bases for rv in rivers for t in rv):
                return False
        return True

    @staticmethod
    def _kan_count(melds):
        """已成立副露里 4 张杠的数量。"""
        return sum(1 for m in (melds or []) if len(m.get("tiles") or []) >= 4)

    @staticmethod
    def _new_river_slots(slot_map, raw_slots):
        """已提交牌河之后真正新增的槽位；旧槽位标签变化/漏检不算新弃牌。

        slot_map 为空表示刚开始跟踪（可能从中局启动），此时只接受从 0 开始
        连续出现的初始牌河；之后只接受紧接着已提交最大槽位的新槽位
        （max+1、max+2...）。牌河显示是连续的（被鸣走时整体左移），
        因此中间出现空洞的槽位一定是动画/高亮误检的幽灵框，或漏读了
        中间某张：此时不要提交——否则幽灵槽位会提前把最大槽位推后，
        之后真实弃牌（槽位更小）永远无法提交，手牌也跟着冻结。
        """
        ordered = sorted((int(i), t) for i, t in (raw_slots or []))
        last = max(slot_map) if slot_map else -1
        new = {}
        for i, t in ordered:
            if i <= last:
                continue  # 旧槽位（已提交过的）无论标签怎么抖都不算新弃牌
            if i != last + 1:
                break  # 空洞：无法确认中间缺失的是漏读还是幽灵框
            new[i] = t
            last = i
        return new

    def _remove_called_slot(self, side, tile):
        """被鸣走的牌从牌河显示中消失：删掉对应槽位并把更高槽位左移一位。"""
        slot_map = self._river_slot_map.get(side)
        if not slot_map:
            return
        hit = [i for i, t in slot_map.items() if base(t) == base(tile)]
        if not hit:
            return
        i = max(hit)
        self._river_slot_map[side] = {
            (j - 1 if j > i else j): t for j, t in slot_map.items() if j != i}
        self._river_slot_candidate.pop(side, None)

    def _blank(self):
        return dict(me=0, bakaze="E", jikaze="E", kyoku=1, honba=0, kyotaku=0,
                    scores=[25000] * 4,
                    hand=[], melds=[[], [], [], []],
                    rivers=[[], [], [], []], dora=[], ura=[], wall_left=70,
                    phase=0, last_tsumo=None, hand_drawn=None, last_discard=None,
                    last_discard_seat=None, riichi=[False] * 4,
                    riichi_accepted=[False] * 4,
                    # 立直宣言牌在各自牌河里的序号（1-based）；LiveModel 用它把
                    # reach 事件插到宣言牌 dahai 之前。None 表示还未确认。
                    riichi_decl_len=[None] * 4, doras_seen=0,
                    # LiveModel 只能在牌河/副露/手牌的 OCR 两帧确认都落定后
                    # 才启动；否则启动瞬间“空牌河”会把历史弃牌当新弃牌重放。
                    settled=False)

    def _update_scores(self, st, new_scores, round_changed):
        """用连续多帧稳定的分数向量检测立直。

        旧实现用相邻两帧差值找 -1000（立直供托）。OCR 偶尔把自家分数多读
        1000（+1000 闪烁）：真实立直者 -1000 的那一帧两者抵消（总和不变），
        下一帧自家回落到正确值时的 -1000 反而被当成自家立直（2027-01-02
        19:37/19:40 两次误判）。这里要求候选分数向量连续 SCORE_STABLE_FRAMES
        帧一致才视为稳定，再与上一稳定向量比较：只有总和恰好 -1000 且恰好
        一个座位减少 900..1100、其余不变时才补立直标记并记录宣言牌序号；
        同总分的座位互换（+1000 闪烁与 -1000 抵消）、±1000 闪烁、以及非立直
        的总和变化都不做立直判定。只有大幅变化（结算/换局残留，任一座位
        变化 >=1500）才重设基线。
        """
        if round_changed:
            self._score_candidate = None
            self._score_candidate_n = 0
            self._score_stable = None
        cand = tuple(int(x) for x in new_scores)
        if len(cand) != 4:
            return
        if self._score_candidate == cand:
            self._score_candidate_n += 1
        else:
            self._score_candidate = cand
            self._score_candidate_n = 1
        if self._score_candidate_n < SCORE_STABLE_FRAMES:
            return
        if self._score_stable is None:
            self._score_stable = list(cand)
            return
        old = tuple(self._score_stable)
        if old == cand:
            return
        old_total = sum(old)
        new_total = sum(cand)
        if new_total == old_total - 1000:
            diffs = [old[i] - cand[i] for i in range(4)]
            drops = [i for i, d in enumerate(diffs) if 900 <= d <= 1100]
            if (len(drops) == 1
                    and all(abs(diffs[i]) < 120 for i in range(4) if i != drops[0])):
                p = drops[0]
                if not st["riichi"][p]:
                    st["riichi"][p] = True
                    st["riichi_accepted"][p] = True
                    st["riichi_decl_len"][p] = len(st["rivers"][p]) or None
                self._score_stable = list(cand)
                return
        if any(abs(old[i] - cand[i]) >= 1500 for i in range(4)):
            # 结算/换局残留等大幅变化：重设基线，不用于立直检测。
            self._score_stable = list(cand)
        # 其余情况（±1000 闪烁互换、非大幅同总分变化）保持旧基线。

    # ---------------------------------------------------------------- update
    def update(self, img: np.ndarray) -> dict:
        r = self.rec.recognize(img)
        self.last_result = r
        if not r.get("table"):
            return self.state or self._blank()
        if self.state is None:
            self.state = self._blank()
        st = self.state

        # 场风/局数/本场变化先做两帧确认；单帧误读（如東4→東1）整帧不采纳，
        # 保留当前局的手牌/牌河/副露/宝牌/分数，避免把中局状态清空。
        rnd = r.get("round") or {}
        bk_now = {"東": "E", "南": "S", "西": "W", "北": "N",
                  "E": "E", "S": "S", "W": "W", "N": "N"}.get(
                      str(rnd.get("bakaze") or ""), None)
        if rnd.get("kyoku") is not None and st.get("kyoku") is not None:
            cand = (bk_now or st.get("bakaze"), int(rnd["kyoku"]),
                    int(rnd["honba"]) if rnd.get("honba") is not None
                    else st.get("honba"))
            cur = (st.get("bakaze"), st.get("kyoku"), st.get("honba"))
            if cand != cur:
                if self._round_candidate == cand:
                    self._round_candidate_n += 1
                else:
                    self._round_candidate, self._round_candidate_n = cand, 1
                if self._round_candidate_n < ROUND_CHANGE_CONFIRM_FRAMES:
                    return st
            else:
                self._round_candidate = None
                self._round_candidate_n = 0

        # 手牌：连同副露合计 13/14 张，且连续一致或高置信才采用。
        # 有副露时纯手牌是 10/11、7/8、4/5 张；按 3 张/副露 计总数。
        # 保留赤五信息（5mr/5pr/5sr）；模型与 JSON 复盘使用同一套牌面。
        hand = sorted(t for t in r["hand"])
        self_melds = self._norm_melds(r["melds"].get("self") or [])
        hand_total = len(hand) + 3 * len(self_melds)
        prev_total = len(st["hand"]) + 3 * len(st["melds"][0])
        raw_self_river = list(r["rivers"].get("self") or [])
        self_river_conf = float((r.get("rivers_confidence") or {}).get("self", 1.0))
        river_indices = r.get("river_indices") or {}
        self_river_indexed = "self" in river_indices
        if self_river_indexed:
            self_raw_slots = list(zip(river_indices.get("self") or [], raw_self_river))
            self_new_slots = self._new_river_slots(self._river_slot_map["self"],
                                                    self_raw_slots)
            self_river_new = ([self_new_slots[i] for i in sorted(self_new_slots)]
                              if self_river_conf >= RIVER_CONF_MIN else [])
            self_river_seen = (
                bool(self_new_slots)
                and self._river_slot_candidate.get("self") == self_new_slots)
        else:
            self_river_new = (_river_tail(st["rivers"][0], raw_self_river)
                              if self_river_conf >= RIVER_CONF_MIN else [])
            self_river_seen = self._river_candidate.get("self") == raw_self_river
        self_river_grew = bool(self_river_new)
        # 手牌减少必须等牌河真正写进 state 后再接受；牌河新增要连续两帧
        # 一致才提交，不能因为当前 raw OCR 看到一张新弃牌就提前接受少牌。
        self_river_will_commit = (
            bool(self_river_new)
            and self_river_conf >= RIVER_CONF_MIN
            and hand_total == 13
            and self_river_seen)
        self_meld_grew = len(self_melds) > len(st["melds"][0])
        # 首次卡牌尚未 settled 时，state 里没有牌河历史可验证起手副露，
        # 用本帧 raw 牌河兜底；settled 之后只看已提交的牌河。
        raw_meld_rivers = None if st.get("settled") else (r.get("rivers") or {})
        # 副露变化同样要连续两帧一致才提交；提交前不要先接受手牌减少，
        # 否则模型会在「手牌已经变、副露还没进 state」的一帧报手牌不一致。
        self_meld_will_commit = (
            self_melds != st["melds"][0]
            and self._meld_candidate.get("self") == self_melds
            and self._self_melds_verifiable(
                st, st["melds"][0], self_melds, raw_meld_rivers))
        accept = hand_total in (13, 14)
        # 同一手牌总数下，只有存在牌河事件（摸切/吃碰后弃牌）或新增杠时
        # 才换手牌；仅凭两帧相同读数不能把 OCR 误读的牌面写进 state。
        if accept and hand != st["hand"]:
            if hand_total == prev_total:
                kan_grew = self._kan_count(self_melds) > self._kan_count(st["melds"][0])
                if not (self_river_will_commit
                        or (self_meld_will_commit and kan_grew)):
                    accept = False
            # 摸牌同样可能被 OCR 误读成一帧的「多一张」。开局庄家
            # （prev_total==0）可直接采用，其余摸牌必须连续两帧一致，
            # 否则动画误检会永久给模型留下一张不存在的牌。
            elif hand_total > prev_total and prev_total != 0 and self._hand_candidate != hand:
                accept = False
        # 动画中「弃牌先离手、牌河后出现」的过渡帧会少一张；等牌河/副露事件出现再接受减牌。
        if accept and hand_total < prev_total and not (self_river_will_commit or self_meld_will_commit):
            accept = False
        if accept and self_melds != st["melds"][0] and not self_meld_will_commit:
            accept = False
        # 14 张（刚摸牌）→ 13 张（打出摸到的牌）时，正确手牌由旧手牌减去
        # 本帧新弃牌唯一确定。OCR 偶尔把赤五花色读错（例如 5pr 读成 5mr），
        # 如果直接采纳，LiveModel 会看到一张换牌；此时按确定性结果纠正。
        # 差异较大（动画/多张误读）则拒绝，等下一帧。
        if (accept and self_river_will_commit and not self_meld_will_commit
                and prev_total == 14 and hand_total == 13):
            expected = list(st["hand"])
            for t in self_river_new:
                expected = _drop_tile(expected, t)
                if expected is None:
                    break
            if expected is not None and len(expected) == len(hand) and hand != expected:
                got = Counter(base(t) for t in hand)
                want = Counter(base(t) for t in expected)
                if sum((want - got).values()) <= 1 and sum((got - want).values()) <= 1:
                    hand = expected
                else:
                    accept = False
        prev_hand = list(st["hand"])
        if accept:
            st["hand"] = hand
            self._hand_candidate = None
            if hand_total == 14 and prev_total == 13:
                added = Counter(hand) - Counter(prev_hand)
                vals = [t for t, n in added.items() for _ in range(n)]
                st["last_tsumo"] = vals[0] if len(vals) == 1 else None
                # 独立保留庄家开局/摸牌识别结果；手牌降到 13 张后
                # last_tsumo 会被清空，但重建事件时仍要知道摸到的是哪张。
                st["hand_drawn"] = st["last_tsumo"]
            elif hand_total == 14 and prev_total == 0:
                st["hand_drawn"] = None
            elif hand_total <= 13:
                st["last_tsumo"] = None
                st["hand_drawn"] = None
        else:
            self._hand_candidate = hand if hand_total in (13, 14) else None
        self._hand = hand

        # 新一局：四家牌河同时清空而手牌在，重置
        new_total = sum(len(r["rivers"].get(s) or []) for s in SIDES)
        if new_total == 0 and sum(len(x) for x in st["rivers"]) > 6 and st["hand"]:
            st["rivers"] = [[], [], [], []]
            st["melds"] = [[], [], [], []]
            st["hand"] = []
            self._hand = None
            self._hand_candidate = None
            self._river_candidate = {}
            self._river_slot_map = {s: {} for s in SIDES}
            self._river_slot_candidate = {}
            self._meld_candidate = {}
            st["riichi"] = [False] * 4
            st["riichi_accepted"] = [False] * 4
            st["last_tsumo"] = None
            st["hand_drawn"] = None
            st["last_discard"] = None
            st["last_discard_seat"] = None
            st["dora"] = []
            self._dora_candidate = None
            self._dora_round_pending = True
            self.last_discard_ts = None
            self._after_call = False
            self._round_candidate = None
            self._round_candidate_n = 0

        # 牌河/副露：牌河只增不减，且新增必须连续两帧一致才采纳。
        # 发牌/摸牌动画里 OCR 偶尔会把同一张牌读成 4 张（例如 8s×4、F×4）；
        # 这类假牌河如果直接写入，旧逻辑再也不会把它缩回去。
        # 牌河是否可提交要用「真正写入 state 的手牌/副露」判断：raw 手牌
        # 可能在副露动画里已降张但 state 因副露闪烁还没接受；若沿用 raw
        # 张数，会把自家弃牌先写进牌河，模型随即把旧手牌多出的一张当成
        # 再摸一次（第五张同牌）。
        # 自家副露即将提交时，牌河判断要用提交后的总张数；st["hand"] 可能
        # 还是降张前的旧读数（例如 13），直接用「旧手牌 + 新副露」会算出
        # 16 而把合法的被鸣弃牌/副露一起卡住。
        state_total = (hand_total if self_meld_will_commit and st["hand"]
                       else len(st["hand"]) + 3 * len(st["melds"][0]))
        # 自家副露还没有通过验证时，不要抢先提交自家牌河：raw 手牌可能已经
        # 随副露降张，而 state 里手牌仍是旧的，先写牌河会让模型看到不一致。
        self_meld_pending = (self_melds != st["melds"][0]
                             and not self_meld_will_commit)
        self_river_accepted = False
        call_cand = (st.get("last_discard"), st.get("last_discard_seat"))
        for k, side in enumerate(SIDES):
            new = list(r["rivers"].get(side) or [])
            cur = st["rivers"][k]
            grew = False
            tail = []
            river_conf = float((r.get("rivers_confidence") or {}).get(side, 1.0))
            if side in river_indices:
                # 槽位是身份：只接受旧牌河之后的槽位；同一槽位 OCR 标签
                # 抖动、旧槽位漏检/两行换行都不能让整条 raw 被重新追加。
                if river_conf < RIVER_CONF_MIN:
                    self._river_slot_candidate.pop(side, None)
                else:
                    raw_slots = list(zip(river_indices.get(side) or [], new))
                    new_slots = self._new_river_slots(self._river_slot_map[side],
                                                       raw_slots)
                    if new_slots:
                        seen = self._river_slot_candidate.get(side) == new_slots
                        if state_total in (13, 14):
                            if seen:
                                # 自家牌河必须等到手牌降到 13 再和手牌
                                # 一起提交；否则 LiveModel 会先弃牌、再把
                                # 尚未消失的手牌当新摸牌。
                                if k != 0 or (state_total == 13
                                              and not self_meld_pending):
                                    self._river_slot_map[side].update(new_slots)
                                    tail = [new_slots[i] for i in sorted(new_slots)]
                                    # st["rivers"] 是完整弃牌历史（含被鸣走的牌），
                                    # 供 LiveModel 重放；显示槽位只负责对齐新弃牌。
                                    st["rivers"][k] = cur + tail
                                    self._river_slot_candidate.pop(side, None)
                                    grew = True
                            else:
                                self._river_slot_candidate[side] = new_slots
                        elif self._river_slot_candidate.get(side) != new_slots:
                            # state 暂时还是 16（副露/手牌尚未同时落定）
                            # 时也要累计候选，避免互相等待。
                            self._river_slot_candidate[side] = new_slots
                    else:
                        self._river_slot_candidate.pop(side, None)
            else:
                tail = _river_tail(cur, new)
                if tail and river_conf < RIVER_CONF_MIN:
                    # 动画遮挡/高亮时整条牌河读数不可信；不提交、也不保留候选。
                    tail = []
                    self._river_candidate.pop(side, None)
                if tail:
                    if state_total in (13, 14):
                        if self._river_candidate.get(side) == new:
                            # 自家牌河必须等到手牌降到 13 再和手牌一起提交；
                            # 否则 LiveModel 会先弃牌、再把尚未消失的手牌当新摸牌。
                            if k != 0 or (state_total == 13
                                          and not self_meld_pending):
                                st["rivers"][k] = cur + tail
                                self._river_candidate.pop(side, None)
                                grew = True
                        else:
                            self._river_candidate[side] = new
                    elif self._river_candidate.get(side) != new:
                        # state 暂时还是 16（副露/手牌尚未同时落定）时也要累计
                        # 牌河候选，否则“先等手牌、牌河等手牌”互相等待，永远
                        # 提交不了。
                        self._river_candidate[side] = new
                else:
                    self._river_candidate.pop(side, None)
            if grew and tail:
                st["last_discard"] = tail[-1]
                st["last_discard_seat"] = k
                self.last_discard_ts = time.time()
                if k == 0:
                    self_river_accepted = True
            melds = self._norm_melds(r["melds"].get(side) or [])
            cur_melds = st["melds"][k]
            if len(melds) < len(cur_melds):
                # 已成立的副露不可能消失。OCR 在鸣牌高亮、其他玩家动作遮挡
                # 时会把边上的副露读丢一两帧；下一帧又读回来会让 LiveModel
                # 看到副露数量回缩并整局失步。保留已有副露，等 OCR 恢复。
                self._meld_candidate.pop(side, None)
            elif melds != cur_melds:
                # 新副露、同数量改写（高亮动画把吃误读成碰）和数量减少（动画
                # 误检）都必须连续两帧一致才提交；调用动画只持续一帧时不能
                # 把副露写进状态，否则手牌与副露会暂时对不上。
                # 自家副露还必须让可见手牌+副露=13/14；动画中手牌尚未减少时
                # 先不提交，等手牌降到合法张数再一起接受。
                if (self._meld_candidate.get(side) == melds
                        and self._melds_compatible(cur_melds, melds)
                        and (k != 0 or len(st["hand"]) + 3 * len(melds) in (13, 14))
                        and (k != 0 or self._self_melds_verifiable(
                            st, cur_melds, melds, raw_meld_rivers))):
                    st["melds"][k] = melds
                    self._meld_candidate.pop(side, None)
                    ct, cs = call_cand
                    if len(melds) > len(cur_melds) and ct is not None and cs is not None and cs != k:
                        for m in melds:
                            if m in cur_melds:
                                continue
                            mt = [base(t) for t in (m.get("tiles") or [])]
                            if (m.get("type") or "") not in ("chi", "pon", "kan") or not mt:
                                continue
                            if base(ct) not in mt:
                                continue
                            # pon→4 的加杠升级不消耗牌河弃牌。
                            if len(mt) >= 4 and any(
                                    len(om.get("tiles") or []) == 3
                                    and all(base(t) == base(ct) for t in (om.get("tiles") or []))
                                    for om in cur_melds):
                                continue
                            self._remove_called_slot(SIDES[cs], ct)
                else:
                    self._meld_candidate[side] = melds
            else:
                self._meld_candidate.pop(side, None)

        # 自己手牌少了一张，但既没有新牌河也没有新副露：通常是弃牌
        # 已离手、牌河 OCR 漏检/延迟。连续两帧同一副小手牌后，按缺少的
        # 那张补一张自己弃牌，否则这张牌会永久留在模型手里，之后摸到
        # 别的牌时出现 hand mismatch。
        if (hand != st["hand"] and hand_total < prev_total
                and self_melds == st["melds"][0]
                and not self_river_will_commit
                and not self_meld_will_commit
                and not self_river_indexed
                and len(raw_self_river) <= len(st["rivers"][0])):
            diff = Counter(st["hand"]) - Counter(hand)
            missing = [t for t, n in diff.items() for _ in range(n)]
            if len(missing) == 1:
                if self._pending_drop and self._pending_drop.get("hand") == hand:
                    tile = missing[0]
                    st["rivers"][0].append(tile)
                    st["hand"] = hand
                    st["last_tsumo"] = None
                    st["hand_drawn"] = None
                    st["last_discard"] = tile
                    st["last_discard_seat"] = 0
                    self.last_discard_ts = time.time()
                    self._hand_candidate = None
                    self._pending_drop = None
                    self._after_call = False
                else:
                    self._pending_drop = {"hand": hand}
            else:
                self._pending_drop = None
        else:
            self._pending_drop = None

        total_hand = len(st["hand"]) + 3 * len(st["melds"][0])
        if self_river_accepted or total_hand <= 13:
            self._after_call = False
        elif self_meld_grew and total_hand == 14:
            self._after_call = True
        # 普通摸牌后的 14 张是 phase=0（可立直/自摸）；只有吃/碰后
        # 直接出牌的 14 张才是 phase=1。
        st["phase"] = 1 if (total_hand == 14 and self._after_call) else 0

        rnd = r.get("round") or {}
        old_kyoku = st.get("kyoku")
        old_honba = st.get("honba")
        old_bakaze = st.get("bakaze")
        bk = bk_now
        if bk:
            st["bakaze"] = bk
        for key in ("kyoku", "honba", "kyotaku", "wall_left"):
            if rnd.get(key) is not None:
                st[key] = rnd[key]
        jk = rnd.get("jikaze")
        if jk in ("E", "S", "W", "N"):
            st["jikaze"] = jk
        round_changed = (rnd.get("kyoku") is not None and old_kyoku is not None
                         and (int(rnd["kyoku"]) != int(old_kyoku)
                              or (rnd.get("honba") is not None and old_honba is not None
                                  and int(rnd["honba"]) != int(old_honba))
                              or (bk is not None and bk != old_bakaze)))
        if round_changed:
            # 新一局：清牌河/副露/立直；手牌下一帧重新读，避免沿用上一局状态。
            st["rivers"] = [[], [], [], []]
            st["melds"] = [[], [], [], []]
            st["hand"] = []
            st["last_tsumo"] = None
            st["last_discard"] = None
            st["last_discard_seat"] = None
            st["riichi"] = [False] * 4
            st["riichi_accepted"] = [False] * 4
            st["riichi_decl_len"] = [None] * 4
            st["phase"] = 0
            st["dora"] = []
            self._dora_candidate = None
            self._dora_round_pending = True
            self._hand = None
            self._hand_candidate = None
            self._river_candidate = {}
            self._river_slot_map = {s: {} for s in SIDES}
            self._river_slot_candidate = {}
            self.last_discard_ts = None
            self._after_call = False
            self._round_candidate = None
            self._round_candidate_n = 0
        raw_dora = list(r.get("dora_indicators") or [])
        hand_ready = len(st.get("hand") or []) in (13, 14)
        if raw_dora and (hand_ready or not self._dora_round_pending):
            old_dora = list(st.get("dora") or [])
            grown_kan = (len(raw_dora) > len(old_dora)
                         and raw_dora[:len(old_dora)] == old_dora)
            if not old_dora or grown_kan:
                # 新局第一张要连续两帧确认；杠宝牌是长度增长，立刻采纳。
                if grown_kan and old_dora:
                    st["dora"] = raw_dora
                    self._dora_candidate = raw_dora
                    self._dora_round_pending = False
                elif raw_dora == self._dora_candidate:
                    st["dora"] = raw_dora
                    self._dora_round_pending = False
                else:
                    self._dora_candidate = raw_dora
            elif raw_dora == old_dora:
                self._dora_candidate = raw_dora
            elif raw_dora == self._dora_candidate:
                # 同长度/缩短的迟到修正（如旧局 8m -> 新局 1m）。LiveModel
                # 会重写 start_kyoku 并重放，保证起手指示牌不再被多计一张。
                st["dora"] = raw_dora
                self._dora_round_pending = False
            else:
                self._dora_candidate = raw_dora
        if r.get("scores") and all(s is not None for s in r["scores"]):
            new_scores = [int(x) for x in r["scores"]]
            st["scores"] = new_scores
            self._update_scores(st, new_scores, round_changed)
        # 给 LiveModel 的启动条件：所有两帧确认候选都为空、且牌局已有手牌。
        # 若在 OCR 尚未填完初始牌河/副露时启动，模型会把历史弃牌误当成新弃牌。
        st["settled"] = (
            not self._river_candidate
            and not self._river_slot_candidate
            and not self._meld_candidate
            and self._hand_candidate is None
            and self._pending_drop is None
            and self._round_candidate is None
            and bool(st["hand"]))
        return st


# ------------------------------------------------------------------ 校验
def eval_session(session: Path, paipu: Path, me: int, offset: float, stride: int = 8,
                 hand_model=None, tile_model=None, limit: int = 0, quiet: bool = False):
    from tools.advisor.ocr.build_verified import load_game
    from tools.advisor.ocr.labels import canon

    g = load_game(str(paipu), me)
    snaps, ab = g["snaps"], g["ab"]
    tr = Tracker(hand_model, tile_model)
    stats = Counter()
    hand_ok = hand_n = 0
    riv_tiles = riv_ok = 0
    riv_cnt_ok = riv_cnt_n = 0
    meld_ok = meld_n = 0
    n = 0
    for j in sorted(session.joinpath("frames").glob("*.json"))[::stride]:
        d = json.loads(j.read_text())
        img = Path(str(j)[:-5] + ".jpg")
        if not img.exists():
            continue
        i = bisect.bisect_left(ab, d["ts"] + offset) - 1
        if i < 0:
            continue
        truth = snaps[i]["state"]
        arr = np.asarray(L.norm_image(Image.open(img).convert("RGB")))
        st = tr.update(arr)
        if not st or not st["hand"]:
            continue
        n += 1
        # 手牌（赤五按普通五比较）
        if Counter(map(base, st["hand"])) == Counter(map(base, truth["hand"])):
            hand_ok += 1
        hand_n += 1
        # 牌河
        for k in range(4):
            exp = [canon(r["tile"]) for r in truth["rivers"][k]]
            got = st["rivers"][k]
            riv_cnt_n += 1
            if len(exp) == len(got):
                riv_cnt_ok += 1
                for a, b in zip(got, exp):
                    riv_tiles += 1
                    riv_ok += base(a) == base(b)
        # 副露（按数量 + 首张）
        for k in range(4):
            tm = truth["melds"][k]
            pm = st["melds"][k]
            meld_n += 1
            def _tiles(m):
                out = []
                for t in m:
                    ts = t["tiles"] if isinstance(t, dict) else t
                    out.extend(base(x) if isinstance(x, str) else base(x.get("tile", "")) for x in ts)
                return Counter(out)
            if len(tm) == len(pm) and _tiles(tm) == _tiles(pm):
                meld_ok += 1
        if limit and n >= limit:
            break
    out = dict(frames=n,
               hand=round(hand_ok / max(1, hand_n), 3),
               river_tile=round(riv_ok / max(1, riv_tiles), 3),
               river_cnt=round(riv_cnt_ok / max(1, riv_cnt_n), 3),
               meld=round(meld_ok / max(1, meld_n), 3))
    if not quiet:
        print(f"frames={n} hand={out['hand']} river_tile={out['river_tile']} "
              f"river_cnt={out['river_cnt']} meld={out['meld']}")
    return out


# ------------------------------------------------------------------ 实时
def grab(window: str | None):
    from PIL import ImageGrab
    if window:
        from tools.advisor.capture import find_window_rect
        box = find_window_rect(window)
        if box is None:
            raise SystemExit(f"window not found: {window}")
        return np.asarray(ImageGrab.grab(bbox=box).convert("RGB"))
    return np.asarray(ImageGrab.grab().convert("RGB"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="")
    ap.add_argument("--paipu", default="")
    ap.add_argument("--me", type=int, default=0)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--window", default="")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tile-model", default=None)
    ap.add_argument("--suggest", action="store_true")
    ap.add_argument("--jsonl", default="")
    a = ap.parse_args(argv)

    if a.session:
        eval_session(Path(a.session), Path(a.paipu), a.me, a.offset, a.stride,
                     a.model, a.tile_model, a.limit)
        return 0

    tr = Tracker(a.model, a.tile_model)
    live_model = None
    sess = None
    if a.suggest:
        from tools.advisor import suggest
        from tools.advisor.live_model import LiveModel
        live_model = LiveModel()
        sess = suggest.load_session()
    print("live loop, Ctrl-C to stop", flush=True)
    try:
        while True:
            arr = L.norm_image(Image.fromarray(grab(a.window or None)))
            st = tr.update(np.asarray(arr))
            if st and st["hand"]:
                line = (f"{st['bakaze']}{st['kyoku']} {st['honba']}本场 {st['scores']} "
                        f"手牌{len(st['hand'])} 河{[len(x) for x in st['rivers']]}")
                if a.suggest and live_model is not None:
                    try:
                        if not live_model.sync(st):
                            raise RuntimeError(live_model.error or "model not synchronized")
                        obs, mask = live_model.encode()
                        adv = suggest.suggest_obs(sess, obs, mask, top=3)
                        line += " 建议 " + ", ".join(f"{t}({p:.2f})" for t, p in adv["top"][:3])
                    except Exception as exc:      # 状态不合法时继续跑，不中断
                        line += f" 建议失败: {type(exc).__name__}: {exc}"
                print(line, flush=True)
                if a.jsonl:
                    with open(a.jsonl, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"ts": time.time(), "state": st}, ensure_ascii=False) + "\n")
            time.sleep(a.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
