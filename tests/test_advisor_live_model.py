"""LiveModel 必须把实时可见状态重建成与 libriichi 训练一致的决策输入。

这里用牌谱事件模拟 OCR Tracker 的可见状态（手牌 + 只增不减的牌河 + 副露），
逐事件喂给 LiveModel，并在每个自家动作前对比直接回放的 libriichi PlayerState。
"""
import unittest
from collections import Counter
from pathlib import Path

from tools.advisor import paipu


def base(tile):
    return {"5mr": "5m", "5pr": "5p", "5sr": "5s"}.get(tile, tile)


ALL_TILES = ([f"{n}{s}" for n in range(1, 10) for s in "mps"]
             + ["E", "S", "W", "N", "P", "F", "C"])


def remove_tile(hand, tile):
    for i, t in enumerate(hand):
        if t == tile:
            hand.pop(i)
            return
    for i, t in enumerate(hand):
        if base(t) == base(tile):
            hand.pop(i)
            return


class TrackerLike:
    """牌谱事件 → LiveModel 实际会看到的 Tracker 状态（无空槽/无 called 元数据）。"""

    def __init__(self, me):
        self.me = me
        self.hands = [[] for _ in range(4)]
        self.melds = [[] for _ in range(4)]
        self.rivers = [[] for _ in range(4)]
        self.scores = [25000] * 4
        self.riichi = [False] * 4
        self.dora = []
        self.oya = 0
        self.bakaze = "E"
        self.kyoku = 1
        self.honba = 0
        self.kyotaku = 0
        self.last_discard = None
        self.last_seat = None
        self.last_tsumo = None
        self.hand_drawn = None

    def rel(self, p):
        return (p - self.me) % 4

    def state(self):
        me = self.me
        return {
            "bakaze": self.bakaze,
            "jikaze": "ESWN"[(me - self.oya) % 4],
            "kyoku": self.kyoku,
            "honba": self.honba,
            "kyotaku": self.kyotaku,
            "scores": [self.scores[(me + i) % 4] for i in range(4)],
            "hand": list(self.hands[me]),
            "melds": [[dict(x) for x in self.melds[(me + i) % 4]] for i in range(4)],
            "rivers": [list(self.rivers[(me + i) % 4]) for i in range(4)],
            "dora": list(self.dora),
            "riichi": [self.riichi[(me + i) % 4] for i in range(4)],
            "riichi_accepted": [self.riichi[(me + i) % 4] for i in range(4)],
            "last_discard": self.last_discard,
            "last_discard_seat": None if self.last_seat is None else self.rel(self.last_seat),
            "last_tsumo": self.last_tsumo,
            "hand_drawn": self.hand_drawn,
        }

    def update(self, ev):
        t = ev.get("type")
        a = ev.get("actor")
        me = self.me
        if t == "start_kyoku":
            self.hands = [list(h) for h in ev["tehais"]]
            self.melds = [[] for _ in range(4)]
            self.rivers = [[] for _ in range(4)]
            self.scores = list(ev["scores"])
            self.riichi = [False] * 4
            self.dora = [ev["dora_marker"]]
            self.oya = int(ev["oya"])
            self.bakaze = ev["bakaze"]
            self.kyoku = int(ev["kyoku"])
            self.honba = int(ev.get("honba", 0))
            self.kyotaku = int(ev.get("kyotaku", 0))
            self.last_discard = None
            self.last_seat = None
            self.last_tsumo = None
            self.hand_drawn = None
            return
        if t == "tsumo":
            self.hands[a].append(ev["pai"])
            if a == me:
                self.last_tsumo = ev["pai"]
                if len(self.hands[me]) == 14:
                    self.hand_drawn = ev["pai"]
        elif t == "dahai":
            remove_tile(self.hands[a], ev["pai"])
            self.rivers[a].append(ev["pai"])
            self.last_discard = ev["pai"]
            self.last_seat = a
            if a == me:
                self.last_tsumo = None
                self.hand_drawn = None
        elif t in ("chi", "pon", "daiminkan"):
            pai = ev["pai"]
            consumed = list(ev.get("consumed") or [])
            for c in consumed:
                remove_tile(self.hands[a], c)
            self.melds[a].append({"type": t, "tiles": [pai] + consumed})
        elif t == "ankan":
            consumed = list(ev["consumed"])
            for c in consumed:
                remove_tile(self.hands[a], c)
            self.melds[a].append({"type": "ankan", "tiles": consumed})
        elif t == "kakan":
            pai = ev["pai"]
            remove_tile(self.hands[a], pai)
            for m in self.melds[a]:
                if m["type"] == "pon" and base(m["tiles"][0]) == base(pai):
                    m["type"] = "kakan"
                    m["tiles"].append(pai)
                    break
        elif t == "reach_accepted":
            self.riichi[a] = True
            self.scores[a] -= 1000
        elif t == "dora":
            self.dora.append(ev["dora_marker"])


class TestLiveModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from tools.advisor.model_state import ModelState, load_libriichi
            load_libriichi()
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"libriichi not available: {exc}") from exc
        cls.ModelState = ModelState

    def test_start_waits_for_settled_flag(self):
        from tools.advisor.live_model import LiveModel

        tr = TrackerLike(0)
        tr.dora = ["S"]
        tr.hands[0] = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                       "1p", "2p", "3p", "E"]
        tr.rivers[2] = ["N", "N"]
        tr.rivers[1] = ["N"]
        st = tr.state()
        st["settled"] = False
        lm = LiveModel()
        self.assertFalse(lm.sync(st))
        self.assertFalse(lm.ready)
        # OCR 把历史牌河补齐后 settled=True，此时合成开局要把这 3 张 N
        # 当历史弃牌重放，而不是等启动后把它们再当新弃牌。
        st["settled"] = True
        self.assertTrue(lm.sync(st))
        self.assertTrue(lm.ready)
        n_discards = [e for e in lm.events
                      if e.get("type") == "dahai" and e.get("pai") == "N"]
        self.assertEqual(len(n_discards), 3)

    def test_call_events_are_moved_before_self_discard(self):
        from tools.advisor.live_model import LiveModel

        lm = LiveModel()
        events = [
            {"type": "dahai", "actor": 3, "pai": "7m", "tsumogiri": False},
            {"type": "tsumo", "actor": 0, "pai": "2m"},
            {"type": "dahai", "actor": 0, "pai": "2m", "tsumogiri": True},
        ]
        tail = lm._take_call_events(0, 3, events)
        self.assertIsNotNone(tail)
        self.assertEqual([e["type"] for e in tail], ["tsumo", "dahai"])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[-1]["actor"], 3)

    def test_new_meld_emitted_by_identity_not_index(self):
        from tools.advisor.live_model import LiveModel

        lm = LiveModel()
        lm.model = object()
        called = []

        def fake_new_meld(st, cur, p, kind, tiles, prev_hand, cur_hand,
                          model, events):
            called.append((p, kind, tuple(tiles)))
            return model

        lm._process_new_meld = fake_new_meld
        w = ("pon", ("W", "W", "W"))
        f = ("pon", ("F", "F", "F"))
        old = {"melds": [[w], [], [], []]}
        cur = {"melds": [[f, w], [], [], []]}
        lm._process_melds({}, old, cur, [], [])
        # 旧副露 W 仍存在；只应该发出新副露 F，不能按位置把 W 重发。
        self.assertEqual(called, [(0, "pon", ("F", "F", "F"))])

    def test_paipu_replay_masks_match_libriichi(self):
        from tools.advisor.live_model import LiveModel

        me = 2
        path = (Path(__file__).resolve().parents[1] / "tools" / "advisor" / "data"
                / "paipu" / "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json")
        doc = paipu.load(str(path), me)
        ref = self.ModelState(me)
        lm = LiveModel()
        sim = TrackerLike(me)
        checked = 0
        prev_ev = None
        for ev in doc.mjai:
            if prev_ev is not None:
                ok = lm.sync(sim.state())
                if ok and prev_ev.get("type") == "reach" and ev.get("actor") == me:
                    # OCR 在立直成立后才知道 riichi；reach 事件本身晚于宣言牌决策，
                    # 这里只跳过这一事件，立直后的摸切仍继续校验 mask。
                    pass
                elif ev.get("actor") == me and ev.get("type") in (
                        "dahai", "chi", "pon", "daiminkan", "ankan", "kakan", "reach"):
                    self.assertTrue(ok, lm.error)
                    _, mask = lm.encode()
                    _, ref_mask = ref.encode()
                    self.assertTrue(
                        (mask == ref_mask).all(),
                        f"mask mismatch at {ev.get('type')} {ev.get('pai')}: "
                        f"{[i for i in range(46) if mask[i] != ref_mask[i]]}",
                    )
                    checked += 1
            ref.update(ev)
            sim.update(ev)
            prev_ev = ev
        self.assertGreater(checked, 10)

    def test_reach_inserted_before_declaration_discard(self):
        from tools.advisor.live_model import LiveModel

        me = 2
        path = (Path(__file__).resolve().parents[1] / "tools" / "advisor" / "data"
                / "paipu" / "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json")
        doc = paipu.load(str(path), me)
        lm = LiveModel()
        sim = TrackerLike(me)
        saw_reach = False
        for ev in doc.mjai:
            if ev.get("type") == "reach" and ev.get("actor") == me:
                saw_reach = True
            if ev.get("type") == "reach_accepted" and ev.get("actor") == me and saw_reach:
                # Tracker 在看到分数下降后才把 riichi 置真。
                sim.update(ev)
                self.assertTrue(lm.sync(sim.state()), lm.error)
                self.assertTrue(any(e.get("type") == "reach" for e in lm.events))
                return
            lm.sync(sim.state())
            sim.update(ev)
        self.fail("no self reach in test game")

    def test_opponent_reach_waits_for_declaration_discard(self):
        """Tracker 先看到立直标记、宣言牌一两帧后才入河时，reach 必须插在宣言牌前。"""
        from tools.advisor.live_model import LiveModel

        me = 3
        path = (Path(__file__).resolve().parents[1] / "tools" / "advisor" / "data"
                / "paipu" / "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json")
        doc = paipu.load(str(path), me)
        lm = LiveModel()
        sim = TrackerLike(me)

        for i, ev in enumerate(doc.mjai):
            if ev.get("type") == "reach" and ev.get("actor") != me:
                sim.riichi[ev["actor"]] = True
                lm.sync(sim.state())
                self.assertFalse(any(e.get("type") == "reach" for e in lm.events))
                decl = doc.mjai[i + 1]
                self.assertEqual(decl.get("type"), "dahai")
                self.assertEqual(decl.get("actor"), ev["actor"])
                sim.update(decl)
                self.assertTrue(lm.sync(sim.state()), lm.error)
                kinds = [e.get("type") for e in lm.events]
                r = kinds.index("reach")
                self.assertEqual(kinds[r + 1], "dahai")
                self.assertEqual(lm.events[r + 1].get("pai"), decl["pai"])
                self.assertEqual(kinds[r + 2], "reach_accepted")
                return
            sim.update(ev)
            lm.sync(sim.state())
        self.fail("no opponent reach in test game")

    def test_self_ocr_swap_with_own_draw_and_discard_recovers(self):
        """OCR 单张误读（3s→5p）+ 正常摸 C/弃牌同时发生时，模型应自愈对齐。"""
        from tools.advisor.live_model import LiveModel, _ps_counts

        me = 2
        path = (Path(__file__).resolve().parents[1] / "tools" / "advisor" / "data"
                / "paipu" / "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json")
        doc = paipu.load(str(path), me)
        lm = LiveModel()
        sim = TrackerLike(me)

        def sync_ok(st):
            # 换局 key 现在需连续两帧确认；这个用例按「事件」而非逐帧调用 sync，
            # 所以首次看到新 key 时补一次同步即可。
            if lm.sync(st):
                return True
            if lm.error and lm.error.startswith("round key change pending"):
                return lm.sync(st)
            return False
        for i, ev in enumerate(doc.mjai):
            if (ev.get("type") == "tsumo" and ev.get("actor") == me
                    and len(sim.hands[me]) == 13
                    and i + 1 < len(doc.mjai)):
                nxt = doc.mjai[i + 1]
                if nxt.get("type") != "dahai" or nxt.get("actor") != me:
                    sim.update(ev)
                    self.assertTrue(sync_ok(sim.state()), lm.error)
                    continue
                # 同步到摸牌前；随后把「摸牌+弃牌」一起喂给模型，模拟 Tracker
                # 在单帧里直接看到 13 张新手牌和一张新弃牌。
                self.assertTrue(lm.ready or lm.sync(sim.state()), lm.error)
                sim.update(ev)
                sim.update(nxt)
                visible = Counter()
                for h in sim.hands:
                    visible.update(base(t) for t in h)
                for r in sim.rivers:
                    visible.update(base(t) for t in r)
                for ms in sim.melds:
                    for m in ms:
                        visible.update(base(t) for t in m["tiles"])
                visible.update(base(t) for t in sim.dora)
                discard = nxt["pai"]
                c = next(t for t in sim.hands[me] if base(t) != base(discard))
                y = next(t for t in ALL_TILES
                         if base(t) != base(c) and visible[base(t)] < 4)
                ocr_hand = list(sim.hands[me])
                remove_tile(ocr_hand, c)
                ocr_hand.append(y)
                st = sim.state()
                st["hand"] = ocr_hand
                self.assertTrue(lm.sync(st), lm.error)
                self.assertEqual(lm.error, None)
                self.assertTrue(lm.ready)
                self.assertTrue(
                    any("corrected self OCR tile" in w for w in lm.warnings),
                    lm.warnings,
                )
                self.assertEqual(_ps_counts(lm.model.ps),
                                 Counter(base(t) for t in ocr_hand))
                return
            sim.update(ev)
            self.assertTrue(sync_ok(sim.state()), lm.error)
        self.fail("no self tsumo+dahai in test game")

    def test_delayed_opponent_discard_keeps_self_draw_turn(self):
        """自家摸牌已入事件流、对手上一张弃牌后一帧才提交时，不能破坏顺序。"""
        import numpy as np
        from tools.advisor.live_model import LiveModel

        me = 2
        path = (Path(__file__).resolve().parents[1] / "tools" / "advisor" / "data"
                / "paipu" / "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json")
        doc = paipu.load(str(path), me)
        lm = LiveModel()
        sim = TrackerLike(me)
        delayed = None
        for i, ev in enumerate(doc.mjai):
            if ev.get("type") == "dahai" and ev.get("actor") != me:
                nxt = doc.mjai[i + 1] if i + 1 < len(doc.mjai) else None
                if nxt and nxt.get("type") == "tsumo" and nxt.get("actor") == me:
                    delayed = ev
                    continue
            sim.update(ev)
            self.assertTrue(lm.sync(sim.state()), lm.error)
            if delayed is not None:
                # 此时自家已摸牌（14 张），模型应该允许自家弃牌。
                _, mask = lm.encode()
                self.assertGreater(int(np.asarray(mask).sum()), 0)
                sim.update(delayed)
                self.assertTrue(lm.sync(sim.state()), lm.error)
                _, mask = lm.encode()
                self.assertGreater(int(np.asarray(mask).sum()), 0)
                tail = [e.get("type") for e in lm.events[-3:]]
                self.assertIn("dahai", tail)
                self.assertEqual(lm.events[-1].get("type"), "tsumo")
                self.assertEqual(lm.events[-1].get("actor"), 0)
                return
        self.fail("no delayed opponent discard case in test game")

    def _replay_until_ready(self, lm, sim, doc, predicate=None):
        """回放到模型就绪（可选额外条件）的状态；返回该状态快照。"""
        import copy

        for ev in doc.mjai:
            sim.update(ev)
            if lm.sync(sim.state()) and lm.ready and (predicate is None or predicate(sim)):
                return copy.deepcopy(sim.state())
        self.fail("model never became ready")

    def test_called_tile_uses_river_history_duplicates_and_red(self):
        """牌河有同牌重复/被鸣牌仍是历史时也能确定被鸣的牌。"""
        from tools.advisor.live_model import LiveModel, LiveModelError

        lm = LiveModel()
        cur = {"rivers": [[], [], ["9m", "9m"], []]}
        self.assertEqual(
            lm._called_tile({"last_discard": "9m", "last_discard_seat": 2},
                            cur, 1, 2, ["9m", "9m", "9m"]),
            "9m",
        )
        # 赤牌必须按颜色精确匹配。
        cur = {"rivers": [[], [], ["5m", "5mr"], []]}
        self.assertEqual(
            lm._called_tile({"last_discard": "5mr", "last_discard_seat": 2},
                            cur, 1, 2, ["5mr", "5mr", "5mr"]),
            "5mr",
        )
        self.assertEqual(
            lm._called_tile({}, {"rivers": [[], [], [], ["3m"]]}, 1, 3,
                            ["3m", "3m", "3m"]),
            "3m",
        )
        with self.assertRaises(LiveModelError):
            lm._called_tile({}, {"rivers": [[], [], [], []]}, 1, 3,
                            ["3m", "3m", "3m"])

    def test_unverifiable_meld_is_skipped_without_losing_model(self):
        """对手副露里的被鸣牌不在牌河时，跳过该副露而不是整局丢同步。"""
        from tools.advisor.live_model import LiveModel

        me = 2
        path = (Path(__file__).resolve().parents[1] / "tools" / "advisor" / "data"
                / "paipu" / "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json")
        doc = paipu.load(str(path), me)
        lm = LiveModel()
        sim = TrackerLike(me)
        self._replay_until_ready(
            lm, sim, doc,
            lambda s: any(s.rivers[p] for p in range(4) if p != me))
        st = sim.state()
        river_bases = {base(t) for r in st["rivers"] for t in r}
        tile = next(t for t in ALL_TILES if base(t) not in river_bases)
        st["melds"][1].append({"type": "pon", "tiles": [tile] * 3})
        self.assertTrue(lm.sync(st), lm.error)
        self.assertTrue(lm.ready)
        self.assertIsNone(lm.error)
        self.assertTrue(any("ignored unverifiable meld" in w for w in lm.warnings),
                        lm.warnings)
        self.assertFalse(any(e.get("type") in ("chi", "pon", "daiminkan")
                             for e in lm.events))
        # 该 OCR 状态持续存在时下一帧仍正常同步（不因反复重试而报错）。
        self.assertTrue(lm.sync(st), lm.error)
        self.assertIsNone(lm.error)
        self.assertTrue(lm.ready)

    def test_bad_frame_rolls_back_and_next_frame_recovers(self):
        """增量同步失败只丢弃本帧，模型/事件流/prev 保留并可继续给建议。"""
        import copy
        from tools.advisor.live_model import LiveModel

        me = 2
        path = (Path(__file__).resolve().parents[1] / "tools" / "advisor" / "data"
                / "paipu" / "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json")
        doc = paipu.load(str(path), me)
        lm = LiveModel()
        sim = TrackerLike(me)
        st0 = self._replay_until_ready(lm, sim, doc)
        before_events = copy.deepcopy(lm.events)
        before_prev = copy.deepcopy(lm.prev)
        st = copy.deepcopy(st0)
        hand = list(st["hand"])
        visible = Counter(base(t) for t in hand)
        visible.update(base(t) for r in st["rivers"] for t in r)
        visible.update(base(t) for ms in st["melds"] for m in ms for t in m["tiles"])
        visible.update(base(t) for t in st["dora"])
        fresh = [t for t in ALL_TILES
                 if base(t) not in visible and not base(t).endswith("r")]
        old = [hand[0], hand[1]]
        for i, t in enumerate(fresh[:2]):
            hand[hand.index(old[i])] = t
        st["hand"] = hand
        self.assertFalse(lm.sync(st))
        self.assertIsNotNone(lm.error)
        self.assertTrue(lm.ready)
        self.assertIsNotNone(lm.model)
        self.assertEqual(lm.events, before_events)
        self.assertEqual(lm.prev, before_prev)
        # 下一帧恢复正确状态，error 应被清掉并继续输出建议。
        self.assertTrue(lm.sync(st0), lm.error)
        self.assertIsNone(lm.error)
        self.assertTrue(lm.ready)
        obs, mask = lm.encode()
        self.assertEqual(len(mask), 46)

    def test_fifth_river_tile_is_skipped_without_losing_model(self):
        """对手牌河 OCR 多出一张第 5 张同牌时，跳过该弃牌并保留模型。"""
        import copy
        from tools.advisor.live_model import LiveModel

        me = 2
        path = (Path(__file__).resolve().parents[1] / "tools" / "advisor" / "data"
                / "paipu" / "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json")
        doc = paipu.load(str(path), me)
        lm = LiveModel()
        sim = TrackerLike(me)
        self._replay_until_ready(lm, sim, doc)
        st = sim.state()
        visible = {base(t) for t in st["hand"]}
        visible.update(base(t) for r in st["rivers"] for t in r)
        visible.update(base(t) for ms in st["melds"]
                       for m in ms for t in m["tiles"])
        visible.update(base(t) for t in st["dora"])
        fifth = next(t for t in ALL_TILES
                     if base(t) not in visible and base(t) not in ("5m", "5p", "5s"))
        p = next(p for p in range(4) if p != me)
        # 先让模型合法看到 4 张，再追加 OCR 误读出的第 5 张。
        sim.rivers[p].extend([fifth] * 4)
        self.assertTrue(lm.sync(sim.state()), lm.error)
        self.assertTrue(lm.ready)
        self.assertIsNone(lm.error)
        before_dahai = sum(1 for e in lm.events if e.get("type") == "dahai"
                           and e.get("pai") == fifth)
        self.assertEqual(before_dahai, 4)
        sim.rivers[p].append(fifth)
        self.assertTrue(lm.sync(sim.state()), lm.error)
        self.assertTrue(lm.ready)
        self.assertIsNone(lm.error)
        self.assertTrue(
            any("ignored duplicate river tile" in w for w in lm.warnings),
            lm.warnings,
        )
        # 坏的那张第 5 张弃牌没有进入事件流，先前 4 张保留。
        self.assertEqual(
            sum(1 for e in lm.events if e.get("type") == "dahai"
                and e.get("pai") == fifth),
            before_dahai,
        )

    def test_stale_start_dora_is_corrected_before_kakan(self):
        """新局起手 dora 用了上一局旧读数（8m）时，后续读到 1m 要重放修正，
        否则加杠第 4 张真实 8m 会被误判成第 5 张。"""
        from tools.advisor.live_model import LiveModel

        def fresh():
            tr = TrackerLike(0)
            tr.hands[0] = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m",
                           "9m", "1p", "2p", "3p", "E"]
            tr.dora = ["8m"]
            tr.bakaze = "E"
            tr.kyoku = 2
            tr.oya = 0
            st = tr.state()
            st["settled"] = True
            return tr, st

        tr, st = fresh()
        lm = LiveModel()
        self.assertTrue(lm.sync(st), lm.error)
        self.assertTrue(lm.ready)
        self.assertEqual(lm.events[0]["dora_marker"], "8m")
        # 新局 dora 读到正确值（长度仍为 1）
        tr.dora = ["1m"]
        self.assertTrue(lm.sync(tr.state()), lm.error)
        self.assertEqual(lm.events[0]["dora_marker"], "1m")
        self.assertTrue(
            any("corrected stale start dora" in w for w in lm.warnings),
            lm.warnings,
        )
        # 自家打 8m，top 碰后加杠；真实 8m 共 4 张（含起手 1 张）。
        tr.hands[0].remove("8m")
        tr.rivers[0].append("8m")
        tr.last_discard = "8m"
        tr.last_seat = 0
        self.assertTrue(lm.sync(tr.state()), lm.error)
        tr.melds[1].append({"type": "pon", "tiles": ["8m", "8m", "8m"]})
        self.assertTrue(lm.sync(tr.state()), lm.error)
        tr.melds[1][0] = {"type": "kan", "tiles": ["8m"] * 4}
        self.assertTrue(lm.sync(tr.state()), lm.error)
        self.assertTrue(any(e.get("type") == "kakan" for e in lm.events))
        self.assertIsNone(lm.error)
        self.assertTrue(lm.ready)

        # 对照：不修正旧 dora 时，同样的加杠会撞上第五张 8m；加杠误读
        # 不能让整局模型失步，而是回滚该加杠、保留原碰并记 warning。
        tr2, st2 = fresh()
        lm2 = LiveModel()
        self.assertTrue(lm2.sync(st2), lm2.error)
        tr2.hands[0].remove("8m")
        tr2.rivers[0].append("8m")
        tr2.last_discard = "8m"
        tr2.last_seat = 0
        self.assertTrue(lm2.sync(tr2.state()), lm2.error)
        tr2.melds[1].append({"type": "pon", "tiles": ["8m", "8m", "8m"]})
        self.assertTrue(lm2.sync(tr2.state()), lm2.error)
        tr2.melds[1][0] = {"type": "kan", "tiles": ["8m"] * 4}
        self.assertTrue(lm2.sync(tr2.state()), lm2.error)
        self.assertIsNone(lm2.error)
        self.assertTrue(lm2.ready)
        self.assertTrue(any("ignored unverifiable kakan" in w for w in lm2.warnings),
                        lm2.warnings)
        self.assertFalse(any(e.get("type") == "kakan" for e in lm2.events))
        # 误读状态持续时下一帧仍正常同步（不反复报错）。
        self.assertTrue(lm2.sync(tr2.state()), lm2.error)
        self.assertIsNone(lm2.error)


if __name__ == "__main__":
    unittest.main()
