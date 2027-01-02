"""ext_tanyao.py 的离线单测（合成的 MJAI 事件/动作，不访问网络、录制或 9222）。

权重与 JAX 都不是必需依赖：缺少 torch、权重文件、JAX 或 TanyaoDojo 参考代码时
对应测试会用 skipTest 明确跳过。测试里的牌/事件全部是手工构造的合成数据。
"""
from __future__ import annotations

import io
import os
import pickle
import sys
import tempfile
import types
import unittest

import numpy as np

from tools import ext_tanyao as E

WEIGHTS = os.environ.get("TANYAO_WEIGHTS") or "/tmp/io_repos/weights/bc_lean_g402.pkl"
JAX_REF_DIR = os.environ.get("TANYAO_JAX_PATH") or "/tmp/io_repos/TanyaoDojo/jax_rl"

try:  # optional
    import torch as _torch  # noqa: F401
    _TORCH_OK = True
except Exception:  # noqa: BLE001
    _TORCH_OK = False


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _phys(base: int, copy: int = 0) -> int:
    """Physical tile id for base-34 tile type; copy=0 is the red five."""
    if base < 27:
        return (base // 9) * 36 + (base % 9) * 4 + copy
    return 108 + (base - 27) * 4 + copy


def _tile_for_slot(slot: int) -> int:
    """A physical tile id carrying base-34 tile ``slot`` (black five for 0..33)."""
    if slot >= 34:
        return 16 + 36 * (slot - 34)
    if slot in E.FIVE_IDX:
        return _phys(slot, 1)  # black 5 (copy 0 is red)
    return _phys(slot, 0)


class FakeAction:
    """Minimal action object mimicking riichienv Action's public fields."""

    def __init__(self, atype, tile=None, consume=None):
        self.action_type = atype if "." in str(atype) else f"ActionType.{atype}"
        self.tile = tile
        self.consume_tiles = list(consume or [])

    def __repr__(self):
        return f"FakeAction({self.action_type}, tile={self.tile}, consume={self.consume_tiles})"


def _counts(spec: str):
    """Parse '123m456p77z' into a 34-count list."""
    h = [0] * 34
    i = 0
    while i < len(spec):
        j = i
        while spec[j].isdigit():
            j += 1
        suit = spec[j]
        base = {"m": 0, "p": 9, "s": 18, "z": 27}[suit]
        for ch in spec[i:j]:
            h[base + int(ch) - 1] += 1
        i = j + 1
    return h


def _hand_state(hand, seat=0):
    """Build a State with hand37 slots set from {slot: count}."""
    st = E.State(seat)
    for slot, cnt in hand.items():
        st.hand37[slot] = cnt
    st._recompute_waits()
    return st


def _tenpai_slots():
    """123m456m789m123p + E (13 tiles), single wait on E."""
    return {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1,
            9: 1, 10: 1, 11: 1, 27: 1}


def _discard_actions(st):
    acts = []
    for slot in range(37):
        if int(st.hand37[slot]) > 0:
            acts.append(FakeAction("DISCARD", _tile_for_slot(slot)))
    return acts


# ---------------------------------------------------------------------------
# shanten
# ---------------------------------------------------------------------------

class TestShanten(unittest.TestCase):
    def test_known_hands(self):
        cases = [
            ("123m456m789m123p11z", -1),   # 4 melds + pair
            ("123m456m789m12p11z", 0),     # 3 melds + pair + taatsu
            ("123m456m789m123p1z", 0),     # 4 melds + single
            ("123m456m789m11p59s", 1),     # 3 melds + pair + 2 singles
            ("1122m3344p5566s77z", -1),    # chiitoi complete
            ("1122m3344p55s123z", 1),      # 5 pairs + 3 singles
            ("19m19p19s1234567z", 0),      # kokushi 13 unique
            ("19m19p19s12345677z", -1),    # kokushi complete
            ("2m9m19p19s1234567z", 1),     # 12 orphan kinds, no pair
        ]
        for spec, want in cases:
            with self.subTest(spec=spec):
                self.assertEqual(E.shanten(_counts(spec)), want)


# ---------------------------------------------------------------------------
# observation
# ---------------------------------------------------------------------------

class TestObservation(unittest.TestCase):
    def _start(self):
        hand0 = ["1m", "2m", "3m", "4m", "5mr", "6m", "7m", "8m", "9m",
                 "1p", "2p", "3p", "E"]
        return {
            "type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 1,
            "kyotaku": 0, "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "tehais": [hand0] + [["1m"] * 13 for _ in range(3)],
            "dora_marker": "1p",
        }

    def test_start_kyoku_planes_and_scalars(self):
        st = E.State(0)
        st.feed(self._start())
        planes, s = st.observation()
        self.assertEqual(planes.shape, (34, 20))
        self.assertEqual(planes.dtype, np.float32)
        self.assertEqual(s.shape, (26,))
        self.assertEqual(s.dtype, np.float32)

        # hand: 123m456m789m123p + E, red 5m
        for t in list(range(9)) + [9, 10, 11, 27]:
            self.assertEqual(planes[t, 0], 1.0, t)
        self.assertEqual(planes[:, 1:4].sum(), 0.0)
        self.assertEqual(planes[4, 4], 1.0)
        self.assertEqual(planes[:, 4].sum(), 1.0)
        self.assertEqual(planes[:, 5].sum(), 0.0)

        # dora 1p shown: visible = hand 1 + dora 1 = 2/4, dora plane 1/4
        self.assertAlmostEqual(float(planes[9, 18]), 0.5, places=7)
        self.assertAlmostEqual(float(planes[9, 19]), 0.25, places=7)

        self.assertEqual(float(s[8]), 0.0)           # tenpai
        self.assertEqual(float(s[9]), 0.0)           # not furiten
        self.assertAlmostEqual(float(s[11]), 0.1)    # honba 1
        self.assertEqual(float(s[13]), 1.0)          # East round
        self.assertEqual(float(s[17]), 1.0)          # seat 0 is oya
        self.assertEqual(float(s[21]), 0.0)          # one dora indicator
        self.assertEqual(float(s[22]), 0.0)          # red in hand not counted
        self.assertAlmostEqual(float(s[25]), 1.0)
        for i in range(4):
            self.assertAlmostEqual(float(s[4 + i]), 0.5)  # 25000/500
        self.assertAlmostEqual(float(s[0]), 0.0)

    def test_events_update_obs(self):
        st = E.State(0)
        st.feed(self._start())

        st.feed({"type": "dora", "dora_marker": "9m"})
        planes, s = st.observation()
        self.assertAlmostEqual(float(planes[8, 19]), 0.25, places=7)
        self.assertAlmostEqual(float(planes[8, 18]), 0.5, places=7)  # hand 1 + dora 1
        self.assertAlmostEqual(float(s[21]), 0.25, places=7)

        st.feed({"type": "tsumo", "actor": 0, "pai": "E"})
        planes, s = st.observation()
        self.assertEqual(st.hand34()[27], 2)
        self.assertEqual(planes[27, 1], 1.0)         # pair
        self.assertEqual(planes[27, 5], 1.0)         # last draw
        self.assertAlmostEqual(float(s[8]), -1.0 / 6.0, places=7)  # agari
        self.assertAlmostEqual(float(s[25]), 69.0 / 70.0, places=7)

        # own discard: furiten on E, append-only river planes
        st.feed({"type": "dahai", "actor": 0, "pai": "E"})
        planes, s = st.observation()
        self.assertEqual(st.hand34()[27], 1)
        self.assertEqual(planes[:, 5].sum(), 0.0)
        self.assertAlmostEqual(float(planes[27, 6]), 0.25, places=7)
        self.assertEqual(planes[27, 10], 1.0)
        self.assertAlmostEqual(float(planes[27, 18]), 0.5, places=7)  # hand 1 + river 1
        self.assertEqual(float(s[9]), 1.0)           # furiten

        # other player's draw/discard: relative river order + last-discard plane
        st.feed({"type": "tsumo", "actor": 1, "pai": "3s"})
        planes, s = st.observation()
        self.assertAlmostEqual(float(s[25]), 68.0 / 70.0, places=7)
        self.assertEqual(planes[:, 5].sum(), 0.0)

        st.feed({"type": "dahai", "actor": 1, "pai": "3s"})
        planes, s = st.observation()
        self.assertAlmostEqual(float(planes[20, 7]), 0.25, places=7)
        self.assertEqual(planes[20, 11], 1.0)
        self.assertAlmostEqual(float(planes[20, 18]), 0.25, places=7)
        self.assertEqual(planes[27, 7].sum(), 0.0)

        # riichi: reach -> dahai(declaration) -> reach_accepted
        st.feed({"type": "reach", "actor": 1})
        self.assertTrue(st.pending_reach[1])
        st.feed({"type": "dahai", "actor": 1, "pai": "9p"})
        self.assertFalse(st.pending_reach[1])
        self.assertFalse(st.riichi[1])               # not until acceptance
        st.feed({"type": "reach_accepted", "actor": 1})
        planes, s = st.observation()
        self.assertTrue(st.riichi[1])
        self.assertEqual(st.scores[1], 240)
        self.assertEqual(st.kyotaku, 1)
        self.assertEqual(float(s[1]), 1.0)
        self.assertAlmostEqual(float(s[5]), 240.0 / 500.0, places=7)
        self.assertAlmostEqual(float(s[12]), 0.1, places=7)

        # a pon by another player updates relative meld plane and visibility
        st.feed({"type": "pon", "actor": 2, "pai": "E", "consumed": ["E", "E"]})
        planes, s = st.observation()
        self.assertAlmostEqual(float(planes[27, 16]), 0.75, places=7)
        self.assertAlmostEqual(float(planes[27, 18]), 1.0, places=7)
        self.assertEqual(st.last_draw, -1)

        # a chi: each tile 1/4 in meld plane, called tile excluded from visibility
        st.feed({"type": "chi", "actor": 3, "pai": "3p", "consumed": ["4p", "5p"]})
        planes, s = st.observation()
        self.assertAlmostEqual(float(planes[11, 17]), 0.25, places=7)
        self.assertAlmostEqual(float(planes[12, 17]), 0.25, places=7)
        self.assertAlmostEqual(float(planes[13, 17]), 0.25, places=7)
        # p3: own hand 1 + chi 1 - called 1 = 1 -> 0.25; p2: hand 1 + chi 1 = 2
        self.assertAlmostEqual(float(planes[11, 18]), 0.25, places=7)
        # 4p/5p are not in our own hand: meld contributes 1/4 each
        self.assertAlmostEqual(float(planes[12, 18]), 0.25, places=7)
        self.assertAlmostEqual(float(planes[13, 18]), 0.25, places=7)

    def test_red_meld_visibility_and_scalars(self):
        st = _hand_state({0: 1, 4: 1})
        st.melds[0] = [["pon", [4, 4, 4], 4, {0}]]
        planes, s = st.observation()
        self.assertAlmostEqual(float(planes[4, 14]), 0.75, places=7)
        # hand black 5 (1) + pon (3) - called (1) = 3 -> 0.75
        self.assertAlmostEqual(float(planes[4, 18]), 0.75, places=7)
        self.assertAlmostEqual(float(s[22]), 1.0 / 3.0, places=7)  # red seen in meld
        self.assertAlmostEqual(float(s[23]), 0.25, places=7)       # one meld / 4

    def test_sync_from_obs(self):
        st = E.State(0)
        st.pending_reach[1] = True
        hand = [_phys(0, 0), _phys(1, 0), 16, _phys(4, 1)]  # 1m 2m 5mr 5m
        discards = [[_phys(2, 0)], [_phys(3, 0)], [], []]
        melds = [
            [],
            [types.SimpleNamespace(meld_type="MeldType.CHI",
                                   tiles=[_phys(11, 0), _phys(12, 0), _phys(13, 0)],
                                   called_tile=_phys(11, 0))],
            [types.SimpleNamespace(meld_type="MeldType.PON",
                                   tiles=[16, _phys(4, 1), _phys(4, 2)],
                                   called_tile=_phys(4, 1))],
            [types.SimpleNamespace(meld_type="MeldType.ANKAN",
                                   tiles=[_phys(0, 0)] * 4, called_tile=None)],
        ]
        obs = types.SimpleNamespace(
            hand=hand, discards=discards, melds=melds,
            dora_indicators=[_phys(9, 0)],
            riichi_declared=[False, True, False, False],
            scores=[25000, 24000, 25000, 25000], riichi_sticks=2,
            drawn_tile=_phys(0, 0),
        )
        st.sync_from_obs(obs)
        self.assertEqual(int(st.hand37[0]), 1)
        self.assertEqual(int(st.hand37[1]), 1)
        self.assertEqual(int(st.hand37[34]), 1)
        self.assertEqual(int(st.hand37[4]), 1)
        self.assertEqual(st.rivers[0], [2])
        self.assertEqual(st.rivers[1], [3])
        self.assertEqual(st.dora_ind, [9])
        self.assertEqual(st.scores, [250, 240, 250, 250])
        self.assertEqual(st.kyotaku, 2)
        # pending reach guard: obs.riichi_declared alone must not set riichi
        self.assertFalse(st.riichi[1])
        chi = st.melds[1][0]
        self.assertEqual(chi[0], "chi")
        self.assertEqual(chi[1], [11, 12, 13])
        self.assertEqual(chi[2], 11)
        pon = st.melds[2][0]
        self.assertEqual(pon[0], "pon")
        self.assertEqual(pon[1], [4, 4, 4])
        self.assertEqual(pon[3], {0})
        ankan = st.melds[3][0]
        self.assertEqual(ankan[0], "kan_closed")
        self.assertEqual(ankan[1], [0, 0, 0, 0])

        st2 = E.State(0)
        st2.sync_from_obs(obs)
        self.assertTrue(st2.riichi[1])


# ---------------------------------------------------------------------------
# mask and action mapping
# ---------------------------------------------------------------------------

class TestMask(unittest.TestCase):
    def test_normal_discards_riichi_pass(self):
        st = _hand_state(_tenpai_slots())
        la = _discard_actions(st) + [
            FakeAction("RIICHI"), FakeAction("PASS"),
        ]
        mask = E.build_mask(st, la)
        for slot in list(range(12)) + [27]:
            self.assertTrue(mask[slot], slot)
        self.assertTrue(mask[72])
        self.assertTrue(mask[84])
        self.assertFalse(mask[71])
        self.assertEqual(int(mask.sum()), 15)  # 13 discards + riichi + pass

        a0 = E.select_action(st, la, 0)
        self.assertIsNotNone(a0)
        self.assertEqual(E._atype(a0), "DISCARD")
        self.assertEqual(E.physical_to_slot(a0.tile), 0)

        riichi = [a for a in la if E._atype(a) == "RIICHI"][0]
        self.assertIs(E.select_action(st, la, 72), riichi)
        passed = [a for a in la if E._atype(a) == "PASS"][0]
        self.assertIs(E.select_action(st, la, 84), passed)

    def test_pending_reach_only_discards_keeping_tenpai(self):
        # 123m456m789m 11p 45s 9s: only discarding 9s keeps shanten <= 0
        hand = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1,
                9: 2, 21: 1, 22: 1, 26: 1}
        st = _hand_state(hand)
        self.assertEqual(E.shanten(st.hand34().tolist()), 0)
        st.pending_reach[0] = True
        la = _discard_actions(st) + [FakeAction("PASS")]
        mask = E.build_mask(st, la)
        self.assertEqual(set(int(x) for x in np.flatnonzero(mask)), {26, 84})
        self.assertFalse(mask[72])

    def test_furiten_blocks_black_and_red_five(self):
        st = _hand_state({0: 1, 1: 1, 2: 1, 4: 1, 34: 1, 9: 1, 10: 1, 11: 1})
        st.forbidden34[4] = True  # e.g. after pon/chi on 5m
        la = _discard_actions(st)
        mask = E.build_mask(st, la)
        self.assertFalse(mask[4])
        self.assertFalse(mask[34])
        for slot in (0, 1, 2, 9, 10, 11):
            self.assertTrue(mask[slot], slot)
        # 1p maps back to the first matching legal discard
        chosen = E.select_action(st, la, 9)
        self.assertIsNotNone(chosen)
        self.assertEqual(E.physical_to_slot(chosen.tile), 9)

    def test_drawn_tile_flag_and_non_drawn_copy(self):
        st = _hand_state({0: 2, 1: 1})
        st.last_draw = 0
        a0 = FakeAction("DISCARD", _phys(0, 0))
        a1 = FakeAction("DISCARD", _phys(0, 1))
        b = FakeAction("DISCARD", _phys(1, 0))
        la = [a0, a1, b]
        mask = E.build_mask(st, la, _phys(0, 1))
        self.assertTrue(mask[0])
        self.assertTrue(mask[1])
        self.assertTrue(mask[71])
        self.assertIs(E.select_action(st, la, 0, _phys(0, 1)), a0)
        self.assertIs(E.select_action(st, la, 71, _phys(0, 1)), a1)
        self.assertIs(E.select_action(st, la, 71, None), a0)

        # single copy of the "drawn" tile: discard slot hidden, tsumogiri flag on
        st2 = _hand_state({0: 1, 1: 1})
        st2.last_draw = 0
        la2 = [FakeAction("DISCARD", _phys(0, 0)), FakeAction("DISCARD", _phys(1, 0))]
        mask2 = E.build_mask(st2, la2, None)
        self.assertFalse(mask2[0])
        self.assertTrue(mask2[1])
        self.assertTrue(mask2[71])

    def test_riichi_only_tsumogiri(self):
        st = _hand_state(_tenpai_slots())
        st.riichi[0] = True
        st.last_draw = 0
        la = _discard_actions(st)
        mask = E.build_mask(st, la)
        self.assertEqual(list(np.flatnonzero(mask)), [71])
        self.assertIs(E.select_action(st, la, 71), la[0])

    def test_pon_black_and_red(self):
        st = _hand_state({4: 2, 34: 1, 9: 1})
        target = _phys(4, 0)  # red 5m discarded by opponent
        p_black = FakeAction("PON", target, [_phys(4, 1), _phys(4, 2)])
        p_red = FakeAction("PON", target, [_phys(4, 1), 16])
        la = [p_black, p_red]
        mask = E.build_mask(st, la)
        self.assertTrue(mask[75])
        self.assertTrue(mask[76])
        self.assertIs(E.select_action(st, la, 75), p_black)
        self.assertIs(E.select_action(st, la, 76), p_red)

        # only black copies in hand -> no red pon slot
        st2 = _hand_state({4: 2, 9: 1})
        mask2 = E.build_mask(st2, la)
        self.assertTrue(mask2[75])
        self.assertFalse(mask2[76])

    def test_chi_patterns_and_red(self):
        # target 3p; hand has 2p, 4p, black 5p and red 5p
        st = _hand_state({10: 1, 12: 1, 13: 1, 35: 1})
        target = _phys(11, 0)
        c0b = FakeAction("CHI", target, [_phys(12, 0), _phys(13, 1)])
        c0r = FakeAction("CHI", target, [_phys(12, 0), _phys(13, 0)])  # red 5p = 52
        c1 = FakeAction("CHI", target, [_phys(10, 0), _phys(12, 0)])
        la = [c0b, c0r, c1]
        mask = E.build_mask(st, la)
        for slot in (78, 79, 80):
            self.assertTrue(mask[slot], slot)
        for slot in (81, 82, 83):
            self.assertFalse(mask[slot], slot)
        self.assertIs(E.select_action(st, la, 78), c0b)
        self.assertIs(E.select_action(st, la, 79), c0r)
        self.assertIs(E.select_action(st, la, 80), c1)

    def test_kan_and_special_actions(self):
        st = _hand_state({0: 4, 4: 3, 34: 1, 9: 1})
        ankan = FakeAction("ANKAN", _phys(0, 0))
        kakan = FakeAction("KAKAN", _phys(4, 1))
        daiminkan = FakeAction("DAIMINKAN", _phys(0, 0))
        tsumo = FakeAction("TSUMO")
        ron = FakeAction("RON")
        passed = FakeAction("PASS")
        kyushu = FakeAction("KYUSHU_KYUHAI")
        la = [ankan, kakan, daiminkan, tsumo, ron, passed, kyushu]
        mask = E.build_mask(st, la)
        self.assertTrue(mask[37])       # ankan 1m
        self.assertTrue(mask[37 + 4])   # kakan 5m
        self.assertTrue(mask[73])
        self.assertTrue(mask[74])
        self.assertTrue(mask[77])
        self.assertTrue(mask[84])
        self.assertTrue(mask[85])
        self.assertIs(E.select_action(st, la, 37), ankan)
        self.assertIs(E.select_action(st, la, 37 + 4), kakan)
        self.assertIs(E.select_action(st, la, 73), tsumo)
        self.assertIs(E.select_action(st, la, 74), ron)
        self.assertIs(E.select_action(st, la, 77), daiminkan)
        self.assertIs(E.select_action(st, la, 84), passed)
        self.assertIs(E.select_action(st, la, 85), kyushu)
        self.assertIsNone(E.select_action(st, la, 86))
        self.assertIsNone(E.select_action(st, la, 70))

    def test_empty_legal_actions(self):
        st = _hand_state(_tenpai_slots())
        mask = E.build_mask(st, [])
        self.assertEqual(int(mask.sum()), 0)
        self.assertIsNone(E.select_action(st, [], 0))


# ---------------------------------------------------------------------------
# adapter plumbing (no weights)
# ---------------------------------------------------------------------------

class TestAgentPlumbing(unittest.TestCase):
    def test_create_agent_errors(self):
        with self.assertRaises(ValueError):
            E.create_agent(0, {})
        with self.assertRaises(FileNotFoundError):
            E.create_agent(0, {"path": "/nonexistent/tanyao.pkl"})

    @unittest.skipUnless(_TORCH_OK, "torch missing")
    def test_agent_act_returns_legal_action(self):
        class DummyModel:
            def __call__(self, planes, scalars):
                import torch
                b = planes.shape[0]
                logits = torch.zeros((b, E.SLOT_N), device=planes.device)
                logits[:, 84] = 9.0  # PASS
                logits[:, 0] = 5.0   # discard 1m
                logits[:, 72] = 1.0  # riichi
                value = torch.zeros((b,), device=planes.device)
                return logits, value

        ag = E.TanyaoAgent(0, "<dummy>", DummyModel(), device="cpu")
        st = _hand_state(_tenpai_slots())
        la = _discard_actions(st) + [FakeAction("RIICHI"), FakeAction("PASS")]
        hand_phys = [_tile_for_slot(s) for s in _tenpai_slots()]
        obs = types.SimpleNamespace(
            hand=hand_phys, discards=[[], [], [], []], melds=[[], [], [], []],
            dora_indicators=[_phys(9, 0)], riichi_declared=[False] * 4,
            scores=[25000] * 4, riichi_sticks=0, drawn_tile=None,
        )
        hand_mjai = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                     "1p", "2p", "3p", "E"]
        ag.feed({"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0,
                 "kyotaku": 0, "oya": 0, "scores": [25000] * 4,
                 "tehais": [hand_mjai] + [["1m"] * 13 for _ in range(3)],
                 "dora_marker": "1p"})
        out = ag.act(obs, la)
        self.assertIsNotNone(out)
        self.assertEqual(E._atype(out), "PASS")
        self.assertEqual(ag.n_acts, 1)
        self.assertEqual(ag.n_errors, 0)
        self.assertEqual(ag.n_mask_empty, 0)
        self.assertEqual(ag.n_map_fail, 0)


# ---------------------------------------------------------------------------
# model / weights (skipped when torch or weights are absent)
# ---------------------------------------------------------------------------

@unittest.skipUnless(_TORCH_OK, "torch missing")
@unittest.skipUnless(os.path.isfile(WEIGHTS), f"weights missing: {WEIGHTS}")
class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = E.load_weight_dict(WEIGHTS)
        cls.model = E.get_model(WEIGHTS, "cpu")

    def _sample_obs(self):
        st = E.State(0)
        st.feed({
            "type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0,
            "kyotaku": 0, "oya": 0, "scores": [25000] * 4,
            "tehais": [[
                "1m", "2m", "3m", "4m", "5mr", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "E",
            ]] + [["1m"] * 13 for _ in range(3)],
            "dora_marker": "1p",
        })
        p1, s1 = st.observation()
        st.feed({"type": "tsumo", "actor": 0, "pai": "E"})
        p2, s2 = st.observation()
        return (p1, s1), (p2, s2)

    def test_weights_and_safe_loader(self):
        self.assertEqual(len(self.params), 92)
        self.assertEqual(E.param_count(self.params), 6240184)
        self.assertEqual(self.params["Conv_0/kernel"].shape, (3, 52, 256))
        self.assertEqual(self.params["Dense_1/kernel"].shape, (8704, 256))
        self.assertEqual(self.params["Dense_2/kernel"].shape, (256, 87))
        self.assertEqual(self.params["Dense_3/kernel"].shape, (256, 1))

        # only numpy globals are allowed
        payload = pickle.dumps({"params": {"x": os.system}})
        with self.assertRaises(pickle.UnpicklingError):
            E._NumpyOnlyUnpickler(io.BytesIO(payload)).load()

        # numpy-only dict round-trip
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            pickle.dump({"params": {"a": {"b": arr}}}, f)
            tmp = f.name
        try:
            loaded = E.load_weight_dict(tmp)
            self.assertEqual(list(loaded), ["a/b"])
            np.testing.assert_array_equal(loaded["a/b"], arr)
        finally:
            os.unlink(tmp)

    def test_forward_shapes_deterministic_and_batch(self):
        (p1, s1), (p2, s2) = self._sample_obs()
        l1, v1 = E.forward_np(self.model, p1, s1, "cpu")
        self.assertEqual(l1.shape, (1, 87))
        self.assertEqual(v1.shape, (1,))
        self.assertTrue(np.isfinite(l1).all())
        self.assertTrue(np.isfinite(v1).all())
        l1b, v1b = E.forward_np(self.model, p1, s1, "cpu")
        np.testing.assert_array_equal(l1, l1b)
        np.testing.assert_array_equal(v1, v1b)

        lb, vb = E.forward_np(
            self.model, np.stack([p1, p2]), np.stack([s1, s2]), "cpu")
        self.assertEqual(lb.shape, (2, 87))
        self.assertEqual(vb.shape, (2,))
        np.testing.assert_allclose(lb[0], l1[0], rtol=0, atol=1e-5)
        l2, _ = E.forward_np(self.model, p2, s2, "cpu")
        np.testing.assert_allclose(lb[1], l2[0], rtol=0, atol=1e-5)

    def test_cuda_matches_cpu(self):
        if not _TORCH_OK:
            self.skipTest("torch missing")
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        (p1, s1), _ = self._sample_obs()
        cpu, _ = E.forward_np(self.model, p1, s1, "cpu")
        gpu_model = E.get_model(WEIGHTS, "cuda")
        gpu, _ = E.forward_np(gpu_model, p1, s1, "cuda")
        self.assertLess(float(np.max(np.abs(cpu - gpu))), 1e-4)

    def test_jax_reference_matches(self):
        jax_dir = JAX_REF_DIR
        if not os.path.isfile(os.path.join(jax_dir, "net_lean.py")):
            self.skipTest("TanyaoDojo net_lean.py not available")
        try:
            import jax.numpy as jnp
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"JAX unavailable: {exc}")
        sys.path.insert(0, jax_dir)
        try:
            import net_lean  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"Flax/net_lean unavailable: {exc}")
        finally:
            try:
                sys.path.remove(jax_dir)
            except ValueError:
                pass

        nested = {}
        for key, val in self.params.items():
            parts = key.split("/")
            d = nested
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = val
        n_blocks = sum(1 for k in self.params if k.startswith("ResBlock1D_")
                       and k.endswith("/Conv_0/kernel"))
        channels = int(self.params["Conv_0/kernel"].shape[2])
        head_dim = int(self.params["Dense_1/kernel"].shape[1])
        net = net_lean.LeanACNet(channels=channels, blocks=n_blocks,
                                 head_dim=head_dim)
        (p1, s1), (p2, s2) = self._sample_obs()
        planes = jnp.asarray(np.stack([p1, p2]))
        scalars = jnp.asarray(np.stack([s1, s2]))
        jl, jv = net.apply({"params": nested},
                           {"planes": planes, "scalars": scalars})
        jl = np.asarray(jl)
        jv = np.asarray(jv)
        ours, ourv = E.forward_np(
            self.model, np.stack([p1, p2]), np.stack([s1, s2]), "cpu")
        self.assertLess(float(np.max(np.abs(ours - jl))), 1e-4)
        self.assertLess(float(np.max(np.abs(ourv - jv))), 1e-4)


if __name__ == "__main__":
    unittest.main()
