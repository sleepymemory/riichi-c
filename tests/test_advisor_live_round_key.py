"""LiveModel 单帧 bakaze/kyoku 抖动保护（Group B）。"""
from __future__ import annotations

import unittest

from tools.advisor.live_model import LiveModel


def _state():
    hand = sorted(["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                   "1p", "2p", "3p", "4p"])
    return {
        "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "jikaze": "S", "scores": [25000] * 4, "hand": hand,
        "melds": [[], [], [], []], "rivers": [[], [], [], []],
        "dora": ["5m"], "riichi": [False] * 4,
        "last_discard": None, "last_discard_seat": None,
        "last_tsumo": None, "hand_drawn": None,
    }


class TestRoundKeyDebounce(unittest.TestCase):
    def test_single_frame_key_flip_does_not_reset(self):
        lm = LiveModel()
        st = _state()
        self.assertTrue(lm.sync(st))
        events, model = len(lm.events), lm.model
        bad = dict(st, bakaze="S")
        self.assertFalse(lm.sync(bad))
        self.assertIn("round key change pending", lm.error)
        self.assertTrue(lm.ready)
        self.assertIs(lm.model, model)
        self.assertEqual(len(lm.events), events)
        # 下一帧恢复正常 key：不重建、继续服务。
        self.assertTrue(lm.sync(st))
        self.assertIs(lm.model, model)
        self.assertIsNone(lm.error)

    def test_two_consecutive_new_keys_reset_and_restart(self):
        lm = LiveModel()
        st = _state()
        self.assertTrue(lm.sync(st))
        old_model = lm.model
        new = dict(st, bakaze="S")
        self.assertFalse(lm.sync(new))
        self.assertIn("round key change pending", lm.error)
        self.assertTrue(lm.sync(new))
        self.assertIsNot(lm.model, old_model)
        self.assertTrue(lm.ready)
        self.assertEqual(lm.round_key, ("S", 1, 0))


if __name__ == "__main__":
    unittest.main()
