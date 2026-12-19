"""live.Tracker phase 语义的离线测试（不加载图像/模型）。

phase=0: 自己摸牌后可以打牌（可立直/自摸和了）；
phase=1: 自己刚吃/碰后直接出牌。
"""
from __future__ import annotations

import unittest
from unittest import mock

from tools.advisor import live


def result(hand, melds=None, self_river=None):
    return {
        "table": True,
        "hand": list(hand),
        "melds": {"self": list(melds or []), "right": [], "top": [], "left": []},
        "rivers": {"self": list(self_river or []), "right": [], "top": [], "left": []},
        "dora_indicators": [], "scores": None, "hand_confidence": 0.9,
        "round": {"bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
                  "wall_left": 70, "jikaze": "E"},
    }


class TestLivePhase(unittest.TestCase):
    def test_draw_phase_then_call_phase(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        fourteen = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "4p", "E"]
        thirteen = fourteen[:-1]
        eleven = fourteen[1:12]  # 11 张 + 一个 3 张副露 = 14

        tr.rec.recognize = lambda _img: result(fourteen)
        st = tr.update(None)
        self.assertEqual(st["phase"], 0, "普通 14 张摸牌后应为 phase=0")
        self.assertEqual(len(st["hand"]), 14)

        tr.rec.recognize = lambda _img: result(thirteen, self_river=["9s"])
        st = tr.update(None)
        self.assertEqual(st["phase"], 0)
        self.assertEqual(len(st["hand"]), 13)
        # 牌河要连续两帧一致才采纳，再给一帧完成弃牌事件。
        st = tr.update(None)

        tr.rec.recognize = lambda _img: result(
            eleven, melds=[{"type": "pon", "tiles": ["E", "E", "E"]}],
            self_river=["9s"])
        st = tr.update(None)
        self.assertEqual(st["phase"], 1, "吃/碰后直接出牌应为 phase=1")
        self.assertEqual(len(st["hand"]), 11)

        tr.rec.recognize = lambda _img: result(
            eleven[:-1], melds=[{"type": "pon", "tiles": ["E", "E", "E"]}],
            self_river=["9s", "1p"])
        st = tr.update(None)
        self.assertEqual(st["phase"], 0, "出牌后应回到 phase=0")
        self.assertEqual(len(st["hand"]), 10)


if __name__ == "__main__":
    unittest.main()
