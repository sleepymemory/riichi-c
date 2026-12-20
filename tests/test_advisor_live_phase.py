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
        # 牌河要连续两帧一致才采纳；手牌减少等牌河提交后再接受。
        self.assertEqual(len(st["hand"]), 14)
        st = tr.update(None)
        self.assertEqual(st["phase"], 0)
        self.assertEqual(len(st["hand"]), 13)

        tr.rec.recognize = lambda _img: result(
            eleven, melds=[{"type": "pon", "tiles": ["E", "E", "E"]}],
            self_river=["9s"])
        # 副露变化要连续两帧一致才提交（避免调用动画/高亮的一帧误检）。
        st = tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["phase"], 1, "吃/碰后直接出牌应为 phase=1")
        self.assertEqual(len(st["hand"]), 11)

        tr.rec.recognize = lambda _img: result(
            eleven[:-1], melds=[{"type": "pon", "tiles": ["E", "E", "E"]}],
            self_river=["9s", "1p"])
        st = tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["phase"], 0, "出牌后应回到 phase=0")
        self.assertEqual(len(st["hand"]), 10)

    def test_draw_confirmation_and_missing_river_recovery(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        fourteen = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "4p", "E"]
        thirteen = fourteen[:-1]
        drawn = fourteen[:-1] + ["9s"]

        tr.rec.recognize = lambda _img: result(fourteen)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)

        tr.rec.recognize = lambda _img: result(thirteen, self_river=["E"])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 13)

        # 单帧「多一张」是动画误检，不采纳（不能被永久写进手牌）。
        tr.rec.recognize = lambda _img: result(drawn, self_river=["E"])
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 13)
        tr.rec.recognize = lambda _img: result(drawn, self_river=["E"])
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)
        self.assertEqual(st["hand_drawn"], "9s")

        # 手牌少回去而牌河没有变化（弃牌 OCR 漏检）连续两帧后，
        # 把缺少的 9s 补成自己的弃牌，避免模型手里永久多一张。
        tr.rec.recognize = lambda _img: result(thirteen, self_river=["E"])
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(st["rivers"][0], ["E", "9s"])
        self.assertIsNone(st["hand_drawn"])

    def test_opponent_meld_never_shrinks(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p"]
        pon = {"type": "pon", "tiles": ["W", "W", "W"]}
        r = result(hand)
        r["melds"]["left"] = [pon]
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["melds"][3]), 1)
        # 遮挡/高亮的单帧或连续两帧漏读不能让已经成立的副露消失。
        r = result(hand)
        r["melds"]["left"] = []
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["melds"][3]), 1)

    def test_self_meld_requires_valid_hand_total(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        thirteen = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "4p"]
        meld = [{"type": "chi", "tiles": ["8m", "7m", "6m"]}]
        tr.rec.recognize = lambda _img: result(thirteen)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 13)
        # 手牌仍 13 张却出现副露（合计 16）时，不能把副露写进状态。
        tr.rec.recognize = lambda _img: result(thirteen, melds=meld)
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["melds"][0], [])
        self.assertEqual(len(st["hand"]), 13)
        # 手牌随鸣牌降到 10 张（10 + 3 = 13）后，手牌与副露一起接受。
        ten = ["1m", "2m", "3m", "4m", "5m", "9m", "1p", "2p", "3p", "4p"]
        tr.rec.recognize = lambda _img: result(ten, melds=meld, self_river=["E"])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 10)
        self.assertEqual([m["type"] for m in st["melds"][0]], ["chi"])

    def test_meld_confidence_does_not_block_draw(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["2m", "3m", "4m", "6m", "7m", "8m", "1p", "2p", "3p", "4p", "E"]
        meld = [{"type": "pon", "tiles": ["9m", "9m", "9m"], "confidence": 0.7}]
        tr.rec.recognize = lambda _img: result(hand, melds=meld)
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["melds"][0]), 1)
        # 手牌 11 + 副露 3 = 14，先打一张回到 13。
        tr.rec.recognize = lambda _img: result(
            hand[:-1], melds=meld, self_river=["E"])
        tr.update(None)
        tr.update(None)
        # 摸牌时 OCR 的副露 confidence 每帧不同，但不应阻塞摸牌确认。
        for confidence in (0.72, 0.65):
            tr.rec.recognize = lambda _img, c=confidence: result(
                hand, melds=[{"type": "pon", "tiles": ["9m", "9m", "9m"],
                              "confidence": c}], self_river=["E"])
            st = tr.update(None)
        self.assertEqual(len(st["hand"]), 11)
        self.assertEqual(st["hand_drawn"], "E")
        self.assertEqual([m["type"] for m in st["melds"][0]], ["pon"])


if __name__ == "__main__":
    unittest.main()
