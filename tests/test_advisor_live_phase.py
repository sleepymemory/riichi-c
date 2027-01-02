"""live.Tracker phase 语义的离线测试（不加载图像/模型）。

phase=0: 自己摸牌后可以打牌（可立直/自摸和了）；
phase=1: 自己刚吃/碰后直接出牌。
"""
from __future__ import annotations

import unittest
from unittest import mock

from tools.advisor import live
from tools.advisor.live import _river_tail


def result(hand, melds=None, self_river=None, dora=None, left_river=None):
    return {
        "table": True,
        "hand": list(hand),
        "melds": {"self": list(melds or []), "right": [], "top": [], "left": []},
        "rivers": {"self": list(self_river or []), "right": [], "top": [],
                   "left": list(left_river or [])},
        "dora_indicators": list(dora or []), "scores": None, "hand_confidence": 0.9,
        "round": {"bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
                  "wall_left": 70, "jikaze": "E"},
    }


class TestLivePhase(unittest.TestCase):
    def test_new_round_dora_is_reconfirmed(self):
        """新局第一帧的宝牌读数可能还是上一局的；清空后要重新连续确认。"""
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]
        r = result(hand, dora=["8m"])
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["dora"], ["8m"])

        # 进入下一局，宝牌读数换成 1m：换局需连续两帧确认，确认当帧清空宝牌。
        r = result(hand, dora=["1m"])
        r["round"]["kyoku"] = 2
        tr.rec.recognize = lambda _img: r
        st = tr.update(None)
        self.assertEqual(st["dora"], ["8m"], "单帧换局不成立，保持旧局宝牌")
        st = tr.update(None)
        self.assertEqual(st["dora"], [], "换局时必须清空宝牌，不能沿用上一局读数")
        st = tr.update(None)
        self.assertEqual(st["dora"], [], "新读数需要连续两帧一致")
        st = tr.update(None)
        self.assertEqual(st["dora"], ["1m"])

        # 杠宝牌是长度增长，应立即采纳，不必等两帧。
        r = result(hand, dora=["1m", "5m"])
        r["round"]["kyoku"] = 2
        tr.rec.recognize = lambda _img: r
        st = tr.update(None)
        self.assertEqual(st["dora"], ["1m", "5m"])

    def test_single_frame_round_glitch_keeps_state(self):
        """单帧把局数读错（如東4→東1）时不能清空中局状态。"""
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        thirteen = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "4p"]
        r = result(thirteen, self_river=["9s"], dora=["8m"])
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["kyoku"], 1)
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(st["rivers"][0], ["9s"])
        self.assertEqual(st["dora"], ["8m"])

        # 单帧误读成東4局、手牌/牌河全空：整帧忽略。
        glitch = result([], self_river=[], dora=["1m"])
        glitch["round"]["kyoku"] = 4
        tr.rec.recognize = lambda _img: glitch
        st = tr.update(None)
        self.assertEqual(st["kyoku"], 1, "单帧局数误读不能换局")
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(st["rivers"][0], ["9s"])
        self.assertEqual(st["dora"], ["8m"])

        # 回到原局后状态仍完整。
        tr.rec.recognize = lambda _img: result(thirteen, self_river=["9s"], dora=["8m"])
        st = tr.update(None)
        self.assertEqual(st["kyoku"], 1)
        self.assertEqual(len(st["hand"]), 13)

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

        # 自家碰 E 必须能从左边牌河确定被鸣的 E。
        tr.rec.recognize = lambda _img: result(
            eleven, melds=[{"type": "pon", "tiles": ["E", "E", "E"]}],
            self_river=["9s"], left_river=["E"])
        # 副露变化要连续两帧一致才提交（避免调用动画/高亮的一帧误检）。
        st = tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["phase"], 1, "吃/碰后直接出牌应为 phase=1")
        self.assertEqual(len(st["hand"]), 11)

        tr.rec.recognize = lambda _img: result(
            eleven[:-1], melds=[{"type": "pon", "tiles": ["E", "E", "E"]}],
            self_river=["9s", "1p"], left_river=["E"])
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

    def test_meld_rewrite_is_not_committed(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]
        pon = {"type": "pon", "tiles": ["2s", "2s", "2s"]}
        r = result(hand)
        r["melds"]["left"] = [pon]
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["melds"][3], [pon])
        # 已提交的副露被 OCR 读成另一组牌时，不能改写 state（模型无法撤回事件）。
        wrong = result(hand)
        wrong["melds"]["left"] = [{"type": "pon", "tiles": ["3s", "3s", "3s"]}]
        tr.rec.recognize = lambda _img: wrong
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["melds"][3], [pon])
        # pon -> 4 张同牌（加杠）可以提交。
        kakan = result(hand)
        kakan["melds"]["left"] = [{"type": "kan", "tiles": ["2s", "2s", "2s", "2s"]}]
        tr.rec.recognize = lambda _img: kakan
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["melds"][3][0]["tiles"], ["2s", "2s", "2s", "2s"])

    def test_self_meld_requires_valid_hand_total(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        thirteen = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "4p"]
        meld = [{"type": "chi", "tiles": ["8m", "7m", "6m"]}]
        tr.rec.recognize = lambda _img: result(thirteen, left_river=["6m"])
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 13)
        # 手牌仍 13 张却出现副露（合计 16）时，不能把副露写进状态。
        tr.rec.recognize = lambda _img: result(thirteen, melds=meld,
                                                left_river=["6m"])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["melds"][0], [])
        self.assertEqual(len(st["hand"]), 13)
        # 手牌随鸣牌降到 10 张（10 + 3 = 13）后，手牌与副露一起接受。
        ten = ["1m", "2m", "3m", "4m", "5m", "9m", "1p", "2p", "3p", "4p"]
        tr.rec.recognize = lambda _img: result(
            ten, melds=meld, self_river=["E"], left_river=["6m"])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 10)
        self.assertEqual([m["type"] for m in st["melds"][0]], ["chi"])

    def test_unverifiable_self_meld_waits_for_called_tile(self):
        """OCR 误检自家吃/碰（旧日志 f03630）时等待，不把无法定位的副露交给模型。"""
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        thirteen = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "4p"]
        eleven = ["1m", "2m", "3m", "4m", "5m", "6m", "8m", "9m",
                  "1p", "2p", "3p"]
        ten = ["1m", "2m", "3m", "4m", "5m", "6m", "8m", "1p", "2p", "3p"]
        meld = [{"type": "chi", "tiles": ["5pr", "6p", "7p"]}]
        tr.rec.recognize = lambda _img: result(thirteen)
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][3], [])
        # 没有左边牌河里的 7p：副露、手牌都保持原样，连续多帧也不提交；
        # 此时自家牌河的读数也不能抢先提交（state 里手牌还是旧的 13 张）。
        tr.rec.recognize = lambda _img: result(
            ten, melds=meld, self_river=["9m"])
        for _ in range(3):
            st = tr.update(None)
        self.assertEqual(st["melds"][0], [])
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(st["rivers"][0], [])
        # 被鸣的 7p 真正出现在左边牌河后，才和手牌、自家牌河一起提交。
        tr.rec.recognize = lambda _img: result(
            ten, melds=meld, left_river=["7p"], self_river=["9m"])
        for _ in range(4):
            st = tr.update(None)
        self.assertEqual([m["type"] for m in st["melds"][0]], ["chi"])
        self.assertEqual(len(st["hand"]), 10)
        self.assertEqual(st["rivers"][0], ["9m"])
        self.assertEqual(st["rivers"][3], ["7p"])

    def test_settled_only_after_initial_rivers_commit(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]
        r = result(hand)
        # 入桌第一帧：手牌已读到，但别人已有牌河还没完成两帧确认。
        r["rivers"]["right"] = ["N"]
        r["rivers"]["top"] = ["N", "N"]
        tr.rec.recognize = lambda _img: r
        st = tr.update(None)
        self.assertEqual(st["rivers"], [[], [], [], []])
        self.assertFalse(st["settled"])
        st = tr.update(None)
        self.assertEqual(st["rivers"][2], ["N", "N"])
        self.assertTrue(st["settled"])

    def test_called_river_tile_then_new_discard(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]
        r = result(hand)
        r["rivers"]["left"] = ["W"]
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][3], ["W"])
        # 被鸣走：raw 牌河变空，但 state 保留历史。
        r["rivers"]["left"] = []
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][3], ["W"])
        # 新弃牌 F 出现在同位置：必须追加，不能被当成同长度误读吞掉。
        r["rivers"]["left"] = ["F"]
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][3], ["W", "F"])
        # 之后 raw 一直只显示 F，不能每帧重复追加。
        for _ in range(4):
            st = tr.update(None)
        self.assertEqual(st["rivers"][3], ["W", "F"])

    def test_river_tail_matches_subsequence(self):
        cur = ["S", "C", "2p", "1s", "P", "S", "3m", "5p", "3m", "C", "4m"]
        # OCR 漏读中间几张时，只是 cur 的子序列，没有新牌。
        self.assertEqual(_river_tail(cur, ["S", "C", "3m", "C", "4m"]), [])
        # 末尾 7m 不在 cur 中，才是新弃牌。
        self.assertEqual(
            _river_tail(cur, ["S", "C", "2p", "1s", "P", "S", "3m", "5p", "7m"]),
            ["7m"])
        # 已追加后同一 raw 不再算新牌（防止五张 7m）。
        self.assertEqual(
            _river_tail(cur + ["7m"],
                        ["S", "C", "2p", "1s", "P", "S", "3m", "5p", "7m"]),
            [])

    def test_meld_confidence_does_not_block_draw(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["2m", "3m", "4m", "6m", "7m", "8m", "1p", "2p", "3p", "4p", "E"]
        meld = [{"type": "pon", "tiles": ["9m", "9m", "9m"], "confidence": 0.7}]
        tr.rec.recognize = lambda _img: result(hand, melds=meld, left_river=["9m"])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["melds"][0]), 1)
        # 手牌 11 + 副露 3 = 14，先打一张回到 13。
        tr.rec.recognize = lambda _img: result(
            hand[:-1], melds=meld, self_river=["E"], left_river=["9m"])
        tr.update(None)
        tr.update(None)
        # 摸牌时 OCR 的副露 confidence 每帧不同，但不应阻塞摸牌确认。
        for confidence in (0.72, 0.65):
            tr.rec.recognize = lambda _img, c=confidence: result(
                hand, melds=[{"type": "pon", "tiles": ["9m", "9m", "9m"],
                              "confidence": c}], self_river=["E"],
                left_river=["9m"])
            st = tr.update(None)
        self.assertEqual(len(st["hand"]), 11)
        self.assertEqual(st["hand_drawn"], "E")
        self.assertEqual([m["type"] for m in st["melds"][0]], ["pon"])


    def test_low_confidence_river_is_ignored(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]
        # 吃碰杠动画期间 OCR 会把人物/按钮读成牌河：整体置信度很低。
        r = result(hand)
        r["rivers"]["top"] = ["9s", "6p", "F", "6p", "C"]
        r["rivers_confidence"] = {"self": 1.0, "right": 1.0,
                                  "top": 0.554, "left": 1.0}
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][2], [])
        # 动画结束、读数恢复高置信度后仍可正常提交。
        r = result(hand)
        r["rivers"]["top"] = ["9s", "6p", "F", "6p", "C"]
        r["rivers_confidence"] = {"self": 1.0, "right": 1.0,
                                  "top": 0.98, "left": 1.0}
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][2], ["9s", "6p", "F", "6p", "C"])

        # 自家牌河低置信度时，不能据此提前接受手牌减少。
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        fourteen = hand + ["E"]
        thirteen = hand
        tr.rec.recognize = lambda _img: result(fourteen)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)
        low = result(thirteen, self_river=["E"])
        low["rivers_confidence"] = {"self": 0.5}
        tr.rec.recognize = lambda _img: low
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)
        self.assertEqual(st["rivers"][0], [])
        ok = result(thirteen, self_river=["E"])
        ok["rivers_confidence"] = {"self": 0.98}
        tr.rec.recognize = lambda _img: ok
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(st["rivers"][0], ["E"])

    def test_indexed_river_label_flip_does_not_duplicate(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]

        def frame(top, indices, conf=0.98):
            r = result(hand)
            r["rivers"]["top"] = list(top)
            r["river_indices"] = {"self": [], "right": [], "top": list(indices),
                                  "left": []}
            r["rivers_confidence"] = {"self": 1.0, "right": 1.0,
                                      "top": conf, "left": 1.0}
            return r

        base = ["S", "N", "1s", "2m", "1p", "2p"]
        tr.rec.recognize = lambda _img: frame(base, range(6))
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][2], base)

        # 同一槽位 0 的标签抖动成 8m，并新出现槽位 6 的红五筒；只应追加
        # 槽位 6 的新牌，绝不能再把整条 raw 追加一次（那会让已有 N 变两张）。
        flipped = ["8m", "N", "1s", "2m", "1p", "2p", "5pr"]
        tr.rec.recognize = lambda _img: frame(flipped, range(7), 0.816)
        st = tr.update(None)
        self.assertEqual(st["rivers"][2], base)
        st = tr.update(None)
        self.assertEqual(st["rivers"][2], base + ["5pr"])

        # raw 回到压缩后的 6 张（漏掉槽位 6）也不能删掉历史或重复追加。
        tr.rec.recognize = lambda _img: frame(base, range(6))
        for _ in range(3):
            st = tr.update(None)
        self.assertEqual(st["rivers"][2], base + ["5pr"])

    def test_indexed_river_missing_old_slots_are_not_new(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]
        old = ["E", "C", "N", "P", "9p", "P", "1p"]
        r = result(hand)
        r["rivers"]["left"] = list(old)
        r["river_indices"] = {"self": [], "right": [], "top": [],
                              "left": list(range(7))}
        r["rivers_confidence"] = {"self": 1.0, "right": 1.0,
                                  "top": 1.0, "left": 0.98}
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][3], old)
        # raw 现在只从槽位 4 开始（旧槽位漏检、标签也不稳定），最后槽位 7
        # 才是新弃牌；不能把整段 4 张当新牌。低置信动画也不能提交。
        r = result(hand)
        r["rivers"]["left"] = ["F", "P", "9p", "1p"]
        r["river_indices"] = {"self": [], "right": [], "top": [],
                              "left": [4, 5, 6, 7]}
        r["rivers_confidence"] = {"self": 1.0, "right": 1.0,
                                  "top": 1.0, "left": 0.98}
        tr.rec.recognize = lambda _img: r
        st = tr.update(None)
        self.assertEqual(st["rivers"][3], old)
        st = tr.update(None)
        self.assertEqual(st["rivers"][3], old + ["1p"])

    def test_indexed_self_discard_requires_two_frames_with_hand(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        fourteen = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "4p", "E"]
        thirteen = fourteen[:-1]
        r = result(fourteen)
        r["river_indices"] = {"self": [], "right": [], "top": [], "left": []}
        tr.rec.recognize = lambda _img: r
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)

        r = result(thirteen, self_river=["E"])
        r["river_indices"] = {"self": [0], "right": [], "top": [], "left": []}
        r["rivers_confidence"] = {"self": 0.98, "right": 1.0,
                                  "top": 1.0, "left": 1.0}
        tr.rec.recognize = lambda _img: r
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)
        self.assertEqual(st["rivers"][0], [])
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(st["rivers"][0], ["E"])

    def test_called_tile_leaves_river_display(self):
        """被鸣走的牌从牌河显示中消失，之后新弃牌仍能按槽位对齐到历史。"""
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["4m", "5m", "9m", "1p", "1p", "2p", "9p", "1s",
                "4s", "5s", "5s", "9s", "N"]

        def frame(self_river, self_idx, left_river=(), left_melds=None):
            r = result(hand, self_river=self_river)
            r["melds"]["left"] = list(left_melds or [])
            r["rivers"]["left"] = list(left_river)
            r["river_indices"] = {"self": list(self_idx), "right": [],
                                  "top": [],
                                  "left": list(range(len(left_river)))}
            r["rivers_confidence"] = {"self": 0.98, "right": 1.0,
                                      "top": 1.0, "left": 0.98}
            return r

        tr.rec.recognize = lambda _img: frame(["W"], [0])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["W"])
        self.assertEqual(st["last_discard"], "W")

        # 左家碰走自家 W：W 从自家牌河显示中消失，1m 出现在槽位 0。
        pon = [{"type": "pon", "tiles": ["W", "W", "W"]}]
        tr.rec.recognize = lambda _img: frame(["1m"], [0], left_melds=pon)
        for _ in range(4):
            st = tr.update(None)
        self.assertEqual(st["melds"][3][0]["type"], "pon")
        self.assertEqual(st["rivers"][0], ["W", "1m"],
                         "历史保留被鸣走的 W，新弃牌 1m 追加在后")
        self.assertEqual(tr._river_slot_map["self"], {0: "1m"})

        tr.rec.recognize = lambda _img: frame(
            ["1m", "N"], [0, 1], left_river=["1p", "9p"], left_melds=pon)
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["W", "1m"])
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["W", "1m", "N"])
        self.assertEqual(st["rivers"][3], ["1p", "9p"])

    def test_indexed_river_ignores_hand_hover_missing_tile(self):
        """鼠标悬停使手牌少读一张时，不能凭差值伪造一张弃牌。"""
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        base = ["4m", "5m", "9m", "1p", "1p", "2p", "9p", "1s",
                "4s", "5s", "5s", "9s", "N"]
        fourteen = base + ["3s"]
        hover = [t for t in fourteen if t != "9m"]
        real = [t for t in fourteen if t != "N"]

        def frame(hand, self_river, self_idx):
            r = result(hand, self_river=self_river)
            r["river_indices"] = {"self": list(self_idx), "right": [],
                                  "top": [], "left": []}
            r["rivers_confidence"] = {"self": 0.98, "right": 1.0,
                                      "top": 1.0, "left": 1.0}
            return r

        tr.rec.recognize = lambda _img: frame(base, ["1m"], [0])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["1m"])
        self.assertEqual(len(st["hand"]), 13)

        tr.rec.recognize = lambda _img: frame(fourteen, ["1m"], [0])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)

        tr.rec.recognize = lambda _img: frame(hover, ["1m"], [0])
        for _ in range(4):
            st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["1m"], "悬停缺牌不能当弃牌")
        self.assertEqual(len(st["hand"]), 14)

        tr.rec.recognize = lambda _img: frame(real, ["1m", "N"], [0, 1])
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["1m"])
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["1m", "N"])
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(st["hand"], sorted(real))

    def test_indexed_river_gap_phantom_does_not_freeze_self(self):
        """槽位 4 的幽灵弃牌不能让 max 越过真实牌河，否则后续弃牌全被卡住。"""
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand13 = sorted(["1m", "1p", "2m", "4m", "5m", "5p", "5pr",
                         "6p", "6s", "7p", "7s", "9p", "F"])
        with9m = sorted(hand13 + ["9m"])
        after1p = sorted([t for t in with9m if t != "1p"])
        draw4s = sorted(after1p + ["4s"])
        afterF = sorted([t for t in draw4s if t != "F"])

        def frame(hand, river, idx):
            r = result(hand, self_river=river)
            r["river_indices"] = {"self": list(idx), "right": [],
                                  "top": [], "left": []}
            r["rivers_confidence"] = {"self": 0.98, "right": 1.0,
                                      "top": 1.0, "left": 1.0}
            return r

        # 已提交 W、1s 两个真实弃牌槽位。
        tr.rec.recognize = lambda _img: frame(hand13, ["W", "1s"], [0, 1])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["W", "1s"])
        self.assertEqual(tr._river_slot_map["self"], {0: "W", 1: "1s"})

        # OCR 在空槽位 4 误检出一张 2s（连续两帧）：不能提交，也不能推进
        # 槽位 frontier。
        tr.rec.recognize = lambda _img: frame(hand13, ["W", "1s", "2s"], [0, 1, 4])
        for _ in range(4):
            st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["W", "1s"])
        self.assertEqual(tr._river_slot_map["self"], {0: "W", 1: "1s"})

        # 摸 9m：13 -> 14 张。
        tr.rec.recognize = lambda _img: frame(with9m, ["W", "1s"], [0, 1])
        for _ in range(3):
            st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)

        # 打 1p（14 -> 13），槽位 2 才是真实的第三张弃牌。
        tr.rec.recognize = lambda _img: frame(after1p, ["W", "1s", "1p"], [0, 1, 2])
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["W", "1s"])
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["W", "1s", "1p"])
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(tr._river_slot_map["self"], {0: "W", 1: "1s", 2: "1p"})
        self.assertEqual(st["hand"], after1p)

        # 摸 4s 再打 F：槽位 3 正常提交。
        tr.rec.recognize = lambda _img: frame(draw4s, ["W", "1s", "1p"], [0, 1, 2])
        for _ in range(3):
            st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)
        tr.rec.recognize = lambda _img: frame(
            afterF, ["W", "1s", "1p", "F"], [0, 1, 2, 3])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], ["W", "1s", "1p", "F"])
        self.assertEqual(st["hand"], afterF)
        self.assertEqual(tr._river_slot_map["self"],
                         {0: "W", 1: "1s", 2: "1p", 3: "F"})

    def test_indexed_river_gap_in_top_is_not_a_new_discard(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]

        def frame(top, indices):
            r = result(hand)
            r["rivers"]["top"] = list(top)
            r["river_indices"] = {"self": [], "right": [], "top": list(indices),
                                  "left": []}
            r["rivers_confidence"] = {"self": 1.0, "right": 1.0,
                                      "top": 0.98, "left": 1.0}
            return r

        tr.rec.recognize = lambda _img: frame(["S", "N"], [0, 1])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][2], ["S", "N"])
        # 槽位 4 的幽灵框（2、3 缺失）不是新弃牌。
        tr.rec.recognize = lambda _img: frame(["S", "N", "2s"], [0, 1, 4])
        for _ in range(3):
            st = tr.update(None)
        self.assertEqual(st["rivers"][2], ["S", "N"])
        # 真实的槽位 2 随后出现，应正常提交。
        tr.rec.recognize = lambda _img: frame(["S", "N", "1p"], [0, 1, 2])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][2], ["S", "N", "1p"])

    def test_self_river_waits_for_hand_to_drop(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        # 两个副露 + 8 张手牌 = 14（刚摸牌）；弃牌 N 先出现在牌河，
        # 但手牌还没从 8 降到 7 时不能提交牌河，否则模型会先弃 N 再把
        # 同一张 N 当成新手牌重新摸到，出现第五张 N。
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m"]
        melds = [
            {"type": "pon", "tiles": ["E", "E", "E"]},
            {"type": "pon", "tiles": ["S", "S", "S"]},
        ]
        r = result(hand, melds=melds, self_river=["N"],
               left_river=["E", "S"])
        tr.rec.recognize = lambda _img: r
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 8)
        self.assertEqual(len(st["melds"][0]), 2)
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["rivers"][0], [])
        self.assertEqual(len(st["hand"]), 8)
        # 手牌真正减少后，牌河与手牌同帧一起接受。若此时副露恰好有一帧
        # 误读（手牌已少但副露还没恢复），state 的手牌仍应是 8 张，
        # 牌河也不能提前提交（否则模型会多见证一张 N）。
        hand7 = hand[:-1]
        bad_melds = [melds[0], {"type": "pon", "tiles": ["W", "W", "W"]}]
        tr.rec.recognize = lambda _img: result(
            hand7, melds=bad_melds, self_river=["N"], left_river=["E", "S"])
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 8)
        self.assertEqual(st["rivers"][0], [])
        # 副露读数恢复后，手牌减少与弃牌一起提交。
        tr.rec.recognize = lambda _img: result(
            hand7, melds=melds, self_river=["N"], left_river=["E", "S"])
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 7)
        self.assertEqual(st["rivers"][0], ["N"])

    def test_same_total_hand_swap_requires_event(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]
        tr.rec.recognize = lambda _img: result(hand)
        st = tr.update(None)
        self.assertEqual(st["hand"], sorted(hand))
        # 没有新牌河/副露事件时，同总数的换牌不能只凭两帧相同就写入。
        wrong = list(hand)
        wrong[-1] = "E"
        tr.rec.recognize = lambda _img: result(wrong)
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(st["hand"], sorted(hand))

    def test_red_five_misread_on_discard_uses_expected_hand(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        fourteen = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "5pr", "5s"]
        tr.rec.recognize = lambda _img: result(fourteen)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 14)
        # 真实动作是打出一张 5s；单帧 OCR 把留在手里的 5pr 误读为 5mr。
        # 正确手牌由「旧手牌 - 弃牌」确定，不能被这帧误读带偏。
        observed = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                    "1p", "2p", "3p", "5mr"]
        tr.rec.recognize = lambda _img: result(observed, self_river=["5s"])
        tr.update(None)
        st = tr.update(None)
        self.assertEqual(len(st["hand"]), 13)
        self.assertEqual(st["rivers"][0], ["5s"])
        self.assertIn("5pr", st["hand"])
        self.assertNotIn("5mr", st["hand"])

    def _score_state(self):
        return {"bakaze": "E", "jikaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
                "scores": [25000] * 4, "hand": [], "melds": [[], [], [], []],
                "rivers": [["1m", "2m"], [], [], []], "dora": [],
                "riichi": [False] * 4, "riichi_accepted": [False] * 4,
                "riichi_decl_len": [None] * 4, "settled": False}

    def test_score_flicker_does_not_mark_self_riichi(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        st = self._score_state()
        for _ in range(3):
            tr._update_scores(st, [41000, 21400, 33000, 4600], False)
        # 下家立直（-1000）同帧自家 OCR 闪烁多读 +1000，持续两帧
        for _ in range(2):
            tr._update_scores(st, [42000, 20400, 33000, 4600], False)
        self.assertEqual(st["riichi"], [False] * 4)
        # 自家回落到正确值：总和 -1000 且只有下家减少 1000
        for _ in range(3):
            tr._update_scores(st, [41000, 20400, 33000, 4600], False)
        self.assertEqual(st["riichi"], [False, True, False, False])
        self.assertEqual(st["riichi_accepted"], [False, True, False, False])

    def test_stable_score_drop_marks_self_riichi_with_decl_len(self):
        with mock.patch("tools.advisor.live.Recognizer"):
            tr = live.Tracker()
        st = self._score_state()
        for _ in range(3):
            tr._update_scores(st, [25000] * 4, False)
        st["rivers"][0] = ["1m", "2m"]
        for _ in range(3):
            tr._update_scores(st, [24000, 25000, 25000, 25000], False)
        self.assertEqual(st["riichi"], [True, False, False, False])
        self.assertEqual(st["riichi_decl_len"][0], 2)

    def test_left_meld_boxes_exclude_hand_column(self):
        from tools.advisor.ocr.layout import left_meld_box_ok

        # f01477：四家都还没有副露；左家竖排手牌底部会被误检成 3 张副露。
        for box in [(384, 566, 441, 615), (368, 617, 441, 668),
                    (351, 671, 441, 723), (333, 726, 441, 793),
                    (315, 783, 435, 855), (324, 980, 368, 1020)]:
            self.assertFalse(left_meld_box_ok(box), box)
        # f08730 左家真实碰 8m（三张竖排在最左侧）。
        for box in [(159, 1074, 294, 1156), (126, 1146, 245, 1242),
                    (100, 1245, 243, 1334)]:
            self.assertTrue(left_meld_box_ok(box), box)
        # f07741 左家两组副露，上面一组的第一张在 y≈892 仍要保留。
        self.assertTrue(left_meld_box_ok((250, 870, 342, 914)))


if __name__ == "__main__":
    unittest.main()
