"""TrackerLike 座位/自风回归用例。

2026-01-02 复核：
- 座次/风位正确公式是 self wind = "ESWN"[(me - oya) % 4]（seat 序号沿
  出牌顺序递增），TrackerLike 本来就是对的；
- 真正镜像的是 paipu._frame 的 (ju - me) 和 recognize 的 SELF_WIND_BY_RED
  映射，已在 fix/live-reset 分支修复；这里用独立推导锁定 TrackerLike 的
  正确性，避免以后按旧 paipu._frame 公式把它「修反」。
"""
from __future__ import annotations

import unittest

from tools.advisor.live_model import JIKAZE_IDX, LiveModel
from tools.advisor.miai_replay import TrackerLike

WINDS = "ESWN"


class TestTrackerLikeWind(unittest.TestCase):
    def test_jikaze_formula(self):
        for me in range(4):
            for oya in range(4):
                t = TrackerLike(me)
                t.oya = oya
                st = t.state()
                self.assertEqual(st["jikaze"], WINDS[(me - oya) % 4],
                                 f"me={me} oya={oya}")

    def test_dealer_relative_seat_matches_live_model_start_event(self):
        # LiveModel 用 oya_rel=(4-JIKAZE_IDX[jikaze])%4；必须与 TrackerLike
        # 的 rel(oya) 一致，否则开局事件里的庄家会落到错误座位。
        for me in range(4):
            for oya in range(4):
                t = TrackerLike(me)
                t.oya = oya
                t.dora = ["5z"]
                st = t.state()
                _, oya_rel = LiveModel(me=me)._start_event(st, ["1m"] * 13)
                self.assertEqual(oya_rel, t.rel(oya), f"me={me} oya={oya}")
                self.assertEqual(oya_rel, (4 - JIKAZE_IDX[st["jikaze"]]) % 4)


if __name__ == "__main__":
    unittest.main()
