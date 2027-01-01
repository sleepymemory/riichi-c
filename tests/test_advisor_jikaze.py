"""自风位映射回归：座次/出牌顺序（不依赖真实牌谱截图）。"""
from __future__ import annotations

import unittest

import numpy as np

from tools.advisor import paipu, recognize

T0 = 1_760_000_000


def _rec(name, data, passed):
    return {"passed": passed, "type": 1,
            "result": {"name": f".lq.{name}", "data": data}}


def _new_round():
    return _rec("RecordNewRound", {
        "chang": 0, "ju": 0, "ben": 0,
        "dora": "5z", "doras": ["5z"],
        "scores": [25000] * 4, "liqibang": 0,
        "left_tile_count": 70, "paishan": "x" * 100,
        "tiles0": ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                   "1p", "2p", "3p", "4p"],
        "tiles1": ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                   "5p", "6p", "7p", "8p"],
        "tiles2": ["1m", "1m", "2m", "3m", "4m", "5mr", "6m", "7m", "9m",
                   "9s", "9s", "9s", "9s"],
        "tiles3": ["6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s",
                   "6s", "7s", "8s", "9s"],
    }, 0)


def _doc():
    return {"head": {"uuid": "test-uuid", "start_time": T0},
            "data": {"name": ".lq.GameDetailRecords",
                     "data": {"actions": [_new_round()], "version": 210715}}}


class TestJikaze(unittest.TestCase):
    def test_paipu_jikaze_by_relative_seat(self):
        # 东1局庄家 seat0；seat 序号沿出牌顺序递增，所以自家自风依次 E/S/W/N。
        for me, wind in ((0, "E"), (1, "S"), (2, "W"), (3, "N")):
            p = paipu.load_doc(_doc(), me=me)
            self.assertEqual(p._frame().jikaze, wind, f"me={me}")

    def test_ocr_red_marker_mapping(self):
        expected = {"bl": "E", "tl": "S", "tr": "W", "br": "N"}
        for key, wind in expected.items():
            img = np.zeros((1511, 2586, 3), dtype=np.uint8)
            x0, y0, x1, y1 = recognize.SELF_WIND_BOXES[key]
            img[y0:y1, x0:x1] = (255, 0, 0)
            self.assertEqual(recognize.Recognizer._read_self_wind(None, img), wind, key)


if __name__ == "__main__":
    unittest.main()
