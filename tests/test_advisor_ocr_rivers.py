"""牌河读取：格位没有吸附到真实牌面时必须丢弃（左家牌河尾部幽灵 P）。"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from tools.advisor import recognize as R


class TestRiverPhantomSlot(unittest.TestCase):
    def _run(self, n_slots, n_faces):
        rec = R.Recognizer.__new__(R.Recognizer)
        seen = []

        def tile_names(crops):
            seen.append(len(crops))
            return ["P"] * len(crops), np.full((len(crops), 1), 0.9)

        rec._tile_names = tile_names
        slot_items = [(i, (5 + 10 * i, 5, 45 + 10 * i, 45)) for i in range(n_slots)]
        faces = []
        for k in range(n_faces):
            cx = 15 + 10 * k
            faces.append((cx - 20, 4, cx + 40, 44, 1000.0))
        img = np.zeros((100, 100, 3), dtype=np.uint8)

        def river_slots(_img, side, with_index=True):
            return slot_items if side == "left" else []

        with mock.patch.object(R.L, "river_slots", side_effect=river_slots), \
                mock.patch.object(R.L, "_faces_in", return_value=faces), \
                mock.patch.object(R, "prepare", side_effect=lambda im, rot=0: im):
            out, conf, indices = rec._read_rivers(img)
        return out, conf, indices, seen

    def test_phantom_slot_without_face_is_dropped(self):
        out, conf, indices, seen = self._run(n_slots=6, n_faces=5)
        self.assertEqual(len(out["left"]), 5)
        self.assertEqual(indices["left"], [0, 1, 2, 3, 4])
        self.assertEqual(len(seen), 10)      # 5 张 × 2 个旋转各分类一次
        self.assertAlmostEqual(conf["left"], 0.9)

    def test_upright_riichi_declaration_tile_face_is_kept(self):
        """立直宣言牌相对该家牌河再转 90°（左家 w<=h），不能按朝向过滤掉。"""
        rec = R.Recognizer.__new__(R.Recognizer)
        rec._tile_names = lambda crops: (
            ["4m"] * len(crops), np.full((len(crops), 1), 0.9))
        slot_items = [(i, (40, 5 + 55 * i, 90, 55 + 55 * i)) for i in range(4)]
        faces = [
            (40, 5, 90, 50, 1000.0),
            (40, 60, 90, 105, 1000.0),
            (40, 115, 90, 160, 1000.0),
            (40, 165, 121, 250, 1000.0),   # 宣言牌面：81×85，w <= h
        ]
        img = np.zeros((260, 140, 3), dtype=np.uint8)

        def river_slots(_img, side, with_index=True):
            return slot_items if side == "left" else []

        with mock.patch.object(R.L, "river_slots", side_effect=river_slots), \
                mock.patch.object(R.L, "_faces_in", return_value=faces), \
                mock.patch.object(R, "prepare", side_effect=lambda im, rot=0: im):
            out, conf, indices = rec._read_rivers(img)
        self.assertEqual(out["left"], ["4m", "4m", "4m", "4m"])
        self.assertEqual(indices["left"], [0, 1, 2, 3])

    def test_all_matched_slots_are_kept(self):
        out, conf, indices, seen = self._run(n_slots=5, n_faces=5)
        self.assertEqual(len(out["left"]), 5)
        self.assertEqual(indices["left"], [0, 1, 2, 3, 4])
        self.assertEqual(len(seen), 10)


if __name__ == "__main__":
    unittest.main()
