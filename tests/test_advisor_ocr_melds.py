"""对家横排副露的分组候选：7 张必须同时给出 3+4 和 4+3 两种切法。"""
import unittest

from tools.advisor.ocr import layout as L


def boxes(n, start=480, step=68, w=64, h=62, y=105):
    return [(start + i * step, y, start + i * step + w, y + h) for i in range(n)]


class TestHorizontalMeldVariants(unittest.TestCase):
    def test_seven_slots_try_both_splits(self):
        slots = boxes(7)
        variants = L.group_melds_horizontal_variants(slots)
        sizes = sorted(tuple(len(g) for g in v) for v in variants)
        self.assertEqual(sizes, [(3, 4), (4, 3)])
        for v in variants:
            flat = [b for g in v for b in g]
            self.assertEqual(flat, sorted(slots, key=lambda b: b[0]))

    def test_six_slots_single_3_3_split(self):
        slots = boxes(6)
        variants = L.group_melds_horizontal_variants(slots)
        self.assertEqual(variants, [[slots[0:3], slots[3:6]]])

    def test_ten_slots_all_3_4_compositions(self):
        slots = boxes(10)
        variants = L.group_melds_horizontal_variants(slots)
        sizes = sorted(tuple(len(g) for g in v) for v in variants)
        self.assertEqual(sizes, [(3, 3, 4), (3, 4, 3), (4, 3, 3)])

    def test_eight_slots_single_4_4_split(self):
        slots = boxes(8)
        variants = L.group_melds_horizontal_variants(slots)
        self.assertEqual([sorted(len(g) for g in v) for v in variants], [[4, 4]])

    def test_separate_groups_combine_variants(self):
        slots = boxes(7) + boxes(3, start=1400)
        variants = L.group_melds_horizontal_variants(slots)
        kinds = sorted(tuple(len(g) for g in v) for v in variants)
        self.assertEqual(kinds, [(3, 4, 3), (4, 3, 3)])


if __name__ == "__main__":
    unittest.main()
