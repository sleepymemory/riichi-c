import unittest

from tools.advisor.ocr.glyphs import kyoku_label, parse_kyoku


class TestKyokuGlyphs(unittest.TestCase):
    def test_parse_kyoku_returns_raw_wind(self):
        self.assertEqual(parse_kyoku("東3局"), ("東", 3))
        self.assertEqual(parse_kyoku("南2局"), ("南", 2))
        self.assertEqual(parse_kyoku("南4局"), ("南", 4))
        self.assertIsNone(parse_kyoku(""))

    def test_kyoku_label_uses_state_bakaze(self):
        # kyoku 只有 1..4；场风必须来自 bakaze，不能用 (kyoku-1)//4 推导。
        self.assertEqual(kyoku_label({"bakaze": "S", "kyoku": 2}, 2), ("南", 2))
        self.assertEqual(kyoku_label({"bakaze": "E", "kyoku": 4}, 4), ("東", 4))
        self.assertEqual(kyoku_label({"bakaze": "W", "kyoku": 1}, 1), ("西", 1))
        self.assertEqual(kyoku_label({"bakaze": "N", "kyoku": 3}, 3), ("北", 3))


if __name__ == "__main__":
    unittest.main()
