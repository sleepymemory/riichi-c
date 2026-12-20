"""live_guard 心跳判定的离线测试（不启动任何子进程）。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.advisor import live_guard


class TestHeartbeatAge(unittest.TestCase):
    def test_missing_file_keeps_last_good_timestamp(self):
        with tempfile.TemporaryDirectory() as d:
            hb = Path(d) / "hb.json"
            # 从未读到心跳：age=None（由调用方按启动宽限期/缺失处理）。
            age, last = live_guard.heartbeat_age(hb, None, 100.0)
            self.assertIsNone(age)
            self.assertIsNone(last)

            hb.write_text(json.dumps({"ts": 90.0}), encoding="utf-8")
            age, last = live_guard.heartbeat_age(hb, None, 100.0)
            self.assertAlmostEqual(age, 10.0)
            self.assertEqual(last, 90.0)

            # 原子替换在 drvfs 上瞬时缺失：不能因此把 age 变成 None/判死。
            hb.unlink()
            age, last = live_guard.heartbeat_age(hb, last, 101.0)
            self.assertAlmostEqual(age, 11.0)
            self.assertEqual(last, 90.0)

    def test_corrupt_file_keeps_last_good_timestamp(self):
        with tempfile.TemporaryDirectory() as d:
            hb = Path(d) / "hb.json"
            hb.write_text("{bad", encoding="utf-8")
            age, last = live_guard.heartbeat_age(hb, 50.0, 60.0)
            self.assertAlmostEqual(age, 10.0)
            self.assertEqual(last, 50.0)

    def test_fresh_heartbeat_updates_timestamp(self):
        with tempfile.TemporaryDirectory() as d:
            hb = Path(d) / "hb.json"
            hb.write_text(json.dumps({"ts": 99.5}), encoding="utf-8")
            age, last = live_guard.heartbeat_age(hb, 50.0, 100.0)
            self.assertAlmostEqual(age, 0.5)
            self.assertEqual(last, 99.5)


if __name__ == "__main__":
    unittest.main()
