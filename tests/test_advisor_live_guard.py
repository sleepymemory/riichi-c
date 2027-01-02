"""live_guard 的离线测试（心跳判定 + live_watch 参数透传，不启动子进程）。"""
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


class TestWatchCmd(unittest.TestCase):
    """live_guard -> live_watch 的参数透传（纯函数，不执行命令）。"""

    def test_default_onnx_cmd_has_no_engine_or_topk(self):
        cmd = live_guard.watch_cmd("/w", "/o.json", "/hb.json")
        self.assertEqual(cmd[1:3], ["-m", "tools.advisor.live_watch"])
        self.assertIn("--win-dir", cmd)
        self.assertEqual(cmd[cmd.index("--win-dir") + 1], "/w")
        self.assertEqual(cmd[cmd.index("--out") + 1], "/o.json")
        self.assertEqual(cmd[cmd.index("--heartbeat") + 1], "/hb.json")
        self.assertEqual(cmd[cmd.index("--frame-timeout") + 1], "8.0")
        self.assertEqual(cmd[cmd.index("--interval") + 1], "0.25")
        self.assertNotIn("--engine", cmd)
        self.assertNotIn("--miai-topk", cmd)
        self.assertNotIn("--jsonl", cmd)

    def test_jsonl_forwarded(self):
        cmd = live_guard.watch_cmd("/w", "/o.json", "/hb.json",
                                   jsonl="/tmp/a.jsonl")
        self.assertEqual(cmd[-2:], ["--jsonl", "/tmp/a.jsonl"])

    def test_non_onnx_engine_forwarded_with_default_topk_omitted(self):
        for engine in ("shadow", "miai"):
            with self.subTest(engine=engine):
                cmd = live_guard.watch_cmd("/w", "/o.json", "/hb.json",
                                           engine=engine)
                self.assertEqual(cmd[-2:], ["--engine", engine])
                self.assertNotIn("--miai-topk", cmd)

    def test_miai_topk_forwarded_only_for_non_onnx(self):
        cmd = live_guard.watch_cmd("/w", "/o.json", "/hb.json",
                                   jsonl="/tmp/a.jsonl", engine="miai",
                                   miai_topk=24)
        self.assertEqual(cmd[-4:], ["--engine", "miai",
                                    "--miai-topk", "24"])
        # onnx 模式即使显式给了 topk 也不下传（与 argparse 帮助一致）。
        cmd_onnx = live_guard.watch_cmd("/w", "/o.json", "/hb.json",
                                        engine="onnx", miai_topk=24)
        self.assertNotIn("--miai-topk", cmd_onnx)
        self.assertNotIn("--engine", cmd_onnx)


if __name__ == "__main__":
    unittest.main()
