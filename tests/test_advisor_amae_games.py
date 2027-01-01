"""amae_player_games.py 的离线测试（不访问 9222 / 不联网）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.advisor import amae_player_games as amae


class TestMergeGames(unittest.TestCase):
    def test_dedup_sort_limit(self):
        a = [
            {"uuid": "261231-aaaa", "ts_ms": 100, "room": "HB"},
            {"uuid": "261231-bbbb", "ts_ms": 300, "room": "HB"},
        ]
        b = [
            {"uuid": "261231-bbbb", "ts_ms": 300, "room": "Thr"},
            {"uuid": "261231-cccc", "ts_ms": 200, "room": "Thr"},
            {"uuid": "261231-dddd", "ts_ms": None, "room": "Thr"},
        ]
        out = amae.merge_games([a, b], 3)
        self.assertEqual([g["uuid"] for g in out], ["261231-bbbb", "261231-cccc", "261231-aaaa"])
        self.assertEqual(out[0]["room"], "HB")
        self.assertEqual(len(out), 3)

    def test_zero_limit_keeps_all(self):
        out = amae.merge_games([[{"uuid": "u1", "ts_ms": 1}, {"uuid": "U1", "ts_ms": 9}]], 0)
        self.assertEqual([g["uuid"] for g in out], ["u1"])

    def test_bad_items_ignored(self):
        out = amae.merge_games([[{"uuid": ""}, {"ts_ms": 1}, "junk"], None], 10)
        self.assertEqual(out, [])


class TestFetchManifest(unittest.TestCase):
    def test_skip_existing_and_fetch(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # u1 已存在（>2000 字节）→ 跳过；u2 第一次失败第二次成功；u3 成功
            (out_dir / "u1.json").write_text("x" * 3000, encoding="utf-8")
            calls: list[str] = []
            attempts = {"u2": 0}

            def runner(uuid, out, seconds):
                calls.append(uuid)
                if uuid == "u2":
                    attempts["u2"] += 1
                    if attempts["u2"] == 1:
                        return 4, "", "ERROR CAPTURE: 抓到的 WebSocket 帧为 0"
                    return 0, "SAVED", ""
                return 0, "SAVED", ""

            manifest = {"games": [{"uuid": "u1"}, {"uuid": "u2"}, {"uuid": "u3"}]}
            res = amae.fetch_manifest(
                manifest, out_dir, seconds=10, retries=2, interval=0,
                runner=runner, sleep=lambda _: None, print_fn=lambda *_: None)
            self.assertEqual((res["fetched"], res["skipped"], res["failed"]), (2, 1, 0))
            self.assertEqual(calls, ["u2", "u2", "u3"])
            self.assertIsNone(res["aborted"])

    def test_abort_after_consecutive_failures(self):
        with tempfile.TemporaryDirectory() as td:
            calls: list[str] = []

            def runner(uuid, out, seconds):
                calls.append(uuid)
                return 4, "", "ERROR CAPTURE: frames 0"

            manifest = {"games": [{"uuid": "u1"}, {"uuid": "u2"}, {"uuid": "u3"}, {"uuid": "u4"}]}
            res = amae.fetch_manifest(
                manifest, Path(td), seconds=10, retries=1, interval=0,
                max_consecutive_failures=2, runner=runner, sleep=lambda _: None,
                print_fn=lambda *_: None)
            self.assertEqual(res["failed"], 2)
            self.assertEqual(calls, ["u1", "u2"])
            self.assertIn("consecutive_failures=2", res["aborted"])

    def test_account_error_stops_immediately(self):
        with tempfile.TemporaryDirectory() as td:
            calls: list[str] = []

            def runner(uuid, out, seconds):
                calls.append(uuid)
                return 3, "", "ERROR ACCOUNT: 账号不符"

            manifest = {"games": [{"uuid": "u1"}, {"uuid": "u2"}]}
            res = amae.fetch_manifest(
                manifest, Path(td), seconds=10, retries=3, interval=0,
                runner=runner, sleep=lambda _: None, print_fn=lambda *_: None)
            self.assertEqual(calls, ["u1"])
            self.assertEqual(res["failed"], 1)
            self.assertIn("last_rc=3", res["aborted"])

    def test_limit(self):
        with tempfile.TemporaryDirectory() as td:
            calls: list[str] = []

            def runner(uuid, out, seconds):
                calls.append(uuid)
                return 0, "SAVED", ""

            manifest = {"games": [{"uuid": "u1"}, {"uuid": "u2"}]}
            res = amae.fetch_manifest(
                manifest, Path(td), seconds=10, retries=1, interval=0, limit=1,
                runner=runner, sleep=lambda _: None, print_fn=lambda *_: None)
            self.assertEqual(calls, ["u1"])
            self.assertEqual(res["fetched"], 1)


if __name__ == "__main__":
    unittest.main()
