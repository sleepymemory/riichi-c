"""session_start `--engine` 参数透传的离线测试（不启动任何进程）。"""
from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

from tools.advisor import session_start


class TestSessionStartEngine(unittest.TestCase):
    WIN_DIR = r"C:\Users\Guoch\dsh_sessions\ms-test"
    JSONL = "/tmp/advice.jsonl"

    def test_default_engine_command_unchanged(self):
        cmd = session_start._guard_cmd(self.WIN_DIR, self.JSONL)
        self.assertEqual(cmd, [
            session_start.PY, "-u", "-m", "tools.advisor.live_guard",
            "--win-dir", self.WIN_DIR, "--out", session_start.ADVICE,
            "--jsonl", self.JSONL,
        ])
        self.assertNotIn("--engine", cmd)
        # 显式 onnx 也必须与默认命令完全一致（旧行为不变）。
        self.assertEqual(cmd, session_start._guard_cmd(self.WIN_DIR, self.JSONL, "onnx"))

    def test_shadow_and_miai_forwarded_to_guard(self):
        for engine in ("shadow", "miai"):
            with self.subTest(engine=engine):
                cmd = session_start._guard_cmd(self.WIN_DIR, self.JSONL, engine)
                self.assertEqual(cmd[-2:], ["--engine", engine])
                self.assertEqual(cmd[:4], [
                    session_start.PY, "-u", "-m", "tools.advisor.live_guard"])
                self.assertEqual(cmd[4:10], [
                    "--win-dir", self.WIN_DIR, "--out", session_start.ADVICE,
                    "--jsonl", self.JSONL,
                ])


class TestSessionStartArgsOffline(unittest.TestCase):
    """--force/--stop/--status/--engine 的分派逻辑（全部 mock，不启服务）。"""

    STATE = {
        "game_pids": [1234],
        "adv": {"heartbeat_age": 1.0, "advice_status": "advice",
                "session": "ms-test"},
    }

    def _patches(self):
        return [
            mock.patch.object(session_start, "PS", "/bin/sh"),
            mock.patch.object(session_start, "_copy_tmp_scripts"),
            mock.patch.object(session_start, "_gather",
                              return_value=dict(self.STATE)),
            mock.patch.object(session_start, "_stop_all"),
        ]

    def test_stop_flag_calls_stop_all_only(self):
        with mock.patch.object(session_start, "_stop_all") as stop, \
             mock.patch.object(session_start, "_report") as report, \
             mock.patch.object(session_start, "_gather") as gather:
            rc = session_start.main(["--stop"])
        self.assertEqual(rc, 0)
        stop.assert_called_once_with()
        report.assert_not_called()
        gather.assert_not_called()

    def test_status_flag_is_read_only(self):
        with mock.patch.object(session_start, "_report",
                               return_value={}) as report, \
             mock.patch.object(session_start, "_gather") as gather, \
             mock.patch.object(session_start, "_fresh_start") as fresh:
            rc = session_start.main(["--status"])
        self.assertEqual(rc, 0)
        report.assert_called_once_with()
        gather.assert_not_called()
        fresh.assert_not_called()

    def test_force_shadow_passes_engine_without_starting_services(self):
        out = io.StringIO()
        with mock.patch.object(session_start, "PS", "/bin/sh"), \
             mock.patch.object(session_start, "_copy_tmp_scripts"), \
             mock.patch.object(session_start, "_stop_all"), \
             mock.patch.object(session_start, "_gather",
                               return_value=dict(self.STATE)), \
             mock.patch.object(session_start, "_fresh_start",
                               side_effect=lambda session, engine: ("ms-x", 1, 2)
                               ) as fresh, \
             mock.patch.object(session_start, "_report",
                               return_value=self.STATE), \
             mock.patch.object(session_start, "_healthy", return_value=True), \
             mock.patch.object(session_start, "subprocess") as subproc, \
             contextlib.redirect_stdout(out):
            rc = session_start.main(["--force", "--engine", "shadow",
                                     "--session", "ms-x"])
        self.assertEqual(rc, 0)
        fresh.assert_called_once_with("ms-x", "shadow")
        self.assertFalse(subproc.Popen.called)
        self.assertIn("READY", out.getvalue())

    def test_healthy_without_force_does_not_restart(self):
        out = io.StringIO()
        with mock.patch.object(session_start, "PS", "/bin/sh"), \
             mock.patch.object(session_start, "_copy_tmp_scripts"), \
             mock.patch.object(session_start, "_gather",
                               return_value=dict(self.STATE)), \
             mock.patch.object(session_start, "_fresh_start") as fresh, \
             mock.patch.object(session_start, "_report",
                               return_value=self.STATE), \
             mock.patch.object(session_start, "_healthy", return_value=True), \
             contextlib.redirect_stdout(out):
            rc = session_start.main(["--engine", "shadow"])
        self.assertEqual(rc, 0)
        fresh.assert_not_called()
        self.assertIn("--force to restart with --engine shadow", out.getvalue())


if __name__ == "__main__":
    unittest.main()
