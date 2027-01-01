"""session_start `--engine` 参数透传的离线测试（不启动任何进程）。"""
from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
