"""fetch_paipu_edge.py 的离线测试（不访问 9222、不联网）。"""
from __future__ import annotations

import base64
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.advisor import fetch_paipu_edge as edge
from tools.advisor.proto import protocol_pb2 as pb

UUID1 = "261220-6e403e1f-efe7-402a-96e2-5273c9e6dd33"
URL1 = (
    "https://game.maj-soul.com/1/?paipu=261220-6e403e1f-efe7-402a-96e2-5273c9e6dd33"
    "_a220048440"
)


def make_frame(uuid: str = UUID1, n_actions: int = 2) -> str:
    g = pb.GameDetailRecords()
    g.version = 1
    for i in range(n_actions):
        a = g.actions.add()
        a.passed = i
        a.type = 4
        a.game_event = 0
    inner = pb.Wrapper()
    inner.name = ".lq.GameDetailRecords"
    inner.data = g.SerializeToString()
    r = pb.ResGameRecord()
    r.head.uuid = uuid
    r.head.start_time = 100
    r.head.end_time = 200
    r.data = inner.SerializeToString()
    w = pb.Wrapper()
    w.name = ".lq.ResGameRecord"
    w.data = r.SerializeToString()
    return base64.b64encode(b"\x03\x00\x00" + w.SerializeToString()).decode()


class TestFetchPaipuEdge(unittest.TestCase):
    def test_normalize_uuid(self):
        self.assertEqual(edge.normalize_uuid(URL1), UUID1)
        self.assertEqual(edge.normalize_uuid(UUID1), UUID1)
        self.assertEqual(edge.normalize_uuid(f"  {UUID1}  "), UUID1)
        for bad in ("", "not-a-uuid", "261220-xxx"):
            with self.assertRaises(edge.FetchError) as cm:
                edge.normalize_uuid(bad)
            self.assertEqual(cm.exception.stage, "INPUT")
            self.assertEqual(cm.exception.code, 6)

    def test_decode_frame_and_pick_largest(self):
        good = make_frame()
        small = base64.b64encode(b"\x03\x00\x00" + b"junk").decode()
        doc = edge.decode_best_frame(
            [{"len": len(small), "data": small}, {"len": len(good), "data": good}],
            UUID1,
        )[0]
        self.assertEqual(doc["head"]["uuid"], UUID1)
        self.assertEqual(len(doc["data"]["data"]["actions"]), 2)

    def test_decode_rejects_wrong_uuid(self):
        good = make_frame(uuid="261220-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        with self.assertRaises(edge.FetchError) as cm:
            edge.decode_best_frame([{"len": len(good), "data": good}], UUID1)
        self.assertEqual(cm.exception.code, 5)

    def test_verify_account(self):
        base = {"ok": True, "href": "https://game.maj-soul.com/1/", "account_id": "121709"}
        self.assertEqual(edge.verify_account(base, "121709"), "121709")
        with self.assertRaises(edge.FetchError):
            edge.verify_account(dict(base, account_id="19421607"), "121709")
        with self.assertRaises(edge.FetchError):
            edge.verify_account(dict(base, account_id="999"), "121709")
        with self.assertRaises(edge.FetchError):
            edge.verify_account(
                dict(base, ok=False, reason="localStorage.webgl_crash_user_v1 missing"), "121709")
        # 当前 Web 客户端没有 GameMgr；校验脚本不得再依赖它。
        self.assertNotIn("GameMgr", edge.ACCOUNT_CHECK_JS)
        self.assertIn("webgl_crash_user_v1", edge.ACCOUNT_CHECK_JS)

    def test_verify_edge_process(self):
        good = [{
            "pid": 4242, "name": "msedge.exe",
            "cmdline": r'"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" '
                       r"--remote-debugging-port=9222 "
                       r"--user-data-dir=C:\Users\Guoch\dsh_edge_prof "
                       r"https://game.maj-soul.com/1/",
        }]
        self.assertEqual(edge.verify_edge_process(good, r"C:\Users\Guoch\dsh_edge_prof"), 4242)
        quoted = [dict(good[0], pid=7, cmdline=r'msedge.exe --user-data-dir="C:\Users\Guoch\dsh_edge_prof"')]
        self.assertEqual(edge.verify_edge_process(quoted, r"C:\Users\Guoch\dsh_edge_prof"), 7)
        for bad in (
            [dict(good[0], cmdline=r'msedge.exe --user-data-dir=C:\Users\Guoch\AppData\Local\Microsoft\Edge\User Data')],
            [dict(good[0], cmdline=r'msedge.exe --remote-debugging-port=9222')],
            [dict(good[0], name="chrome.exe")],
        ):
            with self.assertRaises(edge.FetchError) as cm:
                edge.verify_edge_process(bad, r"C:\Users\Guoch\dsh_edge_prof")
            self.assertEqual(cm.exception.code, 3)

    def test_check_edge_profile_errors(self):
        no_listener = {"rc": 0, "stdout": '{"ok":false,"reason":"no_listener"}',
                       "stderr": "", "timed_out": False}
        with mock.patch.object(edge, "_run_ps", return_value=no_listener):
            with self.assertRaises(edge.FetchError) as cm:
                edge.check_edge_profile("powershell.exe", 9222)
            self.assertEqual(cm.exception.code, 2)
        one = {"rc": 0, "stdout": json.dumps(
            {"pid": 1, "name": "msedge.exe", "cmdline": "msedge.exe --user-data-dir=C:\\x\\dsh_edge_prof"}),
            "stderr": "", "timed_out": False}
        with mock.patch.object(edge, "_run_ps", return_value=one):
            self.assertEqual(edge.check_edge_profile("powershell.exe", 9222)[0]["pid"], 1)

    def test_parse_tab_info(self):
        self.assertEqual(
            edge._parse_tab_info(
                "tab=1A2B mode=reuse https://game.maj-soul.com/1/?paipu=x\n"),
            ("1A2B", True),
        )
        self.assertEqual(
            edge._parse_tab_info("msgs=9\ntab=1A2B mode=new about:blank\n"),
            ("1A2B", False),
        )
        # 旧版脚本没有 mode=，总是新建 tab，应按新建处理。
        self.assertEqual(edge._parse_tab_info("tab=1A2B about:blank\n"), ("1A2B", False))
        self.assertEqual(edge._parse_tab_info("no tab line"), (None, False))

    def test_win_ws3_prefers_existing_game_tab(self):
        src = (Path(edge.HERE) / "win_ws3.ps1").read_text(encoding="utf-8")
        self.assertIn("type -eq 'page'", src)
        self.assertIn("game.maj-soul.com", src)
        self.assertLess(src.index("/json/list"), src.index("/json/new"))
        self.assertIn("mode=", src)
        self.assertIn("[switch]$NewTab", src)

    def test_capture_frames_reports_reuse_and_new(self):
        good = make_frame()
        for mode, expect_reused in (("reuse", True), ("new", False)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                fp = Path(td) / "frames.json"
                fp.write_text(
                    json.dumps([{"len": len(good), "data": good}]), encoding="utf-8")
                stdout = (
                    f"tab=ABC123 mode={mode} https://game.maj-soul.com/1/?paipu={UUID1}\n"
                    "msgs=10 frames=1 out=x\n"
                )
                r = {"rc": 0, "stdout": stdout, "stderr": "", "timed_out": False}
                state = {}
                with mock.patch.object(edge, "_run_ps", return_value=r):
                    frames, tid = edge.capture_frames(
                        "powershell.exe", "win_ws3.ps1", 9222,
                        f"https://game.maj-soul.com/1/?paipu={UUID1}", 5,
                        r"C:\Temp\frames.json", str(fp), state)
                self.assertEqual(tid, "ABC123")
                self.assertEqual(state.get("tab_id"), "ABC123")
                self.assertIs(state.get("tab_reused"), expect_reused)
                self.assertEqual(len(frames), 1)

    def test_capture_frames_timeout_keeps_reuse_state(self):
        r = {
            "rc": None,
            "stdout": "tab=ABC123 mode=reuse https://game.maj-soul.com/1/\n",
            "stderr": "",
            "timed_out": True,
        }
        state = {}
        with mock.patch.object(edge, "_run_ps", return_value=r):
            with self.assertRaises(edge.FetchError) as cm:
                edge.capture_frames(
                    "powershell.exe", "win_ws3.ps1", 9222, "u", 5,
                    "x", "/nonexistent/frames.json", state)
        self.assertEqual(cm.exception.stage, "CAPTURE")
        self.assertEqual(cm.exception.code, 4)
        self.assertEqual(state.get("tab_id"), "ABC123")
        self.assertTrue(state.get("tab_reused"))
        self.assertIn("不会关闭", str(cm.exception))

    def _run_capture_main(self, reused: bool):
        good = make_frame()

        def fake_capture(ps_exe, ws_ps1, port, url, seconds, fw, fsl, state=None):
            if state is not None:
                state["tab_id"] = "ABC123"
                state["tab_reused"] = reused
            return [{"len": len(good), "data": good}], "ABC123"

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / f"{UUID1}.json"
            with mock.patch.object(edge, "ensure_ps1"), \
                    mock.patch.object(edge, "check_edge_profile", return_value=[{"pid": 1}]), \
                    mock.patch.object(edge, "verify_edge_process", return_value=1), \
                    mock.patch.object(edge, "check_account", return_value={}), \
                    mock.patch.object(edge, "verify_account", return_value="121709"), \
                    mock.patch.object(edge, "capture_frames", side_effect=fake_capture), \
                    mock.patch.object(edge, "close_tab") as close:
                rc = edge.main([UUID1, "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.is_file())
            return close

    def test_main_does_not_close_reused_tab(self):
        close = self._run_capture_main(reused=True)
        close.assert_not_called()

    def test_main_closes_new_tab(self):
        close = self._run_capture_main(reused=False)
        close.assert_called_once()
        self.assertEqual(close.call_args.args[-1], "ABC123")

    def test_offline_main_writes_600(self):
        good = make_frame()
        with tempfile.TemporaryDirectory() as td:
            frames = Path(td) / "frames.json"
            frames.write_text(json.dumps([{"len": len(good), "data": good}]), encoding="utf-8")
            out = Path(td) / "paipu" / f"{UUID1}.json"
            rc = edge.main([URL1, "--frames-json", str(frames), "--out", str(out)])
            self.assertEqual(rc, 0)
            d = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(d["head"]["uuid"], UUID1)
            self.assertEqual(oct(stat.S_IMODE(os.stat(out).st_mode)), "0o600")

    def test_main_rejects_bad_input(self):
        with self.assertRaises(edge.FetchError) as cm:
            edge.main(["bad"])
        self.assertEqual(cm.exception.code, 6)


if __name__ == "__main__":
    unittest.main()
