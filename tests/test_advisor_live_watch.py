"""live_watch 自己立直后暂停建议的离线测试（不依赖 Tk/录制器/真实模型）。"""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tools.advisor import live_watch


def _state(riichi):
    hand = sorted(["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                   "1p", "2p", "3p", "4p", "E"])
    return {
        "bakaze": "E", "jikaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "scores": [25000] * 4, "hand": hand, "melds": [[], [], [], []],
        "rivers": [[], [], [], []], "dora": ["S"], "riichi": list(riichi),
        "last_discard": None, "last_discard_seat": None,
        "last_tsumo": None, "hand_drawn": None, "phase": 0,
    }


def _result():
    return {
        "table": True,
        "hand": _state([False] * 4)["hand"],
        "melds": {"self": [], "right": [], "top": [], "left": []},
        "rivers": {"self": [], "right": [], "top": [], "left": []},
        "dora_indicators": [], "scores": None, "hand_confidence": 0.9,
        "round": {"bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
                  "wall_left": 70, "jikaze": "E"},
    }


class TestLiveWatchRiichiPause(unittest.TestCase):
    def _run(self, riichi, ready=True, error=None, state=None, result=None,
             suggest_obs=None):
        state = state or _state(riichi)
        result = result or _result()

        class FakeTracker:
            def __init__(self, *args, **kwargs):
                self.last_result = result
                self.state = state
                self.last_discard_ts = None

            def update(self, arr):
                return state

        class FakeModel:
            def __init__(self):
                self.error = error
                self.warnings = []
                self.ready = ready

            def sync(self, st):
                return self.error is None and ready

            def encode(self):
                return None, [0] * 46

            def encode_with(self, extra_events):
                return None, [0] * 46

        fake_suggest = mock.Mock()
        fake_suggest.suggest_obs.return_value = {"top": [["1m", 0.9]], "special": []}
        fake_suggest.load_session.return_value = object()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_advice.json"
            argv = ["--image", str(Path(tmp) / "f1.jpg"), "--out", str(out)]
            with mock.patch.object(live_watch, "Tracker", FakeTracker), \
                    mock.patch.object(live_watch, "LiveModel", FakeModel), \
                    mock.patch.object(live_watch, "suggest", fake_suggest), \
                    mock.patch.object(live_watch.Image, "open"), \
                    mock.patch.object(live_watch.L, "norm_image", return_value=None), \
                    mock.patch("builtins.print"):
                live_watch.main(argv)
            payload = json.loads(out.read_text(encoding="utf-8"))
            return payload, fake_suggest

    def test_self_riichi_still_gives_advice(self):
        # 立直后仍需显示该打的牌（立直后 libriichi 的 mask 只允许摸切/暗杠）。
        payload, fake_suggest = self._run([True, False, False, False])
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        fake_suggest.suggest_obs.assert_called_once()

    def test_riichi_recommendation_shows_declaration_discard(self):
        state = _state([False] * 4)
        result = _result()
        calls = {"n": 0}

        class FakeTracker:
            def __init__(self, *args, **kwargs):
                self.last_result = result
                self.state = state
                self.last_discard_ts = None

            def update(self, arr):
                return state

        class FakeModel:
            def __init__(self):
                self.error = None
                self.warnings = []
                self.ready = True
                self.me = 0
                self.version = 4

            def sync(self, st):
                return True

            def encode(self):
                return None, [0] * 46

            def encode_with(self, extra_events):
                assert extra_events == [{"type": "reach", "actor": 0}]
                return None, [0] * 46

        def suggest_obs(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"top": [], "special": [["立直", 0.5]]}
            return {"top": [["5m", 0.3]], "special": []}

        fake_suggest = mock.Mock()
        fake_suggest.suggest_obs.side_effect = suggest_obs
        fake_suggest.load_session.return_value = object()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_advice.json"
            argv = ["--image", str(Path(tmp) / "f1.jpg"), "--out", str(out)]
            with mock.patch.object(live_watch, "Tracker", FakeTracker), \
                    mock.patch.object(live_watch, "LiveModel", FakeModel), \
                    mock.patch.object(live_watch, "suggest", fake_suggest), \
                    mock.patch.object(live_watch.Image, "open"), \
                    mock.patch.object(live_watch.L, "norm_image", return_value=None), \
                    mock.patch("builtins.print"):
                live_watch.main(argv)
            payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["立直", 0.5]])
        self.assertEqual(payload["riichi_discard"], ["5m", 0.3])
        self.assertEqual(payload["extra"], "立直宣言: 打 5m")
        self.assertEqual(calls["n"], 2)

    def test_opponent_riichi_still_gives_advice(self):
        payload, fake_suggest = self._run([False, True, False, False])
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        fake_suggest.suggest_obs.assert_called_once()

    def test_sync_failure_hides_stale_advice(self):
        payload, fake_suggest = self._run(
            [False] * 4, error="RuntimeError: on event Kakan { actor: 2, pai: 8m }")
        self.assertEqual(payload["status"], "waiting")
        self.assertEqual(payload["top"], [])
        self.assertEqual(payload["special"], [])
        self.assertEqual(payload["legal_calls"], [])
        self.assertIn("model out of sync", payload["extra"])
        self.assertTrue(any("model sync" in w for w in payload["warnings"]))
        fake_suggest.suggest_obs.assert_not_called()

    def test_sync_failure_in_call_window_hides_stale_advice(self):
        state = _state([False] * 4)
        state["hand"] = state["hand"][:-1]
        result = _result()
        result["hand"] = list(state["hand"])
        state["last_discard"] = "7m"
        state["last_discard_seat"] = 2
        payload, fake_suggest = self._run(
            [False] * 4, error="RuntimeError: on event Kakan", state=state, result=result)
        self.assertEqual(payload["status"], "waiting")
        self.assertEqual(payload["top"], [])
        self.assertEqual(payload["special"], [])
        self.assertEqual(payload["legal_calls"], [])
        self.assertIn("model out of sync", payload["extra"])
        fake_suggest.suggest_obs.assert_not_called()

    def test_call_window_tolerates_short_hand_ocr(self):
        # 对手弃牌时手牌 OCR 偶尔少认 1 张（12/13）；state 仍为 13 张时
        # 不能直接落到 hand+meld=12 的 waiting，否则漏掉吃/碰窗口。
        state = _state([False] * 4)
        state["hand"] = sorted(["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                                "1p", "2p", "3p", "4p"])
        state["rivers"] = [[], [], [], ["5m"]]
        state["last_discard"] = "5m"
        state["last_discard_seat"] = 3
        result = _result()
        result["hand"] = list(state["hand"])[:-1]     # OCR 少一张 = 12
        result["rivers"] = {"self": [], "right": [], "top": [], "left": ["5m"]}

        class FakeTracker:
            def __init__(self, *args, **kwargs):
                self.last_result = result
                self.state = state
                self.last_discard_ts = time.time()

            def update(self, arr):
                return state

        class FakeModel:
            def __init__(self):
                self.error = None
                self.warnings = []
                self.ready = True

            def sync(self, st):
                return True

            def encode(self):
                mask = [0] * 46
                mask[38] = 1
                return None, mask

        fake_suggest = mock.Mock()
        fake_suggest.suggest_obs.return_value = {
            "top": [], "special": [["吃", 0.2], ["过", 0.1]]}
        fake_suggest.load_session.return_value = object()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_advice.json"
            argv = ["--image", str(Path(tmp) / "f1.jpg"), "--out", str(out)]
            with mock.patch.object(live_watch, "Tracker", FakeTracker), \
                    mock.patch.object(live_watch, "LiveModel", FakeModel), \
                    mock.patch.object(live_watch, "suggest", fake_suggest), \
                    mock.patch.object(live_watch.Image, "open"), \
                    mock.patch.object(live_watch.L, "norm_image", return_value=None), \
                    mock.patch("builtins.print"):
                live_watch.main(argv)
            payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "call")
        self.assertEqual(payload["legal_calls"], ["吃"])
        self.assertEqual(payload["special"], [["吃", 0.2]])
        fake_suggest.suggest_obs.assert_called_once()

    def test_startup_not_ready_is_waiting_not_error(self):
        # 起手 14 张但 dora 指示牌还没识别全（Group A）：应显示 waiting，不是 error。
        payload, fake_suggest = self._run([False] * 4, ready=False)
        self.assertEqual(payload["status"], "waiting")
        self.assertEqual(payload["top"], [])
        self.assertIn("model not ready yet", payload["extra"])
        fake_suggest.suggest_obs.assert_not_called()

    def test_advice_recovers_after_next_sync_succeeds(self):
        import itertools
        state = _state([False] * 4)
        result = _result()

        class FakeTracker:
            def __init__(self, *args, **kwargs):
                self.last_result = result
                self.state = state
                self.last_discard_ts = None

            def update(self, arr):
                return state

        class FlakyModel:
            def __init__(self):
                self.error = None
                self.warnings = []
                self.ready = True
                self.calls = 0

            def sync(self, st):
                self.calls += 1
                if self.calls == 1:
                    self.error = "RuntimeError: bad frame"
                    return False
                self.error = None
                return True

            def encode(self):
                return None, [0] * 46

        fake_suggest = mock.Mock()
        fake_suggest.suggest_obs.return_value = {"top": [["1m", 0.9]], "special": []}
        fake_suggest.load_session.return_value = object()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_advice.json"
            f1 = Path(tmp) / "f1.jpg"
            f2 = Path(tmp) / "f2.jpg"
            argv = ["--win-dir", tmp, "--out", str(out), "--interval", "0.05"]
            frames = itertools.chain(
                [(f1, 1, "frame"), (f2, 2, "frame")],
                itertools.repeat(KeyboardInterrupt()))
            def next_frame(_win_dir):
                item = next(frames)
                if isinstance(item, BaseException):
                    raise item
                return item
            with mock.patch.object(live_watch, "Tracker", FakeTracker), \
                    mock.patch.object(live_watch, "LiveModel", FlakyModel), \
                    mock.patch.object(live_watch, "suggest", fake_suggest), \
                    mock.patch.object(live_watch, "latest_frame", side_effect=next_frame), \
                    mock.patch.object(live_watch.Image, "open"), \
                    mock.patch.object(live_watch.L, "norm_image", return_value=None), \
                    mock.patch("builtins.print"):
                with self.assertRaises(KeyboardInterrupt):
                    live_watch.main(argv)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "advice")
            self.assertEqual(payload["top"], [["1m", 0.9]])
            fake_suggest.suggest_obs.assert_called_once()



class TestLiveWatchJsonlTiming(unittest.TestCase):
    def _run(self, ready=True, keep_timing=True):
        state = _state([False] * 4)
        result = _result()

        class FakeTracker:
            def __init__(self, *args, **kwargs):
                self.last_result = result
                self.state = state
                self.last_discard_ts = None

            def update(self, arr):
                return state

        class FakeModel:
            def __init__(self):
                self.error = None
                self.warnings = []
                self.ready = ready

            def sync(self, st):
                return ready

            def encode(self):
                return None, [0] * 46

        fake_suggest = mock.Mock()
        fake_suggest.suggest_obs.return_value = {"top": [["1m", 0.9]], "special": []}
        fake_suggest.load_session.return_value = object()
        clock = (mock.DEFAULT if keep_timing else
                 mock.Mock(side_effect=RuntimeError("clock unavailable")))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_advice.json"
            log = Path(tmp) / "advice.jsonl"
            argv = ["--image", str(Path(tmp) / "f1.jpg"), "--out", str(out),
                    "--jsonl", str(log)]
            with mock.patch.object(live_watch, "Tracker", FakeTracker), \
                    mock.patch.object(live_watch, "LiveModel", FakeModel), \
                    mock.patch.object(live_watch, "suggest", fake_suggest), \
                    mock.patch.object(live_watch.Image, "open"), \
                    mock.patch.object(live_watch.L, "norm_image", return_value=None), \
                    mock.patch("builtins.print"):
                if keep_timing:
                    live_watch.main(argv)
                else:
                    with mock.patch.object(live_watch.time, "perf_counter",
                                           side_effect=RuntimeError("clock unavailable")):
                        live_watch.main(argv)
            payload = json.loads(out.read_text(encoding="utf-8"))
            rows = [json.loads(x) for x in
                    log.read_text(encoding="utf-8").splitlines() if x.strip()]
            return payload, rows, clock

    def test_decision_and_non_decision_rows_have_timing(self):
        payload, rows, _ = self._run(ready=True)
        self.assertEqual(payload["status"], "advice")
        self.assertNotIn("timing", payload)
        t = rows[0]["timing"]
        for key in ("ocr_ms", "lm_ms", "onnx_ms", "total_ms"):
            self.assertIn(key, t)
            self.assertGreaterEqual(t[key], 0.0)
        # 没有 MIAI 阶段时不伪造 0
        self.assertNotIn("miai_sync_ms", t)
        self.assertNotIn("miai_adv_ms", t)

        payload, rows, _ = self._run(ready=False)
        self.assertEqual(payload["status"], "waiting")
        self.assertNotIn("timing", payload)
        t = rows[0]["timing"]
        for key in ("ocr_ms", "lm_ms", "total_ms"):
            self.assertIn(key, t)
            self.assertGreaterEqual(t[key], 0.0)
        self.assertNotIn("onnx_ms", t)
        self.assertNotIn("miai_sync_ms", t)

    def test_timing_exception_does_not_break_advice_or_log(self):
        payload, rows, _ = self._run(ready=True, keep_timing=False)
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "advice")
        self.assertEqual(rows[0].get("timing"), {})


if __name__ == "__main__":
    unittest.main()
