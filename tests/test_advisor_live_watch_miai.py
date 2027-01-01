"""live_watch MIAI 接入（--engine shadow/miai）与 fallback 的离线测试。

不加载 libmikiri/权重、不打开图片、不启动录制：Tracker/LiveModel/suggest 与
MiaiEngine 都是假的，只验证「显示路径 + 日志对比 + 失败 fallback」。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.advisor import live_watch


def _state():
    hand = sorted(["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                   "1p", "2p", "3p", "4p", "E"])
    return {
        "bakaze": "E", "jikaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "scores": [25000] * 4, "hand": hand, "melds": [[], [], [], []],
        "rivers": [[], [], [], []], "dora": ["S"], "riichi": [False] * 4,
        "last_discard": None, "last_discard_seat": None,
        "last_tsumo": None, "hand_drawn": None, "phase": 0,
    }


def _result():
    return {
        "table": True,
        "hand": _state()["hand"],
        "melds": {"self": [], "right": [], "top": [], "left": []},
        "rivers": {"self": [], "right": [], "top": [], "left": []},
        "dora_indicators": [], "scores": None, "hand_confidence": 0.9,
        "round": {"bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
                  "wall_left": 70, "jikaze": "E"},
    }


class _FakeMiai:
    def __init__(self, advice=None, error=None, sync_error=None):
        self._advice = advice
        self._error = error
        self._sync_error = sync_error
        self.advice_calls = 0

    def sync(self, events):
        if self._sync_error:
            raise self._sync_error
        return {"ok": True, "sync_ms": 0.5, "fed": len(events), "events": len(events),
                "pending": False, "disabled": False, "fallback": None}

    def advice(self, mask, top_n=5):
        self.advice_calls += 1
        if self._error:
            raise self._error
        return self._advice

    def reset(self, clear_disabled=True):
        pass


class TestChooseAdvice(unittest.TestCase):
    def setUp(self):
        self.suggest = mock.Mock()
        self.suggest.suggest_obs.return_value = {
            "top": [["1m", 0.9], ["2m", 0.1]], "special": [["过", 0.5]]}
        self.miai_adv = {
            "top": [["2m", 0.8], ["1m", 0.2]], "special": [["过", 0.7]],
            "reply_name": "2m", "chosen_action": 1}

    def test_onnx_mode_never_calls_miai(self):
        miai = _FakeMiai(self.miai_adv)
        with mock.patch.object(live_watch, "suggest", self.suggest):
            adv, comp, used = live_watch.choose_advice(
                miai, "onnx", object(), None, [0] * 46, True)
        self.assertEqual(used, "onnx")
        self.assertIsNone(comp)
        self.assertEqual(adv["top"][0][0], "1m")
        self.assertEqual(miai.advice_calls, 0)
        self.suggest.suggest_obs.assert_called_once()

    def test_shadow_displays_onnx_and_logs_miai_diff(self):
        miai = _FakeMiai(self.miai_adv)
        with mock.patch.object(live_watch, "suggest", self.suggest):
            adv, comp, used = live_watch.choose_advice(
                miai, "shadow", object(), None, [0] * 46, True,
                {"sync_ms": 1.25, "fed": 4, "pending": False})
        self.assertEqual(used, "onnx")
        self.assertEqual(adv["top"][0][0], "1m")
        self.assertTrue(comp["available"])
        self.assertEqual(comp["used"], "onnx")
        self.assertFalse(comp["agree"])
        self.assertEqual(comp["top1"], ["2m", 0.8])
        self.assertEqual(comp["onnx_top1"], ["1m", 0.9])
        self.assertEqual(comp["top"][0], ["2m", 0.8])
        self.assertEqual(comp["special"][0], ["过", 0.7])
        self.assertEqual(comp["confidence"], 0.8)
        self.assertEqual(comp["fed"], 4)
        self.assertEqual(comp["sync_ms"], 1.25)

    def test_miai_mode_uses_miai_without_onnx(self):
        miai = _FakeMiai(self.miai_adv)
        with mock.patch.object(live_watch, "suggest", self.suggest):
            adv, comp, used = live_watch.choose_advice(
                miai, "miai", object(), None, [0] * 46, True)
        self.assertEqual(used, "miai")
        self.assertEqual(adv["top"][0][0], "2m")
        self.assertEqual(comp["used"], "miai")
        self.assertEqual(comp["onnx_top1"], None)
        self.suggest.suggest_obs.assert_not_called()

    def test_miai_unavailable_falls_back_to_onnx(self):
        miai = _FakeMiai(None)
        with mock.patch.object(live_watch, "suggest", self.suggest):
            adv, comp, used = live_watch.choose_advice(
                miai, "miai", object(), None, [0] * 46, True)
        self.assertEqual(used, "onnx")
        self.assertEqual(adv["top"][0][0], "1m")
        self.assertFalse(comp["available"])
        self.assertEqual(comp["used"], "onnx")
        self.assertEqual(comp["onnx_top1"], ["1m", 0.9])
        self.assertEqual(comp["fallback"], "miai_unavailable")
        self.suggest.suggest_obs.assert_called_once()

    def test_miai_exception_falls_back_to_onnx(self):
        miai = _FakeMiai(self.miai_adv, error=RuntimeError("boom"))
        with mock.patch.object(live_watch, "suggest", self.suggest):
            adv, comp, used = live_watch.choose_advice(
                miai, "miai", object(), None, [0] * 46, True)
        self.assertEqual(used, "onnx")
        self.assertEqual(adv["top"][0][0], "1m")
        self.assertIn("miai_error: RuntimeError: boom", comp["fallback"])
        self.suggest.suggest_obs.assert_called_once()

    def test_shadow_miai_exception_still_returns_onnx(self):
        miai = _FakeMiai(self.miai_adv, error=RuntimeError("boom"))
        with mock.patch.object(live_watch, "suggest", self.suggest):
            adv, comp, used = live_watch.choose_advice(
                miai, "shadow", object(), None, [0] * 46, True)
        self.assertEqual(used, "onnx")
        self.assertEqual(adv["top"][0][0], "1m")
        self.assertFalse(comp["available"])
        self.assertIn("miai_error", comp["fallback"])


class TestMainEngineModes(unittest.TestCase):
    def _run(self, engine, miai=None, init_error=None):
        state = _state()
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
                self.ready = True
                self.events = [{"type": "start_kyoku"}]

            def sync(self, st):
                return True

            def encode(self):
                return None, [0] * 46

        fake_suggest = mock.Mock()
        fake_suggest.suggest_obs.return_value = {
            "top": [["1m", 0.9]], "special": []}
        fake_suggest.load_session.return_value = object()
        engine_cls = mock.Mock(return_value=miai)
        if init_error is not None:
            engine_cls.side_effect = init_error
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_advice.json"
            log = Path(tmp) / "advice.jsonl"
            argv = ["--image", str(Path(tmp) / "f1.jpg"), "--out", str(out),
                    "--jsonl", str(log), "--engine", engine]
            with mock.patch.object(live_watch, "Tracker", FakeTracker), \
                    mock.patch.object(live_watch, "LiveModel", FakeModel), \
                    mock.patch.object(live_watch, "suggest", fake_suggest), \
                    mock.patch("tools.advisor.miai_engine.MiaiEngine", engine_cls), \
                    mock.patch.object(live_watch.Image, "open"), \
                    mock.patch.object(live_watch.L, "norm_image", return_value=None), \
                    mock.patch("builtins.print"):
                live_watch.main(argv)
            payload = json.loads(out.read_text(encoding="utf-8"))
            rows = [json.loads(x) for x in
                    log.read_text(encoding="utf-8").splitlines() if x.strip()]
            return payload, rows, fake_suggest, engine_cls

    def test_shadow_main_keeps_onnx_display_and_writes_compare_log(self):
        miai = _FakeMiai({"top": [["2m", 0.8]], "special": [],
                          "reply_name": "2m", "chosen_action": 1})
        payload, rows, fake_suggest, engine_cls = self._run("shadow", miai)
        engine_cls.assert_called_once()
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["engine"], "shadow")
        self.assertTrue(rows[0]["miai"]["available"])
        self.assertEqual(rows[0]["miai"]["top1"], ["2m", 0.8])
        self.assertEqual(rows[0]["miai"]["onnx_top1"], ["1m", 0.9])
        self.assertEqual(rows[0]["miai"]["used"], "onnx")
        fake_suggest.suggest_obs.assert_called_once()
        # shadow 决策行带完整 timing；live_advice.json 内容不多任何字段
        t = rows[0]["timing"]
        for key in ("ocr_ms", "lm_ms", "miai_sync_ms", "onnx_ms",
                    "miai_adv_ms", "total_ms"):
            self.assertIn(key, t)
            self.assertGreaterEqual(t[key], 0.0)
        self.assertNotIn("timing", payload)

    def test_onnx_main_writes_timing_without_miai(self):
        payload, rows, fake_suggest, engine_cls = self._run("onnx")
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        self.assertNotIn("timing", payload)
        self.assertNotIn("engine", rows[0])
        self.assertNotIn("miai", rows[0])
        t = rows[0]["timing"]
        for key in ("ocr_ms", "lm_ms", "onnx_ms", "total_ms"):
            self.assertIn(key, t)
            self.assertGreaterEqual(t[key], 0.0)
        # 没有 MIAI 阶段时不写 miai_sync_ms / miai_adv_ms
        self.assertNotIn("miai_sync_ms", t)
        self.assertNotIn("miai_adv_ms", t)
        engine_cls.assert_not_called()
        fake_suggest.suggest_obs.assert_called_once()

    def test_miai_main_displays_miai_advice(self):
        miai = _FakeMiai({"top": [["2m", 0.8]], "special": [],
                          "reply_name": "2m", "chosen_action": 1})
        payload, rows, fake_suggest, _ = self._run("miai", miai)
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["2m", 0.8]])
        self.assertEqual(rows[0]["miai"]["used"], "miai")
        fake_suggest.suggest_obs.assert_not_called()

    def test_miai_init_failure_keeps_onnx_and_logs_fallback(self):
        payload, rows, fake_suggest, _ = self._run(
            "shadow", init_error=RuntimeError("no libmikiri"))
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        self.assertEqual(rows[0]["engine"], "shadow")
        self.assertEqual(rows[0]["miai"], {"available": False,
                                           "fallback": "init_failed"})
        fake_suggest.suggest_obs.assert_called_once()

    def test_miai_sync_exception_does_not_break_advice(self):
        state = _state()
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
                self.ready = True
                self.events = []

            def sync(self, st):
                return True

            def encode(self):
                return None, [0] * 46

        fake_suggest = mock.Mock()
        fake_suggest.suggest_obs.return_value = {"top": [["1m", 0.9]], "special": []}
        fake_suggest.load_session.return_value = object()
        miai = _FakeMiai({"top": [["2m", 0.8]], "special": []},
                         sync_error=RuntimeError("sync boom"))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_advice.json"
            log = Path(tmp) / "advice.jsonl"
            argv = ["--image", str(Path(tmp) / "f1.jpg"), "--out", str(out),
                    "--jsonl", str(log), "--engine", "shadow"]
            with mock.patch.object(live_watch, "Tracker", FakeTracker), \
                    mock.patch.object(live_watch, "LiveModel", FakeModel), \
                    mock.patch.object(live_watch, "suggest", fake_suggest), \
                    mock.patch("tools.advisor.miai_engine.MiaiEngine", return_value=miai), \
                    mock.patch.object(live_watch.Image, "open"), \
                    mock.patch.object(live_watch.L, "norm_image", return_value=None), \
                    mock.patch("builtins.print"):
                live_watch.main(argv)
            payload = json.loads(out.read_text(encoding="utf-8"))
            row = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        self.assertIn("sync_error", row["miai"]["fallback"])


if __name__ == "__main__":
    unittest.main()


class TestCompareMiaiCands(unittest.TestCase):
    def test_call_window_ignores_discard_top(self):
        from tools.advisor import compare_miai_replay as cmr
        ms = {"top": [["1m", 0.99], ["9s", 0.01]],
              "special": [["碰", 0.4], ["过", 0.6]]}
        call = cmr._miai_cands(ms, False)
        self.assertEqual(call, {"碰": 0.4, "过": 0.6})
        self.assertNotIn("1m", call)
        self.assertIn("1m", cmr._miai_cands(ms, True))
