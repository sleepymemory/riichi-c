"""live_watch 自己立直后暂停建议的离线测试（不依赖 Tk/录制器/真实模型）。"""
from __future__ import annotations

import json
import tempfile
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
    def test_riichi_paused_only_for_self(self):
        self.assertTrue(live_watch.riichi_paused({"riichi": [True, False, False, False]}))
        self.assertFalse(live_watch.riichi_paused({"riichi": [False, True, False, False]}))
        self.assertFalse(live_watch.riichi_paused({}))

    def _run(self, riichi, ready=True):
        state = _state(riichi)

        class FakeTracker:
            def __init__(self, *args, **kwargs):
                self.last_result = _result()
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

    def test_self_riichi_does_not_call_model_for_advice(self):
        payload, fake_suggest = self._run([True, False, False, False])
        self.assertEqual(payload["status"], "riichi")
        self.assertEqual(payload["top"], [])
        self.assertEqual(payload["special"], [])
        self.assertIn("model paused", payload["extra"])
        fake_suggest.suggest_obs.assert_not_called()

    def test_opponent_riichi_still_gives_advice(self):
        payload, fake_suggest = self._run([False, True, False, False])
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        fake_suggest.suggest_obs.assert_called_once()


if __name__ == "__main__":
    unittest.main()
