"""live_watch 的跨局/结果画面复位：连续 N 帧非桌后 Tracker+LiveModel 复位。"""
from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools.advisor import live_watch

HAND = sorted(["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
               "1p", "2p", "3p", "4p", "E"])


def _state():
    return {
        "bakaze": "E", "jikaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "scores": [25000] * 4, "hand": list(HAND), "melds": [[], [], [], []],
        "rivers": [[], [], [], []], "dora": ["S"], "riichi": [False] * 4,
        "last_discard": None, "last_discard_seat": None,
        "last_tsumo": None, "hand_drawn": None, "phase": 0,
    }


def _table_result():
    return {"table": True, "hand": list(HAND),
            "melds": {"self": [], "right": [], "top": [], "left": []},
            "rivers": {"self": [], "right": [], "top": [], "left": []}}


class TestLiveWatchReset(unittest.TestCase):
    def _run(self, markers):
        tracker_instances = []
        reset_calls = []

        class FakeTracker:
            def __init__(self, *args, **kwargs):
                tracker_instances.append(self)
                self.last_result = {"table": False}
                self.state = None
                self.last_discard_ts = None

            def update(self, arr):
                if int(arr[0]) == 1:
                    self.last_result = _table_result()
                    self.state = _state()
                else:
                    self.last_result = {"table": False}
                    self.state = None
                return self.state

        class FakeModel:
            def __init__(self):
                self.error = None
                self.warnings = []
                self.ready = True

            def reset(self):
                reset_calls.append(1)

            def sync(self, st):
                return True

            def encode(self):
                return None, [0] * 46

        fake_suggest = mock.Mock()
        fake_suggest.suggest_obs.return_value = {"top": [["1m", 0.9]], "special": []}
        fake_suggest.load_session.return_value = object()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_advice.json"
            idx = itertools.count(1)
            frames = [(Path(tmp) / f"f{i}.jpg", i, "frame") for i in range(len(markers))]

            def next_frame(_win_dir):
                try:
                    return frames[next(idx) - 1]
                except IndexError:
                    raise KeyboardInterrupt()

            values = iter([np.array([m]) for m in markers])
            with mock.patch.object(live_watch, "Tracker", FakeTracker), \
                    mock.patch.object(live_watch, "LiveModel", FakeModel), \
                    mock.patch.object(live_watch, "suggest", fake_suggest), \
                    mock.patch.object(live_watch, "latest_frame", side_effect=next_frame), \
                    mock.patch.object(live_watch.Image, "open"), \
                    mock.patch.object(live_watch.L, "norm_image",
                                      side_effect=lambda _x: next(values)), \
                    mock.patch("builtins.print"):
                with self.assertRaises(KeyboardInterrupt):
                    live_watch.main(["--win-dir", tmp, "--out", str(out),
                                     "--interval", "0.01"])
            payload = json.loads(out.read_text(encoding="utf-8"))
            return payload, tracker_instances, reset_calls, fake_suggest

    def test_consecutive_nontable_resets_once(self):
        payload, instances, resets, suggest = self._run([1, 0, 0, 0, 1])
        self.assertEqual(len(instances), 2)      # 初始 + 复位一次，之后非桌帧不重复重建
        self.assertEqual(len(resets), 1)
        self.assertEqual(payload["status"], "advice")
        self.assertEqual(payload["top"], [["1m", 0.9]])
        self.assertEqual(suggest.suggest_obs.call_count, 2)

    def test_single_nontable_flicker_does_not_reset(self):
        payload, instances, resets, suggest = self._run([1, 0, 1])
        self.assertEqual(len(instances), 1)
        self.assertEqual(len(resets), 0)
        self.assertEqual(payload["status"], "advice")


if __name__ == "__main__":
    unittest.main()
