"""compare_miai_live 的合成行单测（不依赖录制帧/真实牌谱）。"""
from __future__ import annotations

import unittest
from unittest import mock

from tools.advisor import compare_miai_live as cml


def row(ts, status="advice", session="s1", timing=None, miai=None, frame=None, **extra):
    raw = {"frame_ms": int(round(ts * 1000)), "status": status, "session": session,
           "frame": frame or f"f{int(round(ts * 1000))}.jpg"}
    if timing is not None:
        raw["timing"] = timing
    if miai is not None:
        raw["miai"] = miai
    raw.update(extra)
    return {"frame_ms": raw["frame_ms"], "frame_ts": ts,
            "frame": raw["frame"], "status": status, "raw": raw,
            "miai": miai, "top": [], "special": [], "action": None}


class TestSelectRows(unittest.TestCase):
    def test_session_and_time_window(self):
        rows = [row(10, session="A"), row(20, session="A"),
                row(30, session="B"), row(40, session="A")]
        got = cml.select_rows(rows, session="A", t_min=15, t_max=35)
        self.assertEqual([r["frame_ts"] for r in got], [20])
        self.assertEqual(len(cml.select_rows(rows, session="A")), 3)
        self.assertEqual(len(cml.select_rows(rows, t_min=25, t_max=45)), 2)


class TestLatency(unittest.TestCase):
    def test_timing_and_miai_block_fallback(self):
        rows = [
            row(1, timing={"ocr_ms": 100, "lm_ms": 1, "miai_sync_ms": 2,
                           "onnx_ms": 3, "miai_adv_ms": 0.5, "total_ms": 110}),
            row(2, status="call", miai={"sync_ms": 4.0, "advice_ms": 0.7}),
            row(3, miai={"sync_ms": 6.0, "advice_ms": 0.2, "fallback": "miai_unavailable"}),
            row(4, status="waiting", timing={"ocr_ms": 500, "total_ms": 600}),
        ]
        lat = cml.latency_from_rows(rows)
        self.assertEqual(lat["decision_rows"], 3)
        self.assertEqual(lat["timing_rows"], 1)
        self.assertEqual(lat["ocr_ms"], {"n": 1, "mean": 100.0, "p50": 100.0,
                                         "p95": 100.0, "p99": 100.0, "max": 100.0})
        self.assertEqual(lat["miai_sync_ms"]["n"], 3)
        self.assertEqual(lat["miai_sync_ms"]["p50"], 4.0)
        self.assertEqual(lat["miai_adv_ms"]["n"], 3)
        self.assertEqual(lat["miai_adv_ms"]["p50"], 0.5)
        self.assertEqual(lat["onnx_ms"]["p50"], 3.0)
        self.assertEqual(lat["total_ms"]["p50"], 110.0)
        self.assertEqual(lat["non_ocr_ms"]["p50"], 10.0)
        self.assertEqual(lat["non_ocr_ms"]["n"], 1)

    def test_missing_timing_is_not_zero(self):
        rows = [row(1, status="waiting")]
        lat = cml.latency_from_rows(rows)
        self.assertEqual(lat["decision_rows"], 0)
        self.assertEqual(lat["ocr_ms"], {"n": 0})
        self.assertEqual(lat["non_ocr_ms"], {"n": 0})

    def test_timing_takes_priority_over_miai_block(self):
        rows = [
            row(1, timing={"ocr_ms": 120, "lm_ms": 1.5, "miai_sync_ms": 2.0,
                           "onnx_ms": 4.0, "miai_adv_ms": 0.3, "total_ms": 130},
                miai={"sync_ms": 99.0, "advice_ms": 9.0,
                      "fallback": "miai_unavailable"}),
            row(2, status="call",
                timing={"ocr_ms": 80, "lm_ms": 1.0, "miai_sync_ms": 1.0,
                        "onnx_ms": 3.0, "miai_adv_ms": 0.1, "total_ms": 90},
                miai={"sync_ms": 88.0, "advice_ms": 8.0}),
        ]
        lat = cml.latency_from_rows(rows)
        self.assertEqual(lat["timing_rows"], 2)
        self.assertEqual(lat["miai_sync_ms"]["n"], 2)
        self.assertEqual(lat["miai_sync_ms"]["mean"], 1.5)
        self.assertEqual(lat["miai_sync_ms"]["max"], 2.0)
        self.assertEqual(lat["miai_adv_ms"]["mean"], 0.2)
        self.assertEqual(lat["miai_adv_ms"]["max"], 0.3)
        self.assertEqual(lat["onnx_ms"]["n"], 2)
        self.assertEqual(lat["onnx_ms"]["p50"], 3.0)
        self.assertEqual(lat["non_ocr_ms"]["n"], 2)
        self.assertEqual(lat["non_ocr_ms"]["p50"], 10.0)

    def test_partial_timing_falls_back_only_for_missing_keys(self):
        rows = [row(1, timing={"ocr_ms": 100, "total_ms": 110},
                    miai={"sync_ms": 4.0, "advice_ms": 0.6})]
        lat = cml.latency_from_rows(rows)
        self.assertEqual(lat["ocr_ms"]["p50"], 100.0)
        self.assertEqual(lat["non_ocr_ms"]["p50"], 10.0)
        # timing 里没有 sync/advice 时继续回退 miai 块，而不是丢成 0
        self.assertEqual(lat["miai_sync_ms"]["p50"], 4.0)
        self.assertEqual(lat["miai_adv_ms"]["p50"], 0.6)
        self.assertEqual(lat["onnx_ms"], {"n": 0})


class TestClassifyErrors(unittest.TestCase):
    def test_categories(self):
        rows = [
            row(1, miai={"fallback": "error"}),
            row(2, status="waiting", miai={"fallback": "sync_error: TimeoutError: x"}),
            row(3, miai={"fallback": "disabled", "disabled": True}),
            row(4, miai={"fallback": "miai_error: RuntimeError: x"}),
            row(5, miai={"fallback": "init_failed"}),
            row(6, miai={"fallback": "miai_unavailable"}),
            row(7, status="error"),
            row(8, miai={"fallback": "weird: x"}),
            row(9, miai={"pending": True}),
            row(10, status="error", miai={"fallback": "miai_error: E"}),
        ]
        ec = cml.classify_errors(rows)
        self.assertEqual(ec["sync_errors"], 2)
        self.assertEqual(ec["disabled"], 1)
        self.assertEqual(ec["miai_advice_errors"], 2)
        self.assertEqual(ec["init_failed"], 1)
        self.assertEqual(ec["status_errors"], 2)
        self.assertEqual(ec["other_fallback"], 1)
        self.assertEqual(ec["pending_rows"], 1)
        # miai_error rows 4/10 + status error row 7 + other fallback row 8 = 4
        self.assertEqual(ec["unexpected"], 4)
        self.assertEqual(ec["fallback_reasons"], {
            "error": 1, "sync_error": 1, "disabled": 1, "miai_error": 2,
            "init_failed": 1, "miai_unavailable": 1, "weird": 1})


class FakePaipu:
    def __init__(self, decisions):
        self.decisions = decisions

    def result(self):
        return {"decisions": self.decisions}


def fake_analyze_factory(captured):
    def fake(paipu_path, me, replay_path, raw_dir=None, offset=None, max_gap=2.0,
             summary_path=None, rows=None):
        captured["rows"] = rows
        n = sum(1 for r in (rows or []) if r["status"] in ("advice", "call"))
        return {
            "paipu": str(paipu_path), "me": me, "replay": str(replay_path),
            "offset": 0.0, "max_gap": max_gap,
            "rows": {"n_decision_rows": n, "miai_available": n, "miai_unavailable": 0,
                     "miai_fallback": 0, "agree": n, "diff": 0,
                     "by_status": {"advice": {"n": n, "available": n, "agree": n, "diff": 0}},
                     "fallback_reasons": {}},
            "n_decisions": 2, "n_matched": 1, "n_no_display": 0, "n_no_miai": 0,
            "n_no_candidates": 0, "engine_same_top1": 0, "engine_diff_top1": 0,
            "miai": {"strict": {"top1": 1, "top3": 1, "top5": 1, "rank_dist": {"1": 1}},
                     "lenient": {"top1": 1, "top3": 1, "top5": 1, "rank_dist": {"1": 1}}},
            "onnx": {"strict": {"top1": 1, "top3": 1, "top5": 1, "rank_dist": {"1": 1}},
                     "lenient": {"top1": 1, "top3": 1, "top5": 1, "rank_dist": {"1": 1}}},
            "engine_compare": {"n": 1, "miai_equals_onnx_top1": 1},
            "details": [{"i": 0, "t": 1, "kyoku": 0, "kind": "dahai",
                         "miai_rank": 1, "onnx_rank": 1}],
        }
    return fake


class TestEvaluateAndPool(unittest.TestCase):
    def test_evaluate_filters_rows_and_uses_analyze(self):
        rows = [
            row(50, session="A", timing={"ocr_ms": 100, "total_ms": 105, "miai_sync_ms": 1,
                                         "onnx_ms": 2, "miai_adv_ms": 0.1, "lm_ms": 0}),
            row(250, status="call", session="A"),
            row(500, session="A"),
            row(100, session="B"),
        ]
        captured = {}
        decisions = [{"abs_t": 100.0, "kind": "dahai"},
                     {"abs_t": 200.0, "kind": "pon"}]
        with mock.patch.object(cml.paipu, "load", return_value=FakePaipu(decisions)), \
             mock.patch.object(cml.compare_miai_replay, "analyze",
                               side_effect=fake_analyze_factory(captured)):
            game, game_rows = cml.evaluate_game(
                "live.jsonl", rows, "p.json", 3, session="A", margin=60.0)
        # window = [40, 260] -> t=50 and t=250 (call) are kept
        self.assertEqual([r["frame_ts"] for r in captured["rows"]], [50, 250])
        self.assertEqual([r["frame_ts"] for r in game_rows], [50, 250])
        self.assertEqual(game["frames_total"], 2)
        self.assertEqual(game["rows"]["n_decision_rows"], 2)
        self.assertEqual(game["rates"]["miai_available_rate"], 1.0)
        self.assertEqual(game["by_kyoku"]["0"]["matched"], 1)
        self.assertEqual(game["latency_decision_frames"]["ocr_ms"]["p50"], 100.0)
        self.assertEqual(game["error_counts"]["sync_errors"], 0)

    def test_pooled_counts_and_latency(self):
        rows1 = [row(50, session="A", timing={"ocr_ms": 100, "total_ms": 110,
                                             "miai_sync_ms": 1, "onnx_ms": 2,
                                             "miai_adv_ms": 0.1, "lm_ms": 0})]
        rows2 = [row(300, session="A", timing={"ocr_ms": 200, "total_ms": 220,
                                              "miai_sync_ms": 3, "onnx_ms": 4,
                                              "miai_adv_ms": 0.2, "lm_ms": 0})]
        decisions1 = [{"abs_t": 100.0, "kind": "dahai"}, {"abs_t": 200.0, "kind": "pon"}]
        decisions2 = [{"abs_t": 300.0, "kind": "dahai"}, {"abs_t": 400.0, "kind": "pon"}]
        games = []
        for rows, decisions in ((rows1, decisions1), (rows2, decisions2)):
            with mock.patch.object(cml.paipu, "load", return_value=FakePaipu(decisions)), \
                 mock.patch.object(cml.compare_miai_replay, "analyze",
                                   side_effect=fake_analyze_factory({})):
                g, _gr = cml.evaluate_game("live.jsonl", rows, "p.json", 3,
                                           session="A", margin=60.0)
            games.append(g)
        pooled = cml.pool_games(games, rows1 + rows2)
        self.assertEqual(pooled["n_games"], 2)
        self.assertEqual(pooled["frames_total"], 2)
        self.assertEqual(pooled["rows"]["n_decision_rows"], 2)
        self.assertEqual(pooled["rows"]["miai_available"], 2)
        self.assertEqual(pooled["n_matched"], 2)
        self.assertEqual(pooled["miai"]["lenient"]["top1"], 2)
        self.assertEqual(pooled["engine_compare"]["miai_equals_onnx_top1"], 2)
        self.assertEqual(pooled["latency_decision_frames"]["ocr_ms"]["p50"], 100.0)
        self.assertEqual(pooled["latency_decision_frames"]["ocr_ms"]["p95"], 200.0)
        self.assertEqual(pooled["rates"]["miai_available_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
