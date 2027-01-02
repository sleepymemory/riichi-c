"""shadow_report 的离线测试（只用合成 JSONL，不读真实牌谱/决策）。"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools.advisor import shadow_report


def _write(path: Path, rows, extra_lines=()) -> Path:
    lines = []
    for r in rows:
        if isinstance(r, str):
            lines.append(r)
        else:
            lines.append(json.dumps(r, ensure_ascii=False))
    lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


class TestShadowReport(unittest.TestCase):
    def test_availability_fallback_agreement_latency_and_errors(self):
        rows = [
            {   # shadow advice: available, agree, full timing, warning
                "ts": 1.0, "status": "advice", "session": "ms-test",
                "frame": "f1.jpg", "frame_ms": 1000, "engine": "shadow",
                "miai": {"available": True, "top1": ["1m", 0.9],
                         "onnx_top1": ["1m", 0.9], "agree": True,
                         "top": [["1m", 0.9], ["2m", 0.05]], "special": [],
                         "sync_ms": 30, "fed": 2, "pending": False,
                         "advice_ms": 50, "fallback": None, "used": "miai"},
                "timing": {"ocr_ms": 10, "lm_ms": 20, "miai_sync_ms": 30,
                           "onnx_ms": 40, "miai_adv_ms": 50,
                           "total_ms": 100},
                "warnings": ["w1"],
            },
            {   # shadow advice: available, disagreement
                "ts": 2.0, "status": "advice", "session": "ms-test",
                "frame": "f2.jpg", "frame_ms": 2000, "engine": "shadow",
                "miai": {"available": True, "top1": ["2m", 0.8],
                         "onnx_top1": ["1m", 0.8], "agree": False,
                         "top": [["2m", 0.8], ["3m", 0.1]], "special": [],
                         "sync_ms": 40, "fed": 1, "pending": False,
                         "advice_ms": 60, "fallback": None, "used": "miai"},
                "timing": {"ocr_ms": 20, "lm_ms": 30, "miai_sync_ms": 40,
                           "onnx_ms": 50, "miai_adv_ms": 60,
                           "total_ms": 140},
            },
            {   # shadow call: unavailable + fallback with raw detail (must not leak)
                "ts": 3.0, "status": "call", "session": "ms-test",
                "frame": "f3.jpg", "frame_ms": 3000, "engine": "shadow",
                "miai": {"available": False, "top": [], "special": [["碰", 0.9]],
                         "sync_ms": 35, "fed": 1, "pending": False,
                         "advice_ms": 0, "fallback": "miai_error: ValueError: bad",
                         "used": "onnx"},
                "timing": {"ocr_ms": 30, "total_ms": 60},
            },
            {   # non-decision: sync pending/error fallback, fed/events
                "ts": 4.0, "status": "waiting", "session": "ms-test",
                "frame": "f4.jpg", "frame_ms": 4000, "engine": "shadow",
                "miai": {"sync_ms": 5, "fed": 3, "events": 7,
                         "pending": True, "disabled": False,
                         "fallback": "error: boom"},
                "timing": {"ocr_ms": 15, "total_ms": 55},
            },
            {   # error row with warnings, no miai/timing
                "ts": 5.0, "status": "error", "session": "ms-test",
                "frame": "f5.jpg", "frame_ms": 5000, "engine": "shadow",
                "warnings": ["x", "y"],
            },
            {   # non-decision without timing: fallback to miai.sync_ms/advice_ms
                "ts": 6.0, "status": "waiting_turn", "session": "ms-test",
                "frame": "f6.jpg", "frame_ms": 6000, "engine": "shadow",
                "miai": {"sync_ms": 5, "advice_ms": 7, "fed": 0, "events": 0},
            },
        ]
        with tempfile.TemporaryDirectory() as d:
            p = _write(Path(d) / "synthetic.jsonl", rows)
            rep = shadow_report.summarize_files([p])
            text = shadow_report.render_text(rep)

        self.assertEqual(rep["lines"]["valid"], 6)
        self.assertEqual(rep["lines"]["bad"], 0)
        self.assertEqual(rep["by_engine"]["shadow"]["total"], 6)
        self.assertEqual(rep["by_engine"]["shadow"]["by_status"],
                         {"advice": 2, "call": 1, "waiting": 1, "error": 1,
                          "waiting_turn": 1})

        dec = rep["decisions"]
        self.assertEqual(dec["rows"], 3)
        self.assertEqual(dec["with_miai_block"], 3)
        self.assertEqual(dec["miai_available"], 2)
        self.assertEqual(dec["miai_unavailable"], 1)
        self.assertAlmostEqual(dec["availability_rate"], 2 / 3, places=4)
        self.assertEqual(dec["agree"], 1)
        self.assertEqual(dec["diff"], 1)
        self.assertEqual(dec["agree_considered"], 2)
        self.assertAlmostEqual(dec["agree_rate"], 0.5)
        self.assertEqual(dec["fallback"], 1)
        self.assertEqual(dec["fallback_reasons"], {"miai_error": 1})
        self.assertEqual(dec["unavailable_reasons"], {"miai_error": 1})

        fb = rep["fallback"]
        self.assertEqual(fb["rows_with_fallback"], 2)
        self.assertEqual(fb["reasons"], {"miai_error": 1, "error": 1})
        self.assertEqual(fb["pending_rows"], 1)
        self.assertEqual(fb["disabled_rows"], 0)
        self.assertEqual(fb["sync_error_rows"], 1)
        self.assertEqual(fb["miai_error_rows"], 1)
        self.assertEqual(fb["init_failed_rows"], 0)
        self.assertEqual(fb["miai_unavailable_rows"], 0)

        er = rep["errors"]
        self.assertEqual(er["status_error_rows"], 1)
        self.assertEqual(er["warning_rows"], 2)
        self.assertEqual(er["warnings_total"], 3)

        fd = rep["feed"]
        self.assertEqual(fd["rows"], 5)
        self.assertEqual(fd["fed_total"], 7)
        self.assertEqual(fd["fed_max"], 3)
        self.assertEqual(fd["events_total"], 7)
        self.assertEqual(fd["events_max"], 7)

        lat = rep["latency"]
        self.assertEqual(lat["rows"], 6)
        self.assertEqual(lat["timing_rows"], 4)
        self.assertEqual(lat["stats"]["ocr_ms"]["n"], 4)
        self.assertEqual(lat["stats"]["ocr_ms"]["max"], 30)
        self.assertEqual(lat["stats"]["ocr_ms"]["p95"], 30)
        self.assertEqual(lat["stats"]["non_ocr_ms"]["n"], 4)
        self.assertEqual(lat["stats"]["non_ocr_ms"]["max"], 120)
        # 缺 timing 的行回退到 miai.sync_ms / miai.advice_ms
        # timing.miai_sync_ms/miai_adv_ms 缺失时按行回退到 miai.sync_ms/advice_ms
        self.assertEqual(lat["stats"]["miai_sync_ms"]["n"], 5)
        self.assertEqual(lat["stats"]["miai_adv_ms"]["n"], 4)
        self.assertEqual(lat["stats"]["lm_ms"]["n"], 2)

        self.assertEqual(rep["actual"]["status"], "skipped")
        # 只输出 fallback 分类，不泄露异常细节原文
        self.assertNotIn("ValueError", text)
        self.assertNotIn("boom", text)
        self.assertIn("MIAI decisions", text)

    def test_actual_topk_alignment_and_onnx_limited_fields(self):
        rows = [
            {   # advice: discard + special window, explicit onnx candidates
                "status": "advice", "session": "ms-test", "frame_ms": 1,
                "engine": "shadow", "actual": "1m",
                "miai": {"available": True,
                         "top": [["1m", 0.9], ["2m", 0.05]],
                         "special": [["碰", 0.01]],
                         "onnx_top1": ["1m", 0.7]},
                "onnx_top": [["1m", 0.7], ["2m", 0.2]],
                "onnx_special": [["碰", 0.1]],
            },
            {   # call: discard not considered; actual 过 is rank2
                "status": "call", "session": "ms-test", "frame_ms": 2,
                "engine": "shadow", "actual": "过",
                "miai": {"available": True, "top": [["1m", 0.9]],
                         "special": [["碰", 0.8], ["过", 0.1]],
                         "onnx_top1": ["碰", 0.9]},
            },
            {   # actual not in miai candidates; onnx top1 misses
                "status": "advice", "session": "ms-test", "frame_ms": 3,
                "engine": "shadow", "actual": "9m",
                "miai": {"available": True, "top": [["1m", 0.9]],
                         "special": [], "onnx_top1": ["1m", 0.9]},
            },
            {   # old onnx row: no engine/miai, top gives ONNX top1 only
                "status": "advice", "session": "ms-test", "frame_ms": 4,
                "actual": "5m", "top": [["5m", 1.0]], "special": [],
            },
            {   # non-decision with actual must be ignored
                "status": "waiting", "session": "ms-test", "frame_ms": 5,
                "engine": "shadow", "actual": "1m",
                "miai": {"available": True, "top": [["1m", 0.9]],
                         "special": []},
            },
            {   # call hit; no onnx_top1/top present -> ONNX not counted here
                "status": "call", "session": "ms-test", "frame_ms": 6,
                "engine": "shadow", "actual": "碰",
                "miai": {"available": True, "special": [["碰", 0.8]]},
            },
        ]
        rep = shadow_report.summarize_rows(rows)
        act = rep["actual"]
        self.assertEqual(act["status"], "ok")
        self.assertIsNone(act["reason"])
        self.assertEqual(act["rows_with_actual"], 5)

        m = act["miai"]
        self.assertEqual((m["top1"]["hits"], m["top1"]["n"]), (2, 4))
        self.assertEqual((m["top3"]["hits"], m["top3"]["n"]), (3, 4))
        self.assertEqual((m["top5"]["hits"], m["top5"]["n"]), (3, 4))
        self.assertEqual(m["rank_dist"], {"1": 2, "2": 1, "missing": 1})
        self.assertAlmostEqual(m["top1"]["rate"], 0.5)

        o = act["onnx"]
        # top1: m1 hit, m2 miss (rank none), m3 miss, m4 hit (row top)
        self.assertEqual((o["top1"]["hits"], o["top1"]["n"]), (2, 4))
        # top3/top5 only when explicit onnx_top/onnx_special exist (m1)
        self.assertEqual((o["top3"]["hits"], o["top3"]["n"]), (1, 1))
        self.assertEqual((o["top5"]["hits"], o["top5"]["n"]), (1, 1))
        self.assertTrue(o["has_topk_candidates"])
        self.assertEqual(rep["by_engine"]["onnx"]["total"], 1)

    def test_include_discard_override_for_call(self):
        rows = [{
            "status": "call", "session": "ms-test", "frame_ms": 1,
            "engine": "shadow", "actual": "1m", "include_discard": True,
            "miai": {"available": True, "top": [["1m", 0.9]],
                     "special": []},
        }]
        act = shadow_report.summarize_rows(rows)["actual"]
        self.assertEqual((act["miai"]["top1"]["hits"], act["miai"]["top1"]["n"]),
                         (1, 1))

    def test_bad_lines_blank_and_empty_file(self):
        rows = [
            "",
            "{bad json",
            "[]",
            json.dumps({"status": "waiting", "frame": "f.jpg"}),
        ]
        with tempfile.TemporaryDirectory() as d:
            p = _write(Path(d) / "mixed.jsonl", rows)
            rep = shadow_report.summarize_files([p])
            empty = Path(d) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            rep_empty = shadow_report.summarize_files([empty])
            text_empty = shadow_report.render_text(rep_empty)
        self.assertEqual(rep["lines"], {"lines": 4, "valid": 1, "bad": 2,
                                        "blank": 1})
        self.assertEqual(rep["rows_total"], 1)
        self.assertEqual(rep["by_engine"]["onnx"]["by_status"],
                         {"waiting": 1})
        self.assertIsNone(rep["decisions"]["availability_rate"])
        self.assertEqual(rep_empty["rows_total"], 0)
        self.assertEqual(rep_empty["decisions"]["with_miai_block"], 0)
        self.assertEqual(rep_empty["actual"]["status"], "skipped")
        self.assertIn("no valid rows", text_empty)

    def test_missing_fields_do_not_crash(self):
        rows = [
            {"status": "advice", "miai": {}},          # miai block but empty
            {"status": "advice"},                       # no miai at all
            {"status": "waiting", "miai": "oops"},      # wrong type
            {"status": "call", "miai": {"available": True,
                                        "top1": "bad"},  # malformed top1
             "timing": {"ocr_ms": "x", "total_ms": float("nan")}},
            {"status": None, "engine": None},
        ]
        rep = shadow_report.summarize_rows(rows)
        text = shadow_report.render_text(rep)
        self.assertEqual(rep["decisions"]["rows"], 3)
        self.assertEqual(rep["decisions"]["with_miai_block"], 2)
        self.assertEqual(rep["decisions"]["miai_available"], 1)
        self.assertEqual(rep["decisions"]["miai_unavailable"], 1)
        self.assertEqual(rep["decisions"]["agree_considered"], 0)
        self.assertIsNone(rep["latency"]["stats"]["ocr_ms"].get("p50"))
        self.assertIsInstance(text, str)

    def test_cli_json_output_and_missing_input(self):
        rows = [
            {"status": "advice", "engine": "shadow",
             "miai": {"available": True, "top1": ["1m", 0.9],
                      "onnx_top1": ["1m", 0.9]},
             "timing": {"ocr_ms": 1.0, "total_ms": 2.0}},
            {"status": "waiting", "engine": "shadow",
             "miai": {"pending": True}},
        ]
        with tempfile.TemporaryDirectory() as d:
            p = _write(Path(d) / "cli.jsonl", rows)
            out = Path(d) / "sub" / "report.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = shadow_report.main([str(p), "--json", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(rep["rows_total"], 2)
            self.assertEqual(rep["decisions"]["miai_available"], 1)
            self.assertIn("MIAI decisions", buf.getvalue())
            self.assertNotIn("1m", buf.getvalue())

            buf2 = io.StringIO()
            with contextlib.redirect_stderr(buf2):
                rc2 = shadow_report.main([str(Path(d) / "nope.jsonl")])
            self.assertEqual(rc2, 2)
            self.assertIn("cannot read input", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
