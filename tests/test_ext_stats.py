"""eval_stats 统计公式与加载的合成数据测试（不需要真实对局）。"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import eval_stats as es  # noqa: E402


class TestTDistribution(unittest.TestCase):
    def test_t_critical_95_known_values(self):
        known = {
            1: 12.7062047364,
            2: 4.3026527299,
            3: 3.1824463053,
            10: 2.2281388520,
            30: 2.0422724563,
            100: 1.9839715184,
        }
        for df, expected in known.items():
            self.assertAlmostEqual(es.t_critical_95(df), expected, places=6, msg=f"df={df}")

    def test_t_cdf_symmetry(self):
        for df in (1, 5, 20):
            self.assertAlmostEqual(es.t_cdf(0.0, df), 0.5, places=12)
            self.assertAlmostEqual(es.t_cdf(1.5, df) + es.t_cdf(-1.5, df), 1.0, places=10)


class TestPairedStats(unittest.TestCase):
    def test_mean_se_t_ci(self):
        st = es.paired_stats([1, 2, 3, 4])
        self.assertEqual(st["n"], 4)
        self.assertAlmostEqual(st["mean"], 2.5)
        self.assertAlmostEqual(st["sd"], math.sqrt(5 / 3))
        self.assertAlmostEqual(st["se"], math.sqrt(5 / 3) / 2)
        self.assertAlmostEqual(st["t"], 2.5 / (math.sqrt(5 / 3) / 2))
        half = es.t_critical_95(3) * st["se"]
        self.assertAlmostEqual(st["ci_low"], 2.5 - half)
        self.assertAlmostEqual(st["ci_high"], 2.5 + half)
        self.assertEqual(st["ci95"], [st["ci_low"], st["ci_high"]])

    def test_small_n_and_degenerate(self):
        z = es.paired_stats([])
        self.assertEqual(z["n"], 0)
        self.assertIsNone(z["mean"])
        one = es.paired_stats([3.0])
        self.assertEqual(one["n"], 1)
        self.assertAlmostEqual(one["mean"], 3.0)
        self.assertIsNone(one["se"])
        self.assertIsNone(one["t"])
        self.assertIsNone(one["ci_low"])
        same = es.paired_stats([2.0, 2.0, 2.0])
        self.assertAlmostEqual(same["se"], 0.0)
        self.assertAlmostEqual(same["mean"], 2.0)
        self.assertEqual(same["ci_low"], 2.0)
        self.assertEqual(same["ci_high"], 2.0)
        self.assertEqual(same["t"], float("inf"))
        zero = es.paired_stats([0.0, 0.0])
        self.assertEqual(zero["t"], 0.0)
        neg = es.paired_stats([-1.0, -1.0])
        self.assertEqual(neg["t"], float("-inf"))


class TestRowsAndAggregation(unittest.TestCase):
    def _rows(self):
        # 2 games. A sits twice in game 0 (ranks 1,4 -> mean 2.5);
        # B sits twice in game 0 (ranks 2,3 -> mean 2.5); game 1 A=1, B=4.
        return [
            {"shard": "s0", "game": 0, "players": [
                {"seat": 0, "engine": "A", "rank": 1, "score": 30000},
                {"seat": 1, "engine": "B", "rank": 2, "score": 25000},
                {"seat": 2, "engine": "A", "rank": 4, "score": 10000},
                {"seat": 3, "engine": "B", "rank": 3, "score": 15000},
            ]},
            {"shard": "s0", "game": 1, "players": [
                {"seat": 0, "engine": "A", "rank": 1, "score": 35000},
                {"seat": 1, "engine": "B", "rank": 4, "score": 5000},
                {"seat": 2, "engine": "C", "rank": 2, "score": 22000},
                {"seat": 3, "engine": "C", "rank": 3, "score": 14000},
            ]},
        ]

    def test_aggregate_by_seat_appearances(self):
        eng = es.aggregate(self._rows())
        self.assertEqual(eng["A"]["games"], 3)
        self.assertAlmostEqual(eng["A"]["avg_rank"], (1 + 4 + 1) / 3)
        self.assertEqual(eng["A"]["ranks"], {"1": 2, "2": 0, "3": 0, "4": 1})
        self.assertAlmostEqual(eng["A"]["rank_rate"]["1"], 2 / 3)
        self.assertEqual(eng["B"]["games"], 3)
        self.assertEqual(eng["C"]["games"], 2)

    def test_pairs_cluster_by_game_and_average_multi_seat(self):
        rows = self._rows()
        pairs = es.compute_pairs(rows, ["A", "B", "C"])
        ab = next(p for p in pairs if p["a"] == "A" and p["b"] == "B")
        self.assertEqual(ab["n_games"], 2)  # 不是 4 个座位
        # game0 diff = 2.5-2.5 = 0; game1 diff = 1-4 = -3
        self.assertAlmostEqual(ab["rank"]["mean"], -1.5)
        self.assertAlmostEqual(ab["rank"]["sd"], 3 / math.sqrt(2))
        self.assertAlmostEqual(ab["rank"]["se"], 1.5)
        self.assertAlmostEqual(ab["rank"]["t"], -1.0)
        self.assertAlmostEqual(ab["rank"]["ci_low"],
                               -1.5 - es.t_critical_95(1) * 1.5)
        # scores: game0 mean A=20000, B=20000 -> 0; game1 A=35000,B=5000 -> 30000
        self.assertAlmostEqual(ab["score"]["mean"], 15000.0)
        self.assertAlmostEqual(ab["score"]["se"], 15000.0)
        ac = next(p for p in pairs if p["a"] == "A" and p["b"] == "C")
        self.assertEqual(ac["n_games"], 1)
        self.assertIsNone(ac["rank"]["se"])

    def test_summarize_baseline_direction(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "games.jsonl")
            with open(path, "w") as f:
                for r in self._rows():
                    f.write(json.dumps(r) + "\n")
            rep = es.summarize(path, baseline="B", engine_order=["A", "B", "C"])
            self.assertEqual(rep["engine_order"], ["A", "B", "C"])
            self.assertEqual(rep["baseline"], "B")
            item_a = next(x for x in rep["vs_baseline"] if x["engine"] == "A")
            # baseline B is second in order -> pair is (A,B) = A-B
            self.assertAlmostEqual(item_a["diff_rank"]["mean"], -1.5)
            self.assertAlmostEqual(item_a["diff_score"]["mean"], 15000.0)
            # Baseline A: (A,B) must be negated to give B-A (+1.5)
            rep2 = es.summarize(path, baseline="A", engine_order=["A", "B", "C"])
            item_b = next(x for x in rep2["vs_baseline"] if x["engine"] == "B")
            self.assertAlmostEqual(item_b["diff_rank"]["mean"], 1.5)
            self.assertAlmostEqual(item_b["diff_score"]["mean"], -15000.0)
            # baseline C is last in order -> pair (A,C) = A-C directly
            rep3 = es.summarize(path, baseline="C", engine_order=["A", "B", "C"])
            item_a3 = next(x for x in rep3["vs_baseline"] if x["engine"] == "A")
            self.assertAlmostEqual(item_a3["diff_rank"]["mean"], 1 - 2.5)
            self.assertEqual(item_a3["n_games"], 1)

    def test_parallel_array_jsonl_and_normalize(self):
        row = es.normalize_row(
            {"game": 7, "engines": ["X", "Y"], "ranks": [1, 2],
             "scores": [30000, 20000]}, "s1", 0)
        self.assertEqual(row["shard"], "s1")
        self.assertEqual(row["game"], 7)
        self.assertEqual([p["engine"] for p in row["players"]], ["X", "Y"])
        self.assertEqual(row["players"][0]["seat"], 0)
        with self.assertRaises(ValueError):
            es.normalize_row({"game": 0}, "s", 0)
        with self.assertRaises(ValueError):
            es.normalize_row({"players": [{"rank": 1, "score": 1}]}, "s", 0)

    def test_summary_only_fallback_and_no_double_count(self):
        summary = {
            "games": 4, "seed": 1,
            "by_engine": {
                "A": {"games": 4, "avg_rank": 2.0, "avg_score": 25000.0,
                      "ranks": {"1": 1, "2": 1, "3": 1, "4": 1},
                      "rank_rate": {"1": 0.25, "2": 0.25, "3": 0.25, "4": 0.25}},
                "B": {"games": 4, "avg_rank": 3.0, "avg_score": 15000.0,
                      "ranks": {"1": 0, "2": 1, "3": 1, "4": 2},
                      "rank_rate": {"1": 0.0, "2": 0.25, "3": 0.25, "4": 0.5}},
            },
        }
        with tempfile.TemporaryDirectory() as d:
            shard = os.path.join(d, "s0000")
            os.makedirs(shard)
            with open(os.path.join(shard, "summary.json"), "w") as f:
                json.dump(summary, f)
            rep = es.summarize([d])
            self.assertEqual(rep["engines"]["A"]["games"], 4)
            self.assertAlmostEqual(rep["engines"]["A"]["avg_rank"], 2.0)
            self.assertEqual(rep["pairwise"], [])
            self.assertTrue(any("summary.json" in w for w in rep["warnings"]))
            # Now add games.jsonl for the same shard; summary must not double count.
            with open(os.path.join(shard, "games.jsonl"), "w") as f:
                for gi in range(4):
                    f.write(json.dumps({"game": gi, "players": [
                        {"seat": 0, "engine": "A", "rank": (gi % 4) + 1,
                         "score": 25000},
                        {"seat": 1, "engine": "B", "rank": 4 - (gi % 4),
                         "score": 15000},
                    ]}) + "\n")
            rep2 = es.summarize([d])
            self.assertEqual(rep2["engines"]["A"]["games"], 4)
            self.assertEqual(rep2["engines"]["B"]["games"], 4)
            self.assertEqual(len(rep2["pairwise"]), 1)
            self.assertEqual(rep2["pairwise"][0]["n_games"], 4)
            self.assertEqual(rep2["warnings"], [])


class TestCli(unittest.TestCase):
    def test_cli_json_and_text(self):
        rows = [
            {"shard": "s0", "game": 0, "players": [
                {"seat": 0, "engine": "A", "rank": 1, "score": 30000},
                {"seat": 1, "engine": "B", "rank": 2, "score": 20000},
            ]},
            {"shard": "s0", "game": 1, "players": [
                {"seat": 0, "engine": "B", "rank": 1, "score": 30000},
                {"seat": 1, "engine": "A", "rank": 2, "score": 20000},
            ]},
        ]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "games.jsonl")
            with open(path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = es.main([path, "--baseline", "A", "--pairwise"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("avg_rank", out)
            self.assertIn("1位", out)
            self.assertIn("按局配对差", out)
            self.assertIn("两两配对差矩阵", out)
            self.assertIn("B", out)
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = es.main([path, "--json"])
            self.assertEqual(rc2, 0)
            rep = json.loads(buf2.getvalue())
            self.assertIn("engines", rep)
            self.assertIn("pairwise", rep)
            err = io.StringIO()
            with redirect_stderr(err):
                rc3 = es.main([path, "--baseline", "NOPE"])
            self.assertEqual(rc3, 2)
            self.assertIn("基线", err.getvalue())


if __name__ == "__main__":
    unittest.main()
