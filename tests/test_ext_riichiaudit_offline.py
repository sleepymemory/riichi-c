"""RiichiAudit 离线读牌工具的测试（许可守卫 + MJAI 输入预处理 + 可选模型集成）。

不依赖模型的部分用合成事件即可跑；模型集成测试需要
/tmp/io_repos/RiichiAudit 的源码/权重、torch、以及 build/research 下的已结束
日志，缺任一则 skip。所有样本均为已结束（end_game）牌局。
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools import riichiaudit_offline as ra

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path("/tmp/io_repos/RiichiAudit/weights/our_reader.safetensors")
AUDIT_SRC = Path("/tmp/io_repos/RiichiAudit/src")
SAMPLE_LOG = ROOT / "build" / "research" / "p0_table" / "p0" / "0000.jsonl"


def _sk(tehais=None, bakaze="E", kyoku=1, honba=0):
    th = tehais or [["1m"] * 13, ["2m"] * 13, ["3m"] * 13, ["4m"] * 13]
    return {"type": "start_kyoku", "bakaze": bakaze, "dora_marker": "9s", "kyoku": kyoku,
            "honba": honba, "kyotaku": 0, "oya": 0, "scores": [25000] * 4, "tehais": th}


class TestGuards(unittest.TestCase):
    def test_require_finished_empty(self):
        with self.assertRaises(ra.UnfinishedLogError):
            ra.require_finished([])

    def test_require_finished_rejects_midgame(self):
        evs = [{"type": "start_game"}, _sk(), {"type": "tsumo", "actor": 0, "pai": "1m"}]
        with self.assertRaises(ra.UnfinishedLogError):
            ra.require_finished(evs)

    def test_require_finished_accepts_end_game(self):
        ra.require_finished([{"type": "start_game"}, {"type": "end_game"}])

    def test_analyze_rejects_unfinished_before_loading_model(self):
        # 未结束日志必须在 import riichiaudit/torch 之前被拒绝（即使模型缺失也不报缺模型）。
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "unfinished.jsonl"
            evs = [{"type": "start_game"}, _sk(), {"type": "tsumo", "actor": 0, "pai": "1m"}]
            p.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in evs) + "\n",
                         encoding="utf-8")
            with self.assertRaises(ra.UnfinishedLogError):
                ra.analyze_finished_log(p, seat=0)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = ra.main(["--log", str(p), "--seat", "0"])
            self.assertEqual(rc, 2)
            self.assertIn("拒绝", err.getvalue())


class TestPreprocess(unittest.TestCase):
    def test_split_kyoku(self):
        s1 = _sk()
        s2 = _sk(bakaze="S", kyoku=2)
        evs = [{"type": "start_game"}, s1, {"type": "tsumo", "actor": 0, "pai": "1m"},
               {"type": "dahai", "actor": 0, "pai": "1m"},
               {"type": "end_kyoku"}, s2, {"type": "end_kyoku"}, {"type": "end_game"}]
        segs = ra.split_kyoku(evs)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0][0]["type"], "start_kyoku")
        self.assertEqual(segs[0][-1]["type"], "end_kyoku")
        self.assertEqual(segs[1][0]["bakaze"], "S")
        self.assertEqual(segs[1][-1]["type"], "end_kyoku")

    def test_sanitize_hides_others_only(self):
        s = _sk()
        s["tehais"][0] = ["1m", "2m"] + ["3m"] * 11
        out = ra.sanitize_for_seat(s, me=1)
        self.assertEqual(out["tehais"][0], ["?"] * 13)
        self.assertEqual(out["tehais"][1], ["2m"] * 13)
        self.assertEqual(out["tehais"][2], ["?"] * 13)
        # 原事件不被就地修改
        self.assertEqual(s["tehais"][0][0], "1m")
        t_other = ra.sanitize_for_seat({"type": "tsumo", "actor": 0, "pai": "9p"}, me=1)
        self.assertEqual(t_other["pai"], "?")
        t_me = ra.sanitize_for_seat({"type": "tsumo", "actor": 1, "pai": "9p"}, me=1)
        self.assertEqual(t_me["pai"], "9p")
        # dahai 是公开信息，保持原样
        d = {"type": "dahai", "actor": 0, "pai": "9p"}
        self.assertEqual(ra.sanitize_for_seat(d, me=1)["pai"], "9p")

    def test_moments_for_seat(self):
        seg = [_sk(),
               {"type": "tsumo", "actor": 0, "pai": "1m"},
               {"type": "dahai", "actor": 0, "pai": "1m"},
               {"type": "tsumo", "actor": 1, "pai": "2m"},
               {"type": "dahai", "actor": 1, "pai": "2m"},
               {"type": "chi", "actor": 0},
               {"type": "dahai", "actor": 0, "pai": "3m"},
               {"type": "pon", "actor": 0},
               {"type": "tsumo", "actor": 0, "pai": "4m"}]
        self.assertEqual(ra.moments_for_seat(seg, me=0), [1, 5, 7, 8])

    def test_format_summary(self):
        s = {
            "seat": 3, "room": "jade", "n_kyoku": 1, "views": 1, "skipped": 0,
            "load_s": 0.1, "infer_s": 0.02, "ms_per_view": 20.0,
            "kyoku": [{"id": 1, "bakaze": "E", "kyoku": 1, "honba": 0, "moment": "tsumo",
                       "n_moments": 1, "total_moments": 12,
                       "opponents": [{"tenpai": 0.5, "waits": [["5p", 0.3]],
                                      "danger": [["5p", 0.2]]}] * 3}],
            "aggregate": {"mean_tenpai_by_opp": [0.5, 0.5, 0.5],
                          "max_danger_by_opp": [0.2, 0.2, 0.2]},
        }
        txt = ra.format_summary(s, topk=1)
        self.assertIn("下家 听牌50.0%", txt)
        self.assertIn("待牌[5p=30.0%]", txt)
        self.assertIn("危险[5p=20.0%]", txt)
        self.assertIn("已评1/共12时点", txt)
        self.assertIn("禁止用于进行中对局", txt)


@unittest.skipUnless(WEIGHTS.exists() and AUDIT_SRC.exists() and SAMPLE_LOG.exists()
                     and SAMPLE_LOG.is_file(),
                     "需要 RiichiAudit 源码/权重与已结束样本日志")
class TestModelIntegration(unittest.TestCase):
    def test_analyze_finished_sample(self):
        try:
            s = ra.analyze_finished_log(SAMPLE_LOG, seat=0, moments="last", topk=3)
        except (ra.MissingModelError, ModuleNotFoundError) as exc:
            self.skipTest(f"模型依赖不可用: {exc}")
        self.assertTrue(s["finished"])
        self.assertEqual(s["n_kyoku"], 10)
        self.assertEqual(s["skipped"], 0)
        self.assertEqual(s["views"], 10)
        self.assertIsNotNone(s["ms_per_view"])
        for k in s["kyoku"]:
            self.assertEqual(len(k["opponents"]), 3)
            self.assertEqual(k["total_moments"] >= k["n_moments"], True)
            for o in k["opponents"]:
                self.assertGreaterEqual(o["tenpai"], 0.0)
                self.assertLessEqual(o["tenpai"], 1.0)
                self.assertEqual(len(o["waits"]), 3)
                self.assertEqual(len(o["danger"]), 3)
                for _, p in o["waits"] + o["danger"]:
                    self.assertGreaterEqual(p, 0.0)
                    self.assertLessEqual(p, 1.0)

    def test_unfinished_sample_truncated_is_rejected(self):
        # 取样本日志去掉 end_game，模拟进行中的对局：必须拒绝。
        evs = ra.load_events(SAMPLE_LOG)
        self.assertEqual(evs[-1]["type"], "end_game")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "live.jsonl"
            p.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in evs[:-1]) + "\n",
                         encoding="utf-8")
            with self.assertRaises(ra.UnfinishedLogError):
                ra.analyze_finished_log(p, seat=0)


if __name__ == "__main__":
    unittest.main()
