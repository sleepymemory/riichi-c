"""ext_tournament 规划/预检/合并与 rh_table ext spec 测试（不跑真实长评测）。"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
for p in (ROOT, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)

from tools import eval_stats  # noqa: E402
from tools import ext_tournament as et  # noqa: E402
from tools import rh_table  # noqa: E402


class TestParseSpecExt(unittest.TestCase):
    def test_ext_prefixes(self):
        cases = {
            "p:/tmp/io_repos/weights/pxr_v1.3.pt": ("p", "p:pxr_v1.3.pt"),
            "t:/tmp/io_repos/weights/bc_lean_g402.pkl": ("t", "t:bc_lean_g402.pkl"),
            "e:/tmp/eps/weights.zip": ("e", "e:weights.zip"),
            "l:/tmp/io_repos/weights/RiichiLM-Base": ("l", "l:RiichiLM-Base"),
            "g:/tmp/io_repos/weights/hongdp.pt": ("g", "g:hongdp.pt"),
        }
        for spec, (kind, label) in cases.items():
            sp = rh_table.parse_spec(spec)
            self.assertEqual(sp["kind"], kind, spec)
            self.assertEqual(sp["label"], label, spec)
            self.assertEqual(sp["path"], spec.split(":", 1)[1])

    def test_ext_prefix_requires_path(self):
        for spec in ("p:", "t:", "e:", "l:", "g:"):
            with self.assertRaises(ValueError, msg=spec):
                rh_table.parse_spec(spec)

    def test_unknown_prefix(self):
        with self.assertRaises(ValueError):
            rh_table.parse_spec("z:/tmp/model")

    def test_m_and_x_still_parse(self):
        sp = rh_table.parse_spec("m:build/models/student_v4.onnx:v3")
        self.assertEqual(sp["kind"], "m")
        self.assertEqual(sp["version"], 3)
        self.assertEqual(sp["label"], "m:student_v4.onnx:v3")
        sp2 = rh_table.parse_spec("x:build/miai/riichi-4p-2613.safetensors:H")
        self.assertEqual((sp2["kind"], sp2["bot"]), ("x", "H"))
        self.assertEqual(sp2["label"], "x:riichi-4p-2613.safetensors:H")
        sp3 = rh_table.parse_spec("x:build/miai/riichi-4p-2613.safetensors")
        self.assertEqual(sp3["bot"], "B")


class TestPlanAndCommand(unittest.TestCase):
    def test_plan_shards_even_split_and_unique_contiguous_seeds(self):
        plan = et.plan_shards(10, 3, 100, "/tmp/out")
        self.assertEqual([s["games"] for s in plan], [4, 3, 3])
        self.assertEqual([s["seed_start"] for s in plan], [100, 104, 107])
        self.assertEqual([s["seed_end"] for s in plan], [103, 106, 109])
        seeds = []
        for s in plan:
            seeds.extend(range(s["seed_start"], s["seed_end"] + 1))
        self.assertEqual(seeds, list(range(100, 110)))  # 唯一且可追溯
        self.assertEqual([os.path.basename(s["dir"]) for s in plan],
                         ["s0000", "s0001", "s0002"])

    def test_plan_shards_exact_and_odd(self):
        self.assertEqual([s["games"] for s in et.plan_shards(8, 2, 1, "/o")], [4, 4])
        self.assertEqual([s["games"] for s in et.plan_shards(2, 2, 5, "/o")], [1, 1])
        with self.assertRaises(ValueError):
            et.plan_shards(1, 2, 1, "/o")
        with self.assertRaises(ValueError):
            et.plan_shards(0, 1, 1, "/o")
        with self.assertRaises(ValueError):
            et.plan_shards(4, 0, 1, "/o")

    def test_build_cmd_flags(self):
        cmd = et.build_shard_cmd("/py", "p:/w.pt,x:/a:B", 4, 123,
                                 "/tmp/o/s0000", game_mode=2, keep_log=True,
                                 nice=10)
        self.assertEqual(cmd[:4], ["nice", "-n", "10", "/py"])
        self.assertIn("rh_table.py", cmd[4])
        self.assertIn("--per-game-seed", cmd)
        self.assertNotIn("--no-log", cmd)
        i = cmd.index("--seed")
        self.assertEqual(cmd[i + 1], "123")
        i = cmd.index("--games")
        self.assertEqual(cmd[i + 1], "4")
        i = cmd.index("--out")
        self.assertEqual(cmd[i + 1], "/tmp/o/s0000")
        cmd2 = et.build_shard_cmd("/py", "x:/a:B", 2, 7, "/o/s0",
                                  keep_log=False, nice=0)
        self.assertEqual(cmd2[0], "/py")
        self.assertIn("--no-log", cmd2)

    def test_build_env_sets_omp(self):
        env = et.build_env(3, base={"PATH": "/bin", "JAVA_HOME": "/custom/java"})
        self.assertEqual(env["OMP_NUM_THREADS"], "3")
        self.assertEqual(env["JAVA_HOME"], "/custom/java")  # 用户设置优先
        self.assertEqual(env["PATH"], "/bin")


class TestPreflight(unittest.TestCase):
    def test_missing_weight_for_x(self):
        spec = rh_table.parse_spec("x:/no/such/model.safetensors:B")
        errs = et.preflight_availability([spec], sys.executable, et.build_env(2, {}))
        self.assertTrue(any("路径不存在" in e and "x:model.safetensors:B" in e for e in errs),
                        errs)

    def test_missing_ext_adapter_file(self):
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            sp = {"kind": "p", "path": f.name, "label": "p:fake.pt"}
            with mock.patch.object(et.rh_table, "EXT_MODULES",
                                   {**et.rh_table.EXT_MODULES, "p": "ext_missing_xyz"}):
                errs = et.preflight_availability([sp], sys.executable, et.build_env(2, {}))
        self.assertTrue(any("ext_missing_xyz.py" in e and "不可用" in e for e in errs),
                        errs)

    def test_hongdp_reports_unavailable(self):
        sp = rh_table.parse_spec("g:/no/such/hongdp.pt")
        errs = et.preflight_availability([sp], sys.executable, et.build_env(2, {}))
        self.assertTrue(errs)
        self.assertTrue(any("hongdp" in e.lower() or "权重" in e for e in errs), errs)

    def test_tanyao_missing_adapter_mentions_adapter(self):
        sp = rh_table.parse_spec("t:/tmp/io_repos/weights/bc_lean_g402.pkl")
        if os.path.isfile(os.path.join(TOOLS, "ext_tanyao.py")):
            self.skipTest("ext_tanyao.py 已合入，此用例只验证未合入时的提示")
        errs = et.preflight_availability([sp], sys.executable, et.build_env(2, {}))
        self.assertTrue(any("ext_tanyao.py" in e and "不存在" in e for e in errs), errs)


def _opt(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def _make_fake_runner(captured, fail_indices=(), only_labels=None):
    """Fake the rh_table child: write summary.json + games.jsonl per shard."""
    def runner(cmd, env):
        captured.append({"cmd": list(cmd), "env": dict(env)})
        out = _opt(cmd, "--out")
        games = int(_opt(cmd, "--games"))
        seed = int(_opt(cmd, "--seed"))
        agents = _opt(cmd, "--agents")
        idx = int(os.path.basename(out).lstrip("s") or 0)
        if idx in fail_indices:
            return types.SimpleNamespace(returncode=1)
        specs = [rh_table.parse_spec(s) for s in agents.split(",") if s]
        if only_labels is not None:
            specs = [sp for sp in specs if sp["label"] in only_labels]
        os.makedirs(out, exist_ok=True)
        rows = []
        by_engine = {}
        for gi in range(games):
            seat_spec = {s: specs[(gi + s) % len(specs)] for s in range(4)}
            players = []
            for s in range(4):
                rank = s + 1
                score = (4 - s) * 5000 + 5000
                label = seat_spec[s]["label"]
                players.append({"seat": s, "engine": label, "rank": rank,
                                "score": score})
                acc = by_engine.setdefault(label, {"games": 0, "r": 0.0, "s": 0.0,
                                                   "ranks": {"1": 0, "2": 0,
                                                             "3": 0, "4": 0}})
                acc["games"] += 1
                acc["r"] += rank
                acc["s"] += score
                acc["ranks"][str(rank)] += 1
            rows.append({"game": gi, "seed": seed + gi,
                         "per_game_seed": True, "players": players})
        with open(os.path.join(out, "games.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summary = {"games": games, "seed": seed,
                   "by_engine": {
                       k: {"games": v["games"],
                           "avg_rank": round(v["r"] / v["games"], 3),
                           "avg_score": round(v["s"] / v["games"], 1),
                           "ranks": v["ranks"],
                           "rank_rate": {rk: round(c / v["games"], 4)
                                         for rk, c in v["ranks"].items()}}
                       for k, v in by_engine.items()},
                   "engines_debug": {"p:fake.pt": {"unmatched": 0}}}
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(summary, f)
        return types.SimpleNamespace(returncode=0)
    return runner


class TestMainOrchestration(unittest.TestCase):
    AGENTS = ("x:/m/A.safetensors:B,x:/m/B.safetensors:B,"
              "x:/m/C.safetensors:B,x:/m/D.safetensors:B")

    def _run(self, argv, runner, preflight=None):
        captured = []
        out = io.StringIO()
        err = io.StringIO()
        patches = [
            mock.patch.object(et, "run_subprocess", runner),
            mock.patch.object(et, "preflight_availability",
                              return_value=(preflight if preflight is not None else [])),
        ]
        for p in patches:
            p.start()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                rc = et.main(argv)
        finally:
            for p in reversed(patches):
                p.stop()
        return rc, out.getvalue(), err.getvalue()

    def test_full_run_manifest_and_stats(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "tour")
            captured = []

            def runner(cmd, env):
                captured.append({"cmd": list(cmd), "env": dict(env)})
                return _make_fake_runner([])(cmd, env)

            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "8", "--shards", "2",
                 "--seed-base", "100", "--out", out, "--interp", sys.executable],
                runner)
            self.assertEqual(rc, 0, stderr + stdout)
            self.assertEqual(len(captured), 2)
            # 每 shard 4 局、种子连续、带 --per-game-seed
            for i, c in enumerate(captured):
                cmd = c["cmd"]
                self.assertEqual(_opt(cmd, "--games"), "4")
                self.assertEqual(_opt(cmd, "--seed"), str(100 + 4 * i))
                self.assertIn("--per-game-seed", cmd)
                self.assertEqual(c["env"]["OMP_NUM_THREADS"], "2")
                self.assertEqual(cmd[0], "nice")
            self.assertIn("两两配对差矩阵", stdout)
            self.assertIn("按局配对差", stdout)
            for name in ("A", "B", "C", "D"):
                self.assertIn(f"x:{name}.safetensors:B", stdout)
            self.assertNotIn("WARN", stderr)  # 4 局/shard 覆盖 4 个座位
            with open(os.path.join(out, "manifest.json")) as f:
                man = json.load(f)
            self.assertEqual(man["status"], "ok")
            self.assertEqual([s["seed_start"] for s in man["shards_plan"]],
                             [100, 104])
            self.assertEqual([s["seed_end"] for s in man["shards_plan"]],
                             [103, 107])
            self.assertTrue(all(s["status"] == "ok" for s in man["shards_plan"]))
            for i in range(2):
                with open(os.path.join(out, f"s{i:04d}", "games.jsonl")) as f:
                    rows = [json.loads(x) for x in f]
                self.assertEqual(len(rows), 4)
                self.assertEqual([r["seed"] for r in rows],
                                 list(range(100 + 4 * i, 104 + 4 * i)))

    def test_no_log_flag_forwarded(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "tour")
            captured = []
            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "8", "--shards", "2",
                 "--out", out, "--interp", sys.executable, "--no-log",
                 "--nice", "0"],
                lambda cmd, env: _make_fake_runner(captured)(cmd, env))
            self.assertEqual(rc, 0, stderr + stdout)
            for c in captured:
                self.assertIn("--no-log", c["cmd"])
                self.assertNotEqual(c["cmd"][0], "nice")
    def test_keep_log_default_has_no_no_log(self):
        with tempfile.TemporaryDirectory() as d:
            captured = []
            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "8", "--shards", "2",
                 "--out", os.path.join(d, "tour"), "--interp", sys.executable,
                 "--keep-log"],
                lambda cmd, env: _make_fake_runner(captured)(cmd, env))
            self.assertEqual(rc, 0, stderr + stdout)
            for c in captured:
                self.assertNotIn("--no-log", c["cmd"])

    def test_shard_failure_alerts_and_continues(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "tour")
            captured = []
            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "8", "--shards", "2",
                 "--out", out, "--interp", sys.executable],
                _make_fake_runner(captured, fail_indices={0}))
            self.assertEqual(rc, 1)
            self.assertEqual(len(captured), 2)  # 继续跑完剩余 shard
            self.assertIn("失败 shard", stderr)
            self.assertIn("avg_rank", stdout)  # 仍合并成功的 shard
            with open(os.path.join(out, "manifest.json")) as f:
                man = json.load(f)
            self.assertEqual(man["status"], "partial")
            self.assertEqual(man["shards_plan"][0]["status"], "failed")
            self.assertEqual(man["shards_plan"][1]["status"], "ok")

    def test_missing_engine_alert(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "tour")
            captured = []
            keep = {"x:A.safetensors:B", "x:B.safetensors:B"}
            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "8", "--shards", "2",
                 "--out", out, "--interp", sys.executable],
                _make_fake_runner(captured, only_labels=keep))
            self.assertEqual(rc, 1)
            self.assertIn("缺失引擎", stderr)
            self.assertIn("x:C.safetensors:B", stderr)

    def test_seat_coverage_warning_for_short_shard(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "tour")
            captured = []
            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "2", "--shards", "1",
                 "--out", out, "--interp", sys.executable],
                lambda cmd, env: _make_fake_runner(captured)(cmd, env))
            self.assertEqual(rc, 0, stderr + stdout)
            self.assertIn("未坐遍 4 个座位", stderr)

    def test_preflight_failure_exits_2_without_running(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "tour")
            called = []

            def runner(cmd, env):
                called.append(cmd)
                return types.SimpleNamespace(returncode=0)

            preflight = ["x:/no/such.safetensors:B: 权重/模型路径不存在: /no/such.safetensors"]
            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "4", "--shards", "1",
                 "--out", out, "--interp", sys.executable],
                runner, preflight=preflight)
            self.assertEqual(rc, 2)
            self.assertEqual(called, [])
            self.assertIn("不可用", stderr)
            self.assertFalse(os.path.exists(out))

    def test_nonempty_out_refused(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "tour")
            os.makedirs(out)
            with open(os.path.join(out, "old.txt"), "w") as f:
                f.write("x")
            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "4", "--shards", "1",
                 "--out", out, "--interp", sys.executable],
                _make_fake_runner([]))
            self.assertEqual(rc, 2)
            self.assertIn("非空", stderr)

    def test_bad_args_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "tour")
            rc, stdout, stderr = self._run(
                ["--agents", self.AGENTS, "--games", "1", "--shards", "2",
                 "--out", out, "--interp", sys.executable],
                _make_fake_runner([]))
            self.assertEqual(rc, 2)
            rc2, _, err2 = self._run(
                ["--agents", "z:/tmp/x", "--games", "4", "--shards", "1",
                 "--out", out, "--interp", sys.executable],
                _make_fake_runner([]))
            self.assertEqual(rc2, 2)
            self.assertIn("spec 解析失败", err2)


if __name__ == "__main__":
    unittest.main()
