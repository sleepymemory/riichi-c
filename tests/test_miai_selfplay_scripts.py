"""Tests for scripts/gen_miai_selfplay.sh, scripts/label_miai_selfplay.sh and
scripts/merge_miai_dataset.py.

All tests are hermetic: they only use tempfile directories and DRY_RUN=1 for
the shell scripts (no games, no GPU inference, nothing under build/ touched).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
GEN = SCRIPTS / "gen_miai_selfplay.sh"
LABEL = SCRIPTS / "label_miai_selfplay.sh"
MERGE = SCRIPTS / "merge_miai_dataset.py"
PY = os.environ.get("PY", sys.executable)

BASE_ENV_KEYS = [
    "GAMES", "SHARDS", "SEED_BASE", "OUT", "LOG", "DONE", "FAILED", "DRY_RUN",
    "LOGS", "WAIT_DONE", "LABELED_DONE", "WAIT_GEN_TIMEOUT", "WAIT_POLL",
    "GPU_WAIT_MAX", "WORKERS", "COMPUTE", "CHUNK", "MIN_FREE_MB",
]


def run(cmd, env=None, timeout=120):
    e = os.environ.copy()
    for k in BASE_ENV_KEYS:
        e.pop(k, None)
    if env:
        e.update({k: str(v) for k, v in env.items()})
    return subprocess.run(cmd, env=e, capture_output=True, text=True,
                          timeout=timeout, cwd=str(REPO))


def write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class ScriptBasics(unittest.TestCase):
    def test_scripts_exist_and_syntax(self):
        for p in (GEN, LABEL, MERGE):
            self.assertTrue(p.is_file(), p)
            self.assertTrue(os.access(p, os.X_OK), f"{p} not executable")
        for p in (GEN, LABEL):
            r = run(["bash", "-n", str(p)])
            self.assertEqual(r.returncode, 0, r.stderr)
        r = run([PY, "-m", "py_compile", str(MERGE)])
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_help(self):
        r = run(["bash", str(GEN), "--help"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("GAMES", r.stdout)
        self.assertIn("SHARDS", r.stdout)
        r = run(["bash", str(LABEL), "--help"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("WORKERS", r.stdout)
        self.assertIn("DRY_RUN", r.stdout)
        r = run([PY, str(MERGE), "--help"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--add-logs", r.stdout)
        self.assertIn("--out", r.stdout)


class GenPlan(unittest.TestCase):
    def test_default_plan(self):
        r = run(["bash", str(GEN)], env={"DRY_RUN": 1})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("games=1000 shards=8 seed_base=10000", r.stdout)
        self.assertIn("out=" + str(REPO / "build/rh_miai_selfplay1000"), r.stdout)
        plans = [ln for ln in r.stdout.splitlines() if "plan p" in ln]
        self.assertEqual(len(plans), 8)
        for i, ln in enumerate(plans):
            self.assertIn(f"plan p{i} games=125 seed={10000 + i}", ln)

    def test_uneven_plan_and_agents(self):
        r = run(["bash", str(GEN)], env={"DRY_RUN": 1, "GAMES": 10, "SHARDS": 3, "SEED_BASE": 77})
        self.assertEqual(r.returncode, 0, r.stderr)
        plans = [ln for ln in r.stdout.splitlines() if "plan p" in ln]
        self.assertEqual([p.split("games=")[1].split()[0] for p in plans], ["4", "3", "3"])
        self.assertEqual([p.split("seed=")[1] for p in plans], ["77", "78", "79"])
        self.assertEqual(r.stdout.count("x:build/miai/riichi-4p-2613.safetensors:B"), 4)

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            r = run(["bash", str(GEN)], env={
                "DRY_RUN": 1, "OUT": out, "GAMES": 4, "SHARDS": 2,
                "DONE": Path(td) / "x.DONE", "FAILED": Path(td) / "x.FAILED",
            })
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(out.exists())


class LabelScript(unittest.TestCase):
    def _logs(self, td):
        logs = Path(td) / "logs"
        write(logs / "p0/0000.jsonl")
        write(logs / "p0/0001.jsonl")
        write(logs / "p1/0002.jsonl")
        (logs / "p2").mkdir(parents=True)  # empty shard dir is ignored
        return logs

    def test_dry_run_plan(self):
        with tempfile.TemporaryDirectory() as td:
            logs = self._logs(td)
            done = Path(td) / "gen.DONE"
            write(done)
            out = Path(td) / "labels"
            r = run(["bash", str(LABEL)], env={
                "DRY_RUN": 1, "LOGS": logs, "OUT": out, "WAIT_DONE": done,
                "LABELED_DONE": Path(td) / "labeled.DONE",
                "FAILED": Path(td) / "failed", "WORKERS": 1,
            })
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("would label p0 logs=2", r.stdout)
            self.assertIn("would label p1 logs=1", r.stdout)
            self.assertNotIn("would label p2", r.stdout)
            self.assertFalse(out.exists())

    def test_waits_for_done_then_times_out(self):
        with tempfile.TemporaryDirectory() as td:
            logs = self._logs(td)
            r = run(["bash", str(LABEL)], env={
                "LOGS": logs, "OUT": Path(td) / "labels",
                "WAIT_DONE": Path(td) / "missing.DONE",
                "LABELED_DONE": Path(td) / "labeled.DONE",
                "FAILED": Path(td) / "failed",
                "WAIT_GEN_TIMEOUT": 1, "WAIT_POLL": 1,
            })
            self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            self.assertIn("generation not done", r.stdout)

    def test_no_shards(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "logs").mkdir()
            r = run(["bash", str(LABEL)], env={
                "LOGS": Path(td) / "logs", "OUT": Path(td) / "labels",
                "WAIT_DONE": Path(td) / "x.DONE", "DRY_RUN": 1,
            })
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)


class MergeScript(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def make_base(self, name, shards=None):
        """shards: {shard: {game: content}}; every game gets a .jsonl and .npz."""
        shards = shards or {"p0": {"0000": "a", "0001": "b"}, "dg1": {"0000": "c"}}
        base = self.td / name
        for sh, games in shards.items():
            for g, content in games.items():
                write(base / "logs" / sh / f"{g}.jsonl", content)
                write(base / "labels" / sh / f"{g}.npz", "npz-" + content)
        return base

    def run_merge(self, base, out, add_logs=None, add_labels=None, extra=None):
        cmd = [PY, str(MERGE), "--base", str(base), "--out", str(out),
               "--val-out", str(self.td / (out.name + "_val.txt"))]
        if add_logs:
            cmd += ["--add-logs", str(add_logs), "--add-labels", str(add_labels)]
        if extra:
            cmd += [str(x) for x in extra]
        return run(cmd)

    def make_add(self, name, shards):
        add = self.td / name
        for sh, games in shards.items():
            for g, content in games.items():
                write(add / "logs" / sh / f"{g}.jsonl", content)
                write(add / "labels" / sh / f"{g}.npz", "npz-" + content)
        return add

    def load_manifest(self, out):
        return json.loads((out.parent / "manifest.json").read_text(encoding="utf-8"))

    def test_happy_path_symlink_and_val(self):
        base = self.make_base("base")
        val = self.td / "val_v1.txt"
        write(val, "p0/0000\ndg1/0000\n")
        add = self.make_add("add", {"p0": {"0000": "d"}, "p1": {"0000": "e"}})
        out = self.td / "v5" / "data"
        r = self.run_merge(base, out, add / "logs", add / "labels", ["--val", val])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(os.path.islink(out / "logs" / "p0"))
        self.assertTrue(os.path.islink(out / "labels" / "p0"))
        self.assertTrue((out / "logs" / "sp_p0" / "0000.jsonl").is_file())
        self.assertTrue((out / "labels" / "sp_p1" / "0000.npz").is_file())
        self.assertTrue((out / "logs" / "dg1" / "0000.jsonl").is_file())
        m = self.load_manifest(out)
        self.assertEqual(m["totals"], {
            "shards": 4, "base_games": 3, "added_games": 2,
            "logs": 5, "labels": 5, "paired": 5,
            "missing_labels": 0, "unpaired_labels": 0,
        })
        self.assertEqual(m["duplicates"]["group_count"], 0)
        self.assertEqual(m["errors"], [])
        self.assertEqual(m["val"]["games"], 2)
        self.assertEqual(m["val"]["missing"], [])
        val_out = self.td / "data_val.txt"
        self.assertEqual(val_out.read_text(encoding="utf-8"), "p0/0000\ndg1/0000\n")
        # base was not modified
        self.assertEqual(sorted(p.name for p in (base / "logs").iterdir()), ["dg1", "p0"])

    def test_copy_mode(self):
        base = self.make_base("base")
        add = self.make_add("add", {"p0": {"0000": "d"}})
        out = self.td / "v5" / "data"
        r = self.run_merge(base, out, add / "logs", add / "labels", ["--mode", "copy"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(os.path.islink(out / "logs" / "p0"))
        self.assertTrue((out / "labels" / "sp_p0" / "0000.npz").is_file())

    def test_duplicate_detection(self):
        base = self.make_base("base", {"p0": {"0000": "same"}})
        add = self.make_add("add", {"p0": {"0000": "same"}})
        out = self.td / "o1"
        r = self.run_merge(base, out, add / "logs", add / "labels")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        m = self.load_manifest(out)
        self.assertEqual(m["duplicates"]["group_count"], 1)
        self.assertEqual(m["duplicates"]["extra_copies"], 1)
        self.assertEqual(set(m["duplicates"]["groups"][0]), {"p0/0000", "sp_p0/0000"})
        # fail-on-duplicates -> exit 1 but tree still written and visible
        out2 = self.td / "o2"
        r = self.run_merge(base, out2, add / "logs", add / "labels", ["--fail-on-duplicates"])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.load_manifest(out2)["duplicates"]["group_count"], 1)
        # skip-hash
        out3 = self.td / "o3"
        r = self.run_merge(base, out3, add / "logs", add / "labels", ["--skip-hash"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        m = self.load_manifest(out3)
        self.assertTrue(m["duplicates"]["skipped"])
        self.assertEqual(m["duplicates"]["group_count"], 0)

    def test_missing_and_unpaired_labels(self):
        base = self.make_base("base", {"p0": {"0000": "a"}})
        (base / "labels" / "p0" / "0000.npz").unlink()
        out = self.td / "o1"
        r = self.run_merge(base, out)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        m = self.load_manifest(out)
        self.assertEqual(m["totals"]["missing_labels"], 1)
        self.assertEqual(m["totals"]["paired"], 0)
        self.assertEqual(m["shards"]["p0"]["missing_labels"], ["0000"])

        base2 = self.make_base("base2", {"p0": {"0000": "a"}})
        write(base2 / "labels" / "p0" / "9999.npz", "extra")
        out2 = self.td / "o2"
        r = self.run_merge(base2, out2)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        m = self.load_manifest(out2)
        self.assertEqual(m["totals"]["unpaired_labels"], 1)
        self.assertEqual(m["shards"]["p0"]["unpaired_labels"], ["9999"])

    def test_val_missing_entry(self):
        base = self.make_base("base", {"p0": {"0000": "a"}})
        val = self.td / "val.txt"
        write(val, "p0/0000\np0/9999\nbogus\n")
        out = self.td / "v5" / "data"
        r = self.run_merge(base, out, extra=["--val", val])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        m = self.load_manifest(out)
        self.assertEqual(m["val"]["missing"], ["p0/9999", "bogus"])

    def test_refusals(self):
        base = self.make_base("base")
        add = self.make_add("add", {"p0": {"0000": "d"}})
        # out inside base
        r = self.run_merge(base, base / "data")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertFalse((base / "data").exists())
        # out == base
        r = self.run_merge(base, base)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        # add-logs without add-labels
        r = run([PY, str(MERGE), "--base", str(base), "--add-logs", str(add / "logs"),
                 "--out", str(self.td / "x")])
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        # non-empty out refused, then replaced with --force
        out = self.td / "occupied"
        write(out / "junk.txt", "junk")
        r = self.run_merge(base, out)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        r = self.run_merge(base, out, add / "logs", add / "labels", ["--force"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse((out / "junk.txt").exists())
        self.assertEqual(self.load_manifest(out)["totals"]["logs"], 4)
        # prefix collision when prefix is empty
        r = self.run_merge(base, self.td / "col", add / "logs", add / "labels",
                           ["--add-prefix", ""])
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("collision", r.stderr)

    def test_added_shard_without_labels_refused(self):
        base = self.make_base("base")
        add = self.make_add("add", {"p0": {"0000": "d"}})
        shutil.rmtree(add / "labels" / "p0")
        r = self.run_merge(base, self.td / "o", add / "logs", add / "labels")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("no label dir", r.stderr)


if __name__ == "__main__":
    unittest.main()
