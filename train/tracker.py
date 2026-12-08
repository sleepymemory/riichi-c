"""训练运行的记录与复盘工具。

每个 run 一个目录，自包含：

    runs/<name>/
        config.json     启动参数 + 模型结构
        metrics.jsonl   每次 log/val/save 一行（机器可读）
        saves.md        每次保存一张表（人眼复盘）
        card.md         这一轮的摘要卡
        step-*.pt       检查点

所有 run 汇总到 `train/TRAINING-LOG.md`（随仓库提交，便于对比历史）。
`runs/` 本身在 .gitignore 里，检查点/日志不会进仓库。

用法（一般由 train_rl.py / run_round.sh 调用）：

    from train.tracker import RunLogger
    run = RunLogger("rl1", config={...})
    run.log(step=100, loss=1.2, td=0.9)
    run.save(step=2000, path="runs/rl1/step-00002000.pt", loss=1.1, td=0.8)
    run.eval(step=2000, avg_rank=2.61, avg_pt=-8.1, games=200)
    run.finish(note="round 1")

记录一次外部 1v3 评测：

    python3 -m train.tracker --run-dir runs/rl1 --eval-json path/to/result.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import pathlib
import subprocess
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_RUNS = _ROOT / "runs"
_LOG = _ROOT / "train" / "TRAINING-LOG.md"

_SAVE_HEADER = (
    "# saves\n\n"
    "| time | step | loss | td | cql | aux | lr | samples/s | file |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
)


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=_ROOT, capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else "n/a"
    except Exception:
        return "n/a"


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


class RunLogger:
    def __init__(self, name: str, config: dict, run_dir: str | pathlib.Path | None = None):
        self.name = name
        self.dir = pathlib.Path(run_dir) if run_dir else _RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)

        self.config = dict(config)
        self.config.setdefault("git", _git("rev-parse", "--short", "HEAD"))
        self.config.setdefault("git_dirty", _git("status", "--porcelain") != "")
        (self.dir / "config.json").write_text(
            json.dumps(self.config, indent=2, ensure_ascii=False) + "\n"
        )

        self.metrics_path = self.dir / "metrics.jsonl"
        self.saves_path = self.dir / "saves.md"
        if not self.saves_path.exists():
            self.saves_path.write_text(_SAVE_HEADER)
        self.started = _now()
        self.best_rank: float | None = None
        self.last: dict = {}

    # ---- 基础记录 ----
    def log(self, step: int, event: str = "train", **kw) -> dict:
        rec = {"t": _now(), "step": int(step), "event": event}
        rec.update({k: v for k, v in kw.items() if v is not None})
        with self.metrics_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.last = rec
        return rec

    def save(self, step: int, path: str | pathlib.Path, **kw) -> dict:
        rec = self.log(step, event="save", file=pathlib.Path(path).name, **kw)
        cols = ("loss", "td", "cql", "aux", "lr", "sps")
        row = "| " + rec["t"] + " | " + str(step) + " | " + \
              " | ".join(_fmt(rec.get(k)) for k in cols) + \
              f" | `{pathlib.Path(path).name}` |\n"
        with self.saves_path.open("a") as f:
            f.write(row)
        return rec

    def eval(self, step: int, avg_rank: float, avg_pt: float, games: int,
             label: str = "1v3") -> dict:
        if self.best_rank is None or avg_rank < self.best_rank:
            self.best_rank = float(avg_rank)
        return self.log(step, event="eval", label=label, avg_rank=float(avg_rank),
                        avg_pt=float(avg_pt), games=int(games))

    # ---- 收尾 ----
    def finish(self, note: str = "") -> pathlib.Path:
        card = self.dir / "card.md"
        lines = [
            f"# {self.name}", "",
            f"- updated: {_now()}",
            f"- dir: `{self.dir}`",
            f"- best avg_rank: {self.best_rank if self.best_rank is not None else 'n/a'}",
            "",
            "## config", "", "```json",
            json.dumps(self.config, indent=2, ensure_ascii=False),
            "```", "",
            "## last", "", "```json",
            json.dumps(self.last, indent=2, ensure_ascii=False),
            "```", "",
            "## files", "",
            "- `metrics.jsonl` / `saves.md` / `step-*.pt` / `final.pt`",
        ]
        if note:
            lines += ["", "## note", "", note]
        card.write_text("\n".join(lines) + "\n")

        # 汇总到随仓库提交的 TRAINING-LOG.md
        if not _LOG.exists():
            _LOG.write_text(
                "# Training log\n\n"
                "| date | run | steps | best avg_rank | note |\n"
                "|---|---|---|---|---|\n"
            )
        existing = _LOG.read_text()
        if f"| {self.name} |" in existing:
            rows = [ln for ln in existing.splitlines()
                    if f"| {self.name} |" not in ln]
            _LOG.write_text("\n".join(rows) + "\n")
        row = (f"| {_now()[:10]} | {self.name} | {self.last.get('step', '')} | "
               f"{self.best_rank if self.best_rank is not None else ''} | "
               f"{note.replace('|', '/')} |\n")
        with _LOG.open("a") as f:
            f.write(row)
        return card


def record_eval(run_dir: pathlib.Path, result_path: pathlib.Path) -> dict:
    """把 train/play_vs.py 写出的 result.json 记进 run。"""
    data = json.loads(pathlib.Path(result_path).read_text())
    run_dir = pathlib.Path(run_dir)
    name = run_dir.name
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    run = RunLogger(name, cfg, run_dir=run_dir)
    run.eval(step=int(cfg.get("max_steps", 0)), avg_rank=data["avg_rank"],
             avg_pt=data.get("avg_pt", 0.0), games=data.get("games", 0))
    run.finish(note=f"eval recorded from {result_path}")
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--eval-json", required=True)
    a = ap.parse_args()
    d = record_eval(pathlib.Path(a.run_dir), pathlib.Path(a.eval_json))
    print(f"recorded: avg_rank={d['avg_rank']:.3f} avg_pt={d.get('avg_pt', 0):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
