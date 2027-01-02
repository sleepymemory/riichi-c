#!/usr/bin/env python3
"""Evaluate heterogeneous-table results: per-engine metrics and game-clustered pairs.

输入格式（`tools/rh_table.py` 的输出，或任意兼容 jsonl）：
  * shard 目录里的 `summary.json`（`by_engine` 聚合，旧输出也兼容）；
  * shard 目录里的 `games.jsonl` / `results.jsonl`：一局一行，
    ``{"game": 0, "seed": 5, "players": [{"seat": 0, "engine": "p:x.pt",
    "rank": 1, "score": 25000}, ...]}``；
    也接受 ``{"engines": [...], "ranks": [...], "scores": [...]}`` 的平行数组；
  * 单个 jsonl 文件，或包含若干 shard 子目录的根目录。

统计口径：
  * 每个引擎的 avg_rank/avg_score/1-4 位率按“座位次”计数（与 rh_table 的
    `by_engine` 一致；同一引擎在一局坐多席就计多次）。
  * 配对差按**局** cluster：一场游戏里同一引擎坐多席时先取该引擎在该局的
    平均顺位/点数，再做 引擎−基准 的配对差。每局只贡献一个差值，避免把同一
    局的 4 个座位当独立样本（那会把 SE 低估约 2 倍）。
  * SE 为样本标准差 / sqrt(n)，t = mean / SE，95% CI 用 t 分布临界值
    （自由度 n−1，不是正态 1.96）。n<2 时无法估计 SE，返回 None。

CLI:
  python tools/eval_stats.py OUT_DIR [SHARD_DIR ...] \
      [--baseline LABEL] [--pairwise] [--json]
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import os
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# t distribution (only what the 95% CI needs; no scipy dependency)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    maxit = 300
    eps = 3e-14
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """Student-t CDF P(T <= t)."""
    if df <= 0:
        raise ValueError("df must be positive")
    if t == 0:
        return 0.5
    if math.isinf(t):
        return 1.0 if t > 0 else 0.0
    x = df / (df + t * t)
    tail = 0.5 * _betai(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


@functools.lru_cache(maxsize=256)
def t_critical_95(df: int) -> float:
    """Two-sided 95% Student-t critical value t_{0.975, df}."""
    if df <= 0:
        raise ValueError("df must be >= 1")
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < 0.975:
        hi *= 2.0
        if hi > 1e12:  # pragma: no cover - numerical safety
            return hi
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < 0.975:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# loading / normalizing
# ---------------------------------------------------------------------------

def normalize_row(row, default_shard: str = "", index: int = 0) -> dict:
    """Normalize one game row into ``{"shard","game","seed","players"}``."""
    if not isinstance(row, dict):
        raise ValueError(f"row must be a dict, got {type(row).__name__}")
    players_raw = row.get("players")
    if players_raw is None:
        engs = row.get("engines", row.get("labels"))
        ranks = row.get("ranks")
        scores = row.get("scores")
        if not (isinstance(engs, list) and isinstance(ranks, list)
                and isinstance(scores, list)
                and len(engs) == len(ranks) == len(scores) and engs):
            raise ValueError(
                "row needs either 'players' or equal-length engines/ranks/scores")
        seats = row.get("seats")
        if not isinstance(seats, list) or len(seats) != len(engs):
            seats = list(range(len(engs)))
        players_raw = [
            {"seat": seats[i], "engine": engs[i], "rank": ranks[i],
             "score": scores[i]}
            for i in range(len(engs))
        ]
    if not isinstance(players_raw, list) or not players_raw:
        raise ValueError("row has no players")
    players = []
    for k, p in enumerate(players_raw):
        if not isinstance(p, dict):
            raise ValueError(f"player {k} is not a dict")
        engine = p.get("engine", p.get("label", p.get("agent")))
        if engine is None:
            raise ValueError(f"player {k} has no engine/label")
        if p.get("rank") is None or p.get("score") is None:
            raise ValueError(f"player {k} missing rank/score")
        players.append({
            "seat": p.get("seat", k),
            "engine": str(engine),
            "rank": int(p["rank"]),
            "score": float(p["score"]),
        })
    return {
        "shard": str(row.get("shard", default_shard)),
        "game": row.get("game", row.get("game_id", index)),
        "seed": row.get("seed"),
        "players": players,
    }


def _read_jsonl(path: str, default_shard: str = "") -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rows.append(normalize_row(json.loads(line), default_shard, i))
    return rows


def _load_one_dir(d: Path, sources: list[str], rows: list[dict],
                  summaries: list[dict]) -> None:
    shard_name = d.name
    summary_path = d / "summary.json"
    loaded_any = False
    if summary_path.is_file():
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "by_engine" in raw:
            summaries.append({"shard": shard_name, "summary": raw})
            loaded_any = True
    for name in ("games.jsonl", "results.jsonl"):
        gp = d / name
        if gp.is_file():
            rows.extend(_read_jsonl(str(gp), shard_name))
            loaded_any = True
            break
    if loaded_any:
        sources.append(str(d))
        return
    # Root directory with shard subdirectories.
    children = sorted(p for p in d.iterdir() if p.is_dir())
    for child in children:
        if (child / "summary.json").is_file() or \
                (child / "games.jsonl").is_file() or \
                (child / "results.jsonl").is_file():
            _load_one_dir(child, sources, rows, summaries)


def load_results(paths) -> dict:
    """Load rows and/or summary.json aggregates from files/directories."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    rows: list[dict] = []
    summaries: list[dict] = []
    sources: list[str] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"结果路径不存在: {raw}")
        if p.is_file():
            if p.suffix == ".jsonl":
                rows.extend(_read_jsonl(str(p), p.stem))
                sources.append(str(p))
            elif p.suffix == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "by_engine" in data:
                    summaries.append({"shard": p.parent.name, "summary": data})
                elif isinstance(data, list):
                    for i, r in enumerate(data):
                        rows.append(normalize_row(r, p.parent.name, i))
                elif isinstance(data, dict) and "players" in data:
                    rows.append(normalize_row(data, p.parent.name, 0))
                else:
                    raise ValueError(f"无法识别的结果 JSON: {raw}")
                sources.append(str(p))
            else:
                raise ValueError(f"不支持的结果文件类型: {raw}")
        else:
            _load_one_dir(p, sources, rows, summaries)
    return {"rows": rows, "summaries": summaries, "sources": sources}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def paired_stats(diffs) -> dict:
    """Mean / SE / t / 95% CI of paired differences (cluster = one game)."""
    vals = [float(v) for v in diffs]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "se": None, "t": None,
                "ci_low": None, "ci_high": None, "ci95": None}
    mean = sum(vals) / n
    if n < 2:
        return {"n": n, "mean": mean, "sd": None, "se": None, "t": None,
                "ci_low": None, "ci_high": None, "ci95": None}
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    if se > 0:
        t = mean / se
    else:
        t = 0.0 if mean == 0 else math.copysign(math.inf, mean)
    crit = t_critical_95(n - 1)
    half = crit * se
    return {
        "n": n, "mean": mean, "sd": sd, "se": se, "t": t,
        "ci_low": mean - half, "ci_high": mean + half,
        "ci95": [mean - half, mean + half],
    }


def _new_engine_acc() -> dict:
    return {"games": 0, "rank_sum": 0.0, "score_sum": 0.0,
            "ranks": {"1": 0, "2": 0, "3": 0, "4": 0}}


def _add_engine_counts(acc: dict, n: int, rank_sum: float, score_sum: float,
                       ranks: dict) -> None:
    acc["games"] += n
    acc["rank_sum"] += rank_sum
    acc["score_sum"] += score_sum
    for k in ("1", "2", "3", "4"):
        acc["ranks"][k] += int(ranks.get(k, 0))


def aggregate(rows, summaries=None, engine_order=None) -> dict:
    """Per-engine metrics. Rows are authoritative; summary.json fills gaps."""
    order: list[str] = []
    accs: dict[str, dict] = {}

    def ensure(engine: str):
        if engine not in accs:
            accs[engine] = _new_engine_acc()
            order.append(engine)
        return accs[engine]

    row_shards = set()
    for row in rows:
        shard = row.get("shard", "")
        row_shards.add(shard)
        for p in row["players"]:
            acc = ensure(p["engine"])
            rk = str(int(p["rank"]))
            rank_sum = float(p["rank"])
            score_sum = float(p["score"])
            _add_engine_counts(acc, 1, rank_sum, score_sum, {rk: 1})

    for sm in summaries or []:
        if sm.get("shard") in row_shards:
            continue  # rows already covered this shard; don't double count
        for engine, v in sm["summary"].get("by_engine", {}).items():
            acc = ensure(engine)
            n = int(v.get("games", 0))
            if n <= 0:
                continue
            avg_rank = float(v.get("avg_rank"))
            avg_score = float(v.get("avg_score"))
            _add_engine_counts(acc, n, avg_rank * n, avg_score * n,
                               v.get("ranks") or {})

    if engine_order:
        final_order = [e for e in engine_order if e in accs] + \
                      [e for e in order if e not in engine_order]
    else:
        final_order = order
    out = {}
    for engine in final_order:
        a = accs[engine]
        n = a["games"]
        if n <= 0:
            continue
        ranks = {k: int(a["ranks"][k]) for k in ("1", "2", "3", "4")}
        out[engine] = {
            "games": n,
            "avg_rank": a["rank_sum"] / n,
            "avg_score": a["score_sum"] / n,
            "ranks": ranks,
            "rank_rate": {k: (ranks[k] / n) for k in ("1", "2", "3", "4")},
        }
    return out


def _engine_game_means(rows) -> dict:
    """{(shard, game): {engine: {"rank": mean, "score": mean}}}"""
    per_game: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        key = (row.get("shard", ""), str(row.get("game")))
        bucket = per_game.setdefault(key, {})
        by_engine: dict[str, list] = {}
        for p in row["players"]:
            by_engine.setdefault(p["engine"], []).append(p)
        for engine, ps in by_engine.items():
            entry = bucket.setdefault(engine, {"ranks": [], "scores": []})
            entry["ranks"].extend(float(p["rank"]) for p in ps)
            entry["scores"].extend(float(p["score"]) for p in ps)
    out = {}
    for key, bucket in per_game.items():
        out[key] = {
            e: {"rank": sum(v["ranks"]) / len(v["ranks"]),
                "score": sum(v["scores"]) / len(v["scores"])}
            for e, v in bucket.items()
        }
    return out


def _pair_from_means(per_game: dict, a: str, b: str) -> dict:
    dr, ds = [], []
    for key in sorted(per_game, key=lambda k: (str(k[0]), str(k[1]))):
        bucket = per_game[key]
        if a in bucket and b in bucket:
            dr.append(bucket[a]["rank"] - bucket[b]["rank"])
            ds.append(bucket[a]["score"] - bucket[b]["score"])
    return {
        "a": a, "b": b,
        "n_games": len(dr),
        "rank": paired_stats(dr),
        "score": paired_stats(ds),
    }


def compute_pairs(rows, engine_order) -> list[dict]:
    """All unordered engine pairs, direction a−b with a before b in engine_order."""
    per_game = _engine_game_means(rows)
    pairs = []
    for a, b in itertools.combinations(list(engine_order), 2):
        pairs.append(_pair_from_means(per_game, a, b))
    return pairs


def summarize(paths, baseline=None, engine_order=None) -> dict:
    """Load paths and return a full report (engine metrics + pairs)."""
    data = load_results(paths)
    rows, summaries = data["rows"], data["summaries"]
    warnings: list[str] = []
    if rows and summaries:
        # fine: summaries fill shards without rows
        pass
    engines = aggregate(rows, summaries, engine_order)
    order = list(engines.keys())
    if not order:
        return {"engines": {}, "engine_order": [], "baseline": baseline,
                "vs_baseline": [], "pairwise": [], "sources": data["sources"],
                "warnings": ["没有可用的结果（需要 summary.json 或 games.jsonl）"]}
    if baseline is None:
        baseline = order[0]
    if baseline not in engines:
        raise ValueError(
            f"基线 {baseline!r} 不在结果里；可用引擎: {', '.join(order)}")
    if not rows:
        warnings.append(
            "只有 summary.json（无逐局 games.jsonl），无法计算按局配对的 SE/t/CI")
        pairs = []
    else:
        pairs = compute_pairs(rows, order)
    vs_baseline = []
    for p in pairs:
        a, b = p["a"], p["b"]
        if a == baseline:
            vs_baseline.append({
                "engine": b, "baseline": a, "n_games": p["n_games"],
                "rank": p["rank"], "score": p["score"],
                "diff_rank": _neg_stats(p["rank"]),
                "diff_score": _neg_stats(p["score"]),
            })
        elif b == baseline:
            vs_baseline.append({
                "engine": a, "baseline": b, "n_games": p["n_games"],
                "rank": p["rank"], "score": p["score"],
                "diff_rank": p["rank"], "diff_score": p["score"],
            })
    return {
        "engines": engines,
        "engine_order": order,
        "baseline": baseline,
        "vs_baseline": vs_baseline,
        "pairwise": pairs,
        "sources": data["sources"],
        "warnings": warnings,
    }


def _neg_stats(st: dict) -> dict:
    out = dict(st)
    for k in ("mean", "ci_low", "ci_high"):
        if out.get(k) is not None:
            out[k] = -out[k]
    if out.get("ci95") is not None:
        out["ci95"] = [-out["ci95"][1], -out["ci95"][0]]
    if out.get("t") is not None:
        out["t"] = -out["t"]
    return out


# ---------------------------------------------------------------------------
# formatting / CLI
# ---------------------------------------------------------------------------

def _fmt(x, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{nd}f}"


def format_report(report: dict, show_pairwise: bool = False) -> str:
    lines = []
    engines = report.get("engines") or {}
    order = report.get("engine_order") or list(engines)
    if not engines:
        lines.append("没有可用结果")
        for w in report.get("warnings") or []:
            lines.append(f"WARNING: {w}")
        return "\n".join(lines)
    lines.append(f"{'engine':52s} {'games':>6s} {'avg_rank':>8s} "
                 f"{'avg_score':>10s}  {'1位':>6s} {'2位':>6s} {'3位':>6s} {'4位':>6s}")
    for e in order:
        if e not in engines:
            continue
        v = engines[e]
        rr = v["rank_rate"]
        lines.append(
            f"{e[:52]:52s} {v['games']:6d} {_fmt(v['avg_rank']):>8s} "
            f"{_fmt(v['avg_score'], 1):>10s}  "
            + " ".join(f"{rr[k]*100:5.1f}%" for k in ("1", "2", "3", "4")))
    base = report.get("baseline")
    vs = report.get("vs_baseline") or []
    if vs:
        lines.append("")
        lines.append(f"按局配对差（引擎 − 基线 {base}；rank 负=引擎更好，score 正=引擎更好）")
        lines.append(f"{'engine':48s} {'n':>5s} {'d_rank':>8s} {'SE':>7s} "
                     f"{'t':>7s} {'95%CI_rank':>22s} {'d_score':>9s}")
        for item in vs:
            r = item["diff_rank"]
            s = item["diff_score"]
            ci = "n/a" if r.get("ci_low") is None else \
                f"[{_fmt(r['ci_low'], 3)}, {_fmt(r['ci_high'], 3)}]"
            lines.append(
                f"{item['engine'][:48]:48s} {item['n_games']:5d} "
                f"{_fmt(r.get('mean')):>8s} {_fmt(r.get('se')):>7s} "
                f"{_fmt(r.get('t'), 2):>7s} {ci:>22s} "
                f"{_fmt(s.get('mean'), 1):>9s}")
    if show_pairwise and report.get("pairwise"):
        lines.append("")
        lines.append("两两配对差矩阵（rank: 行 − 列；负=行更好；括号内 n 局）")
        mat = {}
        for p in report["pairwise"]:
            mat[(p["a"], p["b"])] = p["rank"]
            mat[(p["b"], p["a"])] = _neg_stats(p["rank"])
        head = " " * 24 + "".join(f"{e[:14]:>16s}" for e in order)
        lines.append(head)
        for a in order:
            cells = []
            for b in order:
                if a == b:
                    cells.append(f"{'-':>16s}")
                else:
                    st = mat.get((a, b)) or {}
                    cells.append(f"{_fmt(st.get('mean'), 3)+'('+str(st.get('n',0))+')':>16s}")
            lines.append(f"{a[:23]:23s} " + "".join(cells))
    for w in report.get("warnings") or []:
        lines.append(f"WARNING: {w}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="shard 目录 / 结果目录 / jsonl / summary.json")
    ap.add_argument("--baseline", default=None, help="基线引擎 label（默认第一个引擎）")
    ap.add_argument("--pairwise", action="store_true", help="打印两两配对差矩阵")
    ap.add_argument("--json", action="store_true", help="输出完整 JSON 报告")
    args = ap.parse_args(argv)
    try:
        report = summarize(args.paths, baseline=args.baseline)
    except (ValueError, FileNotFoundError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        print(format_report(report, show_pairwise=args.pairwise))
    return 0


if __name__ == "__main__":
    sys.exit(main())
