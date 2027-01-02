#!/usr/bin/env python3
"""Unified external-model tournament runner (shards + game-clustered stats).

把一批外部/内部引擎规格切成 K 个 shard，每个 shard 作为独立子进程运行
`tools/rh_table.py`（座位轮换规则与 rh_table 相同：seat s = specs[(gi+s)%4]），
然后用 `tools/eval_stats.py` 合并 per-engine 指标和按局配对的差值。

Seed 规则（可追溯到唯一 seed）：
    global_game_index = sum(前 i 个 shard 的局数) + 本 shard 内局号 gi
    game_seed         = --seed-base + global_game_index
每个 shard 以 `--seed <shard_start> --per-game-seed` 调 rh_table，使局号 gi 的
Env 种子恰为 shard_start + gi。manifest.json 记录每个 shard 的 seed_start/seed_end。

示例：
    ~/.venvs/riichienv/bin/python tools/ext_tournament.py \
      --agents "p:/tmp/io_repos/weights/pxr_v1.3.pt,x:build/miai/riichi-4p-H-2613.safetensors:H,x:build/miai/riichi-4p-2613.safetensors:B,x:build/miai/riichi-4p-2613.safetensors:B" \
      --games 8 --shards 2 --seed-base 20270101 --out build/ext_tournament_pxr_miai

退出码：0 全部成功；1 有 shard 失败/引擎缺失（仍打印已有统计）；
2 参数错误或预检发现适配器/权重/环境不可用（不会启动任何子进程）。
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import rh_table  # noqa: E402
import eval_stats  # noqa: E402

DEFAULT_JAVA_HOME = "/tmp/epsbridge/jdk-21.0.13.1+2"
DEFAULT_EPSILON_JAR = "/tmp/epsbridge/epsilon-prism-linux.jar"
DEFAULT_RIICHILM_REPO = "/tmp/io_repos/RiichiLM"
DEFAULT_RIICHILM_PYTHON = "/tmp/venv-riichilm/bin/python"


# ---------------------------------------------------------------------------
# planning / commands / env
# ---------------------------------------------------------------------------

def plan_shards(games: int, shards: int, seed_base: int, out: str) -> list[dict]:
    """Split `games` evenly across `shards`; contiguous, unique game seeds."""
    if games < 1:
        raise ValueError("--games 必须 >= 1")
    if shards < 1:
        raise ValueError("--shards 必须 >= 1")
    if games < shards:
        raise ValueError(f"--games ({games}) 不能小于 --shards ({shards})（每 shard 至少 1 局）")
    counts = [games // shards + (1 if i < games % shards else 0)
              for i in range(shards)]
    plan = []
    seed = int(seed_base)
    for i, n in enumerate(counts):
        plan.append({
            "index": i,
            "dir": os.path.join(out, f"s{i:04d}"),
            "games": n,
            "seed_start": seed,
            "seed_end": seed + n - 1,
        })
        seed += n
    return plan


def build_shard_cmd(interp: str, agents: str, games: int, seed: int,
                    shard_dir: str, game_mode: int = 2, keep_log: bool = True,
                    nice: int = 10) -> list[str]:
    cmd = [
        interp, os.path.join(HERE, "rh_table.py"),
        "--agents", agents,
        "--games", str(int(games)),
        "--seed", str(int(seed)),
        "--out", shard_dir,
        "--game-mode", str(int(game_mode)),
        "--per-game-seed",
    ]
    if not keep_log:
        cmd.append("--no-log")
    if nice and nice > 0:
        cmd = ["nice", "-n", str(int(nice))] + cmd
    return cmd


def build_env(omp: int = 2, base: dict | None = None) -> dict:
    """Child-process env: OMP_NUM_THREADS=<omp> + convenience defaults."""
    env = dict(os.environ if base is None else base)
    env["OMP_NUM_THREADS"] = str(int(omp))
    # 只在用户未显式设置时补上本机已验证的默认路径；用户设置优先。
    if not env.get("JAVA_HOME") and os.path.isdir(DEFAULT_JAVA_HOME):
        env["JAVA_HOME"] = DEFAULT_JAVA_HOME
    if not env.get("EPSILON_JAR") and os.path.isfile(DEFAULT_EPSILON_JAR):
        env["EPSILON_JAR"] = DEFAULT_EPSILON_JAR
    return env


def _run_check(interp: str, code: str, env: dict, timeout: int = 120):
    """Run a tiny import/capability probe in the child interpreter."""
    try:
        cp = subprocess.run([interp, "-c", code], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    if cp.returncode == 0:
        return True, ""
    text = (cp.stderr or cp.stdout or "").strip().splitlines()
    msg = text[-1] if text else f"rc={cp.returncode}"
    return False, msg


def preflight_availability(specs: list[dict], interp: str, env: dict,
                           timeout: int = 120) -> list[str]:
    """Return human-readable error strings for unavailable adapters/weights.

    Never instantiates heavy models: only stat checks + light import probes
    (PXR package import, Epsilon Java/JAR lookup, Tanyao/MIAI import)."""
    errors: list[str] = []
    checked: set[str] = set()
    for sp in specs:
        kind, label = sp["kind"], sp["label"]
        path = os.path.expanduser(sp["path"])
        if kind in rh_table.EXT_MODULES:
            mod_name = rh_table.EXT_MODULES[kind]
            mod_path = os.path.join(HERE, mod_name + ".py")
            if not os.path.isfile(mod_path):
                errors.append(
                    f"{label}: 适配器 tools/{mod_name}.py 不存在（该引擎尚未合入当前检出），"
                    f"规格 {kind}: 暂不可用")
                continue
        if kind == "g":
            # hongdp skeleton always explains itself (weights unavailable / no LICENSE).
            try:
                mod = importlib.import_module("ext_hongdp")
                mod.create_agent(0, sp)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{label}: {exc}")
            continue
        if not os.path.exists(path):
            errors.append(f"{label}: 权重/模型路径不存在: {sp['path']}")
            continue
        if kind in checked:
            continue
        checked.add(kind)
        if kind == "p":
            ok, msg = _run_check(
                interp,
                "import sys; sys.path.insert(0, 'tools'); import ext_pxr; "
                "ext_pxr.import_pxr(); print('ok')", env, timeout)
            if not ok:
                errors.append(
                    f"{label}: PXR 运行库不可导入（安装 pxr-mahjong 并设 PXR_SITE，"
                    f"或使用默认 /tmp/pxr_env）: {msg}")
        elif kind == "e":
            ok, msg = _run_check(
                interp,
                "import sys; sys.path.insert(0, 'tools'); import ext_epsilon as e; "
                "print(e._find_java()); print(e._find_jar())", env, timeout)
            if not ok:
                errors.append(
                    f"{label}: Epsilon 需要 Java 21 与 JAR（设 JAVA_HOME/EPSILON_JAR）: {msg}")
        elif kind == "t":
            ok, msg = _run_check(
                interp,
                "import sys; sys.path.insert(0, 'tools'); import ext_tanyao; print('ok')",
                env, timeout)
            if not ok:
                errors.append(f"{label}: Tanyao 适配器不可导入: {msg}")
        elif kind == "l":
            repo = env.get("RH_RIICHILM_REPO") or DEFAULT_RIICHILM_REPO
            py = env.get("RH_RIICHILM_PYTHON") or (
                DEFAULT_RIICHILM_PYTHON
                if os.path.isfile(DEFAULT_RIICHILM_PYTHON) else interp)
            if not os.path.isdir(os.path.join(repo, "src", "mahjong")):
                errors.append(f"{label}: RiichiLM 源码目录不可用: {repo}"
                              "（设 RH_RIICHILM_REPO 指向 clone）")
            if not os.path.exists(py):
                errors.append(f"{label}: RiichiLM Python 不存在: {py}"
                              "（设 RH_RIICHILM_PYTHON）")
        elif kind == "x":
            ok, msg = _run_check(
                interp,
                "import sys; sys.path.insert(0, 'tools'); import riichienv_miai as r; "
                "r.load_library(); print('ok')", env, timeout)
            if not ok:
                errors.append(
                    f"{label}: MIAI 运行库不可用（build/miai 或 MIAI_DIR/MIAI_LIB）: {msg}")
    return errors


def run_subprocess(cmd: list[str], env: dict):
    """Indirection so tests can mock shard execution."""
    return subprocess.run(cmd, env=env, cwd=ROOT)


# ---------------------------------------------------------------------------
# manifest / coverage
# ---------------------------------------------------------------------------

def _write_manifest(path: str, manifest: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _count_by_shard_engine(rows) -> dict:
    counts: dict[tuple, int] = {}
    seats: dict[tuple, set] = {}
    for row in rows:
        shard = row.get("shard", "")
        for p in row["players"]:
            key = (shard, p["engine"])
            counts[key] = counts.get(key, 0) + 1
            seats.setdefault(key, set()).add(int(p["seat"]))
    return {"counts": counts, "seats": seats}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="run rh_table shards and merge ext stats")
    ap.add_argument("--agents", required=True,
                    help="逗号分隔的 rh_table spec：m:/r:/x:/p:/t:/e:/l:/g:")
    ap.add_argument("--games", type=int, default=200, help="总对局数（均分到 shards）")
    ap.add_argument("--shards", type=int, default=1, help="并行/独立 shard 数（当前顺序执行）")
    ap.add_argument("--seed-base", type=int, default=1,
                    help="全局第 0 局的 seed；第 g 局 seed = seed_base + g")
    ap.add_argument("--out", required=True, help="输出根目录（必须不存在或为空）")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--no-log", dest="keep_log", action="store_false",
                     help="不写每局牌谱 {gi}.jsonl（games.jsonl 小结果仍写）")
    grp.add_argument("--keep-log", dest="keep_log", action="store_true",
                     help="保留每局牌谱（默认）")
    ap.set_defaults(keep_log=True)
    ap.add_argument("--nice", type=int, default=10, help="nice 值（0=不加 nice）")
    ap.add_argument("--omp", type=int, default=2, help="子进程 OMP_NUM_THREADS")
    ap.add_argument("--interp", default="~/.venvs/riichienv/bin/python",
                    help="运行 rh_table.py 的解释器")
    ap.add_argument("--game-mode", type=int, default=2, help="riichienv game mode（默认半庄）")
    ap.add_argument("--baseline", default=None,
                    help="配对差基线 engine label（默认第一个 spec 的 label）")
    ap.add_argument("--preflight-timeout", type=int, default=120)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    interp = os.path.expanduser(args.interp)
    if os.path.sep in interp or not shutil.which(interp):
        if not os.path.isfile(interp) or not os.access(interp, os.X_OK):
            print(f"[错误] 解释器不存在或不可执行: {interp}", file=sys.stderr)
            return 2
    else:
        interp = shutil.which(interp) or interp

    raw_specs = [s.strip() for s in args.agents.split(",") if s.strip()]
    if not raw_specs:
        print("[错误] --agents 为空", file=sys.stderr)
        return 2
    try:
        specs = [rh_table.parse_spec(s) for s in raw_specs]
    except ValueError as exc:
        print(f"[错误] spec 解析失败: {exc}", file=sys.stderr)
        return 2
    labels: list[str] = []
    for sp in specs:
        if sp["label"] not in labels:
            labels.append(sp["label"])

    try:
        plan = plan_shards(args.games, args.shards, args.seed_base, args.out)
    except ValueError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2
    if args.omp < 1:
        print("[错误] --omp 必须 >= 1", file=sys.stderr)
        return 2
    if args.nice < 0:
        print("[错误] --nice 必须 >= 0", file=sys.stderr)
        return 2

    out = os.path.abspath(os.path.expanduser(args.out))
    if os.path.exists(out) and os.listdir(out):
        print(f"[错误] --out 目录非空（避免把旧 shard 混进统计）: {out}\n"
              "       请换一个输出目录，或自行清理后重跑。", file=sys.stderr)
        return 2

    env = build_env(args.omp)
    print("[preflight] 检查适配器/权重/环境 ...", flush=True)
    errors = preflight_availability(specs, interp, env, timeout=args.preflight_timeout)
    if errors:
        for err in errors:
            print(f"[不可用] {err}", file=sys.stderr)
        print(f"[退出] 预检失败：{len(errors)} 项不可用；未启动任何对局。", file=sys.stderr)
        return 2

    try:
        os.makedirs(out, exist_ok=True)
    except OSError as exc:
        print(f"[错误] 无法创建输出目录 {out}: {exc}", file=sys.stderr)
        return 2
    manifest_name = "manifest.json"
    manifest_path = os.path.join(out, manifest_name)
    manifest = {
        "tool": "tools/ext_tournament.py",
        "agents": args.agents,
        "specs": [{"kind": sp["kind"], "path": sp["path"], "label": sp["label"]}
                  for sp in specs],
        "labels": labels,
        "games": args.games,
        "shards": args.shards,
        "seed_base": args.seed_base,
        "seed_rule": (
            "game_seed = seed_base + global_game_index; shard i runs "
            "rh_table.py --seed <seed_start> --per-game-seed, so local game gi "
            "gets seed = seed_start + gi"),
        "game_mode": args.game_mode,
        "keep_log": bool(args.keep_log),
        "interp": interp,
        "nice": args.nice,
        "omp": args.omp,
        "baseline": args.baseline or labels[0],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shards_plan": [
            {"index": sh["index"], "dir": sh["dir"], "games": sh["games"],
             "seed_start": sh["seed_start"], "seed_end": sh["seed_end"],
             "status": "pending"}
            for sh in plan
        ],
    }
    _write_manifest(manifest_path, manifest)

    failures: list[str] = []
    shard_status = {}
    for sh in plan:
        shard_dir = sh["dir"]
        cmd = build_shard_cmd(
            interp, args.agents, sh["games"], sh["seed_start"], shard_dir,
            game_mode=args.game_mode, keep_log=args.keep_log, nice=args.nice)
        print(f"[shard {sh['index']+1}/{len(plan)}] games={sh['games']} "
              f"seeds={sh['seed_start']}..{sh['seed_end']} out={shard_dir}",
              flush=True)
        print("  cmd: " + " ".join(cmd), flush=True)
        t0 = time.time()
        rc = 1
        try:
            cp = run_subprocess(cmd, env)
            rc = getattr(cp, "returncode", 0)
        except Exception as exc:  # noqa: BLE001
            print(f"[shard {sh['index']}] 执行异常: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
        summary_ok = os.path.isfile(os.path.join(shard_dir, "summary.json"))
        if rc == 0 and not summary_ok:
            print(f"[shard {sh['index']}] 退出码 0 但缺少 summary.json: {shard_dir}",
                  file=sys.stderr, flush=True)
            rc = 1
        shard_status[sh["index"]] = {
            "returncode": rc, "summary": summary_ok,
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        if rc != 0:
            failures.append(f"shard {sh['index']} (rc={rc}, games={sh['games']})")
            print(f"[WARN] shard {sh['index']} 失败（rc={rc}）；继续其余 shard",
                  file=sys.stderr, flush=True)

    for entry in manifest["shards_plan"]:
        st = shard_status.get(entry["index"])
        entry["returncode"] = None if st is None else st["returncode"]
        entry["summary"] = bool(st and st["summary"])
        entry["elapsed_seconds"] = None if st is None else st["elapsed_seconds"]
        entry["status"] = ("ok" if st and st["returncode"] == 0 and st["summary"]
                           else "failed")
    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    good_dirs = [sh["dir"] for sh in plan
                 if os.path.isfile(os.path.join(sh["dir"], "summary.json"))]
    if not good_dirs:
        manifest["status"] = "failed"
        _write_manifest(manifest_path, manifest)
        print("[错误] 没有成功的 shard（无 summary.json），无法生成统计。", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    data = eval_stats.load_results(good_dirs)
    rows = data["rows"]
    requested_baseline = args.baseline or labels[0]
    try:
        report = eval_stats.summarize(good_dirs, baseline=requested_baseline,
                                      engine_order=labels)
    except ValueError as exc:
        print(f"[WARN] {exc}；改用首个可用引擎作为基线", file=sys.stderr)
        report = eval_stats.summarize(good_dirs, baseline=None, engine_order=labels)

    print("", flush=True)
    print("=" * 78, flush=True)
    print(eval_stats.format_report(report, show_pairwise=True), flush=True)
    print("=" * 78, flush=True)

    missing: list[str] = []
    for label in labels:
        if label not in report["engines"]:
            missing.append(label)
    if missing:
        print("[WARN] 缺失引擎（没有任何结果）: " + ", ".join(missing),
              file=sys.stderr)
    if failures:
        print("[WARN] 失败 shard: " + "; ".join(failures), file=sys.stderr)

    # Per-shard engine counts / seat coverage (each engine should sit all 4 seats).
    stats = _count_by_shard_engine(rows)
    coverage_warnings = []
    for sh in plan:
        shard_name = os.path.basename(sh["dir"])
        for label in labels:
            expected = sh["games"] * sum(1 for sp in specs if sp["label"] == label)
            got = stats["counts"].get((shard_name, label), 0)
            if got < expected:
                coverage_warnings.append(
                    f"shard {sh['index']} 引擎 {label} 结果 {got}/{expected} 局"
                    "（可能失败或缺失）")
            elif len(specs) > 1 and len(stats["seats"].get((shard_name, label), set())) < 4:
                coverage_warnings.append(
                    f"shard {sh['index']} 引擎 {label} 只坐了座位 "
                    f"{sorted(stats['seats'].get((shard_name, label), set()))}，"
                    f"未坐遍 4 个座位（shard 只有 {sh['games']} 局；"
                    f"每 shard 至少 {len(specs)} 局可覆盖轮换）")
    for w in coverage_warnings:
        print(f"[WARN] {w}", file=sys.stderr)
    if report.get("warnings"):
        for w in report["warnings"]:
            print(f"[WARN] {w}", file=sys.stderr)

    manifest["status"] = ("ok" if not failures and not missing else "partial")
    manifest["engine_order"] = report["engine_order"]
    manifest["baseline"] = report["baseline"]
    manifest["missing_engines"] = missing
    manifest["coverage_warnings"] = coverage_warnings
    _write_manifest(manifest_path, manifest)
    print(f"[done] manifest: {manifest_path}", flush=True)
    return 0 if not failures and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
