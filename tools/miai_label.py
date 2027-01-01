#!/usr/bin/env python3
"""Label mjai game logs with MIAI (Mikiri v2613) as an offline teacher.

For every game log we replay the event stream once per seat through the
MIAI C++ session, capture the full MIAI action distribution at every decision
frame and translate it into our 46-action space (see train/bc.py).  The
result is one compressed .npz per game:

    seat  int8   [N]        absolute seat (0..3)
    ev    int32  [N]        event index in the original event stream
    probs float16[N, 46]    teacher distribution over our 46 actions
    mask  uint64 [N]        our legal-action bitmask (from libriichi)
    src   uint8  [N]        0 = direct MIAI top-k distribution
                            1 = post-reach discard synthesised from the
                                reach-family tile distribution
                            2 = post-reach discard fallback (previous discard
                                distribution)
    name  str               game name (relative path, extension stripped)

Rows align with train/data.py::replay_file (every event, seats 0..3 where any
last_cans flag is active).  The MIAI native engine runs one forward pass per
event and seat (~14 ms per event on a 7700X); that is the wall-clock cost, so
use several worker processes (one game per worker at a time).

Usage:
    MORTAL_SRC=$HOME/repo/Mortal/Mortal ~/.venvs/riichienv/bin/python \
        tools/miai_label.py build/rh_miai_1000/p0 \
        --out build/miai_labels --limit 16 --workers 8
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

_MORTAL_SRC = os.environ.get("MORTAL_SRC") or "/home/process/repo/Mortal/Mortal"
os.environ.setdefault("MORTAL_SRC", _MORTAL_SRC)
_LIBRIICHI_DIR = os.path.join(_MORTAL_SRC, "target", "release")
if _LIBRIICHI_DIR not in sys.path:
    sys.path.insert(0, _LIBRIICHI_DIR)

CANS_FIELDS = (
    "can_discard", "can_chi_low", "can_chi_mid", "can_chi_high", "can_pon",
    "can_daiminkan", "can_kakan", "can_ankan", "can_riichi",
    "can_tsumo_agari", "can_ron_agari", "can_ryukyoku",
)
NUM_ACTIONS = 46
PASS_ACTION = 45
# MIAI row (0..33) of a red five -> our red-five discard action id.
RED_ACTION = {4: 34, 13: 35, 22: 36}
# MIAI family -> our action id (families 0..3 and 4..7 handled separately).
FAMILY_ACTION = {
    8: 42, 13: 42,          # kan (ankan/kakan vs daiminkan)
    9: 43, 10: 43,          # tsumo / ron
    11: 41, 12: 41,         # pon / pon with red five
    14: 38, 17: 38,         # chi low (normal / with red five)
    15: 39, 18: 39,         # chi mid
    16: 40, 19: 40,         # chi high
}
GLOBAL_ACTION = {680: PASS_ACTION, 681: 44}  # pass, kyuushu kyuuhai

_LIB = None
_MODEL = None


def _init_worker():
    global _LIB, _MODEL
    import libriichi  # noqa: F401  (ensures import path is wired)
    from tools.riichienv_miai import load_library, load_model
    _LIB = load_library()
    _MODEL = load_model(_LIB)


def read_events(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def map_result(result: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MIAI top_k -> (prob[46], tile_dist[37], reach_tile_dist[37])."""
    p46 = np.zeros(NUM_ACTIONS, np.float32)
    tile_p = np.zeros(37, np.float32)
    reach_p = np.zeros(37, np.float32)
    for t in result.get("top_k") or []:
        aid = int(t["action_id"])
        prob = float(t["prob"])
        if aid >= 680:
            act = GLOBAL_ACTION.get(aid)
            if act is not None:
                p46[act] += prob
            continue
        row, fam = divmod(aid, 20)
        if fam in (0, 2):                       # normal discard
            if 0 <= row < 34:
                p46[row] += prob
                tile_p[row] += prob
        elif fam in (1, 3):                     # red five discard
            act = RED_ACTION.get(row)
            if act is not None:
                p46[act] += prob
                tile_p[act] += prob
        elif fam in (4, 5, 6, 7):               # reach + discard
            act = RED_ACTION.get(row) if fam in (5, 7) else row
            p46[37] += prob
            if 0 <= act < 37:
                reach_p[act] += prob
        else:
            act = FAMILY_ACTION.get(fam)
            if act is not None:
                p46[act] += prob
    return p46, tile_p, reach_p


def decision_masks(events: list[dict], version: int) -> dict[tuple[int, int], int]:
    """(ev, seat) -> bitmask of our 46 legal actions, as in train/data.py."""
    import libriichi
    ps = [libriichi.state.PlayerState(s) for s in range(4)]
    masks: dict[tuple[int, int], int] = {}
    for i, ev in enumerate(events):
        if ev.get("type") in ("start_game", "end_game"):
            continue
        line = json.dumps(ev, separators=(",", ":"))
        for s in range(4):
            ps[s].update(line)
        for s in range(4):
            cans = ps[s].last_cans
            if any(getattr(cans, f) for f in CANS_FIELDS):
                _, mask = ps[s].encode_obs(version, False)
                m = 0
                for k, v in enumerate(mask):
                    if v:
                        m |= 1 << k
                masks[(i, s)] = m
    return masks


def game_name(path: str, root: str) -> str:
    rel = os.path.relpath(path, root) if root else os.path.basename(path)
    for suffix in (".json.gz", ".jsonl.gz", ".json", ".jsonl"):
        if rel.endswith(suffix):
            rel = rel[: -len(suffix)]
            break
    return rel.replace(os.sep, "__")


def label_game(job: tuple[str, str, str, int, int, str]) -> dict:
    path, name, out_dir, version, top_k, bot = job
    t0 = time.perf_counter()
    out_path = os.path.join(out_dir, name + ".npz")
    if os.path.exists(out_path):
        return {"name": name, "skipped": "exists"}
    try:
        events = read_events(path)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "error": f"{type(exc).__name__}: {exc}"}
    if not any(e.get("type") == "start_kyoku" for e in events):
        return {"name": name, "skipped": "no start_kyoku"}
    try:
        masks = decision_masks(events, version)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "error": f"libriichi: {type(exc).__name__}: {exc}"}

    from tools.riichienv_miai import sanitize_event

    our_by_seat: dict[int, list[tuple[int, int]]] = {s: [] for s in range(4)}
    for (i, s), m in masks.items():
        our_by_seat[s].append((i, m))
    for s in range(4):
        our_by_seat[s].sort()

    rows_seat: list[int] = []
    rows_ev: list[int] = []
    rows_probs: list[np.ndarray] = []
    rows_mask: list[int] = []
    rows_src: list[int] = []
    n_direct = n_synth = n_fallback = n_missing = n_only_mia = 0

    try:
        for s in range(4):
            sess = _MODEL.new_mjai_session(seat=s, bot=bot, top_k=top_k)
            direct: dict[int, np.ndarray] = {}
            conds: dict[int, tuple[np.ndarray | None, np.ndarray | None]] = {}
            try:
                for i, ev in enumerate(events):
                    r = sess.feed(sanitize_event(ev, s))
                    if not r.get("acted"):
                        continue
                    tk = r.get("top_k") or []
                    if not tk:
                        continue  # post-reach cached discard: no distribution
                    p46, tile_p, reach_p = map_result(r)
                    direct[i] = p46
                    rs = float(reach_p.sum())
                    ts = float(tile_p.sum())
                    conds[i] = (
                        reach_p / rs if rs > 1e-9 else None,
                        tile_p / ts if ts > 1e-9 else None,
                    )
            finally:
                sess.close()

            our_set = {i for i, _ in our_by_seat[s]}
            n_only_mia += sum(1 for i in direct if i not in our_set)
            last_reach = None
            last_disc = None
            for i, m in our_by_seat[s]:
                if i in direct:
                    probs = direct[i]
                    src = 0
                    n_direct += 1
                    last_reach, last_disc = conds[i]
                elif events[i].get("type") == "reach":
                    cond = conds.get(i - 1, (None, None))
                    r_cond, d_cond = last_reach, last_disc
                    probs = np.zeros(NUM_ACTIONS, np.float32)
                    if r_cond is not None:
                        probs[:37] = r_cond
                        src = 1
                        n_synth += 1
                    elif d_cond is not None:
                        probs[:37] = d_cond
                        src = 2
                        n_fallback += 1
                    else:
                        n_missing += 1
                        continue
                else:
                    n_missing += 1
                    continue
                rows_seat.append(s)
                rows_ev.append(i)
                rows_probs.append(probs)
                rows_mask.append(m)
                rows_src.append(src)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "error": f"miai: {type(exc).__name__}: {exc}"}

    if not rows_ev:
        return {"name": name, "skipped": "no decisions"}
    np.savez_compressed(
        out_path,
        name=np.array(name),
        seat=np.asarray(rows_seat, np.int8),
        ev=np.asarray(rows_ev, np.int32),
        probs=np.asarray(rows_probs, np.float16),
        mask=np.asarray(rows_mask, np.uint64),
        src=np.asarray(rows_src, np.uint8),
    )
    return {
        "name": name,
        "n": len(rows_ev),
        "direct": n_direct,
        "synth": n_synth,
        "fallback": n_fallback,
        "missing": n_missing,
        "only_mia": n_only_mia,
        "secs": round(time.perf_counter() - t0, 2),
    }


def collect_games(inputs: list[str]) -> tuple[list[str], str]:
    """Expand dirs/files into a sorted list of game logs (and the relpath root)."""
    if len(inputs) == 1 and os.path.isdir(inputs[0]):
        root = os.path.abspath(inputs[0])
        games = []
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if fn == "index.jsonl" or fn == "stats.jsonl":
                    continue
                if fn.endswith((".jsonl", ".jsonl.gz", ".json.gz")):
                    games.append(os.path.join(dirpath, fn))
        games.sort()
        return games, root
    games = []
    for p in inputs:
        if os.path.isdir(p):
            for fn in sorted(os.listdir(p)):
                if fn.endswith((".jsonl", ".jsonl.gz", ".json.gz")):
                    games.append(os.path.join(p, fn))
        else:
            games.append(p)
    return games, ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="game log files or directories")
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "build", "miai_labels"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="label at most N games")
    ap.add_argument("--seed", type=int, default=0, help="sample seed for --limit")
    ap.add_argument("--version", type=int, default=4, help="libriichi obs version for masks")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--bot", default="B")
    ap.add_argument("--skip", type=int, default=0, help="skip first N games (sampling offset)")
    args = ap.parse_args()

    if args.workers < 1:
        ap.error("--workers must be >= 1")
    os.makedirs(args.out, exist_ok=True)
    games, root = collect_games(args.logs)
    if not games:
        print("no game logs found", file=sys.stderr)
        return 1
    if args.limit > 0 or args.skip:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(games))
        selected = [games[k] for k in order[args.skip:(args.skip + args.limit) if args.limit > 0 else None]]
        games = selected
    jobs = [(g, game_name(g, root), args.out, args.version, args.top_k, args.bot) for g in games]
    print(f"labeling {len(jobs)} games with {args.workers} workers -> {args.out}", flush=True)

    stats_path = os.path.join(args.out, "stats.jsonl")
    t0 = time.perf_counter()
    done = 0
    summary = {"games": len(jobs), "done": 0, "decisions": 0, "direct": 0,
               "synth": 0, "fallback": 0, "missing": 0, "only_mia": 0, "errors": 0}
    with get_context("fork").Pool(args.workers, initializer=_init_worker) as pool, \
            open(stats_path, "a", encoding="utf-8") as sf:
        for res in pool.imap_unordered(label_game, jobs, chunksize=1):
            done += 1
            sf.write(json.dumps(res, ensure_ascii=False) + "\n")
            sf.flush()
            if "error" in res:
                summary["errors"] += 1
                print(f"[{done}/{len(jobs)}] ERROR {res['name']}: {res['error']}", flush=True)
            elif "skipped" in res:
                pass
            else:
                summary["done"] += 1
                summary["decisions"] += res["n"]
                summary["direct"] += res["direct"]
                summary["synth"] += res["synth"]
                summary["fallback"] += res["fallback"]
                summary["missing"] += res["missing"]
                summary["only_mia"] += res["only_mia"]
                if done % 5 == 0 or done == len(jobs):
                    print(f"[{done}/{len(jobs)}] {res['name']} n={res['n']} "
                          f"direct={res['direct']} synth={res['synth']} fallback={res['fallback']} "
                          f"missing={res['missing']} {res['secs']}s", flush=True)
    elapsed = time.perf_counter() - t0
    summary["secs"] = round(elapsed, 1)
    summary["games_per_sec"] = round(summary["done"] / elapsed, 4) if elapsed else 0
    summary["decisions_per_sec"] = round(summary["decisions"] / elapsed, 1) if elapsed else 0
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
