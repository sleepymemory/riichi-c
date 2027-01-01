#!/usr/bin/env python3
"""Extract and summarise a player's games from the Tenhou 鳳凰卓 log corpus.

Input: the hit list produced by tools/houou_find_player.py --name-contains (one
 gzipped mjai.jsonl path per line), or a fresh scan of the corpus directory.

Output:
  <out>/logs/<game>.mjai.json.json.gz   hard links (or symlinks) to matched logs
  <out>/index.jsonl                     one line per game (date, seat, names)
  <out>/stats.json                      per-ID and combined statistics

The player is identified by Tenhou name only (the logs carry names, not user
ids); pass every known ID of the player via --names.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

DATE_RE = re.compile(r"/(\d{10})gm-")


def read_start(path: str):
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as g:
            return json.loads(g.readline())
    except Exception:
        return None


def load_hits(hits: str, corpus: str | None, name_filter: str | None):
    paths = []
    if hits:
        with open(hits) as f:
            for line in f:
                p = line.split(" ", 1)[0].strip()
                if p:
                    paths.append(p)
    elif corpus:
        for root, _dirs, files in os.walk(corpus):
            for fn in files:
                if fn.endswith(".json.gz"):
                    paths.append(os.path.join(root, fn))
        if name_filter:
            def hit(p):
                d = read_start(p)
                return p if d and name_filter in (d.get("names") or []) else None
            with ThreadPoolExecutor(max_workers=16) as ex:
                paths = [p for p in ex.map(hit, paths, chunksize=512) if p]
    return paths


def date_of(path: str) -> str:
    m = DATE_RE.search(path)
    return m.group(1) if m else ""


def game_stats(path: str):
    """Final seat order, rank, kyoku count and player events for all 4 seats."""
    events = []
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as g:
            for line in g:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
    except Exception:
        return None
    if not events:
        return None
    names = events[0].get("names") or []
    scores = None
    oya = None
    game_oya = None
    kyoku = 0
    agari = [0, 0, 0, 0]
    dealin = [0, 0, 0, 0]
    riichi = [0, 0, 0, 0]
    furo = [0, 0, 0, 0]
    win_pts = [0, 0, 0, 0]
    win_cnt = [0, 0, 0, 0]
    hanchan = False
    for ev in events:
        ty = ev.get("type")
        if ty == "start_kyoku":
            if oya is None:
                game_oya = ev.get("oya", 0)
            oya = ev.get("oya", 0)
            scores = list(ev.get("scores") or [25000] * 4)
            kyoku += 1
            if ev.get("bakaze") == "S":
                hanchan = True
        elif ty == "reach":
            a = ev.get("actor", 0)
            if 0 <= a < 4:
                riichi[a] += 1
        elif ty in ("chi", "pon", "daiminkan"):
            a = ev.get("actor", 0)
            if 0 <= a < 4:
                furo[a] += 1
        elif ty == "hora":
            a = ev.get("actor", 0)
            tgt = ev.get("target", a)
            deltas = ev.get("deltas") or [0, 0, 0, 0]
            if a == tgt:
                agari[a] += 1
                win_cnt[a] += 1
                win_pts[a] += deltas[a] if a < len(deltas) else 0
            else:
                if 0 <= a < 4:
                    agari[a] += 1
                    win_cnt[a] += 1
                    win_pts[a] += deltas[a] if a < len(deltas) else 0
                if 0 <= tgt < 4:
                    dealin[tgt] += 1
            if scores is not None:
                scores = [s + (deltas[i] if i < len(deltas) else 0) for i, s in enumerate(scores)]
        elif ty == "ryukyoku":
            deltas = ev.get("deltas") or [0, 0, 0, 0]
            if scores is not None:
                scores = [s + (deltas[i] if i < len(deltas) else 0) for i, s in enumerate(scores)]
    if scores is None:
        return None
    # Tenhou tie-break: seats closer to the starting dealer rank higher.
    order = sorted(range(4), key=lambda s: (-scores[s], (s - (game_oya or 0)) % 4))
    ranks = {s: i + 1 for i, s in enumerate(order)}
    return {
        "names": names, "date": date_of(path), "file": os.path.basename(path),
        "scores": scores, "ranks": [ranks[s] for s in range(4)],
        "kyoku": kyoku, "hanchan": hanchan,
        "agari": agari, "dealin": dealin, "riichi": riichi, "furo": furo,
        "win_cnt": win_cnt, "win_pts": win_pts,
    }


def summarize(games, target: str):
    """games: list of (stats, seat) for games where `target` sits at `seat`."""
    n = len(games)
    if not n:
        return {"games": 0}
    ranks = collections.Counter()
    score_sum = 0
    kyoku = 0
    hanchan = 0
    agari = dealin = riichi = furo = win_cnt = 0
    win_pts = 0
    years = collections.Counter()
    dates = []
    for st, seat in games:
        ranks[st["ranks"][seat]] += 1
        score_sum += st["scores"][seat]
        kyoku += st["kyoku"]
        hanchan += 1 if st["hanchan"] else 0
        agari += st["win_cnt"][seat]
        dealin += st["dealin"][seat]
        riichi += st["riichi"][seat]
        furo += st["furo"][seat]
        win_cnt += st["win_cnt"][seat]
        win_pts += st["win_pts"][seat]
        years[st["date"][:4]] += 1
        dates.append(st["date"])
    dates.sort()
    return {
        "games": n,
        "date_first": dates[0], "date_last": dates[-1],
        "years": dict(sorted(years.items())),
        "hanchan_games": hanchan, "tonpuu_games": n - hanchan,
        "ranks": {str(k): ranks.get(k, 0) for k in (1, 2, 3, 4)},
        "rank_rate": {str(k): round(ranks.get(k, 0) / n, 4) for k in (1, 2, 3, 4)},
        "avg_rank": round(sum(k * v for k, v in ranks.items()) / n, 4),
        "avg_score": round(score_sum / n, 1),
        "kyoku": kyoku,
        "agari_rate": round(win_cnt / kyoku, 4) if kyoku else 0,
        "dealin_rate": round(dealin / kyoku, 4) if kyoku else 0,
        "riichi_rate": round(riichi / kyoku, 4) if kyoku else 0,
        "furo_rate": round(furo / kyoku, 4) if kyoku else 0,
        "avg_win_delta": round(win_pts / win_cnt, 1) if win_cnt else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", help="hit-list file from houou_find_player.py")
    ap.add_argument("--corpus", help="scan a corpus dir directly (slower)")
    ap.add_argument("--name-filter", help="with --corpus: only files whose start_game names contain this")
    ap.add_argument("--names", required=True, help="comma separated player IDs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    targets = [x.strip() for x in args.names.split(",") if x.strip()]

    paths = load_hits(args.hits, args.corpus, args.name_filter)
    if args.limit:
        paths = paths[: args.limit]
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    per_target = {t: [] for t in targets}
    combined = []
    index_rows = []
    # pass 1: which files contain a target (from start_game names)
    def first(p):
        d = read_start(p)
        return (p, d.get("names") or []) if d else None

    with ThreadPoolExecutor(max_workers=16) as ex:
        firsts = [r for r in ex.map(first, paths, chunksize=512) if r]

    matched = []
    for p, names in firsts:
        hit = [t for t in targets if t in names]
        if hit:
            matched.append((p, names, hit))
    print(f"paths={len(paths)} matched={len(matched)}", flush=True)

    def work(item):
        p, names, hit = item
        st = game_stats(p)
        if st is None:
            return None
        return (p, names, hit, st)

    with ThreadPoolExecutor(max_workers=16) as ex:
        for gi, r in enumerate(ex.map(work, matched, chunksize=64)):
            if r is None:
                continue
            p, names, hit, st = r
            t = hit[0]
            seat = names.index(t)
            # link the log into the dataset
            dst = os.path.join(args.out, "logs", os.path.basename(p))
            if not os.path.exists(dst):
                try:
                    os.link(p, dst)
                except OSError:
                    os.symlink(os.path.abspath(p), dst)
            per_target[t].append((st, seat))
            combined.append((st, seat))
            index_rows.append({
                "file": os.path.basename(dst), "date": st["date"], "player": t,
                "seat": seat, "names": names, "rank": st["ranks"][seat],
                "score": st["scores"][seat], "kyoku": st["kyoku"],
                "hanchan": st["hanchan"],
            })
            if (gi + 1) % 500 == 0:
                print(f"processed {gi+1}/{len(matched)}", flush=True)

    with open(os.path.join(args.out, "index.jsonl"), "w") as f:
        for row in index_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {t: summarize(per_target[t], t) for t in targets}
    stats["__combined__"] = summarize(combined, "combined")
    stats["__names__"] = targets
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
