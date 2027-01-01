#!/usr/bin/env python3
"""Filter the houou mjai corpus by player name.

The mjai logs start with a `start_game` line containing `"names": [...]`.
Each .json.gz is scanned with early stop (first line only), so a full pass
over the 2.5M-game corpus takes a few minutes on 16 threads.

Usage:
  python3 tools/houou_find_player.py --name 杏杏 --out build/xingxing_games.txt
  python3 tools/houou_find_player.py --name-contains 杏 --out /tmp/xing_hits.txt
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

INDEX = "build/houou_index_full.txt"


def first_line(path: str) -> str:
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        return f.readline()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--name", help="exact player name to match")
    ap.add_argument("--name-contains", help="substring match on the raw first line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not args.name and not args.name_contains:
        ap.error("one of --name / --name-contains is required")

    paths = [l.strip() for l in open(args.index) if l.strip()]
    if args.limit:
        paths = paths[: args.limit]
    total = len(paths)
    t0 = time.time()

    def check(p: str):
        try:
            line = first_line(p)
        except Exception as e:  # corrupted/truncated gz -> skip, report count
            return ("ERR", p, repr(e))
        if args.name_contains:
            return (p, None) if args.name_contains in line else None
        if args.name in line:
            try:
                start = json.loads(line)
                if args.name in (start.get("names") or []):
                    return (p, start.get("names"))
            except Exception:
                return None
        return None

    hits = []
    errors = 0
    done = 0
    next_report = 0
    CHUNK = 20000
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        for off in range(0, total, CHUNK):
            for r in ex.map(check, paths[off:off + CHUNK], chunksize=128):
                done += 1
                if r is None:
                    pass
                elif r[0] == "ERR":
                    errors += 1
                else:
                    hits.append(r)
            if done >= next_report:
                el = time.time() - t0
                print(
                    f"{done}/{total} hits={len(hits)} errors={errors} "
                    f"elapsed={el:.0f}s rate={done / max(el, 0.001):.0f}/s",
                    flush=True,
                )
                next_report = done + 200000

    with open(args.out, "w", encoding="utf-8") as f:
        for p, names in hits:
            f.write(p + "\n")
    print(f"DONE total={total} hits={len(hits)} errors={errors} out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
