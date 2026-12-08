#!/usr/bin/env python3
"""把 HuggingFace 的 tenhou parquet 语料转换成每局一个 .json.gz。

用法:
    python3 scripts/parquet_to_logs.py --src build/human_logs_raw/parquet \
        --out build/human_logs --workers 4

每个文件写到 <out>/<game_id 前两位>/<game_id>.json.gz，避免单目录两百万文件。
已存在的文件跳过，可重复运行。
"""
import argparse
import glob
import gzip
import hashlib
import os
import sys
import time

import duckdb


def safe_name(game_id: str, events: str) -> str:
    # game_id 是 BLAKE2b 摘要，这里防御性检查，异常时用内容哈希
    if len(game_id) == 24 and all(c in "0123456789abcdef" for c in game_id):
        return game_id
    return hashlib.blake2b(events.encode(), digest_size=12).hexdigest()


def convert_one(con, path, out_root, level, log_every=20000):
    t0 = time.time()
    rows = con.execute(
        "select game_id, events from read_parquet(?)", [path]
    ).fetchall()
    n = 0
    for game_id, events in rows:
        gid = safe_name(game_id, events)
        sub = os.path.join(out_root, gid[:2])
        dst = os.path.join(sub, gid + ".json.gz")
        if os.path.exists(dst):
            n += 1
            continue
        os.makedirs(sub, exist_ok=True)
        text = events if events.endswith("\n") else events + "\n"
        with gzip.open(dst, "wt", compresslevel=level) as f:
            f.write(text)
        n += 1
        if n % log_every == 0:
            dt = time.time() - t0
            print(f"{os.path.basename(path)} {n}/{len(rows)} {n/dt:.0f} games/s", flush=True)
    dt = time.time() - t0
    print(f"{os.path.basename(path)} done {n} games in {dt:.1f}s ({n/max(dt,1e-9):.0f}/s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="build/human_logs_raw/parquet")
    ap.add_argument("--out", default="build/human_logs")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个 parquet 文件（调试用）")
    ap.add_argument("--mem", default="2GB", help="duckdb 内存上限")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, "*.parquet")))
    if args.limit:
        files = files[: args.limit]
    print(f"{len(files)} parquet files -> {args.out}", flush=True)

    con = duckdb.connect()
    con.execute(f"set memory_limit='{args.mem}'")
    con.execute("set threads=2")
    total0 = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fs in os.walk(args.out) for f in fs
    ) if os.path.isdir(args.out) else 0
    for path in files:
        convert_one(con, path, args.out, args.level)
    total1 = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fs in os.walk(args.out) for f in fs
    )
    print(f"output {total1/1e9:.2f} GB (was {total0/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
