#!/usr/bin/env python3
"""把 Rust 的 gzip 查询表解压成裸字节，交给 ld -r -b binary 嵌入。

为什么这么做：目标机器只有 libz.so.1、没有 zlib 开发头文件，C 侧若链接
zlib 会引入一个不必要的运行时依赖；而这两张表是只读常量，编译期嵌入
最省事，也让「同一份二进制 = 同一份表」这件事在构建层面成立。

产物：
    data/shanten_suhai.raw   1940777 * 5 字节
    data/shanten_jihai.raw     78032 * 5 字节
    data/agari.raw           排序后的和牌分解表（9362 条，每条 24 字节）
    data/uradora_prob.raw    5 × 13 个 f32（单机期望值用的里宝牌统计表）

agari 表原本是 BoomHashMap（9362 个 key，每个 key 对应若干种拆解）。C 侧不需要
哈希，改成按 key 升序排列的定长数组，用二分查找：header u32 count，随后
每条 `u32 key, u8 n, u8 pad[3], u32 div[4]`（n <= 4）。

每张表每个条目 5 字节，每个字节两个 4-bit 数（低半字节在前），共 10 个
数：前 5 个是「不做将」的面子/搭子分解，后 5 个是「做将」的分解。
"""
import argparse
import gzip
import hashlib
import os
import pathlib
import re
import struct
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
_env_src = os.environ.get("MORTAL_SRC", "").strip()
DEFAULT_SRC = (
    pathlib.Path(_env_src) / "libriichi" / "src" / "algo" / "data"
    if _env_src else None
)

AGARI_ENTRIES = 9362

# 名字 -> (源文件名, 解压后应有的字节数)
TABLES = {
    "shanten_suhai": ("shanten_suhai.bin.gz", 1_940_777 * 5),
    "shanten_jihai": ("shanten_jihai.bin.gz", 78_032 * 5),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=pathlib.Path, default=DEFAULT_SRC,
                    help="libriichi 的 algo/data 目录")
    ap.add_argument("--out", type=pathlib.Path, default=REPO / "data",
                    help="输出的 data 目录")
    args = ap.parse_args()
    if args.src is None:
        ap.error("需要 --src，或先 export MORTAL_SRC=/path/to/Mortal")

    args.out.mkdir(parents=True, exist_ok=True)
    for name, (fname, expect) in TABLES.items():
        src = args.src / fname
        if not src.is_file():
            print(f"missing: {src}", file=sys.stderr)
            return 1
        raw = gzip.decompress(src.read_bytes())
        if len(raw) != expect:
            print(f"{name}: size {len(raw)} != {expect}", file=sys.stderr)
            return 1
        dst = args.out / f"{name}.raw"
        dst.write_bytes(raw)
        print(f"{dst.relative_to(REPO)}  {len(raw)} bytes  "
              f"sha256={hashlib.sha256(raw).hexdigest()[:16]}")

    # ---- agari.bin.gz -> 排序后的定长表 ----
    src = args.src / "agari.bin.gz"
    if not src.is_file():
        print(f"missing: {src}", file=sys.stderr)
        return 1
    raw = gzip.decompress(src.read_bytes())
    entries = []
    off = 0
    for _ in range(AGARI_ENTRIES):
        key = struct.unpack_from("<I", raw, off)[0]
        off += 4
        n = raw[off]
        off += 1
        divs = list(struct.unpack_from(f"<{n}I", raw, off))
        off += 4 * n
        entries.append((key, divs))
    if off != len(raw):
        print(f"agari: {len(raw) - off} trailing bytes", file=sys.stderr)
        return 1
    keys = [k for k, _ in entries]
    if len(set(keys)) != len(keys):
        print("agari: duplicated keys", file=sys.stderr)
        return 1
    entries.sort(key=lambda e: e[0])
    out = bytearray(struct.pack("<I", len(entries)))
    for key, divs in entries:
        assert len(divs) <= 4
        out += struct.pack("<IB3x4I", key, len(divs), *divs, *([0] * (4 - len(divs))))
    dst = args.out / "agari.raw"
    dst.write_bytes(out)
    print(f"{dst.relative_to(REPO)}  {len(out)} bytes  "
          f"sha256={hashlib.sha256(out).hexdigest()[:16]}")

    # ---- uradora_prob_table.txt -> 5x13 f32 ----
    src = args.src / "uradora_prob_table.txt"
    if not src.is_file():
        print(f"missing: {src}", file=sys.stderr)
        return 1
    text = src.read_text().strip()
    nums = [float(x) for x in re.findall(r"[-+0-9.eE]+", text)]
    if len(nums) != 5 * 13:
        print(f"uradora: {len(nums)} values != 65", file=sys.stderr)
        return 1
    out = struct.pack("<65f", *nums)
    dst = args.out / "uradora_prob.raw"
    dst.write_bytes(out)
    print(f"{dst.relative_to(REPO)}  {len(out)} bytes  "
          f"sha256={hashlib.sha256(out).hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
