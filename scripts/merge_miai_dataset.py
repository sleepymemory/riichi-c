#!/usr/bin/env python3
"""Merge an added MIAI logs+labels shard set into a new dataset tree.

The output layout is what ``train/distill_miai.py::discover`` expects::

    <out>/logs/<shard>/<name>.jsonl(.gz)
    <out>/labels/<shard>/<name>.npz

Base shards keep their names (p0..p9, dg*, h*, hr*, ...). Added shards are
renamed with a prefix (default ``sp_``) so e.g. ``rh_miai_selfplay540/p0`` ->
``<out>/logs/sp_p0`` and ``miai_labels_selfplay540/p0`` -> ``<out>/labels/sp_p0``.
Shard directories are symlinked by default (like build/distill_miai_v4/data);
``--mode copy`` makes an independent copy instead.

Inputs are only ever read. ``--out`` must not be equal to or inside any input
tree, and a non-empty ``--out`` is refused unless ``--force`` is given.

Example (v4 + new MIAI self-play -> v5, keeping the old 98-game val list)::

    python scripts/merge_miai_dataset.py \
        --base build/distill_miai_v4/data \
        --add-logs build/rh_miai_selfplay540 \
        --add-labels build/miai_labels_selfplay540 \
        --out build/distill_miai_v5/data \
        --val build/distill_miai_v4/val_v1.txt
    # writes build/distill_miai_v5/data/{logs,labels}/..., build/distill_miai_v5/manifest.json
    # and build/distill_miai_v5/val_v1.txt (copy of the old val list)
    # then: python -m train.distill_miai --logs build/distill_miai_v5/data/logs \
    #           --labels build/distill_miai_v5/data/labels \
    #           --val-list build/distill_miai_v5/val_v1.txt ...

Checks performed:
  * log/label pairing per shard (missing labels / unpaired labels),
  * duplicate log content across the merged tree (md5 of raw file bytes;
    gzip files are hashed compressed, so only identical encodes match),
  * every val list entry resolves to an existing log AND label.
Exit code 0 = clean, 1 = written but with warnings/errors recorded in the
manifest, 2 = refused before writing anything.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
import shutil
import sys

LOG_SUFFIXES = (".jsonl", ".jsonl.gz", ".json.gz", ".json")


def err(msg: str) -> None:
    print(f"[merge] ERROR: {msg}", file=sys.stderr)


def warn(msg: str) -> None:
    print(f"[merge] WARN: {msg}", file=sys.stderr)


def is_within(path: str, root: str) -> bool:
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def find_shards(root: str) -> list[str]:
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)))


def log_name(fn: str) -> str:
    for suf in LOG_SUFFIXES:
        if fn.endswith(suf):
            return fn[:-len(suf)]
    return fn


def collect(log_dir: str, label_dir: str):
    logs = {}
    for fn in sorted(os.listdir(log_dir)):
        if fn.endswith(LOG_SUFFIXES):
            logs[log_name(fn)] = os.path.join(log_dir, fn)
    labels = {}
    if os.path.isdir(label_dir):
        for fn in sorted(os.listdir(label_dir)):
            if fn.endswith(".npz"):
                labels[fn[:-4]] = os.path.join(label_dir, fn)
    return logs, labels


def materialize(src_dir: str, dst: str, mode: str) -> None:
    if mode == "symlink":
        os.symlink(os.path.abspath(src_dir), dst)
    elif mode == "copy":
        shutil.copytree(src_dir, dst, symlinks=True)
    else:  # pragma: no cover - argparse restricts choices
        raise ValueError(mode)


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--base", required=True,
                    help="existing dataset dir containing logs/ and labels/")
    ap.add_argument("--add-logs", default="", help="root dir of added log shards (p0, p1, ...)")
    ap.add_argument("--add-labels", default="", help="root dir of added label shards")
    ap.add_argument("--add-prefix", default="sp_",
                    help="prefix for added shard names (default sp_; must keep names unique)")
    ap.add_argument("--out", required=True, help="new dataset data dir (will contain logs/ and labels/)")
    ap.add_argument("--val", default="", help="old val list to copy (relative shard/name lines)")
    ap.add_argument("--val-out", default="",
                    help="where to copy --val (default: <out parent>/val_v1.txt)")
    ap.add_argument("--manifest", default="",
                    help="manifest path (default: <out parent>/manifest.json)")
    ap.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    ap.add_argument("--force", action="store_true",
                    help="replace an existing --out / --val-out (never touches the inputs)")
    ap.add_argument("--skip-hash", action="store_true",
                    help="skip the duplicate-log-content scan")
    ap.add_argument("--fail-on-duplicates", action="store_true",
                    help="exit 1 if duplicate log content is found")
    args = ap.parse_args(argv)

    base_logs = os.path.join(args.base, "logs")
    base_labels = os.path.join(args.base, "labels")
    if not os.path.isdir(base_logs) or not os.path.isdir(base_labels):
        err(f"--base must contain logs/ and labels/: {args.base}")
        return 2

    add_logs = args.add_logs
    add_labels = args.add_labels
    if bool(add_logs) != bool(add_labels):
        err("--add-logs and --add-labels must be given together")
        return 2
    if add_logs:
        if not os.path.isdir(add_logs) or not os.path.isdir(add_labels):
            err(f"missing added shard roots: {add_logs} / {add_labels}")
            return 2

    inputs = [args.base]
    if add_logs:
        inputs += [add_logs, add_labels]
    for root in inputs:
        if is_within(args.out, root) or is_within(root, args.out):
            err(f"--out {args.out} overlaps input {root}; refusing to modify inputs")
            return 2

    out = os.path.abspath(args.out)
    out_parent = os.path.dirname(out)
    manifest_path = os.path.abspath(args.manifest or os.path.join(out_parent, "manifest.json"))
    val_out = ""
    if args.val:
        val_out = os.path.abspath(args.val_out or os.path.join(out_parent, "val_v1.txt"))

    if os.path.exists(out) and os.listdir(out) and not args.force:
        err(f"--out {out} exists and is not empty; use --force to replace it")
        return 2
    if val_out and os.path.exists(val_out) and not args.force:
        err(f"--val-out {val_out} exists; use --force to replace it")
        return 2

    # ---- plan shards (no writes yet) -----------------------------------
    seen: set[str] = set()
    base_names: set[str] = set()
    added_names: set[str] = set()
    plan: list[tuple[str, str, str]] = []
    errors: list[str] = []
    warnings: list[str] = []

    base_ls = set(find_shards(base_logs))
    base_lb = set(find_shards(base_labels))
    for sh in sorted(base_ls | base_lb):
        if sh not in base_ls or sh not in base_lb:
            errors.append(f"base shard {sh!r} incomplete (logs={sh in base_ls}, labels={sh in base_lb})")
            continue
        plan.append((sh, os.path.join(base_logs, sh), os.path.join(base_labels, sh)))
        seen.add(sh)
        base_names.add(sh)

    if add_logs:
        add_ls = find_shards(add_logs)
        add_lb = set(find_shards(add_labels))
        if not add_ls:
            errors.append(f"no shard dirs under --add-logs {add_logs}")
        for sh in add_ls:
            new = args.add_prefix + sh
            if new in seen:
                errors.append(f"shard name collision after prefix: {sh!r} -> {new!r}")
                continue
            if sh not in add_lb:
                errors.append(f"added shard {sh!r} has no label dir under {add_labels}")
                continue
            plan.append((new, os.path.join(add_logs, sh), os.path.join(add_labels, sh)))
            seen.add(new)
            added_names.add(new)
        for sh in sorted(add_lb - set(add_ls)):
            warnings.append(f"added label shard {sh!r} has no log shard under {add_logs}; skipped")

    if not plan:
        err("nothing to merge")
        return 2
    if errors:
        # plan-level problems (incomplete shard, name collision, missing label
        # dir, ...) are fatal: refuse before writing the output tree.
        for e in errors:
            err(e)
        return 2

    # ---- write tree -----------------------------------------------------
    if os.path.exists(out) and args.force:
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out, "labels"), exist_ok=True)

    shards: dict[str, dict] = {}
    tot_logs = tot_labels = 0
    all_log_files: list[tuple[str, str, str]] = []
    written = 0
    for sh, lsrc, lb_src in plan:
        ldst = os.path.join(out, "logs", sh)
        lbdst = os.path.join(out, "labels", sh)
        materialize(lsrc, ldst, args.mode)
        materialize(lb_src, lbdst, args.mode)
        written += 1
        logs, labels = collect(lsrc, lb_src)
        missing = sorted(set(logs) - set(labels))
        unpaired = sorted(set(labels) - set(logs))
        shards[sh] = {
            "logs": len(logs),
            "labels": len(labels),
            "missing_labels": missing,
            "unpaired_labels": unpaired,
        }
        tot_logs += len(logs)
        tot_labels += len(labels)
        for nm, p in logs.items():
            all_log_files.append((sh, nm, p))

    # ---- duplicate content check ---------------------------------------
    dup_groups: list[list[str]] = []
    if not args.skip_hash:
        by_hash: dict[str, list[str]] = collections.defaultdict(list)
        for sh, nm, p in all_log_files:
            by_hash[md5_file(p)].append(f"{sh}/{nm}")
        dup_groups = [v for v in by_hash.values() if len(v) > 1]
        dup_groups.sort()
    duplicate_extra = sum(len(g) - 1 for g in dup_groups)
    if duplicate_extra:
        msg = f"{duplicate_extra} extra copy(ies) of duplicated log content in {len(dup_groups)} group(s)"
        if args.fail_on_duplicates:
            errors.append(msg)
        else:
            warnings.append(msg)

    total_missing = sum(len(v["missing_labels"]) for v in shards.values())
    total_unpaired = sum(len(v["unpaired_labels"]) for v in shards.values())
    if total_missing:
        errors.append(f"{total_missing} log(s) without a label")
    if total_unpaired:
        errors.append(f"{total_unpaired} label(s) without a log")

    # ---- val list -------------------------------------------------------
    val_info: dict = {}
    val_rc_ok = True
    if args.val:
        with open(args.val, encoding="utf-8") as f:
            entries = [ln.strip() for ln in f if ln.strip()]
        missing_val = []
        for entry in entries:
            parts = entry.split("/")
            if len(parts) != 2:
                missing_val.append(entry)
                continue
            sh, nm = parts
            ld = os.path.join(out, "logs", sh)
            lb = os.path.join(out, "labels", sh)
            has_log = any(os.path.exists(os.path.join(ld, nm + suf)) for suf in LOG_SUFFIXES)
            has_lab = os.path.exists(os.path.join(lb, nm + ".npz"))
            if not (has_log and has_lab):
                missing_val.append(entry)
        val_info = {
            "source": os.path.abspath(args.val),
            "dest": val_out,
            "games": len(entries),
            "missing": missing_val,
        }
        if missing_val:
            val_rc_ok = False
            errors.append(f"{len(missing_val)} val entr(ies) do not resolve in the merged tree")
        os.makedirs(os.path.dirname(val_out), exist_ok=True)
        with open(val_out, "w", encoding="utf-8") as f:
            f.write("\n".join(entries) + ("\n" if entries else ""))

    manifest = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "base": os.path.abspath(args.base),
        "add_logs": os.path.abspath(add_logs) if add_logs else "",
        "add_labels": os.path.abspath(add_labels) if add_labels else "",
        "add_prefix": args.add_prefix,
        "out": out,
        "mode": args.mode,
        "totals": {
            "shards": len(shards),
            "base_games": sum(v["logs"] for sh, v in shards.items() if sh in base_names),
            "added_games": sum(v["logs"] for sh, v in shards.items() if sh in added_names),
            "logs": tot_logs,
            "labels": tot_labels,
            "paired": tot_logs - total_missing,
            "missing_labels": total_missing,
            "unpaired_labels": total_unpaired,
        },
        "duplicates": {
            "method": "md5(raw log bytes)",
            "skipped": args.skip_hash,
            "groups": dup_groups[:50],
            "group_count": len(dup_groups),
            "extra_copies": duplicate_extra,
        },
        "val": val_info,
        "shards": shards,
        "warnings": warnings,
        "errors": errors,
    }
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"[merge] out={out} mode={args.mode} shards={len(shards)} "
          f"logs={tot_logs} labels={tot_labels} paired={tot_logs - total_missing} "
          f"missing_labels={total_missing} unpaired_labels={total_unpaired}")
    print(f"[merge] duplicates: groups={len(dup_groups)} extra_copies={duplicate_extra}"
          + (" (hash scan skipped)" if args.skip_hash else ""))
    if args.val:
        print(f"[merge] val: {len(entries)} entries -> {val_out} "
              f"(missing={len(val_info.get('missing', []))})")
    print(f"[merge] manifest={manifest_path}")
    for w in warnings:
        print(f"[merge] WARN: {w}", file=sys.stderr)
    for e in errors:
        print(f"[merge] ERROR: {e}", file=sys.stderr)
    if errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
