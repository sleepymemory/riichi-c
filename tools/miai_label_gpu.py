#!/usr/bin/env python3
"""Label mjai game logs with MIAI (Mikiri v2613) using the GPU model.

Same output format as ``tools/miai_label.py`` (CPU native engine):
one compressed ``.npz`` per game with

    seat  int8   [N]        absolute seat (0..3)
    ev    int32  [N]        event index in the original event stream
    probs float16[N, 46]    teacher distribution over our 46 actions
    mask  uint64 [N]        our legal-action bitmask (from libriichi)
    src   uint8  [N]        0 = direct frame distribution
                            1 = post-reach discard synthesised from the
                                reach-family tile distribution
                            2 = post-reach discard fallback
    name  str               game name (relative path, extension stripped)

Frames come from the native mjai projector (``MikiriProjector``, one per
seat, other seats masked) and the neural forward runs on GPU through
``tools/miai_gpu/miai_gpu_model.py``.  Per-hand frame sequences are fed one
hand at a time (B=1, full sequence in chunks <= ``--chunk`` frames); the ring
is reset for every hand, matching the native session semantics.  Rows are
written seat-major then event-order, identical to the CPU labeler, so the two
outputs can be compared row by row.

Example:
    MORTAL_SRC=$HOME/repo/Mortal/Mortal ~/.venvs/riichienv/bin/python \\
        tools/miai_label_gpu.py build/rh_miai_1000/p0 \\
        --out build/miai_labels_gpu --limit 8 --workers 4 --compute fp32
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
GPU_DIR = os.path.join(HERE, "miai_gpu")
if GPU_DIR not in sys.path:
    sys.path.insert(0, GPU_DIR)

import tools.miai_label as base  # noqa: E402  (sets up libriichi path)
from tools.riichienv_miai import sanitize_event  # noqa: E402

DEFAULT_MODEL = os.path.join(REPO_ROOT, "build", "miai", "riichi-4p-2613.safetensors")
NUM_ACTIONS = 46
RED_ACTION = base.RED_ACTION
FAMILY_ACTION = base.FAMILY_ACTION
GLOBAL_ACTION = base.GLOBAL_ACTION

# --- 684 MIAI actions -> our 46 actions / tile (37) / reach-tile (37) ------
M46 = np.zeros((684, NUM_ACTIONS), np.float32)
MT = np.zeros((684, 37), np.float32)
MR = np.zeros((684, 37), np.float32)
for aid in range(680):
    row, fam = divmod(aid, 20)
    if fam in (0, 2):
        if 0 <= row < 34:
            M46[aid, row] = 1.0
            MT[aid, row] = 1.0
    elif fam in (1, 3):
        act = RED_ACTION.get(row)
        if act is not None:
            M46[aid, act] = 1.0
            MT[aid, act] = 1.0
    elif fam in (4, 5, 6, 7):
        M46[aid, 37] = 1.0  # reach + discard
        act = RED_ACTION.get(row) if fam in (5, 7) else (row if 0 <= row < 34 else None)
        if act is not None and 0 <= act < 37:
            MR[aid, act] = 1.0
    else:
        act = FAMILY_ACTION.get(fam)
        if act is not None:
            M46[aid, act] = 1.0
for gid, act in GLOBAL_ACTION.items():
    M46[gid, act] = 1.0
# 682/683 (DUMMY/NOOP) map to no action of ours.

_LIB = None
_GPU = None


def _init_worker(model_path: str, compute: str, device: str) -> None:
    global _LIB, _GPU
    from tools.riichienv_miai import load_library
    _LIB = load_library()
    import torch  # noqa: F401  (must come after libmikiri_c.so)
    from miai_gpu_model import MikiriGpuModel
    _GPU = MikiriGpuModel(model_path, device=device, compute=compute)


def map_probs(p684: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MIAI probability[684] -> (p46[46], tile_p[37], reach_p[37])."""
    p = np.asarray(p684, dtype=np.float32)
    return M46.T @ p, MT.T @ p, MR.T @ p


def _run_hand_gpu(cells: list[np.ndarray], masks: list[np.ndarray], chunk: int) -> np.ndarray:
    """Forward one hand's frames on GPU; returns probabilities [T, 684] float32."""
    import torch
    c = np.stack(cells).astype(np.int64)
    m = np.stack(masks).astype(bool)
    ring = _GPU.new_ring(1)
    ct = torch.from_numpy(c).unsqueeze(0)
    mt = torch.from_numpy(m).unsqueeze(0)
    with torch.inference_mode():
        out = _GPU.advance(ring, ct, mt, with_outcome=False,
                           max_batch_frames=chunk, return_logits=False)
    return out["probabilities"][0].float().cpu().numpy()


def label_game(job: tuple[str, str, str, int, str, str, int]) -> dict:
    path, name, out_dir, version, bot, compute, chunk = job
    t0 = time.perf_counter()
    out_path = os.path.join(out_dir, name + ".npz")
    if os.path.exists(out_path):
        return {"name": name, "skipped": "exists"}
    try:
        events = base.read_events(path)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "error": f"{type(exc).__name__}: {exc}"}
    if not any(e.get("type") == "start_kyoku" for e in events):
        return {"name": name, "skipped": "no start_kyoku"}
    try:
        masks = base.decision_masks(events, version)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "error": f"libriichi: {type(exc).__name__}: {exc}"}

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
    n_frames_total = 0

    try:
        for s in range(4):
            proj = _LIB.new_projector(players=4, seat=s, east_only=False, bot=bot)
            our = our_by_seat[s]
            our_set = {i for i, _ in our}
            di = 0
            cur_cells: list[np.ndarray] = []
            cur_masks: list[np.ndarray] = []
            cur_evs: list[int] = []
            last_reach = None
            last_disc = None

            def process_hand(end_ev: int) -> None:
                nonlocal di, last_reach, last_disc, n_direct, n_synth
                nonlocal n_fallback, n_missing, n_only_mia, n_frames_total
                if cur_cells:
                    probs_all = _run_hand_gpu(cur_cells, cur_masks, chunk)
                    frame_pos = {}
                    for k, e in enumerate(cur_evs):
                        frame_pos[e] = k
                    n_frames_total += len(cur_evs)
                    # MIAI "acted" frames without a matching decision of ours.
                    for k, e in enumerate(cur_evs):
                        if (e not in our_set) and cur_masks[k][:680].any():
                            n_only_mia += 1
                else:
                    probs_all = None
                    frame_pos = {}
                while di < len(our) and our[di][0] < end_ev:
                    i, m = our[di]
                    di += 1
                    if i in frame_pos:
                        p46, tile_p, reach_p = map_probs(probs_all[frame_pos[i]])
                        src = 0
                        n_direct += 1
                        rs = float(reach_p.sum())
                        ts = float(tile_p.sum())
                        last_reach = reach_p / rs if rs > 1e-9 else None
                        last_disc = tile_p / ts if ts > 1e-9 else None
                        probs = p46
                    elif events[i].get("type") == "reach":
                        probs = np.zeros(NUM_ACTIONS, np.float32)
                        if last_reach is not None:
                            probs[:37] = last_reach
                            src = 1
                            n_synth += 1
                        elif last_disc is not None:
                            probs[:37] = last_disc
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
                cur_cells.clear()
                cur_masks.clear()
                cur_evs.clear()

            try:
                for i, ev in enumerate(events):
                    if ev.get("type") == "start_kyoku":
                        process_hand(i)
                    pf = proj.apply(sanitize_event(ev, s))
                    if pf is not None:
                        cur_cells.append(pf.cells.copy())
                        cur_masks.append(pf.mask.copy())
                        cur_evs.append(i)
                process_hand(len(events))
            finally:
                proj.close()
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "error": f"miai-gpu: {type(exc).__name__}: {exc}"}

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
        "frames": n_frames_total,
        "compute": compute,
        "secs": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="game log files or directories")
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "build", "miai_labels_gpu"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="label at most N games")
    ap.add_argument("--seed", type=int, default=0, help="sample seed for --limit")
    ap.add_argument("--skip", type=int, default=0, help="skip first N games (sampling offset)")
    ap.add_argument("--version", type=int, default=4, help="libriichi obs version for masks")
    ap.add_argument("--bot", default="B")
    ap.add_argument("--compute", default="fp32", choices=["fp32", "tf32", "bf16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--chunk", type=int, default=1024,
                    help="max frames per GPU advance chunk")
    args = ap.parse_args()

    if args.workers < 1:
        ap.error("--workers must be >= 1")
    os.makedirs(args.out, exist_ok=True)
    games, root = base.collect_games(args.logs)
    if not games:
        print("no game logs found", file=sys.stderr)
        return 1
    if args.limit > 0 or args.skip:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(games))
        sel = order[args.skip:(args.skip + args.limit) if args.limit > 0 else None]
        games = [games[k] for k in sel]
    jobs = [(g, base.game_name(g, root), args.out, args.version, args.bot, args.compute, args.chunk)
            for g in games]
    print(f"labeling {len(jobs)} games with {args.workers} GPU workers ({args.compute}) -> {args.out}",
          flush=True)

    stats_path = os.path.join(args.out, "stats.jsonl")
    t0 = time.perf_counter()
    done = 0
    summary = {"games": len(jobs), "done": 0, "decisions": 0, "direct": 0,
               "synth": 0, "fallback": 0, "missing": 0, "only_mia": 0, "frames": 0,
               "errors": 0, "compute": args.compute, "workers": args.workers}
    with get_context("fork").Pool(args.workers, initializer=_init_worker,
                                  initargs=(args.model, args.compute, args.device)) as pool, \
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
                summary["frames"] += res["frames"]
                if done % 5 == 0 or done == len(jobs):
                    print(f"[{done}/{len(jobs)}] {res['name']} n={res['n']} "
                          f"direct={res['direct']} synth={res['synth']} fallback={res['fallback']} "
                          f"missing={res['missing']} frames={res['frames']} {res['secs']}s", flush=True)
    elapsed = time.perf_counter() - t0
    summary["secs"] = round(elapsed, 1)
    summary["games_per_sec"] = round(summary["done"] / elapsed, 4) if elapsed else 0
    summary["decisions_per_sec"] = round(summary["decisions"] / elapsed, 1) if elapsed else 0
    summary["frames_per_sec"] = round(summary["frames"] / elapsed, 1) if elapsed else 0
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
