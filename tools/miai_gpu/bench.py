#!/usr/bin/env python3
"""Throughput benchmark: MIAI (Mikiri) 4p forward on GPU vs native CPU engine.

Two workloads are timed, both with the outcome decoder enabled:

* ``incremental``: B independent sessions advanced one event frame at a time
  (T=1 per call) through their own KV rings -- the online / event-stream path.
* ``prefill``: B hands of T=64 frames processed together in one batched call
  (GPU internally chunks frames at ``max_batch_frames``) -- the batch label
  generation path.

The CPU reference is the native C++ engine through its Python binding
(``advance_batch``).  Feature projection for both is the native C++ mjai
projector on CPU; its cost is measured separately.

Example:
  python tools/miai_gpu/bench.py --compute bf16 fp32 --json tools/miai_gpu/bench_report.json
  # full table from REPORT.md:
  python tools/miai_gpu/bench.py --engine gpu --compute bf16 tf32 fp32 \
      --incremental-batches 1 8 32 --prefill-batches 1 8 32 --repeat 3 \
      --json tools/miai_gpu/bench_gpu_report.json
  python tools/miai_gpu/bench.py --engine cpu --incremental-batches 1 4 \
      --prefill-batches 1 4 --repeat 1 --json tools/miai_gpu/bench_cpu_report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))

from verify import Hand, build_hands  # noqa: E402


def _time(fn, repeat: int, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        if best is None or dt < best:
            best = dt
    return float(best)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(REPO, "build/miai/riichi-4p-2613.safetensors"))
    ap.add_argument("--lib", default=os.path.join(REPO, "build/miai/native/libmikiri_c.so"))
    ap.add_argument("--bindings", default=os.path.join(REPO, "build/miai/bindings/python"))
    ap.add_argument("--logs", default=os.path.join(REPO, "build/rh_miai_1000/p0"))
    ap.add_argument("--games", type=int, default=4, help="logs used for the dataset / decision ratio")
    ap.add_argument("--hands-per-game", type=int, default=2)
    ap.add_argument("--seat", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute", nargs="+", default=["bf16", "fp32"], choices=["fp32", "tf32", "bf16"])
    ap.add_argument("--engine", nargs="+", default=["cpu", "gpu"], choices=["cpu", "gpu"])
    ap.add_argument("--incremental-batches", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--prefill-batches", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--prefill-frames", type=int, default=64)
    ap.add_argument("--max-batch-frames", type=int, default=512,
                    help="MikiriGpuModel.advance cap on B*T per internal GPU chunk")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    sys.path.insert(0, args.bindings)
    import torch
    from mikiri import MikiriLibrary
    from miai_gpu_model import MikiriGpuModel

    lib = MikiriLibrary(args.lib)
    nm = lib.load_file(args.model)
    paths = sorted(glob.glob(os.path.join(args.logs, "*.jsonl")))[: args.games]
    hands = build_hands(lib, paths, args.seat, args.hands_per_game, max_frames=400)
    total_frames = sum(h.frames for h in hands)
    total_dec = sum(int(h.decision.sum()) for h in hands)
    decision_ratio = total_dec / max(1, total_frames)
    # pick a hand long enough for the prefill window
    T = args.prefill_frames
    base = next((h for h in hands if h.frames >= T), max(hands, key=lambda h: h.frames))
    if base.frames < T:
        raise SystemExit(f"no hand with >= {T} frames (max {base.frames}); lower --prefill-frames")
    print(f"dataset: {len(hands)} hands, {total_frames} frames, {total_dec} decision frames "
          f"(ratio {decision_ratio:.3f}); prefill base {base.name} T={T}")
    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda'}; "
          f"torch {torch.__version__}; cpu {platform.processor() or platform.machine()} "
          f"x{os.cpu_count()}")

    report: dict = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
        "decision_ratio": decision_ratio,
        "prefill_frames": T,
        "max_batch_frames": args.max_batch_frames,
        "with_outcome": True,
        "results": {},
    }

    # ---------------- native projector cost (feature extraction) ----------------
    def project_all() -> int:
        n = 0
        for path in paths:
            proj = lib.new_projector(players=4, seat=args.seat, east_only=False, bot="B")
            from verify import sanitize_event
            for line in open(path):
                ev = sanitize_event(json.loads(line), args.seat)
                pf = proj.apply(ev)
                if pf is not None:
                    n += 1
            proj.close()
        return n

    n_events = project_all()
    t_proj = _time(project_all, repeat=max(2, args.repeat), warmup=1)
    proj_rate = n_events / t_proj
    report["projector"] = {
        "events": n_events,
        "seconds": t_proj,
        "events_per_second": proj_rate,
        "frames_per_hand_equivalent": proj_rate,
    }
    print(f"\n[native CPU projector] {n_events} frames in {t_proj:.3f}s = {proj_rate:.1f} frames/s")
    print("  (GPU model consumes its cells/masks; projection is not moved to GPU)")

    # ---------------- incremental T=1 ----------------
    inc_cells = base.cells.astype(np.int16)
    inc_masks = base.masks.astype(np.uint8)
    steps_by_batch = {1: 40, 2: 40, 4: 32, 8: 24, 16: 12, 32: 6, 64: 4}

    def run_incremental_cpu(B: int, steps: int) -> dict:
        rings = [nm.new_ring() for _ in range(B)]
        cells = np.stack([inc_cells[:steps]] * B, axis=0)  # [B,steps,K,S]
        masks = np.stack([inc_masks[:steps]] * B, axis=0)
        def one() -> None:
            for t in range(steps):
                nm.advance_batch(rings, cells[:, t:t + 1], masks[:, t:t + 1], with_outcome=True)
        dt = _time(one, repeat=args.repeat if B <= 8 else max(2, args.repeat - 1), warmup=1)
        return {"batch": B, "steps": steps, "seconds": dt, "frames": B * steps,
                "frames_per_second": B * steps / dt,
                "decisions_per_second": B * steps * decision_ratio / dt,
                "ms_per_step": 1000.0 * dt / steps}

    incremental = {}
    if "cpu" in args.engine:
        for B in args.incremental_batches:
            steps = steps_by_batch.get(B, max(2, 64 // B))
            r = run_incremental_cpu(B, steps)
            incremental[f"cpu|B{B}"] = r
            print(f"[cpu incremental] B={B:3d} steps={steps:3d}: {r['ms_per_step']:8.2f} ms/step "
                  f"({r['frames_per_second']:9.1f} frames/s, {r['decisions_per_second']:7.1f} decisions/s)")
        report["results"]["incremental_cpu"] = incremental

    # ---------------- prefill T=64 ----------------
    pre_cells = np.stack([base.cells[:T]] * 1, axis=0).astype(np.int16)
    pre_masks = np.stack([base.masks[:T]] * 1, axis=0).astype(np.uint8)

    if "cpu" in args.engine:
        prefill = {}
        for B in args.prefill_batches:
            cells_b = np.broadcast_to(pre_cells, (B,) + pre_cells.shape[1:]).copy()
            masks_b = np.broadcast_to(pre_masks, (B,) + pre_masks.shape[1:]).copy()
            rings = [nm.new_ring() for _ in range(B)]
            def one() -> None:
                nm.advance_batch(rings, cells_b, masks_b, with_outcome=True)
            dt = _time(one, repeat=args.repeat, warmup=1)
            r = {"batch": B, "frames": B * T, "seconds": dt, "frames_per_second": B * T / dt,
                 "decisions_per_second": B * T * decision_ratio / dt}
            prefill[f"cpu|B{B}"] = r
            print(f"[cpu prefill] B={B:3d} T={T}: {dt*1000:8.1f} ms/call "
                  f"({r['frames_per_second']:9.1f} frames/s, {r['decisions_per_second']:7.1f} decisions/s)")
        report["results"]["prefill_cpu"] = prefill

    for comp in args.compute:
        if "gpu" not in args.engine:
            continue
        gm = MikiriGpuModel(args.model, device=args.device, compute=comp)
        tag = f"gpu/{comp}"
        # warmup model / allocator
        wr = gm.new_ring(1)
        with torch.inference_mode():
            gm.advance(wr, torch.from_numpy(base.cells[:T].astype(np.int64)).unsqueeze(0),
                       torch.from_numpy(base.masks[:T].astype(bool)).unsqueeze(0), with_outcome=True)
        torch.cuda.synchronize()

        inc = {}
        for B in args.incremental_batches:
            steps = steps_by_batch.get(B, max(2, 64 // B))
            ring = gm.new_ring(B)
            c = torch.from_numpy(np.stack([inc_cells[:steps]] * B).astype(np.int64)).to(args.device)
            m = torch.from_numpy(np.stack([inc_masks[:steps]] * B).astype(bool)).to(args.device)
            def one() -> None:
                with torch.inference_mode():
                    for t in range(steps):
                        gm.advance(ring, c[:, t:t + 1], m[:, t:t + 1], with_outcome=True,
                                   max_batch_frames=args.max_batch_frames)
            for _ in range(1):
                one()
            torch.cuda.synchronize()
            times = []
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                one()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            dt = min(times)
            r = {"batch": B, "steps": steps, "seconds": dt, "frames": B * steps,
                 "frames_per_second": B * steps / dt,
                 "decisions_per_second": B * steps * decision_ratio / dt,
                 "ms_per_step": 1000.0 * dt / steps}
            inc[f"{tag}|B{B}"] = r
            print(f"[{tag} incremental] B={B:3d} steps={steps:3d}: {r['ms_per_step']:8.2f} ms/step "
                  f"({r['frames_per_second']:9.1f} frames/s, {r['decisions_per_second']:7.1f} decisions/s)")
        report["results"][f"incremental_{tag}"] = inc

        pre = {}
        for B in args.prefill_batches:
            ring = gm.new_ring(B)
            cells_b = torch.from_numpy(
                np.stack([base.cells[:T].astype(np.int64)] * B, axis=0)).to(args.device)
            masks_b = torch.from_numpy(
                np.stack([base.masks[:T].astype(bool)] * B, axis=0)).to(args.device)
            def one() -> None:
                with torch.inference_mode():
                    gm.advance(ring, cells_b, masks_b, with_outcome=True,
                               max_batch_frames=args.max_batch_frames)
            one()
            torch.cuda.synchronize()
            times = []
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                one()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            dt = min(times)
            r = {"batch": B, "frames": B * T, "seconds": dt,
                 "frames_per_second": B * T / dt,
                 "decisions_per_second": B * T * decision_ratio / dt}
            pre[f"{tag}|B{B}"] = r
            print(f"[{tag} prefill] B={B:3d} T={T}: {dt*1000:8.1f} ms/call "
                  f"({r['frames_per_second']:9.1f} frames/s, {r['decisions_per_second']:7.1f} decisions/s)")
        report["results"][f"prefill_{tag}"] = pre
        del gm
        torch.cuda.empty_cache()

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
        print("\nwrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
