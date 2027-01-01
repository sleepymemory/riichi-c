#!/usr/bin/env python3
"""Numerical equivalence check: GPU Mikiri 4p forward vs native CPU engine.

The reference is the native C++ engine (``libmikiri_c.so`` via its Python
binding), run one frame at a time with a caller-owned ring -- exactly the
incremental session path.  Frames are built by the native mjai projector from
the real game logs in ``build/rh_miai_1000/p0/*.jsonl`` (other seats masked).

Metrics are computed on legal actions only (illegal logits are masked to the
same sentinel by both engines) and reported for all frames and for "decision"
frames (more than one legal action), which are the positions that matter.

Example:
  python tools/miai_gpu/verify.py --compute fp32 bf16 --games 5 --hands-per-game 2 \
      --chunk 64 --batch 4 --json tools/miai_gpu/verify_report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------

def sanitize_event(ev: dict, seat: int) -> dict:
    """Mask private information of the other seats (same as tools/riichienv_miai.py)."""
    t = ev.get("type")
    if t == "start_kyoku":
        th = ev.get("tehais")
        if isinstance(th, list):
            out = dict(ev)
            out["tehais"] = [list(h) if i == seat else ["?"] * len(h) for i, h in enumerate(th)]
            return out
    elif t == "tsumo":
        if ev.get("actor") != seat:
            out = dict(ev)
            out["pai"] = "?"
            return out
    return ev


@dataclass
class Hand:
    name: str
    cells: np.ndarray  # [T, 39, 72] int16
    masks: np.ndarray  # [T, 684] uint8
    decision: np.ndarray = field(init=False)  # [T] bool, more than one legal action
    legal: list[np.ndarray] = field(init=False)  # per frame legal action indices

    def __post_init__(self) -> None:
        self.decision = self.masks.sum(axis=1) > 1
        self.legal = [np.flatnonzero(m) for m in self.masks]

    @property
    def frames(self) -> int:
        return int(self.cells.shape[0])


def build_hands(lib, log_paths: list[str], seat: int, hands_per_game: int, max_frames: int) -> list[Hand]:
    """Split each game log into per-kyoku hands of projected frames.

    A new projector is only reset at ``start_kyoku`` in the native session, so
    every hand starts with an empty KV ring (``MikiriRing.reset()``).
    """
    hands: list[Hand] = []
    for path in log_paths:
        proj = lib.new_projector(players=4, seat=seat, east_only=False, bot="B")
        game_hands: list[Hand] = []
        cur_cells: list[np.ndarray] = []
        cur_masks: list[np.ndarray] = []
        hand_idx = 0

        def flush() -> None:
            if len(cur_cells) >= 2:
                c = np.stack(cur_cells).astype(np.int16)
                m = np.stack(cur_masks).astype(np.uint8)
                if max_frames and c.shape[0] > max_frames:
                    c, m = c[:max_frames], m[:max_frames]
                game_hands.append(Hand(name=f"{os.path.basename(path)}#h{hand_idx}", cells=c, masks=m))

        with open(path) as fh:
            for line in fh:
                ev = sanitize_event(json.loads(line), seat)
                if ev.get("type") == "start_kyoku":
                    flush()
                    cur_cells, cur_masks = [], []
                    hand_idx += 1
                pf = proj.apply(ev)
                if pf is not None and hand_idx > 0:
                    cur_cells.append(pf.cells.copy())
                    cur_masks.append(pf.mask.copy())
        flush()
        proj.close()
        if hands_per_game:
            game_hands = game_hands[:hands_per_game]
        hands.extend(game_hands)
    return hands


# ---------------------------------------------------------------------------
# reference
# ---------------------------------------------------------------------------

EMPTY = {"logits": [], "probs": [], "action": [], "value": [], "temp": [], "danger": [], "act": []}


def native_reference(mh, hand: Hand, with_outcome: bool) -> dict[str, np.ndarray | None]:
    """Sequential per-frame native advance, like an incremental session."""
    ring = mh.new_ring()
    n = hand.frames
    logits = np.empty((n, hand.masks.shape[1]), dtype=np.float32)
    probs = np.empty_like(logits)
    if with_outcome:
        info = mh.info
        action = np.empty((n, hand.masks.shape[1], info.ending_classes), dtype=np.float32)
        value = np.empty((n, info.value_bins), dtype=np.float32)
        temp = np.empty((n,), dtype=np.float32)
        danger = np.empty((n, info.physical_tiles, info.opponents, info.tile_danger_classes), dtype=np.float32)
    for t in range(n):
        # note: advance() keeps a leading frame axis, so T=1 returns shape [1, ...]
        o = mh.advance(ring, hand.cells[t], hand.masks[t], with_outcome=with_outcome)
        logits[t] = o.logits[0]
        probs[t] = o.probabilities[0]
        if with_outcome:
            action[t] = o.outcome_action_probs[0]
            value[t] = o.outcome_value_probs[0]
            temp[t] = o.outcome_temperature[0]
            danger[t] = o.outcome_tile_danger[0]
    ref = {"logits": logits, "probs": probs}
    if with_outcome:
        ref.update(action=action, value=value, temp=temp, danger=danger)
    return ref


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

class Metrics:
    def __init__(self, with_outcome: bool) -> None:
        self.with_outcome = with_outcome
        self.frames = 0
        self.decisions = 0
        self.frames_all_forced = 0
        self.max_abs_logits = 0.0
        self.max_rel_logits = 0.0
        self.mean_abs_logits = 0.0
        self.max_abs_logits_decision = 0.0
        self.max_abs_probs = 0.0
        self.max_abs_probs_decision = 0.0
        self.argmax_diffs = 0
        self.argmax_diffs_decision = 0
        self.top2_margin_min_decision = None
        self.top2_mismatch_when_margin_gt = {1e-4: 0, 1e-3: 0, 1e-2: 0}
        self.decisions_margin_gt = {1e-4: 0, 1e-3: 0, 1e-2: 0}
        # outcome
        self.max_abs_action = 0.0
        self.mean_abs_action = 0.0
        self.max_abs_action_decision = 0.0
        self.max_abs_value = 0.0
        self.max_abs_temp = 0.0
        self.max_rel_temp = 0.0
        self.max_abs_danger = 0.0
        self.value_argmax_diffs = 0
        self.danger_argmax_diffs = 0
        self.sum_abs_logits = 0.0
        self.n_legal = 0
        self.sum_abs_action = 0.0
        self.n_action = 0

    def update(self, ref: dict, got: dict, hand: Hand, out_mask: np.ndarray) -> None:
        """got arrays are full-hand [T, ...] on CPU; out_mask picks rows to include."""
        n = hand.frames
        # logits / probs
        for t in range(n):
            if not out_mask[t]:
                continue
            self.frames += 1
            legal = hand.legal[t]
            if legal.size > 1:
                self.decisions += 1
            rl = ref["logits"][t][legal].astype(np.float64)
            gl = got["logits"][t][legal].astype(np.float64)
            d = np.abs(gl - rl)
            ma = float(d.max()) if d.size else 0.0
            self.max_abs_logits = max(self.max_abs_logits, ma)
            self.sum_abs_logits += float(d.sum())
            self.n_legal += int(d.size)
            sel = np.abs(rl) > 1.0
            if sel.any():
                self.max_rel_logits = max(self.max_rel_logits, float((d[sel] / np.abs(rl[sel])).max()))
            if legal.size > 1:
                self.max_abs_logits_decision = max(self.max_abs_logits_decision, ma)
            rp = ref["probs"][t][legal].astype(np.float64)
            gp = got["probs"][t][legal].astype(np.float64)
            dp = float(np.abs(gp - rp).max()) if gp.size else 0.0
            self.max_abs_probs = max(self.max_abs_probs, dp)
            if legal.size > 1:
                self.max_abs_probs_decision = max(self.max_abs_probs_decision, dp)
            # argmax agreement (on full 684, ties broken by smaller index via argmax)
            if int(np.argmax(ref["logits"][t])) != int(np.argmax(got["logits"][t])):
                self.argmax_diffs += 1
                if legal.size > 1:
                    self.argmax_diffs_decision += 1
            if legal.size > 1:
                order = np.argsort(-ref["logits"][t][legal])
                margin = float(ref["logits"][t][legal][order[0]] - ref["logits"][t][legal][order[1]])
                if len(order) > 1:
                    if margin > 1e-4:
                        self.decisions_margin_gt[1e-4] += 1
                        if int(np.argmax(got["logits"][t])) != int(np.argmax(ref["logits"][t])):
                            self.top2_mismatch_when_margin_gt[1e-4] += 1
                    if margin > 1e-3:
                        self.decisions_margin_gt[1e-3] += 1
                        if int(np.argmax(got["logits"][t])) != int(np.argmax(ref["logits"][t])):
                            self.top2_mismatch_when_margin_gt[1e-3] += 1
                    if margin > 1e-2:
                        self.decisions_margin_gt[1e-2] += 1
                        if int(np.argmax(got["logits"][t])) != int(np.argmax(ref["logits"][t])):
                            self.top2_mismatch_when_margin_gt[1e-2] += 1
        if not self.with_outcome:
            return
        # action probs: legal actions only
        for t in range(n):
            if not out_mask[t]:
                continue
            legal = hand.legal[t]
            ra = ref["action"][t][legal].astype(np.float64)
            ga = got["action"][t][legal].astype(np.float64)
            da = np.abs(ga - ra)
            ma = float(da.max()) if da.size else 0.0
            self.max_abs_action = max(self.max_abs_action, ma)
            self.sum_abs_action += float(da.sum())
            self.n_action += int(da.size)
            if legal.size > 1:
                self.max_abs_action_decision = max(self.max_abs_action_decision, ma)
        rv = ref["value"][out_mask].astype(np.float64)
        gv = got["value"][out_mask].astype(np.float64)
        self.max_abs_value = max(self.max_abs_value, float(np.abs(gv - rv).max()))
        if rv.shape[0]:
            self.value_argmax_diffs += int((rv.argmax(-1) != gv.argmax(-1)).sum())
        rt = ref["temp"][out_mask].astype(np.float64)
        gt = got["temp"][out_mask].astype(np.float64)
        dt = np.abs(gt - rt)
        self.max_abs_temp = max(self.max_abs_temp, float(dt.max()))
        sel = np.abs(rt) > 1e-6
        if sel.any():
            self.max_rel_temp = max(self.max_rel_temp, float((dt[sel] / np.abs(rt[sel])).max()))
        rd = ref["danger"][out_mask].astype(np.float64)
        gd = got["danger"][out_mask].astype(np.float64)
        self.max_abs_danger = max(self.max_abs_danger, float(np.abs(gd - rd).max()))
        if rd.shape[0]:
            self.danger_argmax_diffs += int((rd.argmax(-1) != gd.argmax(-1)).sum())

    def as_dict(self) -> dict:
        d = {
            "frames": self.frames,
            "decision_frames": self.decisions,
            "legal_entries": self.n_legal,
            "logits_max_abs": self.max_abs_logits,
            "logits_max_rel_gt_1": self.max_rel_logits,
            "logits_mean_abs": self.sum_abs_logits / max(1, self.n_legal),
            "logits_max_abs_decision": self.max_abs_logits_decision,
            "probs_max_abs": self.max_abs_probs,
            "probs_max_abs_decision": self.max_abs_probs_decision,
            "argmax_mismatch_frames": self.argmax_diffs,
            "argmax_mismatch_decision_frames": self.argmax_diffs_decision,
            "decision_argmax_mismatch_when_margin_gt": {
                k: [self.top2_mismatch_when_margin_gt[k], self.decisions_margin_gt[k]] for k in self.decisions_margin_gt
            },
        }
        if self.with_outcome:
            d.update(
                outcome_action_max_abs=self.max_abs_action,
                outcome_action_mean_abs=self.sum_abs_action / max(1, self.n_action),
                outcome_action_max_abs_decision=self.max_abs_action_decision,
                outcome_value_max_abs=self.max_abs_value,
                outcome_value_argmax_mismatch_frames=self.value_argmax_diffs,
                outcome_temp_max_abs=self.max_abs_temp,
                outcome_temp_max_rel=self.max_rel_temp,
                outcome_danger_max_abs=self.max_abs_danger,
                outcome_danger_argmax_mismatch_frames=self.danger_argmax_diffs,
            )
        return d


# ---------------------------------------------------------------------------
# GPU batch runner
# ---------------------------------------------------------------------------

def gpu_run_hand(gm, hand: Hand, with_outcome: bool, chunk: int) -> dict:
    import torch

    ring = gm.new_ring(1)
    cells = torch.from_numpy(hand.cells.astype(np.int64)).unsqueeze(0)
    masks = torch.from_numpy(hand.masks.astype(bool)).unsqueeze(0)
    with torch.inference_mode():
        o = gm.advance(ring, cells, masks, with_outcome=with_outcome, max_batch_frames=chunk)
    out = {
        "logits": o["logits"][0].float().cpu().numpy(),
        "probs": o["probabilities"][0].float().cpu().numpy(),
    }
    if with_outcome:
        out.update(
            action=o["outcome_action_probs"][0].float().cpu().numpy(),
            value=o["outcome_value_probs"][0].float().cpu().numpy(),
            temp=o["outcome_temperature"][0].float().cpu().numpy(),
            danger=o["outcome_tile_danger"][0].float().cpu().numpy(),
        )
    return out


def gpu_run_batched(gm, hands: list[Hand], with_outcome: bool, chunk: int) -> list[dict]:
    import torch

    B = len(hands)
    Tmax = max(h.frames for h in hands)
    cells = np.zeros((B, Tmax) + hands[0].cells.shape[1:], dtype=np.int16)
    masks = np.zeros((B, Tmax, hands[0].masks.shape[1]), dtype=bool)
    lengths = np.array([h.frames for h in hands], dtype=np.int64)
    for b, h in enumerate(hands):
        cells[b, : h.frames] = h.cells
        masks[b, : h.frames] = h.masks.astype(bool)
    ring = gm.new_ring(B)
    device = ring.rings.device
    ct = torch.from_numpy(cells.astype(np.int64)).to(device)
    mt = torch.from_numpy(masks).to(device)
    # chunked by a fixed number of frames, with per-sample length so padded
    # tail frames do not advance positions or touch the ring.
    outs: dict[str, list[torch.Tensor]] = {}
    T = Tmax
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        ln = torch.clamp(torch.from_numpy(lengths).to(device) - t0, min=0, max=t1 - t0)
        with torch.inference_mode():
            o = gm.advance(
                ring, ct[:, t0:t1], mt[:, t0:t1], with_outcome=with_outcome, lengths=ln,
                max_batch_frames=10**9,
            )
        for k, v in o.items():
            outs.setdefault(k, []).append(v)
    res = []
    for b, h in enumerate(hands):
        out = {}
        for k, parts in outs.items():
            full = torch.cat(parts, dim=1)[b, : h.frames]
            name = {
                "logits": "logits",
                "probabilities": "probs",
                "outcome_action_probs": "action",
                "outcome_value_probs": "value",
                "outcome_temperature": "temp",
                "outcome_tile_danger": "danger",
            }[k]
            out[name] = full.float().cpu().numpy()
        res.append(out)
    return res


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(REPO, "build/miai/riichi-4p-2613.safetensors"))
    ap.add_argument("--lib", default=os.path.join(REPO, "build/miai/native/libmikiri_c.so"))
    ap.add_argument("--bindings", default=os.path.join(REPO, "build/miai/bindings/python"))
    ap.add_argument("--logs", default=os.path.join(REPO, "build/rh_miai_1000/p0"))
    ap.add_argument("--games", type=int, default=5, help="number of log files to use")
    ap.add_argument("--hands-per-game", type=int, default=2)
    ap.add_argument("--seat", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=400, help="max frames per hand")
    ap.add_argument("--compute", nargs="+", default=["fp32", "bf16"], choices=["fp32", "tf32", "bf16"])
    ap.add_argument("--chunk", type=int, default=64, help="GPU frames per chunk / later batched chunk frames")
    ap.add_argument("--batch", type=int, default=4, help="batch size for the batched path (0=skip)")
    ap.add_argument("--no-outcome", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    sys.path.insert(0, args.bindings)
    from mikiri import MikiriLibrary
    from miai_gpu_model import MikiriGpuModel

    lib = MikiriLibrary(args.lib)
    nm = lib.load_file(args.model)
    paths = sorted(glob.glob(os.path.join(args.logs, "*.jsonl")))[: args.games]
    if not paths:
        print("no log files found under", args.logs)
        return 2
    t0 = time.time()
    hands = build_hands(lib, paths, args.seat, args.hands_per_game, args.max_frames)
    print(
        f"loaded {len(hands)} hands / {sum(h.frames for h in hands)} frames / "
        f"{sum(int(h.decision.sum()) for h in hands)} decision frames from {len(paths)} games "
        f"in {time.time() - t0:.2f}s"
    )
    if not hands:
        print("no hands built")
        return 2
    with_outcome = not args.no_outcome
    t0 = time.time()
    refs = [native_reference(nm, h, with_outcome) for h in hands]
    print(f"native sequential reference: {time.time() - t0:.2f}s for {sum(h.frames for h in hands)} frames")
    report: dict = {
        "hands": len(hands),
        "total_frames": sum(h.frames for h in hands),
        "total_decision_frames": sum(int(h.decision.sum()) for h in hands),
        "chunk": args.chunk,
        "batch": args.batch,
        "with_outcome": with_outcome,
        "results": {},
    }
    all_rows = np.ones(1, dtype=bool)
    for comp in args.compute:
        gm = MikiriGpuModel(args.model, device=args.device, compute=comp)
        tag = f"{args.device}/{comp}"
        # ---- B=1 chunked path ----
        t0 = time.time()
        met = Metrics(with_outcome)
        got_hands = []
        for h, ref in zip(hands, refs):
            got = gpu_run_hand(gm, h, with_outcome, args.chunk)
            got_hands.append(got)
            met.update(ref, got, h, np.ones(h.frames, dtype=bool))
        elapsed = time.time() - t0
        d = met.as_dict()
        d["gpu_b1_seconds"] = elapsed
        report["results"][tag + "|b1_chunked"] = d
        print(f"\n== {tag}  B=1 chunk={args.chunk}  ({elapsed:.2f}s for {sum(h.frames for h in hands)} frames) ==")
        for k, v in d.items():
            if k != "gpu_b1_seconds":
                print(f"  {k:38s} {v}")
        # ---- batched path (padding + lengths) ----
        if args.batch and args.batch > 1:
            t0 = time.time()
            met_b = Metrics(with_outcome)
            for i in range(0, len(hands), args.batch):
                group = hands[i : i + args.batch]
                gots = gpu_run_batched(gm, group, with_outcome, args.chunk)
                for h, ref, got in zip(group, refs[i : i + args.batch], gots):
                    met_b.update(ref, got, h, np.ones(h.frames, dtype=bool))
            elapsed_b = time.time() - t0
            db = met_b.as_dict()
            db["gpu_batch_seconds"] = elapsed_b
            report["results"][tag + f"|batch{args.batch}"] = db
            print(f"— batched B={args.batch} chunk={args.chunk}: {elapsed_b:.2f}s, "
                  f"logits_max_abs {db['logits_max_abs']:.3g}, probs_max_abs {db['probs_max_abs']:.3g}, "
                  f"argmax_mismatch {db['argmax_mismatch_frames']}")
        del gm
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
        print("\nwrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
