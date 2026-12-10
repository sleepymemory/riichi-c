"""Stage 0b：AWR / CRR 离线策略改进（不做 Q argmax）。

优势 A = R - V(s)（R = GRP 势函数的 kyoku reward），
BC 损失按 w = exp(clip(A/β, -10, 10)) 加权，再做批内归一。
推理仍是 argmax q，但 q 只在人类动作附近被塑形，不会像 CQL 那样乐观外推。

损失 = mean(w * CE(q, a)) + v_w * 0.5*MSE(V, R) + aux_w*CE(rank)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.model import TransformerQ  # noqa: E402
from train.rl.data_rl import ReplayRLDataset  # noqa: E402


def load_paths(path_file: str, limit: int = 0) -> list:
    with open(path_file) as f:
        paths = [ln.strip() for ln in f if ln.strip()]
    return paths[:limit] if limit else paths


@torch.no_grad()
def evaluate(model, dl, device, max_batches: int):
    model.eval()
    agree = n = 0.0
    vae = 0.0
    for i, batch in enumerate(dl):
        if i >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        label = batch["action"].to(device, non_blocking=True)
        target = batch["reward"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(obs)
            v = model.v_head(h).squeeze(1)
            a = model.a_head(h)
        q = (v.unsqueeze(1) + a - a.mean(-1, keepdim=True)).float()
        logits = q.masked_fill(~mask, -1e9)
        agree += (logits.argmax(-1) == label).sum().item()
        vae += F.mse_loss(v.float(), target, reduction="sum").item()
        n += obs.shape[0]
    model.train()
    return {"val_agree": agree / n, "val_vmse": vae / n, "n": int(n)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default="build/bc_train/train.txt")
    ap.add_argument("--val-file", default="build/bc_train/val.txt")
    ap.add_argument("--max-files", type=int, default=50000)
    ap.add_argument("--val-files", type=int, default=128)
    ap.add_argument("--init", default="build/bc_train/cycle-0000.pt")
    ap.add_argument("--out", default="build/rl_awr1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--v-weight", type=float, default=0.5)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--buffer", type=int, default=8)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--val-batches", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")

    train_paths = load_paths(args.train_file, args.max_files)
    val_paths = load_paths(args.val_file, args.val_files)
    print(f"[awr] train_files={len(train_paths)} val_files={len(val_paths)}", flush=True)

    train_ds = ReplayRLDataset(train_paths, version=args.version, buffer=args.buffer,
                               reward_mode="grp", seed=0)
    train_dl = DataLoader(train_ds, batch_size=args.batch, num_workers=args.workers,
                          prefetch_factor=4, persistent_workers=True, drop_last=True)
    val_ds = ReplayRLDataset(val_paths, version=args.version, buffer=args.buffer,
                             reward_mode="grp", seed=7)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=2, prefetch_factor=2)

    ck = torch.load(args.init, map_location="cpu")
    cfg = ck["config"]
    model = TransformerQ(obs_h=cfg["obs_h"], d=cfg["d"], heads=cfg["heads"],
                         layers=cfg["layers"], ff=cfg["ff"]).to(device)
    model.load_state_dict(ck["model"], strict=True)
    # BC 的 v 头是任意偏移（CE 平移不变），AWR 的 V 要落在 GRP 点数尺度，先清零
    model.v_head.reset_parameters()
    print(f"[awr] init={args.init} step={ck.get('step')} beta={args.beta}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    metrics = open(os.path.join(args.out, "metrics.jsonl"), "a")
    vals = open(os.path.join(args.out, "val.jsonl"), "a")
    step = 0
    t0 = time.time()
    t_last = t0
    run = {"bc": 0.0, "vmse": 0.0, "w": 0.0, "n": 0}

    for batch in train_dl:
        if step >= args.steps:
            break
        obs = batch["obs"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        label = batch["action"].to(device, non_blocking=True)
        target = batch["reward"].to(device, non_blocking=True)
        rank = batch["rank"].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(obs)
            v = model.v_head(h).squeeze(1)
            a = model.a_head(h)
            aux = model.aux_head(h)
        q = (v.unsqueeze(1) + a - a.mean(-1, keepdim=True)).float()
        logits = q.masked_fill(~mask, -1e9)
        ce = F.cross_entropy(logits, label, reduction="none")
        with torch.no_grad():
            adv = (target - v.float()).clamp(-10.0, 10.0)
            w = torch.exp(adv / args.beta)
            w = w / w.mean().clamp_min(1e-6)
        bc = (w * ce).mean()
        vmse = 0.5 * F.mse_loss(v.float(), target)
        aux_loss = F.cross_entropy(aux.float(), rank)
        loss = bc + args.v_weight * vmse + args.aux_weight * aux_loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        if not math.isfinite(float(gn)):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        step += 1
        run["bc"] += float(bc.detach()); run["vmse"] += float(vmse.detach())
        run["w"] += float(w.mean()); run["n"] += 1

        if step % 50 == 0:
            now = time.time()
            sps = (50 * args.batch) / max(1e-9, now - t_last)
            m = {"t": now, "step": step, "bc": run["bc"] / run["n"],
                 "vmse": run["vmse"] / run["n"], "w": run["w"] / run["n"],
                 "gn": float(gn), "sps": sps}
            metrics.write(json.dumps(m) + "\n"); metrics.flush()
            print(f"[awr] step={step} bc={m['bc']:.4f} vmse={m['vmse']:.4f} "
                  f"w={m['w']:.3f} gn={m['gn']:.2f} {sps:.0f}/s", flush=True)
            run = {"bc": 0.0, "vmse": 0.0, "w": 0.0, "n": 0}
            t_last = now

        if step % args.save_every == 0:
            torch.save({"model": model.state_dict(), "optim": opt.state_dict(),
                        "config": cfg, "version": args.version, "step": step},
                       os.path.join(args.out, "last.pt"))
        if step % args.eval_every == 0 and step < args.steps:
            ev = evaluate(model, val_dl, device, args.val_batches)
            ev["step"] = step
            vals.write(json.dumps(ev) + "\n"); vals.flush()
            print(f"[val] step={step} agree={ev['val_agree']:.4f} "
                  f"vmse={ev['val_vmse']:.4f} n={ev['n']}", flush=True)

    torch.save({"model": model.state_dict(), "optim": opt.state_dict(),
                "config": cfg, "version": args.version, "step": step},
               os.path.join(args.out, "last.pt"))
    ev = evaluate(model, val_dl, device, args.val_batches)
    print(f"[done] step={step} {time.time()-t0:.0f}s val={ev}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
