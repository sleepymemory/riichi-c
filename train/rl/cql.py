"""离线 CQL：从 BC 权重出发，在人类牌谱上做保守 Q 学习（Stage 0）。

q_target 用 GRP 势函数给出的 kyoku reward（与 Mortal 教师 q 同量纲）。
损失 = 0.5*MSE(q_a, target) + cql_w*(logsumexp(q_masked) - q_a)
       + bc_w*(-log π(a)) + aux_w*CE(rank)

用法：
  python3 -m train.rl.cql --steps 5000 --max-files 50000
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
    if limit:
        paths = paths[:limit]
    return paths


@torch.no_grad()
def evaluate(model, dl, device, max_batches: int, aux_weight: float):
    model.eval()
    mse = cql = ce = agree = n = 0.0
    for i, batch in enumerate(dl):
        if i >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        label = batch["action"].to(device, non_blocking=True)
        target = batch["reward"].to(device, non_blocking=True)
        rank = batch["rank"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q, aux = model(obs, return_aux=True)
        q = q.float()
        logits = q.masked_fill(~mask, -1e9)
        logp = F.log_softmax(logits, -1)
        qa = logits.gather(1, label[:, None]).squeeze(1)
        mse += F.mse_loss(qa, target, reduction="sum").item()
        cql += (torch.logsumexp(logits, -1) - qa).sum().item()
        ce += F.cross_entropy(aux.float(), rank, reduction="sum").item()
        agree += (logits.argmax(-1) == label).sum().item()
        n += obs.shape[0]
    model.train()
    return {"val_mse": mse / n, "val_cql": cql / n, "val_agree": agree / n,
            "val_aux": ce / n, "n": int(n)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default="build/bc_train/train.txt")
    ap.add_argument("--val-file", default="build/bc_train/val.txt")
    ap.add_argument("--max-files", type=int, default=50000)
    ap.add_argument("--val-files", type=int, default=128)
    ap.add_argument("--init", default="build/bc_train/cycle-0000.pt")
    ap.add_argument("--out", default="build/rl_cql1")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--cql-weight", type=float, default=0.5)
    ap.add_argument("--bc-weight", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--buffer", type=int, default=8)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--val-batches", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")

    train_paths = load_paths(args.train_file, args.max_files)
    val_paths = load_paths(args.val_file, args.val_files)
    print(f"[cql] train_files={len(train_paths)} val_files={len(val_paths)}", flush=True)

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
    # BC 只用交叉熵训练，q 的全局平移（v 头）不受约束，可能漂到 -13 之类；
    # RL 的 TD 目标在 GRP 点数尺度（~0），必须先把这个任意偏移清掉，否则 MSE 几百、梯度爆炸。
    model.v_head.reset_parameters()
    print(f"[cql] init={args.init} step={ck.get('step')} cfg={cfg} (v_head reset)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    metrics = open(os.path.join(args.out, "metrics.jsonl"), "a")
    vals = open(os.path.join(args.out, "val.jsonl"), "a")
    step = 0
    t0 = time.time()
    t_last, n_last = t0, 0
    run = {"mse": 0.0, "cql": 0.0, "bc": 0.0, "aux": 0.0, "n": 0}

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
            q, aux = model(obs, return_aux=True)
        q = q.float()
        logits = q.masked_fill(~mask, -1e9)
        logp = F.log_softmax(logits, -1)
        qa = logits.gather(1, label[:, None]).squeeze(1)
        td = 0.5 * F.mse_loss(qa, target)
        cql = (torch.logsumexp(logits, -1) - qa).mean()
        bc = -logp.gather(1, label[:, None]).mean()
        aux_loss = F.cross_entropy(aux.float(), rank)
        loss = td + args.cql_weight * cql + args.bc_weight * bc + \
            args.aux_weight * aux_loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        if not math.isfinite(float(gn)):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        step += 1
        run["mse"] += float(td.detach()); run["cql"] += float(cql.detach())
        run["bc"] += float(bc.detach())
        run["aux"] += float(aux_loss.detach()); run["n"] += 1

        if step % 50 == 0:
            now = time.time()
            sps = (50 * args.batch) / max(1e-9, now - t_last)
            m = {"t": now, "step": step, "mse": run["mse"] / run["n"],
                 "cql": run["cql"] / run["n"], "bc": run["bc"] / run["n"],
                 "aux": run["aux"] / run["n"], "sps": sps, "gn": float(gn)}
            metrics.write(json.dumps(m) + "\n"); metrics.flush()
            print(f"[cql] step={step} mse={m['mse']:.4f} cql={m['cql']:.3f} "
                  f"bc={m['bc']:.3f} gn={m['gn']:.2f} {sps:.0f}/s", flush=True)
            run = {"mse": 0.0, "cql": 0.0, "bc": 0.0, "aux": 0.0, "n": 0}
            t_last = now

        if step % args.save_every == 0:
            torch.save({"model": model.state_dict(), "optim": opt.state_dict(),
                        "config": cfg, "version": args.version, "step": step}, 
                       os.path.join(args.out, "last.pt"))
        if step % args.eval_every == 0 and step < args.steps:
            ev = evaluate(model, val_dl, device, args.val_batches, args.aux_weight)
            ev["step"] = step
            vals.write(json.dumps(ev) + "\n"); vals.flush()
            print(f"[val] step={step} mse={ev['val_mse']:.4f} agree={ev['val_agree']:.4f} "
                  f"cql={ev['val_cql']:.3f} n={ev['n']}", flush=True)

    torch.save({"model": model.state_dict(), "optim": opt.state_dict(),
                "config": cfg, "version": args.version, "step": step},
               os.path.join(args.out, "last.pt"))
    ev = evaluate(model, val_dl, device, args.val_batches, args.aux_weight)
    ev["step"] = step
    vals.write(json.dumps(ev) + "\n"); vals.flush()
    print(f"[done] step={step} {time.time()-t0:.0f}s val={ev}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
