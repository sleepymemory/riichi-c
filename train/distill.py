"""从公开的 Mortal 权重蒸馏一个 2.88M 的 Transformer。

流程：
  1. 用 C 引擎 + 教师 ONNX 跑自对弈，得到 mjai 日志（只含事件，不含 obs）；
  2. 本脚本的 DataLoader 回放日志，得到 (obs, mask)；
  3. 教师（torch 版的 Brain+DQN，直接吃 .pth）在 GPU 上给出 q；
  4. 学生 TransformerQ 拟合教师的 q（Huber + KL + CE），同时预测名次。

用法（在 projects/game/mortal-c 下）：
  python3 -m train.distill --logs build/teacher_logs --teacher build/models/mortal_v3.pth \
      --version 3 --epochs 2 --batch 128 --workers 4 --out build/distill_v3

之后用 train/export_onnx.py 导出成 selfplay 能吃的 ONNX。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.data import OBS_H, ReplayDataset  # noqa: E402
from train.model import TransformerQ  # noqa: E402

MORTAL_SRC = os.environ.get("MORTAL_SRC", "")

if not MORTAL_SRC or not os.path.isdir(os.path.join(MORTAL_SRC, "libriichi")):
    raise SystemExit(
        "MORTAL_SRC is not set to a Mortal checkout; "
        "export MORTAL_SRC=/path/to/Mortal (see README)"
    )


def load_teacher(path: str, version: int, device):
    sys.path.insert(0, MORTAL_SRC)
    from mortal.model import Brain, DQN  # noqa: E402

    sd = torch.load(path, map_location="cpu", weights_only=False)
    if "mortal" not in sd:
        raise SystemExit(f"{path} 不是 Mortal 检查点（缺少 'mortal' 键）")
    cfg = sd.get("config") or {}
    resnet = cfg.get("resnet", cfg)
    conv = int(resnet.get("conv_channels", 192))
    blocks = int(resnet.get("num_blocks", 40))
    brain = Brain(conv_channels=conv, num_blocks=blocks, version=version)
    dqn = DQN(version=version)
    brain.load_state_dict(sd["mortal"])
    dqn.load_state_dict(sd["current_dqn"])
    brain = brain.to(device).eval().requires_grad_(False)
    dqn = dqn.to(device).eval().requires_grad_(False)
    n = sum(p.numel() for p in brain.parameters()) + sum(p.numel() for p in dqn.parameters())
    return brain, dqn, n, cfg


def teacher_q(brain, dqn, obs, mask):
    phi = brain(obs)
    return dqn(phi, mask)


def ensemble_q(teachers, obs, mask):
    """多个教师的 q 取平均。teachers: [(brain, dqn), ...]"""
    if len(teachers) == 1:
        return teacher_q(teachers[0][0], teachers[0][1], obs, mask)
    return torch.stack([teacher_q(b, d, obs, mask) for b, d in teachers]).mean(0)


def make_loader(paths, version, batch, workers, epoch, buffer, limit_games=None):
    ds = ReplayDataset(paths, version=version, seed=1234, buffer=buffer, limit_games=limit_games)
    ds.set_epoch(epoch)
    return DataLoader(
        ds,
        batch_size=batch,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
        prefetch_factor=4 if workers > 0 else None,
    )


@torch.no_grad()
def evaluate(student, teachers, loader, device, max_batches=50):
    student.eval()
    agree = 0
    total = 0
    kl_sum = 0.0
    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        qt = ensemble_q(teachers, obs, mask)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qs = student(obs)
        qs = qs.float()
        qt_f = torch.where(mask, qt, torch.zeros_like(qt))
        qs_f = torch.where(mask, qs, torch.zeros_like(qs))
        agree += (qs.masked_fill(~mask, -float('inf')).argmax(-1) == qt.argmax(-1)).sum().item()
        total += obs.shape[0]
        logp = F.log_softmax(qs.masked_fill(~mask, -1e9), dim=-1)
        p = F.softmax(qt.masked_fill(~mask, -1e9), dim=-1)
        kl_sum += F.kl_div(logp, p, reduction="batchmean").item() * obs.shape[0]
    student.train()
    return (agree / max(1, total), kl_sum / max(1, total), total)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="日志目录（*.json.gz）")
    ap.add_argument("--teacher", required=True, help="教师 .pth，逗号分隔可做集成")
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=60000)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=768)
    ap.add_argument("--buffer", type=int, default=4096)
    ap.add_argument("--q-scale", type=float, default=5.0, help="Huber 前把 q 除以该值（Mortal q 的量级约 ±10）")
    ap.add_argument("--huber-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.3)
    ap.add_argument("--kl-weight", type=float, default=0.3)
    ap.add_argument("--aux-weight", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=1.0, help="KL 目标的 softmax 温度")
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--train-games", type=int, default=0, help="只取前 N 局（调试用，0=全部）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init", default="", help="可选：用已有学生 checkpoint 初始化（跳过 shape 不匹配的层）")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)

    names = sorted(n for n in os.listdir(args.logs) if n.endswith(".json.gz"))
    if not names:
        raise SystemExit(f"{args.logs} 里没有 *.json.gz")
    paths = [os.path.join(args.logs, n) for n in names]
    eval_paths = paths[-args.eval_games:]
    train_paths = paths[:-args.eval_games] if len(paths) > args.eval_games else paths

    teachers = []
    for tp in [x for x in args.teacher.split(",") if x]:
        b, d, tn, tcfg = load_teacher(tp, args.version, device)
        teachers.append((b, d))
        print(f"teacher {os.path.basename(tp)} params={tn/1e6:.2f}M config={tcfg}", flush=True)

    obs_h = OBS_H[args.version]
    student = TransformerQ(obs_h=obs_h, d=args.d, heads=args.heads, layers=args.layers, ff=args.ff).to(device)
    print(f"student params={student.n_params()/1e6:.3f}M obs_h={obs_h}", flush=True)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck) if isinstance(ck, dict) else ck
        own = student.state_dict()
        matched = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        student.load_state_dict(matched, strict=False)
        print(f"init from {args.init}: {len(matched)}/{len(own)} tensors", flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        step = int(ck.get("step", 0))
        print(f"resumed from {args.resume} @ step {step}", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = min(1.0, (s - args.warmup) / max(1, args.max_steps - args.warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    eval_loader = make_loader(eval_paths, args.version, args.batch, 0, 0, buffer=1)
    t_start = time.time()
    samples = 0
    for epoch in range(args.epochs):
        loader = make_loader(
            train_paths, args.version, args.batch, args.workers, epoch, args.buffer,
            limit_games=args.train_games or None,
        )
        for batch in loader:
            obs = batch["obs"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            rank = batch["rank"].to(device, non_blocking=True)

            with torch.no_grad():
                qt = ensemble_q(teachers, obs, mask)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                qs, aux = student(obs, return_aux=True)

            qt_f = torch.where(mask, qt, torch.zeros_like(qt)).float()
            qs_f = torch.where(mask, qs.float(), torch.zeros_like(qs, dtype=torch.float32))
            huber = F.smooth_l1_loss((qs_f - qt_f) / args.q_scale, torch.zeros_like(qs_f), beta=1.0)
            target = qt.argmax(-1)
            ce = F.cross_entropy(qs.masked_fill(~mask, -1e9).float(), target)
            logp = F.log_softmax(qs.masked_fill(~mask, -1e9).float(), dim=-1)
            p = F.softmax((qt.masked_fill(~mask, -1e9).float()) / args.temp, dim=-1)
            kl = F.kl_div(logp, p, reduction="batchmean") * (args.temp ** 2)
            aux_loss = F.cross_entropy(aux.float(), rank) if aux is not None else torch.zeros((), device=device)
            loss = (args.huber_weight * huber + args.ce_weight * ce
                    + args.kl_weight * kl + args.aux_weight * aux_loss)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            step += 1
            samples += obs.shape[0]

            if step % args.log_every == 0:
                el = time.time() - t_start
                print(
                    f"ep{epoch} step={step} loss={loss.item():.4f} hub={huber.item():.4f} "
                    f"ce={ce.item():.3f} kl={kl.item():.3f} aux={aux_loss.item():.3f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} {samples/el:.0f}样本/s",
                    flush=True,
                )

            if step % args.eval_every == 0:
                agree, ekl, n = evaluate(student, teachers, eval_loader, device)
                print(f"  [eval] step={step} top1_agree={agree:.4f} kl={ekl:.4f} n={n}", flush=True)
                with open(os.path.join(args.out, "eval.jsonl"), "a") as f:
                    f.write(json.dumps({"step": step, "agree": agree, "kl": ekl}) + "\n")

            if step % args.save_every == 0 or step == args.max_steps:
                ck = {
                    "model": student.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": step,
                    "version": args.version,
                    "config": {"d": args.d, "layers": args.layers, "heads": args.heads, "ff": args.ff},
                }
                torch.save(ck, os.path.join(args.out, "last.pt"))
            if step >= args.max_steps:
                break
        if step >= args.max_steps:
            break
        ck = {
            "model": student.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "version": args.version,
            "config": {"d": args.d, "layers": args.layers, "heads": args.heads, "ff": args.ff},
        }
        torch.save(ck, os.path.join(args.out, f"epoch{epoch}.pt"))
        print(f"epoch {epoch} done @ step {step}", flush=True)

    torch.save(
        {
            "model": student.state_dict(),
            "step": step,
            "version": args.version,
            "config": {"d": args.d, "layers": args.layers, "heads": args.heads, "ff": args.ff},
        },
        os.path.join(args.out, "final.pt"),
    )
    print(f"done, final.pt @ step {step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
