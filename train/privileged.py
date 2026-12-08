"""特权信息蒸馏实验（oracle observation distillation）。

三个角色：
  P  公开学生：输入 (934,34)，拟合教师 q；
  O  oracle 学生：输入 (934+217,34)，同一批教师 q（特权信息见对手手牌/牌山）；
  D  再把 O 的 q 蒸馏回公开学生（输入仍 934）。

用法：
  # 1) 公开学生 P（对照组）
  python3 -m train.privileged --logs build/dagger1 --teacher build/models/mortal_v3.pth \
      --mode public --max-steps 12000 --out build/priv_p

  # 2) oracle 学生 O
  python3 -m train.privileged --logs build/dagger1 --teacher build/models/mortal_v3.pth \
      --mode oracle --max-steps 12000 --out build/priv_o

  # 3) 公开学生 D，目标改成 O 的 q
  python3 -m train.privileged --logs build/dagger1 --teacher build/models/mortal_v3.pth \
      --mode public --target-ckpt build/priv_o/final.pt --max-steps 12000 --out build/priv_d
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

from train.data import OBS_H  # noqa: E402
from train.model import TransformerQ  # noqa: E402
from train.oracle_data import OracleReplayDataset  # noqa: E402

MORTAL_SRC = os.environ.get("MORTAL_SRC", "")
if not MORTAL_SRC or not os.path.isdir(os.path.join(MORTAL_SRC, "libriichi")):
    raise SystemExit("MORTAL_SRC is not set to a Mortal checkout; see README")

ORACLE_H = {1: 211, 2: 217, 3: 217, 4: 217}


def load_teacher(path: str, version: int, device):
    sys.path.insert(0, MORTAL_SRC)
    from mortal.model import Brain, DQN

    sd = torch.load(path, map_location="cpu", weights_only=False)
    if "mortal" not in sd:
        raise SystemExit(f"{path} 不是 Mortal 检查点")
    cfg = sd.get("config") or {}
    resnet = cfg.get("resnet", cfg)
    brain = Brain(
        conv_channels=int(resnet.get("conv_channels", 192)),
        num_blocks=int(resnet.get("num_blocks", 40)),
        version=version,
    )
    dqn = DQN(version=version)
    brain.load_state_dict(sd["mortal"])
    dqn.load_state_dict(sd["current_dqn"])
    return (
        brain.to(device).eval().requires_grad_(False),
        dqn.to(device).eval().requires_grad_(False),
    )


@torch.no_grad()
def teacher_q(brain, dqn, obs, mask):
    return dqn(brain(obs), mask)


def make_loader(paths, version, batch, workers, epoch, buffer, limit_games=None):
    ds = OracleReplayDataset(
        paths, version=version, seed=1234, buffer=buffer, limit_games=limit_games
    )
    ds.set_epoch(epoch)
    return DataLoader(
        ds,
        batch_size=batch,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def model_input(batch, oracle: bool, device):
    obs = batch["obs"].to(device, non_blocking=True)
    if not oracle:
        return obs
    inv = batch["inv"].to(device, non_blocking=True)
    return torch.cat([obs, inv], dim=1)


@torch.no_grad()
def target_input(batch, device):
    obs = batch["obs"].to(device, non_blocking=True)
    inv = batch.get("inv")
    if inv is not None:
        return torch.cat([obs, inv.to(device, non_blocking=True)], dim=1)
    return obs


@torch.no_grad()
def evaluate(model, target_fn, loader, device, oracle: bool, max_batches=40):
    model.eval()
    agree = 0
    total = 0
    kl_sum = 0.0
    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        x = model_input(batch, oracle, device)
        mask = batch["mask"].to(device, non_blocking=True)
        qt = target_fn(target_input(batch, device), mask)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qs = model(x)
        qs = qs.float()
        agree += (
            qs.masked_fill(~mask, -float("inf")).argmax(-1)
            == qt.masked_fill(~mask, -float("inf")).argmax(-1)
        ).sum().item()
        total += x.shape[0]
        logp = F.log_softmax(qs.masked_fill(~mask, -1e9), dim=-1)
        p = F.softmax(qt.masked_fill(~mask, -1e9), dim=-1)
        kl_sum += F.kl_div(logp, p, reduction="batchmean").item() * x.shape[0]
    model.train()
    return agree / max(1, total), kl_sum / max(1, total), total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--teacher", required=True, help="教师 .pth（v3）")
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--mode", choices=["public", "oracle"], default="public")
    ap.add_argument("--target-ckpt", default="", help="改用该检查点的 q 作为目标（蒸馏）")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=12000)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=768)
    ap.add_argument("--buffer", type=int, default=512)
    ap.add_argument("--q-scale", type=float, default=5.0)
    ap.add_argument("--huber-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.3)
    ap.add_argument("--kl-weight", type=float, default=0.3)
    ap.add_argument("--aux-weight", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--eval-games", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=4000)
    ap.add_argument("--log-every", type=int, default=40)
    ap.add_argument("--train-games", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)

    names = sorted(n for n in os.listdir(args.logs) if n.endswith(".json.gz"))
    if not names:
        raise SystemExit(f"{args.logs} 里没有 *.json.gz")
    paths = [os.path.join(args.logs, n) for n in names]
    eval_paths = paths[-args.eval_games:]
    train_paths = paths[:-args.eval_games] if len(paths) > args.eval_games else paths

    brain, dqn = load_teacher(args.teacher, args.version, device)
    target_model = None
    if args.target_ckpt:
        ck = torch.load(args.target_ckpt, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        ih = int(ck["model"]["inp.weight"].shape[1])
        target_model = TransformerQ(
            obs_h=ih, d=cfg.get("d", 192), heads=cfg.get("heads", 4),
            layers=cfg.get("layers", 6), ff=cfg.get("ff", 768),
        ).to(device).eval().requires_grad_(False)
        target_model.load_state_dict(ck["model"])
        target_model.eval().to(device)
        print(f"target = {args.target_ckpt} obs_h={ih}", flush=True)

        def target_fn(x, mask):
            if ih > x.shape[1]:
                raise SystemExit("target 需要 oracle 输入")
            return target_model(x)
    else:
        def target_fn(x, mask):
            return teacher_q(brain, dqn, x[:, : OBS_H[args.version]], mask)

    oracle = args.mode == "oracle"
    obs_h = OBS_H[args.version] + (ORACLE_H[args.version] if oracle else 0)
    model = TransformerQ(
        obs_h=obs_h, d=args.d, heads=args.heads, layers=args.layers, ff=args.ff
    ).to(device)
    print(f"mode={args.mode} obs_h={obs_h} params={model.n_params()/1e6:.3f}M", flush=True)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd
    )

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = min(1.0, (s - args.warmup) / max(1, args.max_steps - args.warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    eval_loader = make_loader(eval_paths, args.version, args.batch, 0, 0, buffer=1)
    train_loader = make_loader(
        train_paths, args.version, args.batch, args.workers, 0,
        args.buffer, limit_games=args.train_games or None,
    )
    step = 0
    samples = 0
    t0 = time.time()
    stop = False
    for epoch in range(args.epochs):
        for batch in train_loader:
            x = model_input(batch, oracle, device)
            obs = batch["obs"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            rank = batch.get("rank")
            action = batch["action"].to(device, non_blocking=True)

            with torch.no_grad():
                qt = target_fn(target_input(batch, device), mask)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                qs, aux = model(x, return_aux=True)

            qt_f = torch.where(mask, qt, torch.zeros_like(qt)).float()
            qs_f = torch.where(mask, qs.float(), torch.zeros_like(qs, dtype=torch.float32))
            huber = F.smooth_l1_loss(
                (qs_f - qt_f) / args.q_scale, torch.zeros_like(qs_f), beta=1.0
            )
            ce = F.cross_entropy(qs.masked_fill(~mask, -1e9).float(), action)
            logp = F.log_softmax(qs.masked_fill(~mask, -1e9).float(), dim=-1)
            p = F.softmax(qt.masked_fill(~mask, -1e9).float() / args.temp, dim=-1)
            kl = F.kl_div(logp, p, reduction="batchmean") * (args.temp ** 2)
            aux_loss = torch.zeros((), device=device)
            loss = (
                args.huber_weight * huber
                + args.ce_weight * ce
                + args.kl_weight * kl
                + args.aux_weight * aux_loss
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            step += 1
            samples += x.shape[0]

            if step % args.log_every == 0:
                el = time.time() - t0
                print(
                    f"ep{epoch} step={step} loss={loss.item():.4f} "
                    f"hub={huber.item():.4f} ce={ce.item():.3f} kl={kl.item():.3f} "
                    f"{samples/el:.0f}样本/s",
                    flush=True,
                )
            if step % args.eval_every == 0:
                agree, ekl, n = evaluate(
                    model, target_fn, eval_loader, device, oracle
                )
                print(f"  [eval] step={step} top1_agree={agree:.4f} kl={ekl:.4f} n={n}", flush=True)
                with open(os.path.join(args.out, "eval.jsonl"), "a") as f:
                    f.write(json.dumps({"step": step, "agree": agree, "kl": ekl}) + "\n")
            if step % args.save_every == 0:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "step": step,
                        "version": args.version,
                        "config": {
                            "d": args.d, "layers": args.layers,
                            "heads": args.heads, "ff": args.ff, "oracle": oracle,
                        },
                    },
                    os.path.join(args.out, "last.pt"),
                )
            if step >= args.max_steps:
                stop = True
                break
        if stop:
            break

    agree, ekl, n = evaluate(model, target_fn, eval_loader, device, oracle)
    print(f"final eval: top1_agree={agree:.4f} kl={ekl:.4f}", flush=True)
    torch.save(
        {
            "model": model.state_dict(),
            "step": step,
            "version": args.version,
            "config": {
                "d": args.d, "layers": args.layers,
                "heads": args.heads, "ff": args.ff, "oracle": oracle,
            },
            "eval": {"agree": agree, "kl": ekl},
        },
        os.path.join(args.out, "final.pt"),
    )
    print(f"done -> {args.out}/final.pt @ step {step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
