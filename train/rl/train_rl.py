"""离线 CQL：用自对弈日志训练 TransformerQ。

损失（第一步只做保守离线 RL，不做 on-policy）：
    L = smooth_l1(q(s,a), reward)
      + beta * (logsumexp(q_masked) - q(s,a))     # CQL，压非法/未见动作
      + aux_weight * CE(aux, rank)

reward 是每局的点数增减 / 1000（见 train/rl/data_rl.py）；rank 是最终名次。
初始化直接用蒸馏检查点（--init），这样从“会打牌”开始，而不是从随机开始。

用法：
    python3 -m train.rl.train_rl --logs build/rl_logs/iter1 \
        --init build/distill_big5/final.pt --out build/rl_run1 \
        --epochs 3 --batch 256 --max-steps 20000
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
from train.rl.data_rl import ReplayRLDataset, list_logs  # noqa: E402


def make_loader(paths, version, batch, workers, epoch, buffer, limit_games=0):
    ds = ReplayRLDataset(paths, version=version, buffer=buffer,
                         limit_games=limit_games)
    ds.set_epoch(epoch)
    return DataLoader(
        ds, batch_size=batch, num_workers=workers, pin_memory=True,
        drop_last=True, persistent_workers=False,
        prefetch_factor=4 if workers > 0 else None,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--init", default="", help="蒸馏检查点（强烈建议）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--buffer", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--cql-weight", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.05)
    ap.add_argument("--reward-clip", type=float, default=30.0)
    ap.add_argument("--eval-games", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--train-games", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="只跑 20 步，检查链路")
    args = ap.parse_args()

    if args.smoke:
        args.max_steps = min(args.max_steps, 20)
        args.eval_every = 10**9
        args.save_every = 10**9

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)

    paths = list_logs(args.logs)
    if len(paths) < 2:
        raise SystemExit(f"{args.logs} 里的日志太少（{len(paths)}）")
    eval_paths = paths[-args.eval_games:]
    train_paths = paths[:-args.eval_games] if len(paths) > args.eval_games else paths

    obs_h = {1: 938, 2: 942, 3: 934, 4: 1012}[args.version]
    cfg = {"d": 288, "layers": 9, "heads": 4, "ff": 1152}
    model = TransformerQ(obs_h=obs_h, **cfg).to(device)
    step = 0
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        cfg = dict(ck.get("config") or cfg)
        step = int(ck.get("step", 0))
        print(f"init from {args.init} @ step {step} cfg={cfg}", flush=True)
    print(f"model params={model.n_params()/1e6:.3f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=args.wd)

    base_step = step

    def lr_at(s):
        p = min(1.0, s / max(1, args.max_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    t0 = time.time()
    samples = 0
    for epoch in range(args.epochs):
        loader = make_loader(train_paths, args.version, args.batch, args.workers,
                             epoch, args.buffer, args.train_games or None)
        for batch in loader:
            obs = batch["obs"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            action = batch["action"].to(device, non_blocking=True)
            reward = batch["reward"].to(device, non_blocking=True)
            rank = batch["rank"].to(device, non_blocking=True)
            reward = reward.clamp(-args.reward_clip, args.reward_clip)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                q, aux = model(obs, return_aux=True)
            q = q.float()
            qm = q.masked_fill(~mask, -1e9)
            q_sa = q.gather(1, action[:, None]).squeeze(1)
            td = F.smooth_l1_loss(q_sa, reward, beta=1.0)
            cql = (torch.logsumexp(qm, dim=1) - q_sa).mean()
            aux_loss = F.cross_entropy(aux.float(), rank)
            loss = td + args.cql_weight * cql + args.aux_weight * aux_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_at(step - base_step)
            opt.step()
            step += 1
            samples += obs.shape[0]

            if step % args.log_every == 0:
                el = time.time() - t0
                print(f"ep{epoch} step={step} loss={loss.item():.4f} "
                      f"td={td.item():.3f} cql={cql.item():.3f} "
                      f"aux={aux_loss.item():.3f} lr={lr_at(step):.1e} "
                      f"{samples/el:.0f}样本/s", flush=True)

            if (step - base_step) % args.save_every == 0 and step > base_step:
                torch.save({"model": model.state_dict(), "step": step,
                            "version": args.version, "config": cfg},
                           os.path.join(args.out, "last.pt"))
            if step - base_step >= args.max_steps:
                break
        if step - base_step >= args.max_steps:
            break
        torch.save({"model": model.state_dict(), "step": step,
                    "version": args.version, "config": cfg},
                   os.path.join(args.out, f"epoch{epoch}.pt"))

    torch.save({"model": model.state_dict(), "step": step,
                "version": args.version, "config": cfg},
               os.path.join(args.out, "final.pt"))
    print(f"done, final.pt @ step {step}, {samples/ (time.time()-t0):.0f}样本/s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
