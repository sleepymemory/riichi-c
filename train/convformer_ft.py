"""ConvFormerQ 在 MIAI 软标签上的蒸馏训练（复用 train.distill_miai 的数据/评估管线）。

与 train/distill_miai.py 的区别只在模型：这里用 train.convformer.ConvFormerQ，
数据发现、md5 10% val 切分、MiaiDataset 回放、masked soft-label CE、val 指标、
metrics.jsonl / checkpoint 字段都保持一致，便于直接对比与后续脚本分析。

用法（在 mortal-c worktree 下；需要 MORTAL_SRC 指向 Mortal 仓库）：
  MORTAL_SRC=/home/process/repo/Mortal/Mortal ~/.venvs/riichienv/bin/python -u \
    -m train.convformer_ft --logs build/distill_miai_v4/data/logs \
    --labels build/distill_miai_v4/data/labels --out build/research/convformer_smoke \
    --steps 300 --batch 64 --val-batches 4 --val-every 100 --workers 2 \
    --d 192 --heads 4 --layers 6 --ff 768 --conv-channels 192

checkpoint：{"model", "config", "arch": "convformer", "version", "step", "samples",
            "obs_h", "distill"}；config 可用 build_convformer(cfg) 重建模型。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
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

from train.convformer import (  # noqa: E402
    ACTION_SPACE, DEFAULT_CONFIG, build_convformer, count_parameters,
    model_config_from_checkpoint,
)
from train.distill_miai import (  # noqa: E402
    MiaiDataset, discover, split_items, validate,
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    ap = argparse.ArgumentParser(description="ConvFormerQ × MIAI 软标签蒸馏")
    ap.add_argument("--logs", required=True, help="MIAI 自对弈日志根目录（p0..pN/NNNN.jsonl）")
    ap.add_argument("--labels", required=True, help="GPU 标注根目录（p0..pN/NNNN.npz）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", type=int, default=4, help="obs 版本（当前只支持 4）")
    ap.add_argument("--init", default="", help="初始 ConvFormer checkpoint（默认从零）")
    ap.add_argument("--resume", default="", help="续训 checkpoint（模型 + 步数）")
    ap.add_argument("--steps", type=int, default=15000, help="总步数（resume 时为绝对步数）")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--aux-weight", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--buffer", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-games", type=int, default=0, help="训练只用前 N 局（调试）")
    ap.add_argument("--val-batches", type=int, default=200)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                    help="CUDA bf16 autocast（默认开；--no-amp 或 --fp32 关闭）")
    ap.add_argument("--fp32", action="store_true", help="兼容旧参数：等价于 --no-amp")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    # 模型结构
    ap.add_argument("--d", type=int, default=DEFAULT_CONFIG["d"])
    ap.add_argument("--heads", type=int, default=DEFAULT_CONFIG["heads"])
    ap.add_argument("--layers", type=int, default=DEFAULT_CONFIG["layers"])
    ap.add_argument("--ff", type=int, default=DEFAULT_CONFIG["ff"])
    ap.add_argument("--conv-channels", type=int, default=DEFAULT_CONFIG["conv_channels"])
    ap.add_argument("--layer-scale", type=float, default=DEFAULT_CONFIG["layer_scale"])
    ap.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])
    ap.add_argument("--no-aux", action="store_true", help="去掉 rank aux head")
    a = ap.parse_args()

    if a.version != 4:
        raise SystemExit("convformer_ft 目前只面向 v4 obs（1012 行）")
    if a.steps < 1:
        raise SystemExit("--steps 必须 >= 1")
    os.makedirs(a.out, exist_ok=True)
    seed_everything(a.seed)

    items = discover(a.logs, a.labels)
    train_items, val_items = split_items(items, a.val_frac, a.seed)
    if a.max_games:
        train_items = train_items[: a.max_games]
    print(f"[data] games total={len(items)} train={len(train_items)} val={len(val_items)}",
          flush=True)

    if a.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda 但当前 PyTorch 看不到 CUDA")

    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        cfg = model_config_from_checkpoint(ck)
        model = build_convformer(cfg).to(device)
        model.load_state_dict(ck["model"], strict=True)
        print(f"[init] {a.init} step={ck.get('step')} cfg={cfg}", flush=True)
    else:
        cfg = {
            "obs_h": 1012, "d": a.d, "heads": a.heads, "layers": a.layers,
            "ff": a.ff, "conv_channels": a.conv_channels,
            "layer_scale": a.layer_scale, "dropout": a.dropout,
            "use_aux": not a.no_aux,
        }
        model = build_convformer(cfg).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    step = 0
    samples = 0
    if a.resume:
        rck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rck["model"], strict=True)
        step = int(rck.get("step", 0))
        samples = int(rck.get("samples", 0))
        if "optim" in rck:
            try:
                opt.load_state_dict(rck["optim"])
            except Exception as e:  # noqa: BLE001
                print(f"[warn] optim state not loaded: {e}", flush=True)
        print(f"[resume] {a.resume} step={step} samples={samples}", flush=True)

    use_amp = bool(
        a.amp and not a.fp32 and device.type == "cuda"
        and torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 0)
    )
    print(f"[model] arch=convformer params={count_parameters(model)/1e6:.3f}M "
          f"cfg={cfg} device={device} amp={use_amp} lr={a.lr} batch={a.batch} "
          f"workers={a.workers}", flush=True)

    def lr_at(s: int) -> float:
        if s < a.warmup:
            return a.lr * (s + 1) / max(1, a.warmup)
        p = min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * p))

    def save(tag: str):
        torch.save({
            "model": model.state_dict(), "config": cfg, "arch": "convformer",
            "version": a.version, "step": step, "samples": samples,
            "obs_h": 1012,
            "distill": {
                "labels": os.path.basename(os.path.normpath(a.labels)),
                "init": a.init, "lr": a.lr, "steps": a.steps,
            },
        }, os.path.join(a.out, tag))

    metrics_path = os.path.join(a.out, "metrics.jsonl")
    metrics_f = open(metrics_path, "a")

    def log_metrics(d: dict):
        metrics_f.write(json.dumps(d) + "\n")
        metrics_f.flush()

    val_dl = None
    if val_items:
        val_dl = DataLoader(
            MiaiDataset(val_items, a.version, seed=a.seed + 7, buffer=512),
            batch_size=a.batch * 2, num_workers=1, pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

    samples_start = samples
    model.train()
    started = time.time()
    run = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "acc": 0, "n": 0, "nb": 0}
    save("init.pt")

    for epoch in range(1, 1000):
        if step >= a.steps:
            break
        ds = MiaiDataset(train_items, a.version, seed=a.seed, buffer=a.buffer)
        ds.set_epoch(epoch)
        dl = DataLoader(
            ds, batch_size=a.batch, num_workers=a.workers,
            pin_memory=(device.type == "cuda"), drop_last=True,
        )
        for batch in dl:
            if step >= a.steps:
                break
            obs = batch["obs"].to(device, non_blocking=True).float()
            mask = batch["mask"].to(device, non_blocking=True)
            p = batch["probs"].to(device, non_blocking=True).float()
            rank = batch["rank"].to(device, non_blocking=True)
            weight = batch["weight"].to(device, non_blocking=True).float()
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    q, aux = model(obs, return_aux=True)
            else:
                q, aux = model(obs, return_aux=True)
            q = q.float()
            logp = F.log_softmax(q.masked_fill(~mask, -1e9), -1)
            ce = -(p * logp).sum(-1)
            ce_loss = (ce * weight).sum() / weight.sum().clamp_min(1e-6)
            kl_s = (p * (torch.log(p.clamp_min(1e-12)) - logp)).sum(-1)
            kl = (kl_s * weight).sum() / weight.sum().clamp_min(1e-6)
            loss = ce_loss
            if aux is not None and a.aux_weight:
                aux_loss = F.cross_entropy(aux.float(), rank)
                loss = loss + a.aux_weight * aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            step += 1
            samples += obs.shape[0]
            run["loss"] += float(loss.item())
            run["ce"] += float(ce_loss.item())
            run["kl"] += float(kl.item())
            run["acc"] += int((logp.argmax(-1) == p.argmax(-1)).sum())
            run["n"] += int(obs.shape[0])
            run["nb"] += 1
            if step % a.log_every == 0:
                elapsed = max(1e-9, time.time() - started)
                sps = (samples - samples_start) / elapsed
                nb = max(1, run["nb"])
                # 与 distill_miai 一致：loss/ce/kl 按 batch 平均，acc 按样本平均
                m = {"t": time.time(), "step": step, "epoch": epoch, "samples": samples,
                     "loss": run["loss"] / nb, "ce": run["ce"] / nb,
                     "kl": run["kl"] / nb, "acc": run["acc"] / max(1, run["n"]),
                     "lr": lr, "sps": sps}
                log_metrics(m)
                print(f"[train] step={step} loss={m['loss']:.4f} ce={m['ce']:.4f} "
                      f"kl={m['kl']:.4f} acc={m['acc']:.4f} lr={lr:.2e} sps={sps:.0f}",
                      flush=True)
                run = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "acc": 0, "n": 0, "nb": 0}
            if step % a.save_every == 0:
                save("last.pt")
            if step % a.val_every == 0 and val_items:
                ev = validate(model, val_dl, device, a.val_batches)
                ev.update({"t": time.time(), "step": step, "kind": "val"})
                log_metrics(ev)
                print(f"[val] step={step} " + " ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in ev.items() if k not in ("t", "step", "kind")), flush=True)

    save("final.pt")
    if val_items:
        ev = validate(model, val_dl, device, a.val_batches)
        ev.update({"t": time.time(), "step": step, "kind": "val_final"})
        log_metrics(ev)
        print(f"[val] final step={step} " + " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in ev.items() if k not in ("t", "step", "kind")), flush=True)
    print(f"[done] steps={step} samples={samples} elapsed={time.time()-started:.0f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
