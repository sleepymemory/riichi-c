"""从 MIAI (Mikiri 4p) 的离线 GPU 标注蒸馏 TransformerQ（v4 obs 1012）。

数据：
  --logs   build/rh_miai_1000        （p0..p9/NNNN.jsonl，普通 jsonl mjai 事件）
  --labels build/miai_labels_gpu     （p0..p9/NNNN.npz；seat/ev/probs[46]/mask/src）
每个牌的决策点用 libriichi 回放得到 obs（v4）和合法 mask，与标注按 (seat, ev)
对齐。teacher 概率是 MIAI top_k 映射到我们的 46 动作后的分布（src: 0 direct,
1 reach synth, 2 fallback）。loss = 加权 soft-label CE(teacher || student) +
aux_weight * CE(rank)。

用法（在 projects/game/mortal-c 下）：
  MORTAL_SRC=/home/process/repo/Mortal/Mortal ~/.venvs/riichienv/bin/python -u \
    -m train.distill_miai --logs build/rh_miai_1000 --labels build/miai_labels_gpu \
    --init build/distill_v4_dagger1/final.pt --out build/distill_miai_v1 \
    --steps 15000 --batch 128 --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Iterator, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.data import OBS_H, cans_active, final_ranks, libriichi  # noqa: E402
from train.model import TransformerQ  # noqa: E402


def read_events(path: str) -> list[dict]:
    if path.endswith(".gz"):
        import gzip
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mask_to_int(mask) -> int:
    m = 0
    for k, v in enumerate(mask):
        if v:
            m |= 1 << k
    return m


def discover(logs_root: str, labels_root: str) -> List[dict]:
    items = []
    for shard in sorted(os.listdir(labels_root)):
        sd = os.path.join(labels_root, shard)
        if not os.path.isdir(sd):
            continue
        for fn in sorted(os.listdir(sd)):
            if not fn.endswith(".npz"):
                continue
            name = fn[:-4]
            logp = os.path.join(logs_root, shard, name + ".jsonl")
            if not os.path.exists(logp):
                logp_gz = os.path.join(logs_root, shard, name + ".jsonl.gz")
                if os.path.exists(logp_gz):
                    logp = logp_gz
                else:
                    print(f"[warn] missing log for {shard}/{name}", flush=True)
                    continue
            items.append({"shard": shard, "name": name, "log": logp,
                          "label": os.path.join(sd, fn)})
    return items


def split_items(items: Sequence[dict], val_frac: float, seed: int) -> tuple[list, list]:
    train, val = [], []
    for it in items:
        h = int(hashlib.md5(f"{it['shard']}/{it['name']}".encode()).hexdigest()[:8], 16) % 1000
        (val if h < int(val_frac * 1000) else train).append(it)
    random.Random(seed).shuffle(train)
    random.Random(seed + 1).shuffle(val)
    return train, val


def replay_miai(log_path: str, label_path: str, version: int = 4,
                stats: dict | None = None) -> Iterator[dict]:
    events = read_events(log_path)
    ranks = final_ranks(events)
    z = np.load(label_path)
    seat_a = z["seat"]
    ev_a = z["ev"]
    probs_a = z["probs"]
    mask_a = z["mask"]
    src_a = z["src"]
    by_key = {(int(seat_a[j]), int(ev_a[j])): j for j in range(len(seat_a))}
    seen = set()
    ps = [libriichi.state.PlayerState(s) for s in range(4)]
    name = os.path.basename(log_path)
    for i, ev in enumerate(events):
        t = ev.get("type")
        if t in ("start_game", "end_game"):
            continue
        line = json.dumps(ev, separators=(",", ":"))
        for s in range(4):
            ps[s].update(line)
        for s in range(4):
            if not cans_active(ps[s].last_cans):
                continue
            j = by_key.get((s, i))
            if j is None:
                if stats is not None:
                    stats["unlabeled"] = stats.get("unlabeled", 0) + 1
                continue
            seen.add((s, i))
            obs, mask = ps[s].encode_obs(version, False)
            m = np.array(mask, dtype=bool, copy=True)
            if mask_to_int(mask) != int(mask_a[j]):
                if stats is not None:
                    stats["mask_mismatch"] = stats.get("mask_mismatch", 0) + 1
                continue
            p = probs_a[j].astype(np.float32) * m
            tot = float(p.sum())
            if not np.isfinite(tot) or tot <= 1e-8:
                if stats is not None:
                    stats["empty_probs"] = stats.get("empty_probs", 0) + 1
                continue
            p /= tot
            yield {
                "obs": np.array(obs, dtype=np.float32, copy=True),
                "mask": m,
                "probs": p.astype(np.float32),
                "rank": np.int64(ranks[s]),
                "weight": np.float32(0.5 if int(src_a[j]) == 2 else 1.0),
                "game": name[-12:],
            }
    if stats is not None and len(seen) < len(by_key):
        stats["unused_labels"] = stats.get("unused_labels", 0) + (len(by_key) - len(seen))


class MiaiDataset(IterableDataset):
    def __init__(self, items: Sequence[dict], version: int = 4, seed: int = 0,
                 buffer: int = 2048, limit_games: int | None = None):
        super().__init__()
        self.items = list(items)
        self.version = version
        self.seed = seed
        self.buffer = buffer
        self.limit_games = limit_games
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        info = get_worker_info()
        items = list(self.items)
        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(items)
        if info is not None:
            items = items[info.id::info.num_workers]
        if self.limit_games is not None:
            items = items[: self.limit_games]
        buf: List[dict] = []
        for it in items:
            for smp in replay_miai(it["log"], it["label"], self.version):
                if self.buffer <= 1:
                    yield smp
                    continue
                buf.append(smp)
                if len(buf) >= self.buffer:
                    j = rng.randrange(len(buf))
                    buf[j], buf[-1] = buf[-1], buf[j]
                    yield buf.pop()
        if self.buffer > 1:
            rng.shuffle(buf)
            yield from buf


def build_model(ck: dict) -> TransformerQ:
    cfg = ck.get("config", {})
    version = int(ck.get("version", 4))
    model = TransformerQ(
        obs_h=OBS_H[version],
        d=cfg.get("d", 288),
        heads=cfg.get("heads", 4),
        layers=cfg.get("layers", 9),
        ff=cfg.get("ff", 1152),
    )
    model.load_state_dict(ck["model"])
    return model


def model_config(ck: dict) -> dict:
    cfg = ck.get("config", {})
    return {"d": cfg.get("d", 288), "heads": cfg.get("heads", 4),
            "layers": cfg.get("layers", 9), "ff": cfg.get("ff", 1152)}


@torch.no_grad()
def validate(model, loader, device, max_batches: int = 200) -> dict:
    model.eval()
    n = 0
    acc = 0
    ce_sum = kl_sum = w_sum = 0.0
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True).float()
        mask = batch["mask"].to(device, non_blocking=True)
        p = batch["probs"].to(device, non_blocking=True).float()
        w = batch["weight"].to(device, non_blocking=True).float()
        q, _ = model(obs, return_aux=True)
        logp = F.log_softmax(q.float().masked_fill(~mask, -1e9), -1)
        ce = -(p * logp).sum(-1)
        kl = (p * (torch.log(p.clamp_min(1e-12)) - logp)).sum(-1)
        ce_sum += float((ce * w).sum())
        kl_sum += float((kl * w).sum())
        w_sum += float(w.sum())
        acc += int((logp.argmax(-1) == p.argmax(-1)).sum())
        n += int(p.shape[0])
    model.train()
    if n == 0:
        return {"val_n": 0}
    return {"val_n": n, "val_ce": ce_sum / max(1e-9, w_sum),
            "val_kl": kl_sum / max(1e-9, w_sum), "val_acc": acc / n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="MIAI 自对弈日志根目录（含 p0..pN/NNNN.jsonl）")
    ap.add_argument("--labels", required=True, help="GPU 标注根目录（含 p0..pN/NNNN.npz）")
    ap.add_argument("--init", default="", help="初始 checkpoint（默认从零）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", type=int, default=4)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=300)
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
    ap.add_argument("--resume", default="")
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()

    if a.version != 4:
        raise SystemExit("distill_miai 目前只面向 v4 obs（1012 行）")
    os.makedirs(a.out, exist_ok=True)
    items = discover(a.logs, a.labels)
    train_items, val_items = split_items(items, a.val_frac, a.seed)
    if a.max_games:
        train_items = train_items[: a.max_games]
    print(f"[data] games total={len(items)} train={len(train_items)} val={len(val_items)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        cfg = model_config(ck)
        model = build_model(ck).to(device)
        print(f"[init] {a.init} step={ck.get('step')} cfg={cfg}", flush=True)
    else:
        cfg = {"d": 288, "heads": 4, "layers": 9, "ff": 1152}
        ck = {"config": cfg, "version": a.version}
        model = TransformerQ(obs_h=OBS_H[a.version], **cfg).to(device)
    if a.resume:
        rck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rck["model"])
        print(f"[resume] {a.resume} step={rck.get('step')}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume:
        rck = torch.load(a.resume, map_location="cpu", weights_only=False)
        if "optim" in rck:
            try:
                opt.load_state_dict(rck["optim"])
            except Exception as e:  # noqa: BLE001
                print(f"[warn] optim state not loaded: {e}", flush=True)

    use_amp = (not a.fp32) and torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 0)
    print(f"[model] {sum(p.numel() for p in model.parameters())/1e6:.2f}M device={device} amp={use_amp} "
          f"lr={a.lr} batch={a.batch} workers={a.workers}", flush=True)

    def lr_at(s: int) -> float:
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * p))

    def save(tag: str):
        torch.save({"model": model.state_dict(), "config": cfg, "version": a.version,
                    "step": step, "samples": samples, "obs_h": OBS_H[a.version],
                    "distill": {"labels": os.path.basename(os.path.normpath(a.labels)),
                                "init": a.init, "lr": a.lr, "steps": a.steps}},
                   os.path.join(a.out, tag))

    metrics_path = os.path.join(a.out, "metrics.jsonl")
    metrics_f = open(metrics_path, "a")

    def log_metrics(d: dict):
        metrics_f.write(json.dumps(d) + "\n")
        metrics_f.flush()

    val_dl = DataLoader(MiaiDataset(val_items, a.version, seed=a.seed + 7, buffer=512),
                        batch_size=a.batch * 2, num_workers=1, pin_memory=True,
                        drop_last=False)

    step = 0
    samples = 0
    model.train()
    started = time.time()
    run = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "acc": 0, "n": 0}
    save("init.pt")
    for epoch in range(1, 1000):
        ds = MiaiDataset(train_items, a.version, seed=a.seed, buffer=a.buffer)
        ds.set_epoch(epoch)
        dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=True,
                        drop_last=True)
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
            aux_loss = F.cross_entropy(aux.float(), rank)
            loss = ce_loss + a.aux_weight * aux_loss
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
            if step % a.log_every == 0:
                sps = samples / max(1e-9, time.time() - started)
                m = {"t": time.time(), "step": step, "epoch": epoch, "samples": samples,
                     "loss": run["loss"] / a.log_every, "ce": run["ce"] / a.log_every,
                     "kl": run["kl"] / a.log_every, "acc": run["acc"] / max(1, run["n"]),
                     "lr": lr, "sps": sps}
                log_metrics(m)
                print(f"[train] step={step} loss={m['loss']:.4f} ce={m['ce']:.4f} "
                      f"kl={m['kl']:.4f} acc={m['acc']:.4f} lr={lr:.2e} sps={sps:.0f}", flush=True)
                run = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "acc": 0, "n": 0}
            if step % a.save_every == 0:
                save("last.pt")
            if step % a.val_every == 0 and val_items:
                ev = validate(model, val_dl, device, a.val_batches)
                ev.update({"t": time.time(), "step": step, "kind": "val"})
                log_metrics(ev)
                print(f"[val] step={step} " + " ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in ev.items() if k not in ("t", "step", "kind")), flush=True)
        if step >= a.steps:
            break
    save("final.pt")
    if val_items:
        ev = validate(model, val_dl, device, a.val_batches)
        ev.update({"t": time.time(), "step": step, "kind": "val_final"})
        log_metrics(ev)
        print(f"[val] final step={step} " + " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in ev.items() if k not in ("t", "step", "kind")), flush=True)
    print(f"[done] steps={step} samples={samples} elapsed={time.time()-started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
