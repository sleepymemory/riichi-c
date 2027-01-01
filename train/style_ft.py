"""把现有学生模型特化到某个玩家的麻将风格（样式微调 / style fine-tuning）。

数据：build/daidaishou_houou/index.jsonl（每行 file/player/seat，天凤呆呆兽牌谱）
      + build/daidaishou_houou/logs/*.json.gz（mjai 事件流）
只取 index 里标注的玩家座位的决策点，标签为该玩家实际打出的动作。
基础模型：build/distill_v4_dagger1/final.pt（v4 obs，9.46M Transformer，即
          release/riichi_dagger_v4.onnx 的基座）。
损失：CE(label) + anchor_weight * KL(base || current) + aux_weight * CE(rank)
其中 KL 项把当前策略锚在基础模型上，防止在 44 万条样本上过拟合后丢光牌力。
参考模型（base）冻结在显存里，不参与反传。

在 NUC（GTX 1060 6GB，Pascal 无 bf16）上默认 fp32，避免 bf16 autocast 不可用：
  MORTAL_SRC=/srv/agent/workspace/mortal-c-style/Mortal \\
  python3 -m train.style_ft --logs build/daidaishou_houou/logs \\
      --index build/daidaishou_houou/index.jsonl \\
      --base build/distill_v4_dagger1/final.pt \\
      --out build/style_daidaishou_v1 --steps 6000 --batch 128 --workers 4

训练完导出 ONNX：
  python3 -m train.export_onnx --ckpt build/style_daidaishou_v1/final.pt \\
      --out build/style_daidaishou_v1/riichi_style_v1.onnx
"""

from __future__ import annotations

import argparse
import gzip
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

from train.bc import find_label, NUM_ACTIONS, ACT_PASS  # noqa: E402
from train.data import OBS_H, cans_active, final_ranks, libriichi, read_events  # noqa: E402
from train.model import TransformerQ  # noqa: E402

_ACTION_NAMES = ("discard", "riichi", "chi", "pon", "kan", "agari", "ryukyoku", "pass")


def action_group(a: int) -> str:
    if a <= 36:
        return "discard"
    if a == 37:
        return "riichi"
    if 38 <= a <= 40:
        return "chi"
    if a == 41:
        return "pon"
    if a == 42:
        return "kan"
    if a == 43:
        return "agari"
    if a == 44:
        return "ryukyoku"
    return "pass"


def replay_style(path: str, seat: int, version: int) -> Iterator[dict]:
    """只回放目标座位（index.jsonl 的 seat）的决策点。"""
    events = read_events(path)
    ranks = final_ranks(events)
    name = os.path.basename(path)
    ps = [libriichi.state.PlayerState(s) for s in range(4)]
    for i, ev in enumerate(events):
        t = ev.get("type")
        if t in ("start_game", "end_game"):
            continue
        line = json.dumps(ev, separators=(",", ":"))
        for s in range(4):
            ps[s].update(line)
        cans = ps[seat].last_cans
        if not cans_active(cans):
            continue
        label = find_label(events, i, seat)
        if label is None or not (0 <= label < NUM_ACTIONS):
            continue
        obs, mask = ps[seat].encode_obs(version, False)
        m = np.array(mask, dtype=bool, copy=True)
        if not m[label]:
            continue  # 动作与掩码不一致的脏样本直接丢弃
        yield {
            "obs": np.array(obs, dtype=np.float32, copy=True),
            "mask": m,
            "label": np.int64(label),
            "rank": np.int64(ranks[seat]),
            "weight": np.float32(1.0),
            "game": name,
        }


class StyleDataset(IterableDataset):
    def __init__(self, items: Sequence[dict], logs_dir: str, version: int = 4,
                 seed: int = 0, buffer: int = 2048, limit_games: int | None = None):
        super().__init__()
        self.items = list(items)
        self.logs_dir = logs_dir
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
            path = os.path.join(self.logs_dir, it["file"])
            for smp in replay_style(path, int(it["seat"]), self.version):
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


def load_index(index_path: str) -> List[dict]:
    items = []
    with open(index_path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                items.append(json.loads(ln))
    return items


def split_items(items: Sequence[dict], val_frac: float, seed: int) -> tuple[list, list]:
    train, val = [], []
    for it in items:
        h = int(hashlib.md5(it["file"].encode()).hexdigest()[:8], 16) % 1000
        (val if h < int(val_frac * 1000) else train).append(it)
    random.Random(seed).shuffle(train)
    return train, val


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
def validate(model, ref, loader, device, anchor_temp: float, max_batches: int = 200) -> dict:
    model.eval()
    n = acc = 0
    ce_sum = kl_sum = 0.0
    act = torch.zeros(8)
    pred = torch.zeros(8)
    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True).float()
        mask = batch["mask"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        q, _ = model(obs, return_aux=True)
        q = q.float()
        logits = q.masked_fill(~mask, -1e9)
        logp = F.log_softmax(logits, -1)
        ce = -logp.gather(1, label[:, None]).squeeze(1)
        q_ref, _ = ref(obs, return_aux=True)
        logp_ref = F.log_softmax(q_ref.masked_fill(~mask, -1e9) / anchor_temp, -1)
        logp_cur = F.log_softmax(logits / anchor_temp, -1)
        kl = (logp_ref.exp() * (logp_ref - logp_cur)).masked_fill(~mask, 0.0).sum(-1)
        ce_sum += float(ce.sum())
        kl_sum += float(kl.sum())
        top1 = logits.argmax(-1)
        acc += int((top1 == label).sum())
        n += int(label.numel())
        # 行动类型分布（人类标签 vs 模型 top1）
        for i in range(label.numel()):
            la = int(label[i]); pa = int(top1[i])
            act[("discard", "riichi", "chi", "pon", "kan", "agari", "ryukyoku", "pass").index(action_group(la))] += 1
            pred[("discard", "riichi", "chi", "pon", "kan", "agari", "ryukyoku", "pass").index(action_group(pa))] += 1
    model.train()
    if n == 0:
        return {"val_n": 0}
    out = {"val_n": n, "val_ce": ce_sum / n, "val_kl": kl_sum / n, "val_acc": acc / n}
    names = ("discard", "riichi", "chi", "pon", "kan", "agari", "ryukyoku", "pass")
    for i, nm in enumerate(names):
        out[f"human_{nm}_rate"] = float(act[i]) / n
        out[f"model_{nm}_rate"] = float(pred[i]) / n
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="mjai 日志目录（*.json.gz）")
    ap.add_argument("--index", required=True, help="index.jsonl（file/player/seat）")
    ap.add_argument("--base", required=True, help="基础 checkpoint final.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", type=int, default=4)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--anchor-weight", type=float, default=0.5)
    ap.add_argument("--anchor-temp", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--buffer", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-games", type=int, default=0, help="只用前 N 局（调试）")
    ap.add_argument("--val-batches", type=int, default=200)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--resume", default="")
    ap.add_argument("--fp32", action="store_true", help="强制 fp32（Pascal/1060 用）")
    a = ap.parse_args()

    if a.version != 4:
        raise SystemExit("style_ft 目前只面向 v4 obs（1012 行），请保持 --version 4")
    os.makedirs(a.out, exist_ok=True)
    items = load_index(a.index)
    train_items, val_items = split_items(items, a.val_frac, a.seed)
    if a.max_games:
        train_items = train_items[: a.max_games]
    train_items = [it for it in train_items if os.path.exists(os.path.join(a.logs, it["file"]))]
    val_items = [it for it in val_items if os.path.exists(os.path.join(a.logs, it["file"]))]
    print(f"[data] games train={len(train_items)} val={len(val_items)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.base, map_location="cpu", weights_only=False)
    cfg = model_config(ck)
    model = build_model(ck).to(device)
    if a.resume:
        rck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rck["model"])
        print(f"[resume] {a.resume} step={rck.get('step')}", flush=True)
    ref = build_model(ck).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    train_ds = StyleDataset(train_items, a.logs, a.version, seed=a.seed,
                            buffer=a.buffer, limit_games=None)
    val_ds = StyleDataset(val_items, a.logs, a.version, seed=a.seed + 1, buffer=512)
    train_dl = DataLoader(train_ds, batch_size=a.batch, num_workers=a.workers,
                          pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=a.batch * 2, num_workers=1, pin_memory=True,
                        drop_last=False)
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
          f"lr={a.lr} anchor={a.anchor_weight} batch={a.batch}", flush=True)

    def lr_at(s: int) -> float:
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * p))

    def save(tag: str):
        torch.save({"model": model.state_dict(), "config": cfg, "version": a.version,
                    "step": step, "samples": samples, "obs_h": OBS_H[a.version],
                    "style": {"index": os.path.basename(a.index),
                              "anchor_weight": a.anchor_weight, "lr": a.lr,
                              "steps": a.steps}}, os.path.join(a.out, tag))

    metrics_path = os.path.join(a.out, "metrics.jsonl")
    metrics_f = open(metrics_path, "a")

    def log_metrics(d: dict):
        metrics_f.write(json.dumps(d) + "\n")
        metrics_f.flush()

    step = 0
    samples = 0
    model.train()
    started = time.time()
    last_save = time.time()
    run = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "acc": 0, "n": 0}
    save("init.pt")
    for epoch in range(1, 1000):
        train_ds.set_epoch(epoch)
        for batch in train_dl:
            if step >= a.steps:
                break
            obs = batch["obs"].to(device, non_blocking=True).float()
            mask = batch["mask"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            rank = batch["rank"].to(device, non_blocking=True)
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    q, aux = model(obs, return_aux=True)
                    q_ref, _ = ref(obs, return_aux=True)
            else:
                q, aux = model(obs, return_aux=True)
                q_ref, _ = ref(obs, return_aux=True)
            q = q.float()
            logits = q.masked_fill(~mask, -1e9)
            logp = F.log_softmax(logits, -1)
            ce = -logp.gather(1, label[:, None]).squeeze(1)
            if a.label_smoothing > 0:
                n_valid = mask.sum(-1).float().clamp_min(1.0)
                uni = logp.masked_fill(~mask, 0.0).sum(-1) / n_valid
                ce = (1.0 - a.label_smoothing) * ce - a.label_smoothing * uni
            ce_loss = ce.mean()
            q_ref = q_ref.float()
            logp_ref = F.log_softmax(q_ref.masked_fill(~mask, -1e9) / a.anchor_temp, -1)
            logp_cur = F.log_softmax(logits / a.anchor_temp, -1)
            kl = (logp_ref.exp() * (logp_ref - logp_cur)).masked_fill(~mask, 0.0).sum(-1).mean()
            aux_loss = F.cross_entropy(aux.float(), rank)
            loss = ce_loss + a.anchor_weight * kl + a.aux_weight * aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            step += 1
            samples += obs.shape[0]
            run["loss"] += float(loss.item())
            run["ce"] += float(ce_loss.item())
            run["kl"] += float(kl.item())
            run["acc"] += int((logits.argmax(-1) == label).sum())
            run["n"] += int(label.numel())
            if step % a.log_every == 0:
                sps = samples / max(1e-9, time.time() - started)
                m = {"t": time.time(), "step": step, "epoch": epoch, "samples": samples,
                     "loss": run["loss"] / a.log_every, "ce": run["ce"] / a.log_every,
                     "kl": run["kl"] / a.log_every, "acc": run["acc"] / run["n"],
                     "lr": lr, "sps": sps}
                log_metrics(m)
                print(f"[train] step={step} loss={m['loss']:.4f} ce={m['ce']:.4f} "
                      f"kl={m['kl']:.4f} acc={m['acc']:.4f} lr={lr:.2e} sps={sps:.0f}", flush=True)
                run = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "acc": 0, "n": 0}
            if step % a.save_every == 0:
                save("last.pt")
                last_save = time.time()
            if step % a.val_every == 0 and val_items:
                ev = validate(model, ref, val_dl, device, a.anchor_temp, a.val_batches)
                ev.update({"t": time.time(), "step": step, "kind": "val"})
                log_metrics(ev)
                print(f"[val] step={step} " + " ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in ev.items() if k not in ("t", "step", "kind")), flush=True)
        if step >= a.steps:
            break
    save("final.pt")
    if val_items:
        ev = validate(model, ref, val_dl, device, a.anchor_temp, a.val_batches)
        ev.update({"t": time.time(), "step": step, "kind": "val_final"})
        log_metrics(ev)
        print(f"[val] final step={step} " + " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in ev.items() if k not in ("t", "step", "kind")), flush=True)
    print(f"[done] steps={step} samples={samples} elapsed={time.time()-started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
