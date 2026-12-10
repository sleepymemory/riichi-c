"""天凤人类牌谱的从零行为克隆（BC）。

与 train/distill.py 的区别：没有老师，标签就是人类实际打出的那一手。
数据来自 scripts/parquet_to_logs.py 转出的 mjai 日志（build/human_logs）。

流程：
  - 索引 build/human_index.txt（全量 212 万局路径，find 生成）
  - 按文件名 md5 切分：test / val / train（互不重叠，写 split.json）
  - IterableDataset：DataLoader worker 里边回放边编码（不落盘 obs）
  - 每约 2 小时一个 cycle：保存 checkpoint、跑 val、写 metrics，继续下一轮
  - 另有每 30 分钟的 last.pt 快照，掉电最多丢 30 分钟

动作空间 46（与 libriichi 一致）：
  0..33 普通弃牌，34..36 赤五弃牌，37 立直，38..40 吃（被鸣牌为低/中/高），
  41 碰，42 杠，43 和，44 九种九牌，45 pass。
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
from contextlib import nullcontext
from typing import Iterator, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.data import OBS_H, cans_active, final_ranks, libriichi, read_events  # noqa: E402
from train.model import TransformerQ  # noqa: E402

ACT_PASS = 45
NUM_ACTIONS = 46
_SUIT = {"m": 0, "p": 1, "s": 2, "z": 3}
_HONOR = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}
_LABELS = ("discard", "riichi", "chi", "pon", "kan", "agari", "ryukyoku", "pass")


def pai_id(s: str) -> int:
    """mjai 牌字符串 -> 0..36（34..36 是赤五）。"""
    if s in _HONOR:
        return _HONOR[s]
    if len(s) == 3 and s[2] == "r":
        return 34 + _SUIT[s[1]]
    return _SUIT[s[1]] * 9 + int(s[0]) - 1


def find_label(events: Sequence[dict], i: int, seat: int) -> int:
    """在事件 i 之后，找 seat 实际做的动作；没做动作则视为 pass。"""
    for j in range(i + 1, len(events)):
        ev = events[j]
        if ev.get("actor") != seat:
            continue
        t = ev.get("type")
        if t == "dahai":
            return pai_id(ev["pai"])
        if t == "reach":
            return 37
        if t == "chi":
            called = pai_id(ev["pai"])
            a, b = sorted(pai_id(x) for x in ev["consumed"])
            return 38 + (0 if called < a else (1 if called < b else 2))
        if t == "pon":
            return 41
        if t == "kan":
            return 42
        if t == "hora":
            return 43
        if t == "ryukyoku":
            return 44
        if t in ("none", "reach_accepted"):
            return ACT_PASS if t == "none" else None  # type: ignore[return-value]
        if t in ("tsumo", "start_kyoku", "end_kyoku", "end_game"):
            break
    return ACT_PASS


def final_scores(events: Sequence[dict]) -> List[int]:
    scores = [25000] * 4
    for ev in events:
        t = ev.get("type")
        if t == "end_game":
            s = ev.get("scores")
            if s and len(s) == 4:
                scores = [int(x) for x in s]
        elif t in ("hora", "ryukyoku"):
            d = ev.get("deltas")
            if d and len(d) == 4:
                scores = [a + int(x) for a, x in zip(scores, d)]
    return scores


def replay_bc(path: str, version: int, filter_rank: int = 3,
              rank_weights: Sequence[float] | None = None,
              point_beta: float = 0.0) -> Iterator[dict]:
    events = read_events(path)
    ranks = final_ranks(events)
    scores = final_scores(events) if point_beta > 0 else None
    name = os.path.basename(path)
    ps = [libriichi.state.PlayerState(s) for s in range(4)]
    for i, ev in enumerate(events):
        t = ev.get("type")
        if t in ("start_game", "end_game"):
            continue
        line = json.dumps(ev, separators=(",", ":"))
        for s in range(4):
            ps[s].update(line)
        for s in range(4):
            if ranks[s] > filter_rank:
                continue
            cans = ps[s].last_cans
            if not cans_active(cans):
                continue
            label = find_label(events, i, s)
            if label is None or not (0 <= label < NUM_ACTIONS):
                continue
            obs, mask = ps[s].encode_obs(version, False)
            m = np.array(mask, dtype=bool, copy=True)
            if not m[label]:
                continue  # 动作与掩码不一致的脏样本直接丢弃
            yield {
                "obs": np.array(obs, dtype=np.float32, copy=True),
                "mask": m,
                "label": np.int64(label),
                "rank": np.int64(ranks[s]),
                "weight": np.float32(
                    rank_weights[ranks[s]] if rank_weights else
                    (math.exp(max(-3.0, min(3.0, (scores[s] - 25000) / 1000.0 / point_beta)))
                     if point_beta > 0 else 1.0)),
                "game": name,
            }


class BCDataset(IterableDataset):
    def __init__(self, paths: Sequence[str], version: int = 3, seed: int = 0,
                 buffer: int = 4096, limit_games: int | None = None,
                 rank_weights: Sequence[float] | None = None, filter_rank: int = 3,
                 point_beta: float = 0.0):
        super().__init__()
        self.paths = list(paths)
        self.version = version
        self.seed = seed
        self.buffer = buffer
        self.limit_games = limit_games
        self.rank_weights = rank_weights
        self.filter_rank = filter_rank
        self.point_beta = point_beta
        self.epoch = 0
        self.games_seen = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        info = get_worker_info()
        files = list(self.paths)
        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(files)
        if info is not None:
            files = files[info.id::info.num_workers]
        if self.limit_games is not None:
            files = files[: self.limit_games]
        buf: List[dict] = []
        for path in files:
            for smp in replay_bc(path, self.version, self.filter_rank, self.rank_weights,
                                 self.point_beta):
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


def make_split(index: str, out_dir: str, train_games: int, val_games: int,
               test_games: int, seed: int) -> dict:
    """按文件名 md5 稳定切分；返回路径列表。"""
    with open(index) as f:
        names = [ln.strip() for ln in f if ln.strip()]
    test, val, train = [], [], []
    for n in names:
        h = int(hashlib.md5(n.encode()).hexdigest()[:8], 16) % 1000
        if h < 3:
            test.append(n)
        elif h < 6:
            val.append(n)
        else:
            train.append(n)
    # 超出目标规模时截断（test/val 少一点没关系）
    test = test[:test_games] if test_games > 0 else test
    val = val[:val_games] if val_games > 0 else val
    random.Random(seed).shuffle(train)
    if train_games > 0:
        train = train[:train_games]
    os.makedirs(out_dir, exist_ok=True)
    split = {"all": len(names), "train": len(train), "val": len(val), "test": len(test),
             "seed": seed}
    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump(split, f, indent=1)
    for tag, lst in (("train", train), ("val", val), ("test", test)):
        with open(os.path.join(out_dir, f"{tag}.txt"), "w") as f:
            f.write("\n".join(lst) + "\n")
    return {"train": train, "val": val, "test": test, "stats": split}


@torch.no_grad()
def validate(model, loader, device, max_batches: int = 40, aux_w: float = 0.2,
             fp32: bool = False) -> dict:
    model.eval()
    loss_sum = acc = total = 0
    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        rank = batch["rank"].to(device, non_blocking=True)
        with (nullcontext() if fp32 else torch.autocast("cuda", dtype=torch.bfloat16)):
            q, aux = model(obs, return_aux=True)
        q = q.float()
        logits = q.masked_fill(~mask, -1e9)
        loss = F.cross_entropy(logits, label) + aux_w * F.cross_entropy(aux.float(), rank)
        pred = logits.argmax(-1)
        loss_sum += loss.item() * obs.shape[0]
        acc += (pred == label).sum().item()
        total += obs.shape[0]
    model.train()
    return {"val_loss": loss_sum / max(1, total), "val_acc": acc / max(1, total),
            "val_samples": total}


def load_model(ckpt_path: str, device) -> tuple:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = TransformerQ(obs_h=cfg["obs_h"], d=cfg["d"], heads=cfg["heads"],
                         layers=cfg["layers"], ff=cfg["ff"]).to(device)
    model.load_state_dict(ck["model"])
    return model, ck, cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="build/human_index.txt")
    ap.add_argument("--out", default="build/bc_train")
    ap.add_argument("--games", type=int, default=500000, help="训练局数上限（0=全量）")
    ap.add_argument("--val-games", type=int, default=2000)
    ap.add_argument("--test-games", type=int, default=2000)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--total-steps", type=int, default=1_048_576)
    ap.add_argument("--stop-step", type=int, default=0, help="到达该 step 后正常退出（0=不设）")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--buffer", type=int, default=4096)
    ap.add_argument("--cycle-hours", type=float, default=2.0)
    ap.add_argument("--snapshot-min", type=float, default=30.0)
    ap.add_argument("--val-batches", type=int, default=40)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="关闭 bf16 autocast（稳定性优先）")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="难例加权：逐样本 CE 乘 (1-p)^gamma 后按权重均值归一（0=关闭）")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--rank-weights", type=str, default="",
                   help="按终局顺位给样本加权，逗号分隔 4 个数（1 位→4 位），空=不加权")
    ap.add_argument("--point-beta", type=float, default=0.0,
                   help="按终局点数加权：w=exp(clip((score-25000)/1000/beta,-3,3))，0=关闭")
    ap.add_argument("--filter-rank", type=int, default=3,
                   help="只用终局顺位 <= 它的样本训练（0=只用第一名，3=全部）")
    ap.add_argument("--gn-skip", type=float, default=8.0, help="梯度范数超过该值则跳过该步")
    ap.add_argument("--cool-loss", type=float, default=1.5, help="loss 超过该值触发 lr 冷却")
    ap.add_argument("--cool-factor", type=float, default=0.5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--resume", default="", help="从 checkpoint 续训")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda")
    stats_path = os.path.join(a.out, "split.json")
    if os.path.exists(stats_path) and os.path.exists(os.path.join(a.out, "train.txt")):
        split = {k: [ln.strip() for ln in open(os.path.join(a.out, f"{k}.txt")) if ln.strip()]
                 for k in ("train", "val", "test")}
        stats = json.load(open(stats_path))
    else:
        sp = make_split(a.index, a.out, a.games, a.val_games, a.test_games, a.seed)
        split, stats = sp, sp["stats"]
    print(f"split: train={len(split['train'])} val={len(split['val'])} "
          f"test={len(split['test'])} (all={stats['all']})", flush=True)

    obs_h = OBS_H[a.version]
    torch.manual_seed(a.seed)
    model = TransformerQ(obs_h=obs_h, d=a.d, heads=a.heads, layers=a.layers, ff=a.ff).to(device)
    print(f"params={model.n_params()/1e6:.2f}M obs_h={obs_h} "
          f"d={a.d} L={a.layers} ff={a.ff}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    start_step = 0
    start_cycle = 0
    elapsed_prior = 0.0
    if a.resume:
        model2, ck, cfg = load_model(a.resume, device)
        model.load_state_dict(ck["model"])
        if "optim" in ck:
            opt.load_state_dict(ck["optim"])
        start_step = int(ck.get("step", 0))
        start_cycle = int(ck.get("cycle", 0))
        elapsed_prior = float(ck.get("elapsed", 0.0))
        start_samples = int(ck.get("samples", 0))
        print(f"resumed {a.resume} step={start_step} cycle={start_cycle} samples={start_samples}", flush=True)
    cfg = {"obs_h": obs_h, "d": a.d, "heads": a.heads, "layers": a.layers, "ff": a.ff}

    rw = None
    if a.rank_weights.strip():
        rw = tuple(float(x) for x in a.rank_weights.split(","))
        if len(rw) != 4:
            raise SystemExit("--rank-weights 需要 4 个数，如 1,0.7,0.35,0.15")
    train_ds = BCDataset(split["train"], version=a.version, seed=a.seed, buffer=a.buffer,
                         rank_weights=rw, filter_rank=a.filter_rank,
                         point_beta=a.point_beta)
    train_dl = DataLoader(train_ds, batch_size=a.batch, num_workers=a.workers,
                          pin_memory=True, prefetch_factor=4, persistent_workers=True,
                          drop_last=True)
    val_ds = BCDataset(split["val"], version=a.version, seed=a.seed + 7, buffer=1)
    val_dl = DataLoader(val_ds, batch_size=a.batch, num_workers=4, pin_memory=True)

    model.train()
    if a.compile:
        model = torch.compile(model, mode="reduce-overhead")

    metrics = open(os.path.join(a.out, "metrics.jsonl"), "a")
    vals = open(os.path.join(a.out, "val.jsonl"), "a")
    started = time.time()
    cycle_start = started
    last_snap = started
    step = start_step
    cycle = start_cycle
    epoch = 0
    samples = start_samples if a.resume else 0
    run_loss = 0.0
    run_acc = 0
    run_n = 0
    skipped = 0
    cooled = 0
    bad_streak = 0
    spike_saved = False
    lr_scale = float(ck.get("lr_scale", 1.0)) if a.resume else 1.0
    gn_last = 0.0
    t_last = time.time()
    t_last_n = 0

    def lr_at(s: int) -> float:
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = min(1.0, (s - a.warmup) / max(1, a.total_steps - a.warmup))
        return a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    def write_state(**kw):
        st = {"cycle": cycle, "step": step, "epoch": epoch, "samples": samples,
              "games": len(split["train"]), "elapsed": time.time() - started + elapsed_prior,
              "started": started, "cycle_start": cycle_start, "updated": time.time(),
              "skipped": skipped, "cooled": cooled, "lr_scale": lr_scale}
        st.update(kw)
        tmp = os.path.join(a.out, "state.json.tmp")
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, os.path.join(a.out, "state.json"))

    def save_ckpt(tag: str):
        ck = {"model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
              "optim": opt.state_dict(), "config": cfg, "version": a.version,
              "step": step, "cycle": cycle, "elapsed": time.time() - started + elapsed_prior,
              "samples": samples, "epoch": epoch, "lr_scale": lr_scale, "cooled": cooled}
        torch.save(ck, os.path.join(a.out, tag))

    def do_cycle_end():
        nonlocal cycle, cycle_start, last_snap
        ev = validate(model, val_dl, device, a.val_batches, a.aux_weight, a.fp32)
        ev.update({"cycle": cycle, "step": step, "samples": samples,
                   "elapsed": time.time() - started + elapsed_prior})
        vals.write(json.dumps(ev) + "\n"); vals.flush()
        save_ckpt(f"cycle-{cycle:04d}.pt")
        save_ckpt("last.pt")
        with open(os.path.join(a.out, "cycles.md"), "a") as f:
            f.write(f"| {cycle} | {step} | {samples/1e6:.1f}M | {ev['val_loss']:.4f} | "
                    f"{ev['val_acc']*100:.2f}% | {time.strftime('%H:%M')} |\n")
        print(f"[cycle] {cycle} step={step} val_loss={ev['val_loss']:.4f} "
              f"val_acc={ev['val_acc']:.4f} n={ev['val_samples']}", flush=True)
        cycle += 1
        cycle_start = time.time()
        last_snap = time.time()

    print(f"[start] {time.strftime('%F %T')} lr={a.lr} batch={a.batch} "
          f"workers={a.workers} cycle={a.cycle_hours}h", flush=True)
    write_state()
    for batch in train_dl:
        if a.stop_step and step >= a.stop_step:
            break
        obs = batch["obs"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        rank = batch["rank"].to(device, non_blocking=True)
        lr = max(a.min_lr, lr_at(step) * lr_scale)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with (nullcontext() if a.fp32 else torch.autocast("cuda", dtype=torch.bfloat16)):
            q, aux = model(obs, return_aux=True)
        q = q.float()
        logits = q.masked_fill(~mask, -1e9)
        logp = F.log_softmax(logits, -1)
        ce = -logp.gather(1, label[:, None]).squeeze(1)
        ce_raw = ce
        if a.label_smoothing > 0:
            # 只在合法动作内做平滑：均匀项也只覆盖 mask=True 的列
            n_valid = mask.sum(-1).float().clamp_min(1.0)
            uni = logp.masked_fill(~mask, 0.0).sum(-1) / n_valid
            ce = (1.0 - a.label_smoothing) * ce - a.label_smoothing * uni
        if a.focal_gamma > 0:
            # 难例加权：模型对标签越没把握（CE 越大），权重越高；按批内均值归一，保持 loss 量级
            with torch.no_grad():
                p = torch.exp(-ce_raw.detach()).clamp(0.0, 1.0)
                w = (1.0 - p).pow(a.focal_gamma)
                w = w / w.mean().clamp_min(1e-6)
            ce = ce * w
        w = batch["weight"].to(device, non_blocking=True)
        loss = (ce * w).sum() / w.sum().clamp_min(1e-6) + a.aux_weight * F.cross_entropy(aux.float(), rank)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        gn_last = float(gn)
        lv = loss.item()
        # 只在 warmup 之后、且确实出现异常高 loss 时才冷却；
        # 冷启动阶段 loss≈2.0 属正常，不应触发（曾导致 lr 被压到 1/20）
        bad_streak = bad_streak + 1 if (lv > a.cool_loss and step > a.warmup) else 0
        if bad_streak >= 3 and lr_scale > 0.05:
            # 连续 3 步 loss 异常抬高：lr 减半，避免进入恶性循环
            lr_scale = max(0.05, lr_scale * a.cool_factor)
            cooled += 1
            bad_streak = 0
        if lv > 2.0 and not spike_saved:
            save_ckpt('spike.pt')
            spike_saved = True
        if not math.isfinite(gn_last) or gn_last > a.gn_skip:
            # 发散保护：跳过这一步，不让坏梯度污染权重
            opt.zero_grad(set_to_none=True)
            skipped += 1
            continue
        opt.step()
        step += 1
        samples += obs.shape[0]
        run_loss += loss.item()
        run_acc += (logits.argmax(-1) == label).sum().item()
        run_n += obs.shape[0]

        now = time.time()
        if step % 50 == 0:
            sps = (samples - t_last_n) / max(1e-9, now - t_last)
            t_last, t_last_n = now, samples
            m = {"t": now, "step": step, "cycle": cycle, "samples": samples,
                 "loss": run_loss / max(1, 50), "acc": run_acc / max(1, run_n),
                 "lr": lr, "sps": sps, "gn": gn_last, "skipped": skipped,
                 "cooled": cooled, "lr_scale": lr_scale}
            metrics.write(json.dumps(m) + "\n"); metrics.flush()
            run_loss = 0.0; run_acc = 0; run_n = 0
            write_state(loss=m["loss"], acc=m["acc"], sps=sps, lr=lr)
            if step % 500 == 0:
                print(f"[train] step={step} cycle={cycle} loss={m['loss']:.4f} "
                      f"acc={m['acc']:.4f} lr={lr:.2e} {sps:.0f} samples/s", flush=True)
        epoch = samples // max(1, len(split["train"]) * 600)
        if now - last_snap >= a.snapshot_min * 60:
            save_ckpt("last.pt")
            last_snap = now
        if now - cycle_start >= a.cycle_hours * 3600:
            save_ckpt("last.pt")
            do_cycle_end()
    save_ckpt("last.pt")
    print("[done] dataset exhausted", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
