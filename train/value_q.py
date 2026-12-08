"""训练 V_q(s) = max_a q_teacher(s,a)：教师策略的“状态价值”。

比用终局顺位当标签（value.py）稳定得多：终局名次被运气主导，单点观测
几乎不可预测；教师 q 的最大值是其策略下“从该状态继续”的期望回报，
跨状态连续、方差小。用 V_q 做搜索叶子估值，等价于把教师的局部分数
沿时间轴累积起来，跨状态可比。

用法：
  python3 -m train.value_q --logs build/dagger1 --teacher build/models/mortal_v3.pth \
      --version 3 --max-steps 6000 --out build/valueq_v3
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from train.data import OBS_H, ReplayDataset  # noqa: E402
from train.distill import load_teacher, teacher_q  # noqa: E402
from train.model import ValueNet  # noqa: E402


def collate(batch):
    return {
        "obs": torch.from_numpy(np.stack([b["obs"] for b in batch])),
        "mask": torch.from_numpy(np.stack([b["mask"] for b in batch])),
    }


def make_loader(paths, version, batch, workers, epoch, buffer, limit_games=None):
    ds = ReplayDataset(
        paths, version=version, seed=7, buffer=buffer, limit_games=limit_games
    )
    ds.set_epoch(epoch)
    return DataLoader(
        ds, batch_size=batch, num_workers=workers, pin_memory=True,
        drop_last=True, persistent_workers=workers > 0, collate_fn=collate,
        prefetch_factor=4 if workers > 0 else None,
    )


@torch.no_grad()
def evaluate(model, brain, dqn, loader, device, max_batches=40):
    model.eval()
    se = ae = 0.0
    n = 0
    preds, tgts = [], []
    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        qt = teacher_q(brain, dqn, obs, mask)
        t = qt.masked_fill(~mask, -1e9).max(-1).values.float()
        v = model(obs)
        se += F.mse_loss(v, t, reduction="sum").item()
        ae += (v - t).abs().sum().item()
        n += obs.shape[0]
        preds.append(v.float().cpu())
        tgts.append(t.cpu())
    model.train()
    p = torch.cat(preds).numpy()
    t = torch.cat(tgts).numpy()
    corr = float(np.corrcoef(p, t)[0, 1]) if p.std() > 1e-9 else 0.0
    return float(se / max(1, n)), float(ae / max(1, n)), corr, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--train-games", type=int, default=3000)
    ap.add_argument("--eval-games", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=768)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)

    names = sorted(n for n in os.listdir(args.logs) if n.endswith(".json.gz"))
    paths = [os.path.join(args.logs, n) for n in names]
    eval_paths = paths[-args.eval_games:]
    train_paths = paths[:-args.eval_games]

    brain, dqn, tn, _ = load_teacher(args.teacher, args.version, device)
    print(f"teacher params={tn/1e6:.2f}M", flush=True)

    model = ValueNet(
        obs_h=OBS_H[args.version], d=args.d, heads=args.heads,
        layers=args.layers, ff=args.ff,
    ).to(device)
    print(f"V params={model.n_params()/1e6:.3f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    eval_loader = make_loader(eval_paths, args.version, args.batch, 0, 0, buffer=1)

    step = 0
    t0 = time.time()
    stop = False
    for epoch in range(args.epochs):
        loader = make_loader(
            train_paths, args.version, args.batch, args.workers, epoch,
            buffer=256, limit_games=args.train_games,
        )
        for batch in loader:
            obs = batch["obs"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            with torch.no_grad():
                qt = teacher_q(brain, dqn, obs, mask)
            t = qt.masked_fill(~mask, -1e9).max(-1).values.float()
            v = model(obs)
            loss = F.smooth_l1_loss(v, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % args.log_every == 0:
                print(
                    f"ep{epoch} step={step} loss={loss.item():.4f} "
                    f"{(step*args.batch)/(time.time()-t0):.0f}样本/s",
                    flush=True,
                )
            if step % args.eval_every == 0:
                mse, mae, corr, n = evaluate(model, brain, dqn, eval_loader, device)
                print(
                    f"  [eval] step={step} mse={mse:.4f} mae={mae:.4f} "
                    f"corr={corr:.4f} n={n}",
                    flush=True,
                )
                torch.save(
                    {"model": model.state_dict(), "step": step,
                     "version": args.version,
                     "config": {"d": args.d, "layers": args.layers,
                                "heads": args.heads, "ff": args.ff},
                     "eval": {"mse": mse, "mae": mae, "corr": corr}},
                    os.path.join(args.out, "last.pt"),
                )
            if step >= args.max_steps:
                stop = True
                break
        if stop:
            break

    mse, mae, corr, n = evaluate(model, brain, dqn, eval_loader, device)
    print(f"final eval: mse={mse:.4f} mae={mae:.4f} corr={corr:.4f}", flush=True)
    ck = {"model": model.state_dict(), "step": step, "version": args.version,
          "config": {"d": args.d, "layers": args.layers, "heads": args.heads,
                     "ff": args.ff},
          "eval": {"mse": mse, "mae": mae, "corr": corr}}
    torch.save(ck, os.path.join(args.out, "final.pt"))

    model.eval()
    dummy = torch.zeros(1, OBS_H[args.version], 34, device=device)
    onnx_path = os.path.join(args.out, "value.onnx")
    torch.onnx.export(
        model, dummy, onnx_path, opset_version=17,
        input_names=["obs"], output_names=["value"], dynamo=False,
        dynamic_axes={"obs": {0: "batch"}, "value": {0: "batch"}},
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    x = np.random.randn(4, OBS_H[args.version], 34).astype(np.float32)
    y = sess.run(None, {"obs": x})[0]
    with torch.no_grad():
        yt = model(torch.from_numpy(x).to(device)).float().cpu().numpy()
    print(f"exported {onnx_path} max_abs_diff={np.abs(y.reshape(-1) - yt).max():.2e}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
