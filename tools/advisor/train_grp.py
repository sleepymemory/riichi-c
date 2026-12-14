"""训练 GRP：从局初状态序列预测最终名次（4 家 × 4 名次概率）。

输入 (N, L, 7): [grand_kyoku, honba, kyotaku, s0..s3]，分数 /25000
输出 24 种名次排列的 logits → softmax → (4, 4) 名次概率矩阵

用法：
  PYTHONPATH=. python3 -m tools.advisor.train_grp --data build/grp_data.npz \
      --out build/models/grp.pth --epochs 8
"""
from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PERMS = torch.tensor(list(permutations(range(4))), dtype=torch.long)


class GRP(nn.Module):
    def __init__(self, hidden=64, layers=2, inp=8):
        super().__init__()
        self.rnn = nn.GRU(inp, hidden, layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden * layers, hidden * layers), nn.ReLU(inplace=True),
            nn.Linear(hidden * layers, 24))
        self.register_buffer("perms", PERMS)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h.transpose(0, 1).flatten(1)
        return self.fc(h)

    def matrix(self, logits):
        probs = logits.softmax(-1)
        pt = self.perms.transpose(0, 1)          # (4, 24)
        out = torch.zeros(probs.shape[0], 4, 4, dtype=probs.dtype)
        for p in range(4):
            for r in range(4):
                out[:, p, r] = probs[:, pt[p] == r].sum(-1)
        return out


def perm_index(ranks):
    for i, q in enumerate(permutations(range(4))):
        if q == ranks:
            return i
    return -1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="build/grp_data.npz")
    ap.add_argument("--out", default="build/models/grp.pth")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    a = ap.parse_args(argv)

    z = np.load(a.data)
    X, L, P = z["X"], z["L"].astype(np.int64), z["P"].astype(np.int64)
    n = len(X)
    print(f"games={n} avg_len={L.mean():.2f}")

    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    n_val = max(2000, n // 20)
    val, tr = idx[:n_val], idx[n_val:]

    Xv = torch.from_numpy(X[val]); Lv = torch.from_numpy(L[val]); Pv = torch.from_numpy(P[val])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = GRP().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    def batches(ids, bs):
        for i in range(0, len(ids), bs):
            sel = ids[i:i + bs]
            yield (torch.from_numpy(X[sel]), torch.from_numpy(L[sel]), torch.from_numpy(P[sel]))

    best = 0.0
    for ep in range(a.epochs):
        model.train()
        tot = cnt = 0
        for xb, lb, pb in batches(tr, a.batch):
            xb, lb, pb = xb.to(dev), lb.to(dev), pb.to(dev)
            logits = model(xb, lb)
            loss = F.cross_entropy(logits, pb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * len(pb); cnt += len(pb)
        sched.step()
        model.eval()
        with torch.no_grad():
            logits = model(Xv.to(dev), Lv.to(dev))
            loss_v = float(F.cross_entropy(logits, Pv.to(dev)))
            pred = logits.argmax(-1).cpu()
            acc = float((pred == Pv).float().mean())
            m = model.matrix(logits)
            ranks = torch.zeros(len(Pv), 4, dtype=torch.long)
            for i, p in enumerate(Pv.tolist()):
                ranks[i, list(permutations(range(4)))[p]] = torch.arange(4)
            marg = float((m.argmax(-1).cpu() == ranks).float().mean())
        print(f"ep {ep+1} train_loss={tot/cnt:.4f} val_loss={loss_v:.4f} "
              f"perm_acc={acc:.4f} rank_acc={marg:.4f}", flush=True)
        if acc >= best:
            best = acc
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "hidden": 64, "layers": 2,
                        "inp": 8, "val_perm_acc": acc, "val_rank_acc": marg}, a.out)
    print("saved", a.out, "best_perm_acc", best)


if __name__ == "__main__":
    main()
