"""独立评估一个学生检查点与教师的一致率 / KL。

用法：
  python3 -m train.eval_ckpt --ckpt build/distill_v3/final.pt \
      --logs build/teacher_logs --teacher build/models/mortal_v3.pth --games 64
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.data import OBS_H, ReplayDataset  # noqa: E402
from train.distill import load_teacher, teacher_q  # noqa: E402
from train.model import TransformerQ  # noqa: E402


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 个文件（换一组）")
    ap.add_argument("--by-action", action="store_true", help="按教师动作类别拆分一致率")
    a = ap.parse_args()

    dev = torch.device("cuda")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    ver = int(ck.get("version", 3))
    student = TransformerQ(
        obs_h=OBS_H[ver], d=cfg.get("d", 192), heads=cfg.get("heads", 4),
        layers=cfg.get("layers", 6), ff=cfg.get("ff", 768),
    ).to(dev).eval()
    student.load_state_dict(ck["model"])
    brain, dqn, _, _ = load_teacher(a.teacher, ver, dev)

    names = sorted(n for n in os.listdir(a.logs) if n.endswith(".json.gz"))
    names = names[a.skip:a.skip + a.games]
    ds = ReplayDataset([os.path.join(a.logs, n) for n in names], version=ver, buffer=512)
    dl = DataLoader(ds, batch_size=a.batch, num_workers=4, pin_memory=True)

    def cat(a: torch.Tensor) -> torch.Tensor:
        # 0..36 弃牌, 37 立直, 38..40 吃, 41 碰, 42 杠, 43 和, 44 九种九牌, 45 pass
        return torch.where(a <= 36, 0, torch.where(a == 37, 1, torch.where(a <= 40, 2,
               torch.where(a == 41, 3, torch.where(a == 42, 4, torch.where(a == 43, 5,
               torch.where(a == 44, 6, 7)))))))

    agree = total = 0
    kl_sum = 0.0
    n_cat = torch.zeros(8, dtype=torch.long, device=dev)
    ok_cat = torch.zeros(8, dtype=torch.long, device=dev)
    for batch in dl:
        obs = batch["obs"].to(dev, non_blocking=True)
        mask = batch["mask"].to(dev, non_blocking=True)
        qt = teacher_q(brain, dqn, obs, mask)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qs = student(obs)
        qs = qs.float()
        p_s = qs.masked_fill(~mask, -float("inf")).argmax(-1)
        p_t = qt.argmax(-1)
        hit = p_s == p_t
        agree += hit.sum().item()
        total += obs.shape[0]
        logp = F.log_softmax(qs.masked_fill(~mask, -1e9), dim=-1)
        p = F.softmax(qt.masked_fill(~mask, -1e9), dim=-1)
        kl_sum += F.kl_div(logp, p, reduction="batchmean").item() * obs.shape[0]
        if a.by_action:
            c = cat(p_t)
            n_cat += torch.bincount(c, minlength=8)
            ok_cat += torch.bincount(c[hit], minlength=8)
    print(f"games={len(names)} samples={total} top1_agree={agree/max(1,total):.4f} kl={kl_sum/max(1,total):.4f}")
    if a.by_action:
        labels = ["discard", "riichi", "chi", "pon", "kan", "agari", "ryukyoku", "pass"]
        for i, lb in enumerate(labels):
            n = int(n_cat[i])
            if n:
                print(f"  {lb:9s} n={n:7d} agree={int(ok_cat[i])/n:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
