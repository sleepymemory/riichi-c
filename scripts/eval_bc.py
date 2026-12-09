"""对某个 BC checkpoint 跑一遍 val（loss/acc），不改训练。"""
import argparse, json, os, sys
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.bc import BCDataset, validate, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="build/bc_train/last.pt")
    ap.add_argument("--split", default="build/bc_train/val.txt")
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    a = ap.parse_args()

    paths = [l.strip() for l in open(a.split) if l.strip()]
    ds = BCDataset(paths, version=3, seed=7, buffer=1024)
    dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=True)
    model, ck, cfg = load_model(a.ckpt, torch.device("cuda"))
    ev = validate(model, dl, torch.device("cuda"), a.batches, a.aux_weight)
    print(json.dumps({"ckpt": a.ckpt, "step": ck.get("step"), "config": cfg, **ev},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
