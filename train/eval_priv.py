"""比较 P/O/D 与教师 q 的一致性（同一批 held-out 局面）。"""

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from train.data import OBS_H  # noqa: E402
from train.model import TransformerQ  # noqa: E402
from train.oracle_data import OracleReplayDataset  # noqa: E402
from train.privileged import load_teacher, teacher_q  # noqa: E402

MORTAL_SRC = os.environ["MORTAL_SRC"]


def load_ckpt(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    ih = int(ck["model"]["inp.weight"].shape[1])
    m = TransformerQ(
        obs_h=ih, d=cfg["d"], heads=cfg["heads"], layers=cfg["layers"], ff=cfg["ff"]
    ).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck["config"].get("oracle", False)


def main() -> int:
    device = torch.device("cuda")
    logs = sys.argv[1] if len(sys.argv) > 1 else "build/dagger1"
    names = sorted(n for n in os.listdir(logs) if n.endswith(".json.gz"))[-32:]
    paths = [os.path.join(logs, n) for n in names]
    ds = OracleReplayDataset(paths, version=3, seed=0, buffer=1, limit_games=None)
    loader = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=2)

    brain, dqn = load_teacher("build/models/mortal_v3.pth", 3, device)
    p, _ = load_ckpt("build/priv_p/final.pt", device)
    o, po = load_ckpt("build/priv_o/final.pt", device)
    d, _ = load_ckpt("build/priv_d/final.pt", device)
    print(f"P oracle={po}, O oracle={po}, D oracle={po}")

    names_ = ["teacher", "P", "O", "D"]
    agg = {a: {b: 0 for b in names_} for a in names_}
    n = 0
    with torch.no_grad():
        for batch in loader:
            obs = batch["obs"].to(device)
            inv = batch["inv"].to(device)
            mask = batch["mask"].to(device)
            qt = teacher_q(brain, dqn, obs, mask)
            qs = {
                "teacher": qt,
                "P": p(obs),
                "O": o(torch.cat([obs, inv], dim=1)),
                "D": d(obs),
            }
            top = {
                k: v.masked_fill(~mask, -float("inf")).argmax(-1)
                for k, v in qs.items()
            }
            for a in names_:
                for b in names_:
                    agg[a][b] += (top[a] == top[b]).sum().item()
            n += obs.shape[0]
    print(f"n={n}")
    for a in names_:
        print(a, " ".join(f"{b}={agg[a][b]/n:.4f}" for b in names_))
    return 0


if __name__ == "__main__":
    sys.exit(main())
