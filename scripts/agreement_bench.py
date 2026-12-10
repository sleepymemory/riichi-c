"""人类决策一致率基准：同一批留出人类局面，比较各模型 top-1 与 NLL。

用法：
  python3 scripts/agreement_bench.py --split build/bc_train/val.txt --games 40 \
      --model v3_student:build/models/student_v4.onnx:3 \
      --model mortal_v3:build/models/mortal_v3.onnx:3 \
      --model m2024_min:build/models/m20240308_mortal_min.onnx:4 ...
"""
import argparse
import os
import sys

import numpy as np

MORTAL_SRC = os.environ.get("MORTAL_SRC", "")
if not MORTAL_SRC:
    raise SystemExit("MORTAL_SRC not set")
sys.path.insert(0, os.path.join(MORTAL_SRC, "target", "release"))
import libriichi  # noqa: E402
import onnxruntime as ort  # noqa: E402


def collect(paths, version, want):
    loader = libriichi.dataset.GameplayLoader(version, oracle=False, trust_seed=True)
    obs_l, mask_l, act_l = [], [], []
    for p in paths:
        if len(act_l) >= want:
            break
        try:
            games = loader.load_gz_log_files([p])[0]
        except Exception as e:
            print("skip", p, e, file=sys.stderr)
            continue
        for g in games:
            obs = g.take_obs()
            masks = g.take_masks()
            acts = g.take_actions()
            n = min(len(obs), len(masks), len(acts))
            for i in range(n):
                if len(act_l) >= want:
                    break
                obs_l.append(np.asarray(obs[i], dtype=np.float32))
                mask_l.append(np.asarray(masks[i], dtype=bool))
                act_l.append(int(acts[i]))
    return np.stack(obs_l), np.stack(mask_l), np.asarray(act_l, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="build/bc_train/val.txt")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--model", action="append", default=[],
                    help="name:path:version")
    a = ap.parse_args()
    paths = [l.strip() for l in open(a.split) if l.strip()][: a.games]

    groups = {}
    for spec in a.model:
        name, path, ver = spec.rsplit(":", 2)
        groups.setdefault(int(ver), []).append((name, path))

    for ver, models in sorted(groups.items()):
        obs, mask, act = collect(paths, ver, a.samples)
        h = obs.shape[1]
        print(f"[v{ver}] samples={len(act)} obs={obs.shape} human_action_mean={act.mean():.2f}", flush=True)
        for name, path in models:
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            names = [i.name for i in sess.get_inputs()]
            k_obs = "obs" if "obs" in names else names[0]
            k_mask = "mask" if "mask" in names else None
            top1 = 0
            nll = 0.0
            for s in range(0, len(act), a.batch):
                o = obs[s:s + a.batch]
                m = mask[s:s + a.batch]
                feed = {k_obs: o}
                if k_mask:
                    feed[k_mask] = m
                q = sess.run(None, feed)[0].astype(np.float64)
                q = np.where(m, q, -1e9)
                q -= q.max(axis=1, keepdims=True)
                logp = q - np.log(np.exp(q).sum(axis=1, keepdims=True))
                top1 += (logp.argmax(1) == act[s:s + a.batch]).sum()
                nll += -logp[np.arange(len(logp)), act[s:s + a.batch]].sum()
            print(f"  {name:16s} top1={top1/len(act):.4f}  nll={nll/len(act):.4f}  ({path})", flush=True)


if __name__ == "__main__":
    main()
