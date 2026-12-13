"""原始录屏流上的端到端评估（不经过 hand_v5 的门禁筛选）。

hand_v5.npz 里的帧是「旧模型 tiles_v1 已经切对 + 认对」的干净帧，只代表好帧。
这里对每个 dahai 决策取候选帧（与 build_verified 同样的时间窗），**不做 multiset 门禁**，
直接用待测模型预测，再与牌谱手牌比 multiset：
  - frame hand_all：候选帧里整手全对的比例
  - decision coverage：至少有一帧整手全对的决策比例（实际可用的决策覆盖率）

用法：
  PYTHONPATH=. python3 -m tools.advisor.ocr.eval_stream \
      --config tools/advisor/data/ocr/config_v5.json \
      --model tools/advisor/data/ocr/hand_cnn_v5.pt
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from tools.advisor.ocr.build_verified import load_game, no_melds
from tools.advisor.ocr.grid import crop, frame_slots, load_rgb
from tools.advisor.ocr.labels import canon, sort_key
from tools.advisor.ocr.predict_hands import predict_session
from tools.advisor.ocr.verify import load_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-per-window", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--canon-pred", action="store_true",
                    help="把预测里的赤五(5mr/5pr/5sr)折成 5m/5p/5s 再比（用于 37 类旧模型）")
    a = ap.parse_args()

    net, classes = load_model(a.model)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net.to(dev)
    cfg = json.load(open(a.config))

    tot_f = ok_f = 0
    tot_d = ok_d = 0
    per_game = defaultdict(lambda: [0, 0, 0, 0])  # frames, ok_f, dec, ok_d
    for item in cfg:
        sess, me = item["session"], item["me"]
        tag = item.get("tag") or os.path.basename(sess.rstrip("/"))
        cache = item.get("cache") or f"tools/advisor/data/ocr/pred_{tag}.npz"
        if not os.path.exists(cache):
            cache = f"tools/advisor/data/ocr/pred_{os.path.basename(sess.rstrip('/'))}.npz"
        recs = predict_session(sess, cache)
        g = load_game(item["paipu"], me)
        decs, snaps, ab = g["decs"], g["snaps"], g["ab"]
        t0, t1 = g["t0"], g["t1"]
        recs = [r for r in recs if t0 <= r["ts"] <= t1]
        gf, gof, gd, god = 0, 0, 0, 0
        t_start = time.time()
        for d in decs:
            if not no_melds(d["state"], me):
                continue
            hand = [canon(t) for t in d["state"]["hand"]]
            if len(hand) not in (13, 14):
                continue
            i = bisect.bisect_left(ab, d["abs_t"]) - 1
            if i < 0:
                continue
            kind = snaps[i]["kind"]
            lab = sorted(hand, key=sort_key) if len(hand) == 13 else (
                sorted(hand, key=sort_key) if kind == "RecordNewRound"
                else sorted(hand[:-1], key=sort_key) + [hand[-1]])
            start = (d["abs_t"] - 4.0) if len(lab) == 14 else snaps[i]["abs_t"]
            if len(lab) == 14:
                start = max(start, snaps[i]["abs_t"])
            end = d["abs_t"] - 0.05
            cand = [r for r in recs if start + 0.20 <= r["ts"] + item["offset"] < end
                    and r["n"] == len(lab)]
            if len(cand) > a.max_per_window:
                idx = np.linspace(0, len(cand) - 1, a.max_per_window).round().astype(int)
                cand = [cand[j] for j in idx]
            if not cand:
                continue
            crops = []
            for r in cand:
                img = load_rgb(os.path.join(sess, "frames", r["name"] + ".jpg"))
                sl = frame_slots(img, len(lab))
                if sl is None:
                    break
                crops.append((r["name"], np.stack([crop(img, s) for s in sl])))
            if len(crops) != len(cand):
                continue
            x = np.stack([c for _, c in crops]).astype(np.float32) / 255.0
            nf = x.shape[0]
            with torch.no_grad():
                xt = x.reshape(-1, 64, 48, 3).transpose(0, 3, 1, 2)
                pr = net(torch.from_numpy(xt).to(dev)).argmax(1).cpu().numpy().reshape(nf, -1)
            hit = 0
            cf = canon if a.canon_pred else (lambda s: s)
            for j in range(len(cand)):
                if Counter(cf(classes[k]) for k in pr[j]) == Counter(lab):
                    hit += 1
            gf += len(cand)
            gof += hit
            gd += 1
            god += int(hit > 0)
        t = time.time() - t_start
        print(f"{tag:12s} frames {gof}/{gf} dec {god}/{gd}  {t:.1f}s", flush=True)
        per_game[tag] = [gf, gof, gd, god]
        tot_f += gf
        ok_f += gof
        tot_d += gd
        ok_d += god
    print(f"TOTAL frames {ok_f}/{tot_f}={ok_f / max(1, tot_f):.4f}  "
          f"decisions {ok_d}/{tot_d}={ok_d / max(1, tot_d):.4f}")
    print(f"model={a.model}")
    if a.out:
        json.dump(dict(model=a.model, frames=[ok_f, tot_f], decisions=[ok_d, tot_d],
                       per_game=per_game), open(a.out, "w"), indent=2)
        print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
