"""调试：在真实对局里对比每个候选的判断价值。"""
import sys
sys.path.insert(0, ".")
import numpy as np
import torch

from train.rl.game import Game, RP_ARENA_END
from train.rl.bind import mask_view
from train.rl.policy import load_policy, q_values
from train.rl.search import Lookahead

model, info = load_policy("build/distill_big5/final.pt", "cuda")
version = int(info["version"])


def q_fn(obs_list):
    return q_values(model, np.stack(obs_list).astype(np.float32), "cuda")


g = Game(version)
g.start(555002, 0)
la = Lookahead(q_fn, depth=10, max_cands=6)
step = 0
while step < 40:
    st, decs = g.poll()
    if st == RP_ARENA_END:
        g.commit([])
        continue
    q = q_fn([g.obs(d) for d in decs])
    seat = None
    for i, d in enumerate(decs):
        if d.cans.can_discard and (g.mask(d).sum() > 1):
            seat = d.seat
            qi = i
            break
    if seat is None:
        g.commit([(d.seat, int(np.argmax(np.where(g.mask(d), q[i], -np.inf))), -1)
                  for i, d in enumerate(decs)])
        step += 1
        continue
    d = decs[qi]
    m = mask_view(d)
    cands = [int(a) for a in np.flatnonzero(m) if a <= 36]
    print("step", step, "seat", seat, "cands", cands)
    print("q_root", {a: round(float(q[qi][a]), 3) for a in cands})
    # 手工算每个候选的价值
    base = g.live_scores()
    for a in cands:
        cg = g.clone()
        acts = [(seat, a, -1)] + [(od.seat, 45, -1) for od in decs if od.seat != seat]
        cg.commit(acts)
        val = None
        for _ in range(10):
            st2, ds2 = cg.poll()
            if st2 == RP_ARENA_END:
                cg.commit([])
                val = (cg.scores()[seat] - base[seat]) / 1000.0
                break
            if any(x.seat == seat for x in ds2):
                d2 = next(x for x in ds2 if x.seat == seat)
                row = q_fn([cg.obs(d2)])[0]
                val = float(np.max(np.where(mask_view(d2), row, -np.inf))) + \
                      (cg.live_scores()[seat] - base[seat]) / 1000.0
                break
            cg.commit([(x.seat, int(np.argmax(np.where(mask_view(x), q_fn([cg.obs(x)])[0], -np.inf))), -1) for x in ds2])
        print("  cand", a, "val", None if val is None else round(val, 3))
        cg.close()
    print("  search pick", la.choose(g, decs, seat, q[qi]))
    print("  greedy pick", int(np.argmax(np.where(m, q[qi], -np.inf))))
    break
g.close()
