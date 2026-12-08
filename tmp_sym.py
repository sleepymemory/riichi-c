"""引擎座位对称性测试：随机合法动作，统计四家平均名次。"""
import sys
import numpy as np

sys.path.insert(0, ".")
from train.rl.game import Game, RP_ARENA_END
from train.rl.bind import mask_view

rng = np.random.default_rng(0)
ranks = {s: [] for s in range(4)}
for i in range(120):
    g = Game(3)
    g.start(123000, i)
    try:
        while not g.ended():
            st, decs = g.poll()
            if st == RP_ARENA_END:
                g.commit([])
                continue
            acts = []
            for d in decs:
                m = mask_view(d)
                idx = np.flatnonzero(m)
                acts.append((d.seat, int(rng.choice(idx)), -1))
            g.commit(acts)
        g.commit([])
        sc = g.scores()
        order = sorted(range(4), key=lambda k: (-int(sc[k]), k))
        for s in range(4):
            ranks[s].append(order.index(s))
    finally:
        g.close()

for s in range(4):
    print(s, round(float(np.mean(ranks[s])), 3))
