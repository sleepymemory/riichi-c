"""对拍：教师 q vs GRP 势函数 reward（同量纲检查）。"""
import gzip, json, os, sys
import numpy as np, torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "python"))
os.environ.setdefault("MORTAL_SRC", os.path.join(os.path.expanduser("~"), "repo/Mortal/Mortal"))

from mortal_c import MortalC
from train.rl.reward import GRPReward
from train.rl.data_rl import action_of, final_ranks_from_scores, ACTION_EVENTS
from train.distill import load_teacher

VER = 3
logs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build/teacher_self")
names = sorted(n for n in os.listdir(logs) if n.endswith(".json.gz"))[:3]
brain, dqn, _, _ = load_teacher(os.path.join(ROOT, "build/models/mortal_v3.pth"), VER, torch.device("cuda"))
gr = GRPReward()

all_t, all_q = [], []
for n in names:
    path = os.path.join(logs, n)
    rewards = gr.rewards_for_path(path)
    env = MortalC(version=VER)
    players = [env.player(i) for i in range(4)]
    recs = []
    scores = [25000]*4
    ky = -1
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                if '"start_kyoku"' in line:
                    ky += 1
                ev = json.loads(line)
                t = ev.get("type"); actor = ev.get("actor")
                if t in ACTION_EVENTS and actor is not None:
                    a = action_of(ev)
                    if a is not None:
                        obs, mask = players[actor].encode_obs(False)
                        if 0 <= a < 46 and mask[a] and 0 <= ky < len(rewards):
                            recs.append((torch.from_numpy(obs.copy()), torch.from_numpy(mask.copy()),
                                         actor, ky, a))
                env.update_batch(players, line)
                if t in ("hora", "ryukyoku") and ev.get("deltas"):
                    scores = [scores[i] + int(ev["deltas"][i]) for i in range(4)]
    finally:
        env.close()
    if not recs:
        continue
    obs = torch.stack([r[0] for r in recs]).cuda()
    mask = torch.stack([r[1] for r in recs]).cuda()
    with torch.inference_mode():
        q = dqn(brain(obs), mask)
    for i, (o, m, seat, k, a) in enumerate(recs):
        all_t.append(rewards[k][seat])
        all_q.append(float(q[i, a]))
    print(f"{n}: kyoku={len(rewards)} samples={len(recs)}")

t = np.asarray(all_t); q = np.asarray(all_q)
print(f"n={t.size} reward mean={t.mean():.3f} std={t.std():.3f}")
print(f"teacher q mean={q.mean():.3f} std={q.std():.3f}")
print("corr", np.corrcoef(t, q)[0, 1])
A = np.vstack([t, np.ones_like(t)]).T
coef, *_ = np.linalg.lstsq(A, q, rcond=None)
print("q ~ a*reward+b:", coef)
for lo, hi in [(-1, 1), (1, 2), (2, 3)]:
    sel = (t > lo) & (t <= hi)
    if sel.sum() > 20:
        print(f"reward in ({lo},{hi}]: n={sel.sum()} q_mean={q[sel].mean():.2f} q_std={q[sel].std():.2f}")
