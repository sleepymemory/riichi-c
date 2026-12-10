"""Stage 1：在线自对弈 PPO（带 BC 锚定与 value head）。

策略就是 TransformerQ 的 masked softmax(q)；V 用 v_head。奖励是 GRP 口径的
"本局点数"（千点单位），γ=1，每局（kyoku）一条轨迹。

损失：
  L = -min(ratio*A, clip(ratio,1±c)*A) + vf*w_v*MSE(V, R) - ent*H
      + kl*w_kl*KL(π_θ || π_BC)      （锚定 BC，防跑偏）

用法：
  python3 -m train.rl.ppo --init build/bc_train/cycle-0000.pt \\
      --bc build/bc_train/cycle-0000.pt --envs 32 --steps-per-iter 4096 \\
      --iters 200 --out build/rl_ppo1
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..bc import load_model
from ..model import TransformerQ
from .vec_env import VecSelfPlay, policy_q


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="build/bc_train/cycle-0000.pt")
    p.add_argument("--bc", default=None, help="BC 锚点模型（默认=--init）")
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--steps-per-iter", type=int, default=4096)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--vlr", type=float, default=5e-5, help="v_head 单独的学习率（V 通常学得更慢）")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--ent", type=float, default=0.0)
    p.add_argument("--kl", type=float, default=1.0)
    p.add_argument("--max-grad", type=float, default=1.0)
    p.add_argument("--kl-stop", type=float, default=0.03, help="单批 KL 超过它则提前结束本 iter 的 epoch")
    p.add_argument("--vf-warmup", type=int, default=0, help="前 N 个 iter 只训 V、冻结策略")
    p.add_argument("--freeze-encoder", action="store_true", help="冻结 Transformer 主干，只训 a_head/v_head")
    p.add_argument("--version", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--out", default="build/rl_ppo1")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def advantages(rewards: np.ndarray, values: np.ndarray, episodes: np.ndarray,
               dones: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """每局独立算 return-to-go（reward 只在局末，γ=1 时常数）。"""
    n = len(rewards)
    ret = np.zeros(n, np.float32)
    adv = np.zeros(n, np.float32)
    i = 0
    while i < n:
        j = i + 1
        while j < n and episodes[j] == episodes[i]:
            j += 1
        g = 0.0
        for k in range(j - 1, i - 1, -1):
            g = rewards[k] + gamma * g
            ret[k] = g
            adv[k] = g - values[k]
        i = j
    return ret, adv


def main() -> int:
    a = parse_args()
    device = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    model, ck, cfg = load_model(a.init, device)
    # v_head 在 BC 里只是任意偏移（softmax 平移不变），RL 需要从 0 附近开始学
    with torch.no_grad():
        model.v_head.weight.zero_()
        model.v_head.bias.zero_()
    if a.freeze_encoder:
        for name, prm in model.named_parameters():
            prm.requires_grad_(name.startswith("a_head.") or name.startswith("v_head."))
    model.train()

    bc, _, _ = load_model(a.bc or a.init, device)
    bc.eval()
    for p in bc.parameters():
        p.requires_grad_(False)

    vparams = list(model.v_head.parameters())
    vids = {id(x) for x in vparams}
    others = [x for x in model.parameters() if id(x) not in vids]
    opt = torch.optim.AdamW(
        [{"params": others, "lr": a.lr},
         {"params": vparams, "lr": a.vlr}], weight_decay=0.01)
    env = VecSelfPlay(a.envs, model, version=a.version, device=device, seed=a.seed)

    log_path = os.path.join(a.out, "train.jsonl")
    t0 = time.time()
    total_steps = 0
    best = None

    for it in range(1, a.iters + 1):
        tr = env.collect(min_steps=a.steps_per_iter)
        if len(tr) < 64:
            continue
        ret, adv = advantages(tr.reward, tr.value, tr.episode, tr.done, a.gamma)
        adv_t = torch.from_numpy(adv).to(device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.from_numpy(ret).to(device)

        obs = torch.from_numpy(tr.obs).to(device).float()          # [N,934,34]
        masks = torch.from_numpy(tr.mask).to(device)
        acts = torch.from_numpy(tr.action).to(device)
        old_logp = torch.from_numpy(tr.logprob).to(device)

        n = len(tr)
        idx = np.arange(n)
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "gn": 0.0}
        nb = 0
        stop = False
        for _ep in range(a.epochs):
            if stop:
                break
            np.random.shuffle(idx)
            for s in range(0, n, a.minibatch):
                b = idx[s:s + a.minibatch]
                bi = torch.from_numpy(b).to(device)
                v, q = policy_q(model, obs[bi], masks[bi])
                logp = torch.log_softmax(q, dim=-1)
                lp = logp.gather(1, acts[bi, None]).squeeze(1)
                ratio = torch.exp(lp - old_logp[bi])
                pg = -torch.min(ratio * adv_t[bi],
                                torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv_t[bi]).mean()
                vf = F.mse_loss(v, ret_t[bi])
                ent = -(q.softmax(-1) * logp).sum(-1).mean()

                with torch.no_grad():
                    _, q_bc = policy_q(bc, obs[bi], masks[bi])
                    p_bc = torch.softmax(q_bc, -1)
                kl = (p_bc * (torch.log(p_bc + 1e-8) - logp)).sum(-1).mean()

                if it <= a.vf_warmup:
                    loss = a.vf * vf
                else:
                    loss = pg + a.vf * vf - a.ent * ent + a.kl * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_grad)
                opt.step()
                for k, v_ in (("pg", pg), ("vf", vf), ("ent", ent), ("kl", kl), ("gn", gn)):
                    stats[k] += float(v_.detach())
                nb += 1
                if float(kl.detach()) > a.kl_stop:
                    stop = True
                    break

        total_steps += n
        rec = {k: round(v / max(1, nb), 4) for k, v in stats.items()}
        rec.update({
            "iter": it, "steps": n, "total": total_steps,
            "rew": round(float(tr.reward.mean()), 4),
            "train_deg": round(float((tr.done.sum()) / max(1, len(tr))), 3),
            "sps": round(total_steps / max(1e-9, (time.time() - t0)), 0),
        })
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[ppo] {rec}", flush=True)

        if it % a.save_every == 0 or it == a.iters:
            sd = (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict()
            torch.save({"model": sd, "config": cfg, "version": a.version},
                       os.path.join(a.out, "last.pt"))
            torch.save({"model": sd, "config": cfg, "version": a.version},
                       os.path.join(a.out, f"step-{total_steps:07d}.pt"))

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
