#!/usr/bin/env python3
"""用 riichienv（Rust 规则引擎）跑外部模型：riichippo 2025 / 2026 权重。

模型来自 HF `zangjiucheng/riichippo`（2025-model/model_50.pth），
架构来自 GitHub `zangjiucheng/RiichiEnv-PPO`（ResNet 74x34, 16 blocks, 192 ch, 82 actions）。

用法：
    ~/.venvs/riichienv/bin/python tools/riichienv_runner.py \
        --model build/models/riichippo_2025.pth --games 20 --out build/rh_logs

座位 0 由模型打，1-3 随机；每局结束把 env.mjai_log 写成 JSONL，便于用我们自己的
C 引擎重放同一副牌，比较两家模型在同一状态下的动作选择。
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

RIICHIENV_SRC = os.environ.get(
    "RIICHIENV_SRC", os.path.join(os.path.expanduser("~"), "repo/RiichiEnv-PPO")
)
sys.path.insert(0, os.path.join(RIICHIENV_SRC, "riichienv-ml/src"))

from riichienv_ml.models.actor_critic import ActorCriticNetwork  # noqa: E402
from riichienv import RiichiEnv  # noqa: E402


def load_model(path, device='cpu'):
    model = ActorCriticNetwork(
        in_channels=74, num_actions=82, conv_channels=192,
        num_blocks=16, fc_dim=512, tile_dim=34,
    )
    sd = torch.load(path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval().to(device)
    return model, missing, unexpected


def choose(model, obs, device, sample=False, temperature=1.0):
    feat = np.frombuffer(obs.encode(), dtype=np.float32).reshape(74, 34).copy()
    x = torch.from_numpy(feat).unsqueeze(0).to(device)
    mask = torch.from_numpy(np.frombuffer(obs.mask(), dtype=np.uint8).copy()).bool().to(device)
    with torch.no_grad():
        logits, _ = model(x)
    logits = logits[0].masked_fill(~mask, -1e9)
    if sample:
        probs = torch.softmax(logits / max(temperature, 1e-4), dim=-1)
        return int(torch.multinomial(probs, 1).item())
    return int(torch.argmax(logits).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--games', type=int, default=20)
    ap.add_argument('--out', default='build/rh_logs')
    ap.add_argument('--hero-seat', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--sample', action='store_true')
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--game-mode', type=int, default=2, help='0=一局,1=东风,2=半庄')
    ap.add_argument('--shuffle-seat', action='store_true')
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, missing, unexpected = load_model(args.model, args.device)
    print(f'[model] loaded, missing={len(missing)} unexpected={len(unexpected)}', flush=True)
    if missing:
        print('  missing sample:', missing[:3])
    if unexpected:
        print('  unexpected sample:', unexpected[:3])

    os.makedirs(args.out, exist_ok=True)
    results = []
    t0 = time.time()
    for gi in range(args.games):
        env = RiichiEnv(args.game_mode)
        obs_dict = env.reset()
        decisions = 0
        while not env.done():
            actions = {}
            for pid, obs in obs_dict.items():
                legal = obs.legal_actions()
                if not legal:
                    continue
                if pid == args.hero_seat:
                    idx = choose(model, obs, args.device, args.sample, args.temperature)
                    a = obs.find_action(idx) or legal[0]
                    decisions += 1
                else:
                    a = random.choice(legal)
                actions[pid] = a
            if not actions:
                break
            obs_dict = env.step(actions)

        scores = [int(x) for x in env.scores()]
        ranks = [int(x) for x in env.ranks()]
        hero_rank = ranks[args.hero_seat]
        results.append({'scores': scores, 'ranks': ranks, 'hero_rank': hero_rank,
                        'hero_score': scores[args.hero_seat], 'decisions': decisions})

        log = env.mjai_log
        if log is not None:
            fn = os.path.join(args.out, f'{gi:04d}.jsonl')
            with open(fn, 'w', encoding='utf-8') as f:
                for ev in log:
                    f.write(json.dumps(ev, ensure_ascii=False) + '\n')

        el = time.time() - t0
        avg_rank = sum(r['hero_rank'] for r in results) / len(results)
        avg_score = sum(r['hero_score'] for r in results) / len(results)
        print(f'[game {gi + 1}/{args.games}] rank={hero_rank} score={scores[args.hero_seat]} '
              f'elapsed={el:.1f}s avg_rank={avg_rank:.3f} avg_score={avg_score:.1f}', flush=True)

    summary = {
        'model': args.model,
        'games': len(results),
        'avg_rank': sum(r['hero_rank'] for r in results) / len(results),
        'avg_score': sum(r['hero_score'] for r in results) / len(results),
        'rank_counts': [sum(1 for r in results if r['hero_rank'] == k) for k in (1, 2, 3, 4)],
        'results': results,
    }
    with open(os.path.join(args.out, 'result.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('summary:', {k: summary[k] for k in ('games', 'avg_rank', 'avg_score', 'rank_counts')}, flush=True)


if __name__ == '__main__':
    main()
