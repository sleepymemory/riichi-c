"""回放 mjai 日志，产出 RL 训练样本（obs, mask, action, reward, rank）。

和 `train/data.py`（蒸馏用）的区别：
- 这里只要**事件 actor 的那一个动作**，不需要对 4 个座位都编码；
- reward 默认来自 GRP 势函数（和教师 q 同量纲），也可用 `--reward points`
  退回原始点数/1000；GRP 由 `train/rl/reward.py` 按局前缀复算；
- rank 来自整局结束后的累计得分；
- 杠（ankan/kakan）暂时记成动作 42（“杠”），不训练选哪张杠牌——
  C 侧 `rp_action_to_event` 在没有 kan_tile 时会退回候选里的第一张。

日志里没有“pass”事件，所以 by-pass 的决策无法从这里恢复；这是刻意的：
RL 第一阶段只学“有事件发生”的动作，pass 由 mask 里的 45 在推理时保留。
"""

from __future__ import annotations

import gzip
import json
import os
import random
import sys
import time
from typing import Iterator, List, Optional, Sequence

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.join(_ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "python"))

from mortal_c import MortalC  # noqa: E402

OBS_H = {1: 938, 2: 942, 3: 934, 4: 1012}
HONORS = "ESWNPFC"
ACTION_EVENTS = {
    "dahai", "reach", "chi", "pon", "daiminkan",
    "ankan", "kakan", "hora", "ryukyoku",
}


def tile_from_str(s: str) -> int:
    if s in HONORS:
        return 27 + HONORS.index(s)
    if s.endswith("r"):
        suit = s[1]
        return 34 + {"m": 0, "p": 1, "s": 2}[suit]
    num = int(s[0])
    suit = s[1]
    if suit == "z":
        return 27 + num - 1
    return {"m": 0, "p": 9, "s": 18}[suit] + num - 1


def action_of(ev: dict) -> Optional[int]:
    t = ev.get("type")
    if t == "dahai":
        return tile_from_str(ev["pai"])
    if t == "reach":
        return 37
    if t == "chi":
        pai = tile_from_str(ev["pai"])
        cons = sorted(tile_from_str(x) for x in ev["consumed"])
        if pai < cons[0]:
            return 38
        if pai > cons[-1]:
            return 40
        return 39
    if t == "pon":
        return 41
    if t == "daiminkan":
        return 42
    if t in ("ankan", "kakan"):
        return 42
    if t == "hora":
        return 43
    if t == "ryukyoku":
        return 44
    return None


def final_ranks_from_scores(scores: Sequence[int]) -> List[int]:
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    ranks = [0, 0, 0, 0]
    for r, seat in enumerate(order):
        ranks[seat] = r
    return ranks


def _replay_file(path: str, version: int, env: MortalC, reward_scale: float = 1000.0,
                 limit: int = 0, grp=None) -> List[dict]:
    """完整回放一个文件，返回样本列表（rank 已填）。

    grp 不为 None 时用 GRP 势函数 reward（每局每位一个值），否则用点数/1000。
    """
    players = [env.player(i) for i in range(4)]
    samples: List[dict] = []
    kyoku_rewards = grp.rewards_for_path(path) if grp is not None else None
    try:
        scores = [0, 0, 0, 0]
        cur_delta = [0, 0, 0, 0]
        pending: List[dict] = []
        ky = -1
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('{"type":"start_game"') or line.startswith('{"type":"end_game"'):
                    continue
                ev = json.loads(line)
                t = ev.get("type")
                actor = ev.get("actor")
                if t == "start_kyoku":
                    ky += 1
                if t in ACTION_EVENTS and actor is not None:
                    a = action_of(ev)
                    if a is not None:
                        obs, mask = players[actor].encode_obs(False)
                        if 0 <= a < 46 and mask[a]:
                            pending.append({
                                "obs": obs,
                                "mask": mask,
                                "action": a,
                                "seat": actor,
                                "ky": ky,
                            })
                env.update_batch(players, line)
                if t in ("hora", "ryukyoku") and ev.get("deltas"):
                    for i in range(4):
                        cur_delta[i] += int(ev["deltas"][i])
                elif t == "end_kyoku":
                    for s in pending:
                        k = s.pop("ky")
                        if kyoku_rewards is not None and 0 <= k < len(kyoku_rewards):
                            s["reward"] = float(kyoku_rewards[k][s["seat"]])
                        else:
                            s["reward"] = cur_delta[s["seat"]] / reward_scale
                    scores = [scores[i] + cur_delta[i] for i in range(4)]
                    samples.extend(pending)
                    pending = []
                    cur_delta = [0, 0, 0, 0]
                if limit and len(samples) + len(pending) >= limit:
                    break
        if pending:  # 没有 end_kyoku 的截断局
            for s in pending:
                k = s.pop("ky")
                if kyoku_rewards is not None and 0 <= k < len(kyoku_rewards):
                    s["reward"] = float(kyoku_rewards[k][s["seat"]])
                else:
                    s["reward"] = 0.0
            samples.extend(pending)
        ranks = final_ranks_from_scores(scores)
        for s in samples:
            s["rank"] = ranks[s["seat"]]
        return samples
    finally:
        for p in players:
            p.close()


def list_logs(logs: str) -> List[str]:
    names = sorted(n for n in os.listdir(logs) if n.endswith(".json.gz"))
    return [os.path.join(logs, n) for n in names]


from torch.utils.data import IterableDataset, get_worker_info  # noqa: E402


class ReplayRLDataset(IterableDataset):
    """按文件流式回放；worker 按文件取模分片。"""

    def __init__(self, paths: Sequence[str], version: int = 3,
                 reward_scale: float = 1000.0, buffer: int = 256,
                 seed: int = 0, limit_games: int = 0,
                 reward_mode: str = "grp", grp_path: Optional[str] = None):
        self.paths = list(paths)
        self.version = version
        self.reward_scale = reward_scale
        self.buffer = max(1, buffer)
        self.seed = seed
        self.limit_games = limit_games
        self.reward_mode = reward_mode
        self.grp_path = grp_path
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def samples_per_file(self) -> int:
        return 560

    def __iter__(self):
        import torch

        wi = get_worker_info()
        wid = wi.id if wi else 0
        nw = wi.num_workers if wi else 1
        paths = self.paths[wid::nw]
        rng = random.Random(self.seed + self.epoch * 100003 + wid)
        order = list(paths)
        rng.shuffle(order)
        env = MortalC(version=self.version)
        grp = None
        if self.reward_mode == "grp":
            from train.rl.reward import GRPReward

            grp = GRPReward(self.grp_path) if self.grp_path else GRPReward()
        buf: List[dict] = []
        try:
            for pi, path in enumerate(order):
                if self.limit_games and pi >= self.limit_games:
                    break
                try:
                    samples = _replay_file(path, self.version, env,
                                           reward_scale=self.reward_scale, grp=grp)
                except Exception as exc:  # 单个坏日志不拖死整个 loader
                    print(f"[data_rl] skip {os.path.basename(path)}: {exc}", file=sys.stderr)
                    continue
                rng.shuffle(samples)
                buf.extend(samples)
                while len(buf) >= self.buffer:
                    take = buf[: self.buffer]
                    del buf[: self.buffer]
                    for s in take:
                        yield {
                            "obs": torch.from_numpy(s["obs"]),
                            "mask": torch.from_numpy(s["mask"]),
                            "action": torch.tensor(s["action"], dtype=torch.long),
                            "reward": torch.tensor(s["reward"], dtype=torch.float32),
                            "rank": torch.tensor(s["rank"], dtype=torch.long),
                        }
            for s in buf:
                yield {
                    "obs": torch.from_numpy(s["obs"]),
                    "mask": torch.from_numpy(s["mask"]),
                    "action": torch.tensor(s["action"], dtype=torch.long),
                    "reward": torch.tensor(s["reward"], dtype=torch.float32),
                    "rank": torch.tensor(s["rank"], dtype=torch.long),
                }
        finally:
            env.close()


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--games", type=int, default=4, help="probe 取前 N 局")
    ap.add_argument("--reward", choices=["grp", "points"], default="grp")
    args = ap.parse_args()

    paths = list_logs(args.logs)[: args.games]
    env = MortalC(version=args.version)
    grp = None
    if args.reward == "grp":
        from train.rl.reward import GRPReward

        grp = GRPReward()
    t0 = time.time()
    total = 0
    counts = {}
    rewards = []
    try:
        for p in paths:
            ss = _replay_file(p, args.version, env, grp=grp)
            total += len(ss)
            for s in ss:
                counts[s["action"]] = counts.get(s["action"], 0) + 1
                rewards.append(s["reward"])
    finally:
        env.close()
    el = time.time() - t0
    print(f"files={len(paths)} samples={total} ({total/el:.0f}/s) time={el:.2f}s")
    print("action histogram:", dict(sorted(counts.items())))
    if rewards:
        r = np.asarray(rewards)
        print(f"reward mean={r.mean():.3f} std={r.std():.3f} min={r.min():.2f} max={r.max():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
