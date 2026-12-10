"""多局并行自对弈环境（Stage 1 PPO 的数据源）。

设计目标：N 局同时跑、每 tick 一次批量前向，避免逐局逐决策调用模型。
每局固定一个"学生座位"（env_idx % 4），其余三家共享当前策略权重（自对弈；
后续再加对手池）。

arena 状态机是事件驱动的：
    poll() -> (status, decs)   status 0=有决策，1=END(需 commit([]))
    commit([(seat, action, kan_tile), ...])

每 tick 对每个 env poll 一次，收集当轮所有座位的决策，一次前向出 q，
采样动作后提交。学生座位的决策进入缓冲区；对手的决策只用于推进。

奖励：GRP 口径的"本局最终点"，在 kyoku 边界（game.kyoku() 变化或 ended）
用 scores 的差值结算；同局内奖励为 0，最后一个学生 transition 拿奖励。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch

from ..model import TransformerQ
from .game import Game

_OBS_W = 34


def policy_q(model: TransformerQ, obs: torch.Tensor, masks: torch.Tensor):
    """返回 (v, q)：q 已加 mask；v 是 v_head 输出。"""
    h = model.encode(obs)
    v = model.v_head(h).squeeze(-1)
    a = model.a_head(h)
    q = v.unsqueeze(-1) + a - a.mean(dim=-1, keepdim=True)
    q = q.masked_fill(~masks, -1e9)
    return v, q


@dataclass
class Transitions:
    obs: np.ndarray            # [N, obs_h, 34] float16
    mask: np.ndarray           # [N, 46] bool
    action: np.ndarray         # [N] int64
    logprob: np.ndarray        # [N] float32
    value: np.ndarray          # [N] float32
    reward: np.ndarray         # [N] float32
    done: np.ndarray           # [N] bool
    episode: np.ndarray        # [N] int64（同一局同一个 id）

    def __len__(self) -> int:
        return int(self.action.shape[0])


@dataclass
class _EnvState:
    game: Game
    seat: int
    ep_id: int
    kyoku: int
    start_scores: np.ndarray
    buf: List[Dict] = field(default_factory=list)
    episodes_done: int = 0


class VecSelfPlay:
    def __init__(self, n_envs: int, model: TransformerQ, version: int = 3,
                 device: torch.device | str = "cuda", seed: int = 0):
        self.n = int(n_envs)
        self.model = model
        self.version = int(version)
        self.device = torch.device(device)
        self.rng = random.Random(seed)
        self.obs_h = model.obs_h
        self._rows: List[Dict] = []
        self.ep_counter = 0
        self.envs: List[_EnvState] = []
        self._new_game_all()

    # ------------------------------------------------------------
    def _new_game(self, i: int, seat: int | None = None) -> _EnvState:
        g = Game(version=self.version, need_obs=True, names=("p0", "p1", "p2", "p3"))
        g.start(self.rng.getrandbits(64), self.rng.getrandbits(64))
        st = _EnvState(
            game=g,
            seat=(i % 4) if seat is None else seat,
            ep_id=self.ep_counter,
            kyoku=g.kyoku(),
            start_scores=g.live_scores(),
        )
        self.ep_counter += 1
        return st

    def _new_game_all(self):
        for e in self.envs:
            e.game.close()
        self.envs = [self._new_game(i) for i in range(self.n)]

    def close(self):
        for e in self.envs:
            e.game.close()
        self.envs = []

    # ------------------------------------------------------------
    def _finish_episode(self, st: _EnvState, scores: np.ndarray):
        if not st.buf:
            return
        r = float((scores.astype(np.int64) - st.start_scores.astype(np.int64))[st.seat]) / 3000.0
        st.buf[-1]["reward"] = r
        st.buf[-1]["done"] = 1.0
        for b in st.buf:
            b["episode"] = st.ep_id
        self._rows.extend(st.buf)
        st.buf = []
        st.episodes_done += 1

    def _check_boundary(self, st: _EnvState):
        """每 tick 之后调用：kyoku 变化或终局则结算。"""
        cur = st.game.kyoku()
        ended = bool(st.game.ended())
        if not ended and cur == st.kyoku:
            return
        scores = st.game.scores() if (ended or cur != st.kyoku) else st.game.live_scores()
        self._finish_episode(st, scores)
        st.start_scores = scores.astype(np.int32)
        st.kyoku = cur

    # ------------------------------------------------------------
    @torch.no_grad()
    def _tick(self) -> int:
        """推进每个 env 一个 tick。返回本 tick 收集的学生 transition 数。"""
        obs_list: List[np.ndarray] = []
        mask_list: List[np.ndarray] = []
        seats: List[int] = []
        env_ids: List[int] = []
        decs_flat: List = []

        for ei, st in enumerate(self.envs):
            status, decs = st.game.poll()
            if status == 1:  # END
                st.game.commit([])
                self._check_boundary(st)
                continue
            oh = st.game.obs_h
            for d in decs:
                if d.kan_obs:
                    o = np.ctypeslib.as_array(d.kan_obs, shape=(oh, _OBS_W)).copy()
                    m = np.ctypeslib.as_array(d.kan_mask, shape=(46,)).copy()
                else:
                    o = np.ctypeslib.as_array(d.obs, shape=(oh, _OBS_W)).copy()
                    m = np.ctypeslib.as_array(d.mask, shape=(46,)).copy()
                obs_list.append(o.astype(np.float16))
                mask_list.append(m)
                seats.append(int(d.seat))
                env_ids.append(ei)
                decs_flat.append(d)

        if not obs_list:
            return 0

        obs_t = torch.from_numpy(np.stack(obs_list)).to(self.device).float()
        mask_t = torch.from_numpy(np.stack(mask_list).astype(bool)).to(self.device)
        v, q = policy_q(self.model, obs_t, mask_t)
        p = torch.softmax(q, dim=-1)
        act = torch.multinomial(p, 1).squeeze(-1)
        logp = torch.log(p.gather(1, act[:, None]).squeeze(1) + 1e-12)
        act_np = act.cpu().numpy()
        logp_np = logp.cpu().numpy()
        v_np = v.cpu().numpy()

        by_env: Dict[int, List[int]] = {}
        for k, ei in enumerate(env_ids):
            by_env.setdefault(ei, []).append(k)

        added = 0
        for ei, ks in by_env.items():
            st = self.envs[ei]
            acts = []
            for k in ks:
                d = decs_flat[k]
                a = int(act_np[k])
                acts.append((d.seat, a, -1))
                if d.seat == st.seat:
                    st.buf.append({
                        "obs": obs_list[k],
                        "mask": mask_list[k],
                        "action": a,
                        "logprob": float(logp_np[k]),
                        "value": float(v_np[k]),
                        "reward": 0.0,
                        "done": 0.0,
                    })
                    added += 1
            st.game.commit(acts)
            self._check_boundary(st)

        for i, st in enumerate(self.envs):
            if st.game.ended():
                st.game.close()
                self.envs[i] = self._new_game(i)
        return added

    # ------------------------------------------------------------
    def collect(self, min_steps: int = 2000, max_ticks: int = 100000) -> Transitions:
        """跑 tick 直到本局缓冲区累计 >= min_steps 条学生 transition。

        返回的 rows 只包含**已结算**的局（done=True），便于 GAE 按局截断；
        未结束局的 buf 留到下次。
        """
        start = len(self._rows)
        steps = sum(len(e.buf) for e in self.envs)
        ticks = 0
        while steps < min_steps and ticks < max_ticks:
            self._tick()
            ticks += 1
            steps = (len(self._rows) - start) + sum(len(e.buf) for e in self.envs)
        rows = self._rows[start:]
        self._rows = []
        # 只保留本次新增；已完成的行清掉，未完成的行留在 buf 里
        return self._pack(rows)

    def _pack(self, rows: List[Dict]) -> Transitions:
        if not rows:
            return Transitions(
                obs=np.zeros((0, self.obs_h, _OBS_W), np.float16),
                mask=np.zeros((0, 46), bool),
                action=np.zeros(0, np.int64), logprob=np.zeros(0, np.float32),
                value=np.zeros(0, np.float32), reward=np.zeros(0, np.float32),
                done=np.zeros(0, bool), episode=np.zeros(0, np.int64),
            )
        return Transitions(
            obs=np.stack([r["obs"] for r in rows]).astype(np.float16),
            mask=np.stack([r["mask"] for r in rows]).astype(bool),
            action=np.array([r["action"] for r in rows], np.int64),
            logprob=np.array([r["logprob"] for r in rows], np.float32),
            value=np.array([r["value"] for r in rows], np.float32),
            reward=np.array([r["reward"] for r in rows], np.float32),
            done=np.array([r["done"] for r in rows], np.float32) > 0.5,
            episode=np.array([r["episode"] for r in rows], np.int64),
        )
