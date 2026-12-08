"""V(s) 引导的 1-ply 搜索。

与 Lookahead 的区别：分叉后推进到"下一次自家决策"，叶子价值不再用
max_a q(s',a)（跨状态不可比），而是用独立训练的 V(s')（预测本局最终
顺位点，[3,1,-1,-3]/3）。终局直接给 uma 值。

代价：每个候选要推进若干步（批量合并推理），比贪心慢 10–30 倍。
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .bind import Decision, mask_view
from .game import Game, RP_ARENA_END

UMA = [3.0, 1.0, -1.0, -3.0]


def uma_of(scores: np.ndarray, seat: int) -> float:
    order = sorted(range(4), key=lambda i: (-int(scores[i]), i))
    return UMA[order.index(seat)] / 3.0


class ValueLookahead:
    def __init__(
        self,
        q_fn: Callable[[List[np.ndarray]], np.ndarray],
        v_fn: Callable[[List[np.ndarray]], np.ndarray],
        max_cands: int = 4,
        max_depth: int = 10,
    ):
        self.q_fn = q_fn
        self.v_fn = v_fn
        self.max_cands = max_cands
        self.max_depth = max_depth

    def choose(
        self,
        game: Game,
        decs: Sequence[Decision],
        seat: int,
        q_root: np.ndarray,
    ) -> Optional[int]:
        ours = next((d for d in decs if d.seat == seat), None)
        if ours is None or not ours.cans.can_discard:
            return None
        mask = mask_view(ours)
        cands = [int(a) for a in np.flatnonzero(mask) if a <= 36]
        if len(cands) <= 1:
            return None
        cands.sort(key=lambda a: float(q_root[a]), reverse=True)
        cands = cands[: self.max_cands]

        active: List[Tuple[int, Game]] = []
        for a in cands:
            cg = game.clone()
            acts = [(seat, a, -1)]
            acts += [(od.seat, 45, -1) for od in decs if od.seat != seat]
            cg.commit(acts)
            active.append((a, cg))

        best_v, best_a = -math.inf, cands[0]
        try:
            for _ in range(self.max_depth):
                if not active:
                    break
                states: List[tuple] = []
                others_batch: List[np.ndarray] = []
                leaf_batch: List[np.ndarray] = []
                for a, cg in active:
                    st, ds = cg.poll()
                    if st == RP_ARENA_END:
                        states.append(("term", None))
                        continue
                    if not ds:
                        states.append(("pass", None))
                        continue
                    my = next(
                        (d for d in ds if d.seat == seat and d.cans.can_discard),
                        None,
                    )
                    if my is not None:
                        leaf_batch.append(cg.obs(my))
                        states.append(("leaf", len(leaf_batch) - 1))
                    else:
                        for d in ds:
                            others_batch.append(cg.obs(d))
                        states.append(("others", ds))

                q = self.q_fn(others_batch) if others_batch else None
                v = self.v_fn(leaf_batch) if leaf_batch else None

                nxt: List[Tuple[int, Game]] = []
                qi = 0
                for (a, cg), (kind, payload) in zip(active, states):
                    if kind == "term":
                        cg.commit([])
                        val = uma_of(cg.scores(), seat)
                        if val > best_v:
                            best_v, best_a = val, a
                        continue
                    if kind == "pass":
                        cg.commit([])
                        nxt.append((a, cg))
                        continue
                    if kind == "leaf":
                        val = float(v[payload])
                        if val > best_v:
                            best_v, best_a = val, a
                        continue
                    ds = payload
                    acts = []
                    for d in ds:
                        m = mask_view(d)
                        acts.append(
                            (d.seat, int(np.argmax(np.where(m, q[qi], -np.inf))), -1)
                        )
                        qi += 1
                    cg.commit(acts)
                    nxt.append((a, cg))
                active = nxt
            return best_a
        finally:
            for _, cg in active:
                cg.close()
