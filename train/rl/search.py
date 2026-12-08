"""1-ply lookahead：在决策点把对局分叉，用学生策略把每个候选推进到
下一次自家决策，再用 q 的最大值当价值。

只对「可打牌」的决策做搜索；鸣牌/杠/立直等仍走贪心。搜索用小批量
跨候选合并推理（每个深度一次 forward）。
"""

from __future__ import annotations

import math
import os
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

_DEBUG = bool(os.environ.get("RP_SEARCH_DEBUG"))

from .bind import Decision, mask_view
from .game import Game, RP_ARENA_END


class Lookahead:
    def __init__(
        self,
        q_fn: Callable[[List[np.ndarray]], np.ndarray],
        depth: int = 12,
        max_cands: int = 8,
        terminal_scale: float = 1.0,
        live_score: bool = True,
    ):
        self.q_fn = q_fn
        self.depth = depth
        self.max_cands = max_cands
        self.terminal_scale = terminal_scale
        self.live_score = live_score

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
        # 按当前策略的 q 剪枝，保留最可能的前 K 个候选
        if len(cands) > self.max_cands:
            cands.sort(key=lambda a: float(q_root[a]), reverse=True)
            cands = cands[: self.max_cands]

        # 记录分叉前的实时分数，终局价值用「相对当前」的点数差
        base_scores = game.live_scores()
        clones: List[Tuple[int, Game]] = []
        try:
            for a in cands:
                cg = game.clone()
                acts = [(seat, a, -1)]
                for od in decs:
                    if od.seat == seat:
                        continue
                    # 鸣牌机会一律 pass（搜索只看打牌这一层）
                    acts.append((od.seat, 45, -1))
                cg.commit(acts)
                clones.append((a, cg))

            best_v = -math.inf
            best_a = cands[0]
            active = clones
            for _ in range(self.depth):
                if not active:
                    break
                stages = []
                batch = []
                for a, cg in active:
                    st, ds = cg.poll()
                    if st == RP_ARENA_END:
                        stages.append(("term", cg))
                    elif any(d.seat == seat and d.cans.can_discard for d in ds):
                        stages.append(("ours", ds))
                        for d in ds:
                            if d.seat == seat:
                                batch.append(cg.obs(d))
                    else:
                        stages.append(("others", ds))
                        for d in ds:
                            batch.append(cg.obs(d))
                q = self.q_fn(batch) if batch else None
                qi = 0
                nxt: List[Tuple[int, Game]] = []
                for (a, cg), (kind, payload) in zip(active, stages):
                    if kind == "term":
                        # poll 的 END 可能还没写 final_scores，commit([]) 触发
                        # 幂等的 g_finalize。
                        cg.commit([])
                        sc = cg.scores()
                        v = (float(sc[seat]) - float(base_scores[seat])) / 1000.0
                        if v > best_v:
                            best_v, best_a = v, a
                        continue
                    ds = payload
                    if kind == "ours":
                        d = next(x for x in ds if x.seat == seat and x.cans.can_discard)
                        m = mask_view(d)
                        row = q[qi]
                        qi += 1
                        if _DEBUG:
                            print(f"    [ours] a={a} seats={[x.seat for x in ds]} action_ok={d.cans.can_discard}")
                        v = float(np.max(np.where(m, row, -np.inf)))
                        # q 只覆盖「本局（kyoku）剩余期望点」，跨局时要把
                        # 已经落袋的点数补上，否则和牌/流局结束的局会被低估。
                        if self.live_score:
                            v += (float(cg.live_scores()[seat]) - float(base_scores[seat])) / 1000.0
                        if _DEBUG:
                            print(f"    [ours] a={a} qnext={float(np.max(np.where(m, row, -np.inf))):.3f} v={v:.3f}")
                        if v > best_v:
                            best_v, best_a = v, a
                        continue
                    acts = []
                    for d in ds:
                        m = mask_view(d)
                        row = q[qi]
                        qi += 1
                        acts.append((d.seat, int(np.argmax(np.where(m, row, -np.inf))), -1))
                    cg.commit(acts)
                    nxt.append((a, cg))
                active = nxt
            return best_a
        finally:
            for _, cg in clones:
                cg.close()


def terminal_from_scores(scores: np.ndarray, base: np.ndarray, seat: int) -> float:
    return (float(scores[seat]) - float(base[seat])) / 1000.0


class ScoreLookahead:
    """把每个候选打牌推进到本局（kyoku）结束，用实际点数差当价值。

    注意：C 引擎里牌山是固定的，所以这条 rollout 是「知道牌山」的确定性
    推演，只适合在我们自己的自对弈评测里衡量上限。
    """

    def __init__(self, q_fn, max_cands: int = 3, max_polls: int = 400):
        self.q_fn = q_fn
        self.max_cands = max_cands
        self.max_polls = max_polls

    def choose(self, game, decs, seat, q_root):
        ours = next((d for d in decs if d.seat == seat), None)
        if ours is None or not ours.cans.can_discard:
            return None
        mask = mask_view(ours)
        cands = [int(a) for a in np.flatnonzero(mask) if a <= 36]
        if len(cands) <= 1:
            return None
        cands.sort(key=lambda a: float(q_root[a]), reverse=True)
        cands = cands[: self.max_cands]
        base = game.live_scores().astype(np.float64)
        k0 = game.kyoku()
        best_v, best_a = -math.inf, None
        for a in cands:
            cg = game.clone()
            try:
                acts = [(seat, a, -1)]
                acts += [(od.seat, 45, -1) for od in decs if od.seat != seat]
                cg.commit(acts)
                v = None
                for _ in range(self.max_polls):
                    st, ds = cg.poll()
                    if st == RP_ARENA_END:
                        cg.commit([])
                        v = (cg.scores().astype(np.float64)[seat] - base[seat]) / 1000.0
                        break
                    if cg.kyoku() != k0:
                        v = (cg.live_scores().astype(np.float64)[seat] - base[seat]) / 1000.0
                        break
                    if not ds:
                        cg.commit([])
                        continue
                    q = self.q_fn([cg.obs(d) for d in ds])
                    cg.commit([
                        (d.seat, int(np.argmax(np.where(mask_view(d), q[i], -np.inf))), -1)
                        for i, d in enumerate(ds)
                    ])
                if v is not None and v > best_v:
                    best_v, best_a = v, a
            finally:
                cg.close()
        return best_a
