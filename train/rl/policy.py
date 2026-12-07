"""策略封装：加载蒸馏检查点、做带掩码的采样/贪心。

q 的语义：未加 mask 的动作值；所有决策都要求调用方传入 mask。
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def load_policy(path: str, device="cuda", obs_h: Optional[int] = None):
    from ..model import TransformerQ

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "model" not in ck:
        raise SystemExit(f"{path} 不是学生检查点（缺少 'model' 键）")
    cfg = ck.get("config") or {}
    version = int(ck.get("version", 3))
    if obs_h is None:
        obs_h = {1: 938, 2: 942, 3: 934, 4: 1012}[version]
    model = TransformerQ(
        obs_h=obs_h,
        d=int(cfg.get("d", 192)),
        heads=int(cfg.get("heads", 4)),
        layers=int(cfg.get("layers", 6)),
        ff=int(cfg.get("ff", 768)),
    )
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, {"version": version, "obs_h": obs_h, "step": ck.get("step", 0)}


@torch.no_grad()
def q_values(model, obs: np.ndarray, device="cuda") -> np.ndarray:
    t = torch.from_numpy(obs).to(device, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = model(t)
    return q.float().cpu().numpy()


def masked_actions(
    q: np.ndarray,
    mask: np.ndarray,
    temperature: float = 1.0,
    greedy: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """q: [N,46], mask: [N,46] -> actions [N] int64。"""
    rng = np.random.default_rng() if rng is None else rng
    qm = np.where(mask, q / max(temperature, 1e-6), -np.inf)
    if greedy:
        return qm.argmax(-1).astype(np.int64)
    out = np.empty(len(q), dtype=np.int64)
    for i in range(len(q)):
        x = qm[i]
        m = x.max()
        if not np.isfinite(m):
            out[i] = 45  # 全非法：pass（正常不会发生）
            continue
        p = np.exp(x - m)
        p /= p.sum()
        out[i] = int(rng.choice(len(p), p=p))
    return out


def masked_action_probs(q: np.ndarray, mask: np.ndarray) -> np.ndarray:
    qm = np.where(mask, q, -np.inf)
    m = qm.max(-1, keepdims=True)
    p = np.exp(qm - m)
    return p / np.maximum(p.sum(-1, keepdims=True), 1e-30)


def kan_tiles(model, kan_obs: np.ndarray, kan_masks: np.ndarray,
              device="cuda", greedy: bool = False,
              rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """杠视角：在 0..33 的掩码里选一张；返回 tile id（0..33）。"""
    q = q_values(model, kan_obs, device)
    acts = masked_actions(q, kan_masks, temperature=1.0, greedy=greedy, rng=rng)
    return np.minimum(acts, 33)


def softmax_np(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    xm = np.where(mask, x, -np.inf)
    m = xm.max(-1, keepdims=True)
    p = np.exp(xm - m)
    return p / np.maximum(p.sum(-1, keepdims=True), 1e-30)
