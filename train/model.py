"""学生模型：把 34 个牌位当 token 的小型 pre-LN Transformer。

设计参考 STS2 的 encoder 风格（pre-LN、LayerScale、GELU），但输入不是词表
embedding，而是每张牌位一行 1012 维的手写特征：

    obs [B, 1012, 34]
      -> transpose -> [B, 34, 1012]
      -> Linear(1012, d) + LayerNorm + 可学习位置嵌入
      -> N x Block(d, heads, ff)   (pre-LN, LayerScale)
      -> mean/max pool -> MLP
      -> dueling: V(1) + A(46) - mean(A)

默认 d=192, layers=6, heads=4, ff=768，约 2.88M 参数，比原版 ResNet-40
（10.8M）小 3.7 倍；单步训练快约 4 倍、推理快约 3 倍。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, layer_scale: float = 1e-4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, ff),
            nn.GELU(),
            nn.Linear(ff, d),
        )
        self.gamma1 = nn.Parameter(torch.full((d,), layer_scale))
        self.gamma2 = nn.Parameter(torch.full((d,), layer_scale))

    def forward(self, x: Tensor) -> Tensor:
        h = self.ln1(x)
        x = x + self.gamma1 * self.attn(h, h, h, need_weights=False)[0]
        x = x + self.gamma2 * self.mlp(self.ln2(x))
        return x


class TransformerQ(nn.Module):
    def __init__(
        self,
        obs_h: int = 1012,
        d: int = 192,
        heads: int = 4,
        layers: int = 6,
        ff: int = 768,
        action_space: int = 46,
        use_aux: bool = True,
    ):
        super().__init__()
        self.obs_h = obs_h
        self.d = d
        self.action_space = action_space
        self.use_aux = use_aux

        self.inp = nn.Linear(obs_h, d)
        self.ln_in = nn.LayerNorm(d)
        self.pos = nn.Parameter(torch.zeros(1, 34, d))
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(d)
        self.pool = nn.Sequential(
            nn.Linear(2 * d, 256),
            nn.GELU(),
        )
        self.v_head = nn.Linear(256, 1)
        self.a_head = nn.Linear(256, action_space)
        self.aux_head = nn.Linear(256, 4) if use_aux else None
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, obs: Tensor, return_aux: bool = False):
        """obs: [B, obs_h, 34] float32 -> q: [B, 46]（未加 mask）。"""
        h = self.encode(obs)
        v = self.v_head(h)
        a = self.a_head(h)
        q = v + a - a.mean(dim=-1, keepdim=True)
        if return_aux:
            aux = self.aux_head(h) if self.aux_head is not None else None
            return q, aux
        return q

    def encode(self, obs: Tensor) -> Tensor:
        x = obs.transpose(1, 2)              # [B, 34, obs_h]
        x = self.ln_in(self.inp(x)) + self.pos
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_out(x)
        h = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)
        return self.pool(h)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ValueNet(nn.Module):
    """和 TransformerQ 同样的 encoder，只输出 V(s)。

    训练目标是「本局最终顺位的期望点」（[3,1,-1,-3]），给搜索当叶子估值。
    与 q 不同，V 是在同一尺度下可直接跨状态比较的。
    """

    def __init__(
        self,
        obs_h: int = 934,
        d: int = 192,
        heads: int = 4,
        layers: int = 6,
        ff: int = 768,
    ):
        super().__init__()
        self.obs_h = obs_h
        self.inp = nn.Linear(obs_h, d)
        self.ln_in = nn.LayerNorm(d)
        self.pos = nn.Parameter(torch.zeros(1, 34, d))
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(d)
        self.pool = nn.Sequential(
            nn.Linear(2 * d, 256),
            nn.GELU(),
        )
        self.v_head = nn.Linear(256, 1)
        self.apply(TransformerQ._init)

    def forward(self, obs: Tensor) -> Tensor:
        x = obs.transpose(1, 2)
        x = self.ln_in(self.inp(x)) + self.pos
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_out(x)
        h = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)
        h = self.pool(h)
        return self.v_head(h).squeeze(-1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    m = TransformerQ()
    x = torch.randn(2, 1012, 34)
    q, aux = m(x, return_aux=True)
    print("params", m.n_params(), "q", tuple(q.shape), "aux", tuple(aux.shape))
    for name, mod in [("d192x6 ff768", m)]:
        pass
