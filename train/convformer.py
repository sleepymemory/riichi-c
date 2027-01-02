"""ConvFormerQ：自研的「花色局部卷积 stem + 牌 token 关系偏置注意力 + 结构化动作头」网络。

设计目标（clean-room，参考公开的麻将网络思路，不复用第三方代码）：

    obs [B, 1012, 34]  （行=特征，列=34 牌种）
      ├─ 花色局部卷积 stem
      │    3 门（每门 9 张）共享 Conv2d(kernel=(1,3), padding=(0,1))，只在门内相邻牌种间
      │    卷积，不跨门；字牌（7 张）用 1x1 Conv1d。得到 [B, conv_channels, 34]。
      │    LayerNorm + tile 投影到 d 维 + tile 类型 embedding -> 34 个 tile token。
      ├─ global token：learned CLS + obs 的牌间均值投影 + 卷积特征 mean/max pool 投影。
      └─ L 层 Pre-LN block：
            - 多头自注意力，带「关系类别」加性偏置（同种/同门距离/异门/字牌/global 等），
              每个 head 对每类关系学一个 bias（35x35 的关系类别矩阵由牌种静态决定）。
            - FFN：Linear -> GELU -> Linear。
            - LayerScale 初始化为 1.0（不是 1e-4，避免残差支路起步被压死）。

    结构化动作头（46 槽，与 libriichi / train.bc 的动作空间完全一致）：
      0..33 普通弃牌：34 个 tile token 共享一个标量打分头 + 每个 tile 的 bias；
      34..36 赤五弃牌：取对应花色 5 的 tile token，与赤五专属向量做内积 + bias
                       （34->5m, 35->5p, 36->5s）；
      37..45 全局动作（立直/吃x3/碰/杠/和/九种九牌/pass）：global token 过一个小 MLP。
    输出 [B, 46] 未加 mask 的 logits（接口与 TransformerQ 的 q 等价，训练时外面套
    masked log_softmax + soft-label CE 即可）。

注意：这不是 Mortal 的 Q 网络；值是未校准的 logits，和 TQ 管线一样直接做 softmax。
"""

from __future__ import annotations

import argparse
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 动作空间（与 train/bc.py、libriichi 一致）
# ---------------------------------------------------------------------------
ACTION_SPACE = 46
NUM_TILE_TYPES = 34
NUM_NORMAL_DISCARDS = 34
NUM_RED_FIVES = 3
RED_BASE_TILES = (4, 13, 22)          # 5m, 5p, 5s
FIRST_GLOBAL_ACTION = 37              # 37=立直, 38..40=吃, 41=碰, 42=杠, 43=和, 44=九种九牌, 45=pass
NUM_GLOBAL_ACTIONS = ACTION_SPACE - FIRST_GLOBAL_ACTION   # 9

N_SUITS = 3
SUIT_LEN = 9
N_HONORS = 7
NUM_SUIT_TILES = N_SUITS * SUIT_LEN

# 关系类别（用于关系偏置查找表）
REL_GLOBAL_GLOBAL = 0
REL_GLOBAL_TILE = 1
REL_SAME_TILE = 2
REL_SAME_SUIT_D1 = 3
REL_SAME_SUIT_D2 = 4
REL_SAME_SUIT_FAR = 5
REL_DIFF_SUIT = 6
REL_HONOR_PAIR = 7
REL_SUIT_HONOR = 8
NUM_RELATIONS = 9

DEFAULT_CONFIG = {
    "obs_h": 1012,
    "d": 192,
    "heads": 4,
    "layers": 6,
    "ff": 768,
    "conv_channels": 192,
    "layer_scale": 1.0,
    "dropout": 0.0,
    "use_aux": True,
}


def tile_relation_class(i: int, j: int) -> int:
    """两张牌种（0..33，0..8 万 / 9..17 筒 / 18..26 索 / 27..33 字）的关系类别。"""
    if i == j:
        return REL_SAME_TILE
    si, sj = i < NUM_SUIT_TILES, j < NUM_SUIT_TILES
    if not si and not sj:
        return REL_HONOR_PAIR
    if si != sj:
        return REL_SUIT_HONOR
    a, b = i // SUIT_LEN, j // SUIT_LEN
    if a != b:
        return REL_DIFF_SUIT
    dist = abs(i - j)
    if dist == 1:
        return REL_SAME_SUIT_D1
    if dist == 2:
        return REL_SAME_SUIT_D2
    return REL_SAME_SUIT_FAR


def build_relation_matrix() -> Tensor:
    """[1 + 34, 1 + 34]：index 0 是 global token，1..34 是 tile 0..33。"""
    n = 1 + NUM_TILE_TYPES
    rel = torch.zeros(n, n, dtype=torch.long)
    rel[0, 0] = REL_GLOBAL_GLOBAL
    rel[0, 1:] = REL_GLOBAL_TILE
    rel[1:, 0] = REL_GLOBAL_TILE
    for a in range(NUM_TILE_TYPES):
        for b in range(NUM_TILE_TYPES):
            rel[1 + a, 1 + b] = tile_relation_class(a, b)
    return rel


class ConvFormerBlock(nn.Module):
    """Pre-LN 关系偏置自注意力 + GELU FFN + LayerScale(1.0 初始化)。"""

    def __init__(self, d: int, heads: int, ff: int, layer_scale: float = 1.0,
                 dropout: float = 0.0):
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d={d} 不能被 heads={heads} 整除")
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.dropout = dropout

        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, ff),
            nn.GELU(),
            nn.Linear(ff, d),
        )
        self.gamma1 = nn.Parameter(torch.full((d,), float(layer_scale)))
        self.gamma2 = nn.Parameter(torch.full((d,), float(layer_scale)))

    def forward(self, x: Tensor, rel_bias: Tensor) -> Tensor:
        """x: [B, L, d]；rel_bias: [heads, L, L] 加性关系偏置。"""
        b, l, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(b, l, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
        scores = scores + rel_bias.unsqueeze(0)          # broadcast over batch
        attn = torch.softmax(scores, dim=-1)
        if self.dropout > 0:
            attn = F.dropout(attn, p=self.dropout, training=self.training)
        y = (attn @ v).transpose(1, 2).reshape(b, l, d)
        x = x + self.gamma1 * self.out_proj(y)
        x = x + self.gamma2 * self.mlp(self.ln2(x))
        return x


class ConvFormerQ(nn.Module):
    def __init__(
        self,
        obs_h: int = 1012,
        d: int = 192,
        heads: int = 4,
        layers: int = 6,
        ff: int = 768,
        conv_channels: int = 192,
        layer_scale: float = 1.0,
        dropout: float = 0.0,
        use_aux: bool = True,
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            raise TypeError(f"ConvFormerQ 收到未知参数: {sorted(kwargs)}")
        self.obs_h = int(obs_h)
        self.d = int(d)
        self.heads = int(heads)
        self.layers = int(layers)
        self.ff = int(ff)
        self.conv_channels = int(conv_channels)
        self.layer_scale = float(layer_scale)
        self.dropout = float(dropout)
        self.use_aux = bool(use_aux)
        self.action_space = ACTION_SPACE

        # ---- 花色局部卷积 stem ----
        # obs 的 27 张数牌 reshape 成 [B, obs_h, 3, 9]，conv2d 的 kernel 高=1 保证不跨门。
        self.suit_conv = nn.Conv2d(
            self.obs_h, self.conv_channels, kernel_size=(1, 3),
            padding=(0, 1), bias=True,
        )
        self.honor_conv = nn.Conv1d(self.obs_h, self.conv_channels, kernel_size=1, bias=True)
        self.stem_norm = nn.LayerNorm(self.conv_channels)
        self.tile_proj = nn.Linear(self.conv_channels, self.d)
        self.tile_emb = nn.Parameter(torch.zeros(1, NUM_TILE_TYPES, self.d))
        self.global_emb = nn.Parameter(torch.zeros(1, 1, self.d))
        self.global_obs = nn.Linear(self.obs_h, self.d)
        self.global_conv = nn.Linear(2 * self.conv_channels, self.d)

        # ---- 关系偏置自注意力主体 ----
        self.blocks = nn.ModuleList([
            ConvFormerBlock(self.d, self.heads, self.ff, self.layer_scale, self.dropout)
            for _ in range(self.layers)
        ])
        # 每个 head 对每类关系一个可学习加性 bias
        self.rel_bias = nn.Parameter(torch.zeros(self.heads, NUM_RELATIONS))
        self.register_buffer("rel_class", build_relation_matrix(), persistent=False)

        self.ln_out = nn.LayerNorm(self.d)

        # ---- 结构化动作头 ----
        self.discard_head = nn.Linear(self.d, 1)
        self.discard_bias = nn.Parameter(torch.zeros(NUM_NORMAL_DISCARDS))
        self.red_head = nn.Parameter(torch.zeros(NUM_RED_FIVES, self.d))
        self.red_bias = nn.Parameter(torch.zeros(NUM_RED_FIVES))
        self.register_buffer("red_tile_idx", torch.tensor(RED_BASE_TILES, dtype=torch.long),
                             persistent=False)
        self.global_action_head = nn.Sequential(
            nn.Linear(self.d, self.d),
            nn.GELU(),
            nn.Linear(self.d, NUM_GLOBAL_ACTIONS),
        )
        self.aux_head = nn.Linear(self.d, 4) if self.use_aux else None

        self.apply(self._init)
        # apply 只初始化 Linear/Conv/LayerNorm；下面的 Parameter 单独初始化。
        nn.init.trunc_normal_(self.tile_emb, std=0.02)
        nn.init.trunc_normal_(self.global_emb, std=0.02)
        nn.init.trunc_normal_(self.red_head, std=0.02)
        nn.init.zeros_(self.rel_bias)
        # LayerScale 的 gamma 在 __init__ 里已设为 layer_scale（默认 1.0），不要被覆盖。

    @staticmethod
    def _init(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # -- 前向各段 ---------------------------------------------------------
    def stem(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """返回 (tiles [B,34,d], conv_features [B,C,34])。"""
        b, h, w = obs.shape
        if h != self.obs_h or w != NUM_TILE_TYPES:
            raise ValueError(f"obs 形状应为 [B,{self.obs_h},{NUM_TILE_TYPES}]，得到 {tuple(obs.shape)}")
        suits = obs[:, :, :NUM_SUIT_TILES].reshape(b, h, N_SUITS, SUIT_LEN)
        honors = obs[:, :, NUM_SUIT_TILES:]                 # [B,H,7]
        c_suit = F.gelu(self.suit_conv(suits))              # [B,C,3,9]
        c_honor = F.gelu(self.honor_conv(honors))           # [B,C,7]
        conv = torch.cat([c_suit.flatten(2), c_honor], dim=2)   # [B,C,34]
        conv_t = conv.transpose(1, 2)                       # [B,34,C]
        tiles = self.tile_proj(self.stem_norm(conv_t)) + self.tile_emb
        return tiles, conv

    def encode(self, obs: Tensor) -> Tensor:
        """返回 [B, 1+34, d] token：index 0 = global，1..34 = tile 0..33（已过 ln_out）。"""
        tiles, conv = self.stem(obs)
        mean_obs = obs.mean(dim=2)                          # [B, obs_h]
        pooled = torch.cat([conv.mean(dim=2), conv.amax(dim=2)], dim=1)  # [B, 2C]
        g = (self.global_emb
             + self.global_obs(mean_obs).unsqueeze(1)
             + self.global_conv(pooled).unsqueeze(1))
        x = torch.cat([g, tiles], dim=1)                    # [B,35,d]
        rel_bias = self.rel_bias[:, self.rel_class]         # [heads, 35, 35]
        for blk in self.blocks:
            x = blk(x, rel_bias)
        return self.ln_out(x)

    def action_logits(self, x: Tensor) -> Tensor:
        """把编码后的 token [B,35,d] 映射为 46 槽结构化 logits。"""
        global_tok = x[:, 0]
        tiles = x[:, 1:]
        discard = self.discard_head(tiles).squeeze(-1) + self.discard_bias   # [B,34]
        red_tile = tiles[:, self.red_tile_idx]                              # [B,3,d]
        red = (red_tile * self.red_head.unsqueeze(0)).sum(dim=-1) + self.red_bias
        glob = self.global_action_head(global_tok)
        return torch.cat([discard, red, glob], dim=-1)

    def forward(self, obs: Tensor, return_aux: bool = False):
        """obs: [B, obs_h, 34] float -> q: [B, 46] 未加 mask 的 logits。"""
        x = self.encode(obs)
        q = self.action_logits(x)
        if return_aux:
            aux = self.aux_head(x[:, 0]) if self.aux_head is not None else None
            return q, aux
        return q

    # -- 统计 -------------------------------------------------------------
    def count_parameters(self, trainable_only: bool = True) -> int:
        ps = self.parameters()
        return sum(p.numel() for p in ps if (p.requires_grad or not trainable_only))

    def n_params(self) -> int:
        return self.count_parameters()

    def config(self) -> dict:
        return {
            "obs_h": self.obs_h, "d": self.d, "heads": self.heads,
            "layers": self.layers, "ff": self.ff,
            "conv_channels": self.conv_channels,
            "layer_scale": self.layer_scale, "dropout": self.dropout,
            "use_aux": self.use_aux,
        }


def build_convformer(config: dict | None = None, **overrides) -> ConvFormerQ:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    cfg.update(overrides)
    known = {k: cfg[k] for k in DEFAULT_CONFIG}
    return ConvFormerQ(**known)


def model_config_from_checkpoint(ck: dict) -> dict:
    if ck.get("arch") not in (None, "convformer"):
        raise ValueError(f"checkpoint arch={ck.get('arch')!r} 不是 convformer")
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(ck.get("config", {}))
    return {k: cfg[k] for k in DEFAULT_CONFIG}


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters()
               if (p.requires_grad or not trainable_only))


def main() -> int:
    ap = argparse.ArgumentParser(description="ConvFormerQ 自检/参数量统计")
    ap.add_argument("--obs-h", type=int, default=1012)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--ff", type=int, default=768)
    ap.add_argument("--conv-channels", type=int, default=192)
    ap.add_argument("--layer-scale", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--no-aux", action="store_true")
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()
    cfg = {"obs_h": a.obs_h, "d": a.d, "heads": a.heads, "layers": a.layers,
           "ff": a.ff, "conv_channels": a.conv_channels,
           "layer_scale": a.layer_scale, "dropout": a.dropout,
           "use_aux": not a.no_aux}
    model = build_convformer(cfg)
    x = torch.randn(a.batch, a.obs_h, NUM_TILE_TYPES)
    q, aux = model(x, return_aux=True)
    print(f"cfg={model.config()}")
    print(f"params={count_parameters(model)/1e6:.3f}M q={tuple(q.shape)} "
          f"aux={None if aux is None else tuple(aux.shape)} "
          f"finite={bool(torch.isfinite(q).all())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
