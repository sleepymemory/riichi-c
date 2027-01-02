"""ConvFormerQ 离线单测（不依赖训练数据 / 不依赖 libriichi）。"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.convformer import (  # noqa: E402
    ACTION_SPACE, NUM_GLOBAL_ACTIONS, NUM_RED_FIVES, RED_BASE_TILES,
    ConvFormerQ, build_convformer, count_parameters,
)


def tiny_model(**kw) -> ConvFormerQ:
    cfg = dict(obs_h=1012, d=32, heads=2, layers=2, ff=64, conv_channels=16,
               layer_scale=1.0, dropout=0.0, use_aux=True)
    cfg.update(kw)
    return build_convformer(cfg)


def make_mask(b: int, n_valid: int = 8) -> torch.Tensor:
    mask = torch.zeros(b, ACTION_SPACE, dtype=torch.bool)
    # 混合普通弃牌 / 赤五 / 全局动作，保证结构化动作头的三段都被覆盖
    slots = [0, 1, 17, 26, 34, 35, 36, 37, 43, 45]
    for s in slots[:n_valid]:
        mask[:, s] = True
    return mask


def test_relation_matrix_and_red_tile_mapping():
    m = tiny_model()
    rel = m.rel_class
    assert rel.shape == (35, 35)
    assert rel[0, 0].item() == 0           # global-global
    assert rel[0, 1].item() == 1           # global-tile
    assert rel[1, 1].item() == 2           # same tile
    assert rel[1, 2].item() == 3           # same suit dist 1
    assert rel[1, 3].item() == 4           # same suit dist 2
    assert rel[1, 5].item() == 5           # same suit far
    assert rel[1, 10].item() == 6          # different suit
    assert rel[28, 29].item() == 7         # honor pair (tiles 27,28 at idx 28,29)
    assert rel[1, 28].item() == 8          # suit-honor
    assert m.red_tile_idx.tolist() == list(RED_BASE_TILES) == [4, 13, 22]


def test_forward_shapes_and_structured_action_head():
    torch.manual_seed(0)
    m = tiny_model().eval()
    b = 3
    obs = torch.randn(b, 1012, 34)
    with torch.no_grad():
        q, aux = m(obs, return_aux=True)
        x = m.encode(obs)
    assert q.shape == (b, ACTION_SPACE) == (b, 46)
    assert aux.shape == (b, 4)
    assert x.shape == (b, 35, m.d)
    assert torch.isfinite(q).all() and torch.isfinite(aux).all()

    # 逐段手工核对 46 槽输出顺序：0..33 弃牌、34..36 赤五、37..45 全局动作
    global_tok, tiles = x[:, 0], x[:, 1:]
    normal = m.discard_head(tiles).squeeze(-1) + m.discard_bias
    red_tiles = tiles[:, m.red_tile_idx]
    red = (red_tiles * m.red_head.unsqueeze(0)).sum(-1) + m.red_bias
    glob = m.global_action_head(global_tok)
    assert glob.shape[-1] == NUM_GLOBAL_ACTIONS == 9
    expect = torch.cat([normal, red, glob], dim=-1)
    assert torch.allclose(q, expect, atol=1e-6)

    # 赤五槽必须由对应花色 5 的 tile token 驱动：翻转 red_head[k] 时，
    # 槽 34+k 的变化量应恰为 -2 * dot(tile_token[5s], red_head[k])，其它槽不变。
    with torch.no_grad():
        for k, tile_id in enumerate(RED_BASE_TILES):
            before = q[:, 34 + k].clone()
            prod = (tiles[:, tile_id] * m.red_head[k]).sum(-1)
            m.red_head[k].mul_(-1.0)
            q2 = m.action_logits(m.encode(obs))
            m.red_head[k].mul_(-1.0)
            assert torch.allclose(q2[:, 34 + k], before - 2.0 * prod, atol=1e-5)
            for j in range(NUM_RED_FIVES):
                if j != k:
                    assert torch.allclose(q[:, 34 + j], q2[:, 34 + j], atol=1e-6)
            for normal_slot in range(34):
                assert torch.allclose(q[:, normal_slot], q2[:, normal_slot], atol=1e-6)
            for global_slot in range(37, ACTION_SPACE):
                assert torch.allclose(q[:, global_slot], q2[:, global_slot], atol=1e-6)


def test_parameter_count_and_layerscale_init():
    m = tiny_model()
    n = sum(p.numel() for p in m.parameters())
    assert m.count_parameters() == n == count_parameters(m) == m.n_params()
    assert n > 0
    # LayerScale 正常初始化（1.0），不是 1e-4
    for blk in m.blocks:
        assert torch.allclose(blk.gamma1, torch.ones_like(blk.gamma1))
        assert torch.allclose(blk.gamma2, torch.ones_like(blk.gamma2))
    # config 可无损重建
    m2 = build_convformer(m.config())
    assert m2.count_parameters() == n
    # 默认配置参数量量级 sanity（约 3.8M，不应是 0 或离谱大）
    big = ConvFormerQ()
    assert 2_000_000 < big.count_parameters() < 8_000_000


def test_default_config_flag_roundtrip():
    m = ConvFormerQ(obs_h=1012, d=64, heads=8, layers=1, ff=128, conv_channels=24)
    x = torch.randn(2, 1012, 34)
    assert m(x).shape == (2, 46)
    assert m.count_parameters() == sum(p.numel() for p in m.parameters())


def test_mask_soft_ce_compatible_and_backward():
    torch.manual_seed(1)
    m = tiny_model()
    b = 4
    obs = torch.randn(b, 1012, 34, requires_grad=True)
    mask = make_mask(b)
    target = torch.rand(b, ACTION_SPACE)
    target = target * mask
    target = target / target.sum(-1, keepdim=True)
    rank = torch.tensor([0, 1, 2, 3])
    weight = torch.tensor([1.0, 0.5, 1.0, 1.0])

    q, aux = m(obs, return_aux=True)
    logp = F.log_softmax(q.masked_fill(~mask, -1e9), dim=-1)
    # 被 mask 的槽概率必须严格为 0，合法槽有限
    assert torch.isfinite(logp).all()
    probs = logp.exp()
    assert torch.allclose(probs[~mask], torch.zeros_like(probs[~mask]), atol=1e-7)
    ce = -(target * logp).sum(-1)
    loss = (ce * weight).sum() / weight.sum() + 0.05 * F.cross_entropy(aux, rank)
    assert torch.isfinite(loss)
    loss.backward()

    grad_names = ["suit_conv.weight", "honor_conv.weight", "tile_emb",
                  "global_obs.weight", "rel_bias", "red_head", "discard_head.weight",
                  "global_action_head.0.weight", "aux_head.weight"]
    named = dict(m.named_parameters())
    for name in grad_names:
        g = named[name].grad
        assert g is not None, f"no grad for {name}"
        assert torch.isfinite(g).all(), f"non-finite grad for {name}"
        assert g.abs().sum() > 0, f"zero grad for {name}"
    assert obs.grad is not None and torch.isfinite(obs.grad).all()
    assert torch.isfinite(named["blocks.0.qkv.weight"].grad).all()


def test_short_synthetic_training_decreases_loss():
    torch.manual_seed(2)
    m = tiny_model()
    b = 8
    obs = torch.randn(b, 1012, 34)
    mask = make_mask(b, n_valid=10)
    # 固定一个合法动作作为 one-hot 软标签，反复拟合同一小批数据
    action = torch.tensor([0, 1, 17, 26, 34, 36, 37, 45])
    target = F.one_hot(action, ACTION_SPACE).float() * mask
    target = target / target.sum(-1, keepdim=True)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=0.0)

    def step_loss() -> float:
        q = m(obs)
        logp = F.log_softmax(q.masked_fill(~mask, -1e9), dim=-1)
        loss = -(target * logp).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        return float(loss.item())

    first = step_loss()
    for _ in range(24):
        last = step_loss()
    assert torch.isfinite(torch.tensor(last))
    assert last < first * 0.9, f"loss did not decrease: {first:.4f} -> {last:.4f}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
