#!/usr/bin/env python3
"""PyTorch/CUDA inference for the Mikiri (MIAI) 4-player mahjong model.

This is a from-scratch reimplementation of the model forward pass described by
``/tmp/mikiri`` (``spec/format_v1.md``, ``src/mikiri/core/runtime.cpp`` and the
WGSL reference kernels).  It loads the ``.safetensors`` package directly and
reproduces the native ``MikiriModelHandle.advance`` / ``advance_batch`` API at
the tensor level (cells + legal mask in, logits/probabilities and optional
outcome decoder outputs out), including the exact BF16 sliding-KV ring:

    ring shape [batch, layers, 2, keys, kv_heads, window-1, head_dim]

Usage::

    from miai_gpu_model import MikiriGpuModel, GpuRing
    model = MikiriGpuModel("build/miai/riichi-4p-2613.safetensors",
                           device="cuda", compute="bf16")
    ring = model.new_ring(batch=4)
    out = model.advance(ring, cells, legal_masks, with_outcome=True)

``cells`` is ``[B, T, 39, 72]`` (or ``[T, 39, 72]`` for B=1) with the same
encoding as the native projector (absent cell = -1).  ``legal_masks`` is
``[B, T, 684]``.  The native CPU projector can stay on the CPU; only the model
forward runs on the GPU.

Three precision modes:
  * ``compute="fp32"``: BF16 weights are upcast to FP32 once, all matmuls and
    attention run in FP32.  Closest to the reference (the reference itself uses
    FP32 compute with BF16 weight values and a BF16 KV ring).
  * ``compute="tf32"``: same FP32 tensors, but cuBLAS/cuDNN TF32 Tensor Cores
    are enabled for the FP32 matmuls (10-bit mantissa).  Middle ground.
  * ``compute="bf16"``: matrix weights stay BF16, activations are cast to BF16
    for linear/attention matmuls (FP32 accumulation on tensor cores), while
    norms, softmax, residuals and all outputs stay FP32.  Fast path.

The KV ring is stored in the model's native precision (BF16 for this package),
so every mode feeds the same rounded keys/values into temporal attention.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

MASKED_LOGIT = -1e30
ENTRY_ALPHA = 0.003


# ---------------------------------------------------------------------------
# safetensors
# ---------------------------------------------------------------------------

_SAFETENSORS_DTYPES = {
    "F64": (np.float64, torch.float64),
    "F32": (np.float32, torch.float32),
    "F16": (np.float16, torch.float16),
    "I64": (np.int64, torch.int64),
    "I32": (np.int32, torch.int32),
    "I16": (np.int16, torch.int16),
    "I8": (np.int8, torch.int8),
    "U8": (np.uint8, torch.uint8),
}


def read_safetensors(path: str, device: str = "cpu"):
    """Minimal safetensors reader (no `safetensors` pip package required).

    BF16 tensors are kept as torch.bfloat16.  Returns ``(tensors, metadata)``.
    """
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
        payload = f.read()
    metadata = header.pop("__metadata__", {})
    tensors: dict[str, torch.Tensor] = {}
    for name, info in header.items():
        dtype = info["dtype"]
        shape = info["shape"]
        begin, end = info["data_offsets"]
        raw = payload[begin:end]
        if dtype == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).copy()
            t = torch.from_numpy(u).view(torch.bfloat16).reshape(shape)
        else:
            if dtype not in _SAFETENSORS_DTYPES:
                raise ValueError(f"unsupported safetensors dtype {dtype} for {name}")
            np_dtype, _ = _SAFETENSORS_DTYPES[dtype]
            arr = np.frombuffer(raw, dtype=np_dtype).copy().reshape(shape)
            t = torch.from_numpy(arr)
        tensors[name] = t.to(device=device)
    return tensors, metadata


# ---------------------------------------------------------------------------
# small math helpers (all FP32 unless noted)
# ---------------------------------------------------------------------------


def inv_freq(dim: int, base: float) -> torch.Tensor:
    """Matches build_inv_freq in runtime.cpp (double pow then float cast)."""
    half = dim // 2
    i = torch.arange(half, dtype=torch.float64)
    v = 1.0 / torch.pow(torch.tensor(float(base), dtype=torch.float64), i / half)
    return v.to(torch.float32)


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def rms_norm_gain(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm(x, eps) * gain


def rotate_half_split(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    a = x[..., :half]
    b = x[..., half:]
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


# ---------------------------------------------------------------------------
# Ring state
# ---------------------------------------------------------------------------


@dataclass
class GpuRing:
    """Sliding KV cache for a batch of independent sessions.

    rings:     [B, L, 2, K, Hkv, cap, d] in ring dtype (BF16)
    positions: [B] int64 absolute frame position since last reset
    """

    rings: torch.Tensor
    positions: torch.Tensor

    @property
    def batch(self) -> int:
        return int(self.positions.shape[0])

    def reset(self, indices: Optional[torch.Tensor] = None) -> None:
        if indices is None:
            self.positions.zero_()
        else:
            self.positions[indices] = 0

    def clone(self) -> "GpuRing":
        return GpuRing(self.rings.clone(), self.positions.clone())


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class MikiriGpuModel:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        compute: str = "bf16",
        ring_dtype: Optional[str] = None,
        allow_tf32: bool = False,
        attn_score_budget: int = 16_000_000,
    ) -> None:
        if compute not in ("fp32", "bf16", "tf32"):
            raise ValueError("compute must be 'fp32', 'tf32' or 'bf16'")
        self.device = torch.device(device)
        self.compute = compute
        self.attn_score_budget = int(attn_score_budget)

        if self.device.type == "cuda":
            tf32 = bool(allow_tf32) or compute == "tf32"
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32

        raw, metadata = read_safetensors(model_path, device="cpu")
        self.raw_tensors = raw
        meta_blob = metadata.get("mikiri")
        if meta_blob is None:
            raise ValueError("safetensors file has no __metadata__.mikiri manifest")
        self.meta: dict[str, Any] = json.loads(meta_blob)
        self.param_count = int(sum(t.numel() for t in raw.values()))

        a = self.meta["actor"]
        o = self.meta.get("outcome", {})
        r = self.meta["riichi"]

        self.width = int(a["width"])
        self.layers = int(a["layers"])
        self.keys = int(a["keys"])
        self.tile_keys = int(a["tile_keys"])
        self.slots = int(a["slots"])
        self.cell_vocab = int(a["cell_vocab"])
        self.tile_families = int(a["tile_families"])
        self.global_actions = int(a["global_actions"])
        self.actions = int(a["actions"])
        self.window = int(a["window"])
        self.temporal_heads = int(a["temporal_heads"])
        self.temporal_kv_heads = int(a["temporal_kv_heads"])
        self.temporal_head_dim = int(a["temporal_head_dim"])
        self.spatial_heads = int(a["spatial_heads"])
        self.spatial_head_dim = int(a["spatial_head_dim"])
        self.rope_base = float(a["rope_base"])
        self.eps = float(a["rms_eps"])
        self.ffn_width = int(a["ffn_width"])
        self.has_outcome = bool(o)
        self.is_bf16 = self.meta.get("matrix_dtype", "bf16") == "bf16"
        self.inv_freq_temporal = inv_freq(self.temporal_head_dim, self.rope_base)
        self.inv_freq_entry = inv_freq(self.width, self.rope_base)
        self.ring_dtype = (
            torch.bfloat16
            if (ring_dtype or ("bf16" if self.is_bf16 else "fp32")) == "bf16"
            else torch.float32
        )
        if not self.is_bf16:
            self.ring_dtype = torch.float32
        self.cap = self.window - 1
        self.streams = self.keys * self.temporal_kv_heads
        self.attn_dtype = torch.bfloat16 if compute == "bf16" else torch.float32

        # Convert matrix weights once.
        self.weights: dict[str, torch.Tensor] = {}
        for name, t in raw.items():
            if t.dtype == torch.bfloat16:
                w = t if compute == "bf16" else t.float()
            elif t.dtype in (torch.float16,):
                w = t.float()
            else:
                w = t
            self.weights[name] = w.to(device=self.device)

        # Entry RoPE cos/sin for actor and outcome embedding tables.
        entry_angle = math.log(ENTRY_ALPHA) * self.inv_freq_entry
        self.entry_cos = torch.cos(entry_angle).to(self.device)
        self.entry_sin = torch.sin(entry_angle).to(self.device)

        if self.has_outcome:
            self.outcome_width = int(o["width"])
            self.outcome_ffn_width = int(o["ffn_width"])
            self.outcome_ffn_kind = str(o.get("ffn_kind", "relu2"))
            self.outcome_qk_norm = bool(o.get("qk_norm", True))
            self.ending_classes = int(o["ending_classes"])
            self.opponents = int(o["opponents"])
            self.tile_danger_classes = int(o["tile_danger_classes"])
            self.value_bins = int(o["value_bins"])
            self.value_support = tuple(float(v) for v in o.get("value_support", [-6.0, 9.0]))
            self.temperature_unit = float(o.get("temperature_unit", 1.0 / 512.0))
            self.opp_tile_heads = self.opponents * self.tile_danger_classes
            self.inv_freq_entry_out = inv_freq(self.outcome_width, self.rope_base)
            out_angle = math.log(ENTRY_ALPHA) * self.inv_freq_entry_out
            self.entry_cos_out = torch.cos(out_angle).to(self.device)
            self.entry_sin_out = torch.sin(out_angle).to(self.device)

        self.physical_tiles = int(r["physical_tiles"])
        self.red_tile_rows = tuple(int(v) for v in r["red_tile_rows"])
        self.outcome_inv_freq_temporal = inv_freq(self.temporal_head_dim, self.rope_base)

        # Zero row for absent cells (-1 -> row 0).  Kept FP32 (embedding tables
        # are FP32 in the package and embeddings run in FP32 in the reference).
        if self.device == torch.device("cpu") or True:
            cell_tbl = self.weights["actor.embed.cell"]
            self.actor_cell_table0 = torch.cat(
                [torch.zeros(1, cell_tbl.shape[1], dtype=cell_tbl.dtype, device=self.device), cell_tbl],
                dim=0,
            )
            self.actor_key_table = self.weights["actor.embed.key"]
            if self.has_outcome:
                octbl = self.weights["outcome.embed.cell"]
                self.outcome_cell_table0 = torch.cat(
                    [torch.zeros(1, octbl.shape[1], dtype=octbl.dtype, device=self.device), octbl],
                    dim=0,
                )
                self.outcome_key_table = self.weights["outcome.embed.key"]

    # -- introspection ------------------------------------------------------

    def describe(self) -> str:
        a = self.meta["actor"]
        o = self.meta.get("outcome", {})
        lines = [
            f"release: {self.meta.get('release')}  schema: {self.meta.get('schema')}  "
            f"matrix_dtype: {self.meta.get('matrix_dtype')}",
            f"params: {self.param_count:,}",
            f"actor: layers={a['layers']} width={a['width']} ffn={a['ffn_width']} "
            f"temporal={a['temporal_heads']}h/{a['temporal_kv_heads']}kv/{a['temporal_head_dim']}d "
            f"spatial={a['spatial_heads']}h/{a['spatial_head_dim']}d window={a['window']}",
            f"vocab: keys={a['keys']} slots={a['slots']} cells={a['cell_vocab']} "
            f"actions={a['actions']} tile_families={a['tile_families']} globals={a['global_actions']}",
        ]
        if o:
            lines.append(
                f"outcome: width={o['width']} ffn={o['ffn_width']} kind={o.get('ffn_kind')} "
                f"value_bins={o['value_bins']} support={o.get('value_support')} "
                f"ending={o['ending_classes']} opponents={o['opponents']} "
                f"tile_danger_classes={o['tile_danger_classes']} qk_norm={o.get('qk_norm')}"
            )
        lines.append(f"ring: cap={self.cap} dtype={self.ring_dtype} streams={self.streams}")
        return "\n".join(lines)

    # -- ring ---------------------------------------------------------------

    def new_ring(self, batch: int = 1, device: Optional[str] = None, dtype=None) -> GpuRing:
        dev = self.device if device is None else torch.device(device)
        dt = self.ring_dtype if dtype is None else dtype
        shape = (batch, self.layers, 2, self.keys, self.temporal_kv_heads, self.cap, self.temporal_head_dim)
        rings = torch.zeros(shape, dtype=dt, device=dev)
        positions = torch.zeros(batch, dtype=torch.int64, device=dev)
        return GpuRing(rings, positions)

    # -- linear / embedding helpers ----------------------------------------

    def _w(self, name: str) -> torch.Tensor:
        return self.weights[name]

    def _mm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self.weights[name]
        if w.dtype == torch.bfloat16:
            return F.linear(x.to(torch.bfloat16), w).float()
        return F.linear(x, w)

    def _embed(
        self,
        cells: torch.Tensor,
        table0: torch.Tensor,
        key_table: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        """cells [B,T,K,S] int64 -> embeddings [B,T,K,width] FP32."""
        B, T, K, S = cells.shape
        ids = cells + 1  # absent -1 -> 0 (zero row)
        flat = ids.reshape(-1)
        rows = B * T * K
        offsets = torch.arange(rows, dtype=torch.int64, device=cells.device) * S
        x = F.embedding_bag(flat, table0, offsets, mode="sum")
        x = x.reshape(B, T, K, width)
        x = x + key_table.unsqueeze(0).unsqueeze(0)
        return rotate_half_split(x, cos, sin)

    # -- attention helpers --------------------------------------------------

    def _temporal_mask(self, positions: torch.Tensor, T: int) -> torch.Tensor:
        """Mask over [ring slots (cap) | new frames (T)] for each frame.

        Ring slots are kept in physical slot order (order does not matter for
        softmax); slot s holds the frame written ``d in [1,cap]`` steps ago where
        d = ((pos - s - 1) mod cap) + 1, and is valid only if d <= valid_length
        and d <= W - t - 1 (the sliding window for query frame t).
        """
        B = positions.shape[0]
        cap = self.cap
        W = self.window
        s = torch.arange(cap, dtype=torch.int64, device=positions.device)
        d = ((positions[:, None] - s[None, :] - 1) % cap) + 1  # [B,cap]
        prev = positions.clamp(max=cap)
        t = torch.arange(T, dtype=torch.int64, device=positions.device)
        limit_t = W - 1 - t  # [T]
        old_valid = d[:, None, :] <= torch.minimum(prev[:, None, None], limit_t[None, :, None])
        # A new key t' is visible from query t when t' <= t and it is still
        # inside the sliding window: t' > t - W.  When T > W the naive
        # t' <= t condition lets frames older than the window leak in.
        new_valid = (t[None, :] <= t[:, None]) & (t[None, :] > (t[:, None] - W))
        new_valid = new_valid[None, :, :].expand(B, T, T)
        return torch.cat((old_valid, new_valid), dim=2)  # [B,T,cap+T]

    def _spatial_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """q,k,v: [B,T,H,K,d] -> [B,T,H,K,d] FP32."""
        scale = 1.0 / math.sqrt(q.shape[-1])
        ad = self.attn_dtype
        qa = q.to(ad)
        ka = k.to(ad)
        va = v.to(ad)
        scores = torch.matmul(qa, ka.transpose(-1, -2)) * scale
        p = torch.softmax(scores.float(), dim=-1).to(ad)
        return torch.matmul(p, va).float()

    def _temporal_attention(
        self,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        old_k: torch.Tensor,
        old_v: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """q [B,T,K,Hq,d] FP32; k_new/v_new [B,T,K,Hkv,d] FP32 (ring-rounded values);
        old_k/old_v [B,K,Hkv,cap,d] ring dtype; mask [B,T,cap+T] bool.
        Returns [B,T,K,Hq,d] FP32.
        """
        B, T, K, Hq, d = q.shape
        Hkv = self.temporal_kv_heads
        group = Hq // Hkv
        cap = self.cap
        S = cap + T
        scale = 1.0 / math.sqrt(d)
        ad = self.attn_dtype

        qv = q.reshape(B, T, K, Hkv, group, d).permute(0, 2, 3, 4, 1, 5)  # [B,K,Hkv,g,T,d]
        qv = qv.to(ad)
        kn = k_new.permute(0, 2, 3, 1, 4).to(ad)  # [B,K,Hkv,T,d]
        vn = v_new.permute(0, 2, 3, 1, 4).to(ad)
        out = torch.empty((B, K, Hkv, group, T, d), dtype=torch.float32, device=q.device)
        m = mask[:, None, None, None, :, :]  # [B,1,1,1,T,S]
        per_key = B * Hkv * group * T * S
        ck = max(1, min(K, self.attn_score_budget // max(per_key, 1)))
        for k0 in range(0, K, ck):
            k1 = min(K, k0 + ck)
            kseq = torch.cat((old_k[:, k0:k1].to(ad), kn[:, k0:k1]), dim=3)
            vseq = torch.cat((old_v[:, k0:k1].to(ad), vn[:, k0:k1]), dim=3)
            scores = torch.einsum("bchgtd,bchsd->bchgts", qv[:, k0:k1], kseq) * scale
            scores = scores.float().masked_fill(~m, float("-inf"))
            p = torch.softmax(scores, dim=-1).to(ad)
            o = torch.einsum("bchgts,bchsd->bchgtd", p, vseq)
            out[:, k0:k1] = o.float()
        out = out.permute(0, 4, 1, 2, 3, 5).reshape(B, T, K, Hq, d)
        return out

    def _ffn(self, x: torch.Tensor, prefix: str, kind: str) -> torch.Tensor:
        h = self._mm(rms_norm(x, self.eps), prefix + ".up.weight")
        if kind == "relu2":
            h = torch.relu(h)
            h = h * h
        elif kind == "swiglu":
            a, b = h.chunk(2, dim=-1)
            h = F.silu(a) * b
        else:
            raise ValueError(f"unsupported ffn_kind {kind!r}")
        return x + self._mm(h, prefix + ".down.weight")

    # -- ring read/write ----------------------------------------------------

    def _old_kv(self, ring: GpuRing, layer: int):
        # rings[:, layer] -> [B,2,K,Hkv,cap,d]
        rl = ring.rings[:, layer]
        return rl[:, 0], rl[:, 1]

    def _write_ring(
        self,
        ring: GpuRing,
        layer: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        base_positions: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        """Write the newest min(T,cap) frames of each batch into the ring.

        k_new/v_new: [B,T,K,Hkv,d] in ring dtype.  base_positions: [B] before the
        chunk.  lengths: [B] number of real frames in the chunk.
        """
        B, T, K, Hkv, d = k_new.shape
        cap = self.cap
        rings = ring.rings
        same = bool(torch.all(lengths == lengths[0]).item())
        if same:
            L = int(lengths[0].item())
            if L <= 0:
                return
            t0 = max(0, L - cap)
            slots = (base_positions[:, None] + torch.arange(t0, L, device=k_new.device)[None, :]) % cap
            # [B,Tk] -> [B,1,1,Tk,1] -> [B,K,Hkv,Tk,d]
            idx = slots[:, None, None, :, None].expand(B, K, Hkv, L - t0, d)
            ksrc = k_new[:, t0:L].permute(0, 2, 3, 1, 4).to(rings.dtype)
            vsrc = v_new[:, t0:L].permute(0, 2, 3, 1, 4).to(rings.dtype)
            rings[:, layer, 0].scatter_(3, idx, ksrc)
            rings[:, layer, 1].scatter_(3, idx, vsrc)
            return
        for b in range(B):
            L = int(lengths[b].item())
            if L <= 0:
                continue
            t0 = max(0, L - cap)
            slots = (int(base_positions[b].item()) + torch.arange(t0, L, device=k_new.device)) % cap
            ksrc = k_new[b, t0:L].permute(1, 2, 0, 3).to(rings.dtype)
            vsrc = v_new[b, t0:L].permute(1, 2, 0, 3).to(rings.dtype)
            rings[b, layer, 0, :, :, slots, :] = ksrc.to(rings.dtype)
            rings[b, layer, 1, :, :, slots, :] = vsrc.to(rings.dtype)

    # -- one forward chunk (no internal frame splitting) --------------------

    def _advance_chunk(
        self,
        ring: GpuRing,
        cells: torch.Tensor,
        legal_mask: torch.Tensor,
        lengths: torch.Tensor,
        with_outcome: bool,
    ) -> dict[str, torch.Tensor]:
        B, T, K, S = cells.shape
        dev = cells.device
        cap = self.cap
        eps = self.eps
        base_positions = ring.positions.clone()

        x = self._embed(
            cells,
            self.actor_cell_table0,
            self.actor_key_table,
            self.entry_cos,
            self.entry_sin,
            self.width,
        )
        if with_outcome:
            if not self.has_outcome:
                raise ValueError("model package has no outcome head")
            xo = self._embed(
                cells,
                self.outcome_cell_table0,
                self.outcome_key_table,
                self.entry_cos_out,
                self.entry_sin_out,
                self.outcome_width,
            )

        # Temporal mask and RoPE tables for this chunk.
        tmask = self._temporal_mask(base_positions, T)  # [B,T,cap+T]
        abs_pos = base_positions[:, None] + torch.arange(T, device=dev)[None, :]  # [B,T]
        angles = abs_pos.to(torch.float32)[:, :, None] * self.inv_freq_temporal.to(dev)[None, None, :]
        cos = torch.cos(angles)[:, :, None, None, :]  # [B,T,1,1,d/2]
        sin = torch.sin(angles)[:, :, None, None, :]

        Hs = self.spatial_heads
        Ht = self.temporal_heads
        Hkv = self.temporal_kv_heads
        ds = self.spatial_head_dim
        dt = self.temporal_head_dim
        Sdim = Hs * ds
        Qdim = Ht * dt
        Kdim = Hkv * dt

        for l in range(self.layers):
            pfx = f"actor.blocks.{l}"

            # ---- pre_spatial attention ----
            qkv = self._mm(rms_norm(x, eps), pfx + ".pre_spatial.qkv.weight")
            q = qkv[..., :Sdim].reshape(B, T, K, Hs, ds)
            k = qkv[..., Sdim:2 * Sdim].reshape(B, T, K, Hs, ds)
            v = qkv[..., 2 * Sdim:].reshape(B, T, K, Hs, ds)
            q = rms_norm_gain(q, self._w(pfx + ".pre_spatial.q_norm"), eps)
            k = rms_norm_gain(k, self._w(pfx + ".pre_spatial.k_norm"), eps)
            qt = q.permute(0, 1, 3, 2, 4)  # [B,T,Hs,K,d]
            kt = k.permute(0, 1, 3, 2, 4)
            vt = v.permute(0, 1, 3, 2, 4)
            o = self._spatial_attention(qt, kt, vt).permute(0, 1, 3, 2, 4).reshape(B, T, K, Sdim)
            x = x + self._mm(o, pfx + ".pre_spatial.output.weight")

            # ---- pre_ffn ----
            x = self._ffn(x, pfx + ".pre_ffn", "relu2")

            # ---- temporal GQA ----
            qkv = self._mm(rms_norm(x, eps), pfx + ".temporal.qkv.weight")
            tq = qkv[..., :Qdim].reshape(B, T, K, Ht, dt)
            tk = qkv[..., Qdim:Qdim + Kdim].reshape(B, T, K, Hkv, dt)
            tv = qkv[..., Qdim + Kdim:].reshape(B, T, K, Hkv, dt)
            tq = rms_norm_gain(tq, self._w(pfx + ".temporal.q_norm"), eps)
            tk = rms_norm_gain(tk, self._w(pfx + ".temporal.k_norm"), eps)
            tq = rotate_half_split(tq, cos, sin)
            tk = rotate_half_split(tk, cos, sin)
            # Ring precision: round new K and V to the ring dtype (BF16 RNE).
            tk_r = tk.to(self.ring_dtype).float()
            tv_r = tv.to(self.ring_dtype).float()
            old_k, old_v = self._old_kv(ring, l)
            attn = self._temporal_attention(tq, tk_r, tv_r, old_k, old_v, tmask)
            x = x + self._mm(attn.reshape(B, T, K, Qdim), pfx + ".temporal.output.weight")

            # ---- mid_ffn ----
            x = self._ffn(x, pfx + ".mid_ffn", "relu2")

            # ---- post_spatial attention (tap K/V for the outcome decoder) ----
            qkv = self._mm(rms_norm(x, eps), pfx + ".post_spatial.qkv.weight")
            q = qkv[..., :Sdim].reshape(B, T, K, Hs, ds)
            k = qkv[..., Sdim:2 * Sdim].reshape(B, T, K, Hs, ds)
            v = qkv[..., 2 * Sdim:].reshape(B, T, K, Hs, ds)
            q = rms_norm_gain(q, self._w(pfx + ".post_spatial.q_norm"), eps)
            k = rms_norm_gain(k, self._w(pfx + ".post_spatial.k_norm"), eps)
            tap_k = k  # normalized K [B,T,K,Hs,d]
            tap_v = v  # raw V [B,T,K,Hs,d]
            qt = q.permute(0, 1, 3, 2, 4)
            kt = k.permute(0, 1, 3, 2, 4)
            vt = v.permute(0, 1, 3, 2, 4)
            o = self._spatial_attention(qt, kt, vt).permute(0, 1, 3, 2, 4).reshape(B, T, K, Sdim)
            x = x + self._mm(o, pfx + ".post_spatial.output.weight")

            # ---- post_ffn ----
            x = self._ffn(x, pfx + ".post_ffn", "relu2")

            # ---- outcome decoder layer (uses this layer's actor taps) ----
            if with_outcome:
                opfx = f"outcome.blocks.{l}"
                # temporal cross-attention
                oq = self._mm(rms_norm(xo, eps), opfx + ".temporal.query.weight")
                oq = oq.reshape(B, T, K, Ht, dt)
                if self.outcome_qk_norm:
                    oq = rms_norm_gain(oq, self._w(opfx + ".temporal.q_norm"), eps)
                oq = rotate_half_split(oq, cos, sin)
                # Keys/values are the actor temporal taps (already ring-rounded)
                # and the previous ring entries of this layer.
                oattn = self._temporal_attention(oq, tk_r, tv_r, old_k, old_v, tmask)
                xo = xo + self._mm(oattn.reshape(B, T, K, Qdim), opfx + ".temporal.output.weight")
                # spatial cross-attention
                oq = self._mm(rms_norm(xo, eps), opfx + ".spatial.query.weight")
                oq = oq.reshape(B, T, K, Hs, ds)
                if self.outcome_qk_norm:
                    oq = rms_norm_gain(oq, self._w(opfx + ".spatial.q_norm"), eps)
                oqt = oq.permute(0, 1, 3, 2, 4)
                kt = tap_k.permute(0, 1, 3, 2, 4)
                vt = tap_v.permute(0, 1, 3, 2, 4)
                o = self._spatial_attention(oqt, kt, vt).permute(0, 1, 3, 2, 4).reshape(B, T, K, Sdim)
                xo = xo + self._mm(o, opfx + ".spatial.output.weight")
                xo = self._ffn(xo, opfx + ".ffn", self.outcome_ffn_kind)

            # ---- commit this layer's fresh KV to the ring ----
            self._write_ring(ring, l, tk_r, tv_r, base_positions, lengths)

        # ---- actor readout ----
        y = rms_norm(x, eps) * self._w("actor.output_norm")
        tile_logits = self._mm(y[:, :, : self.tile_keys], "actor.readout.tile.weight")
        tile_logits = tile_logits + self._w("actor.readout.tile.bias")
        global_logits = self._mm(y[:, :, self.keys - 1], "actor.readout.global.weight")
        global_logits = global_logits + self._w("actor.readout.global.bias")
        logits = torch.cat(
            (tile_logits.reshape(B, T, self.tile_keys * self.tile_families), global_logits), dim=-1
        )
        logits = logits.masked_fill(~legal_mask, MASKED_LOGIT)
        probs = torch.softmax(logits, dim=-1)
        probs = probs.nan_to_num(0.0) * legal_mask.to(probs.dtype)

        out: dict[str, torch.Tensor] = {"logits": logits, "probabilities": probs}

        if with_outcome:
            yo = rms_norm(xo, eps) * self._w("outcome.output_norm")
            state = yo[:, :, self.keys - 1]  # [B,T,256]
            # value distribution
            vlog = self._mm(state, "outcome.value.weight") + self._w("outcome.value.bias")
            out["outcome_value_probs"] = torch.softmax(vlog, dim=-1)
            # temperature
            tlog = self._mm(state, "outcome.temperature.weight") + self._w("outcome.temperature.bias")
            out["outcome_temperature"] = self.temperature_unit * torch.exp(tlog.squeeze(-1))
            # per-ending-class action distribution
            tile_act = self._mm(yo[:, :, : self.tile_keys], "outcome.readout.tile.weight")
            tile_act = tile_act + self._w("outcome.readout.tile.bias")
            tile_act = tile_act.reshape(
                B, T, self.tile_keys * self.tile_families, self.ending_classes
            )
            glob_act = self._mm(state, "outcome.readout.global.weight")
            glob_act = glob_act + self._w("outcome.readout.global.bias")
            glob_act = glob_act.reshape(B, T, self.global_actions, self.ending_classes)
            act_logits = torch.cat((tile_act, glob_act), dim=2)  # [B,T,684,32]
            act_logits = act_logits.masked_fill(~legal_mask.unsqueeze(-1), MASKED_LOGIT)
            aprobs = torch.softmax(act_logits, dim=-1)
            aprobs = aprobs.nan_to_num(0.0) * legal_mask.unsqueeze(-1).to(aprobs.dtype)
            out["outcome_action_probs"] = aprobs
            # tile danger: 37 physical tiles x opponents x classes
            danger = self._mm(yo[:, :, : self.tile_keys], "outcome.tile_danger.weight")
            danger = danger + self._w("outcome.tile_danger.bias")  # [B,T,34,42]
            d = danger.reshape(
                B, T, self.tile_keys, 2, self.opp_tile_heads
            )  # col block 0: normal, 1: red-tile rows
            normal = d[:, :, :, 0, :]  # [B,T,34,21]
            red = d[:, :, list(self.red_tile_rows), 1, :]  # [B,T,3,21]
            phys = torch.cat((normal, red), dim=2)  # [B,T,37,21]
            phys = phys.reshape(
                B, T, self.physical_tiles, self.opponents, self.tile_danger_classes
            )
            out["outcome_tile_danger"] = torch.softmax(phys, dim=-1)

        return out

    # -- public advance -----------------------------------------------------

    def advance(
        self,
        ring: GpuRing,
        cells,
        legal_masks,
        *,
        with_outcome: bool = False,
        lengths=None,
        max_batch_frames: int = 512,
        return_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Advance sessions by T frames and return outputs.

        cells: [B,T,K,S] int (list/ndarray/tensor), or [T,K,S] for B=1.
        legal_masks: [B,T,A] bool/uint8, or [T,A] for B=1.
        lengths: optional [B] real frames per sample (padding at the tail).  Only
            real frames are written to the ring and advance positions; padded
            queries are still computed and returned but masked/ignored by caller.
        max_batch_frames: cap on B*T per internal chunk (bounds activation
            memory; a long sequence is processed as sequential ring chunks).
        """
        if not torch.is_tensor(cells):
            cells = torch.as_tensor(np.asarray(cells), dtype=torch.int64)
        else:
            cells = cells.to(torch.int64)
        if not torch.is_tensor(legal_masks):
            legal_masks = torch.as_tensor(np.asarray(legal_masks))
        legal_masks = legal_masks.to(device=cells.device, dtype=torch.bool)
        if cells.ndim == 3:
            cells = cells.unsqueeze(0)
            legal_masks = legal_masks.unsqueeze(0)
        if cells.ndim != 4:
            raise ValueError(f"cells must be [B,T,K,S], got {tuple(cells.shape)}")
        B, T, K, S = cells.shape
        if B != ring.batch:
            raise ValueError(f"ring batch {ring.batch} != cells batch {B}")
        if K != self.keys or S != self.slots:
            raise ValueError(f"expected cells [...,{self.keys},{self.slots}], got {K},{S}")
        if cells.shape[0] != legal_masks.shape[0] or T != legal_masks.shape[1]:
            raise ValueError("legal_masks shape mismatch")
        dev = ring.rings.device
        cells = cells.to(dev)
        legal_masks = legal_masks.to(dev)
        if lengths is None:
            lengths = torch.full((B,), T, dtype=torch.int64, device=dev)
        else:
            lengths = torch.as_tensor(lengths, dtype=torch.int64, device=dev).reshape(B)

        # Move requested frames in chunks of <= max_batch_frames.
        chunk_T = max(1, min(T, max(1, int(max_batch_frames) // max(B, 1))))
        results: list[dict[str, torch.Tensor]] = []
        for t0 in range(0, T, chunk_T):
            t1 = min(T, t0 + chunk_T)
            local_len = torch.clamp(lengths - t0, min=0, max=t1 - t0)
            out = self._advance_chunk(ring, cells[:, t0:t1], legal_masks[:, t0:t1], local_len, with_outcome)
            ring.positions += local_len
            results.append(out)
        if len(results) == 1:
            out = results[0]
        else:
            out = {
                key: torch.cat([r[key] for r in results], dim=1) for key in results[0].keys()
            }
        if not return_logits:
            out.pop("logits", None)
        return out

    # convenience alias
    advance_batch = advance


def load_model(model_path: str, device: str = "cuda", compute: str = "bf16", **kwargs) -> MikiriGpuModel:
    return MikiriGpuModel(model_path, device=device, compute=compute, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mikiri GPU model info")
    ap.add_argument("--model", default=os.path.join("build", "miai", "riichi-4p-2613.safetensors"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute", default="bf16", choices=["bf16", "tf32", "fp32"])
    ap.add_argument("--info", action="store_true", help="print architecture and param count")
    args = ap.parse_args()

    print(f"torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device: {torch.cuda.get_device_name(0)}  "
              f"cc: {torch.cuda.get_device_capability(0)}  "
              f"torch cuda: {torch.version.cuda}")
    model = load_model(args.model, device=args.device, compute=args.compute)
    print(model.describe())
    if args.info:
        # show tensor grouping summary
        groups: dict[str, int] = {}
        for name, t in model.raw_tensors.items():
            key = name.rsplit(".", 2)[0] if ".blocks." in name else name.rsplit(".", 1)[0]
            groups[key] = groups.get(key, 0) + t.numel()
        print("param groups:")
        for k in sorted(groups):
            print(f"  {groups[k]:>10,}  {k}")


if __name__ == "__main__":
    main()
