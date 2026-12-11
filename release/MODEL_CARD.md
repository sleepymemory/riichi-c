# Model card — riichi-c trained networks

Two networks are shipped for local testing. Both are plain ONNX graphs (opset 17,
dynamically batched) and run with ONNX Runtime 1.20 CPU or CUDA.

## Files

| file | obs | params | size | training |
|---|---|---|---|---|
| `riichi_bc_weighted_v3.onnx` | 934 × 34 (v3) | 9.44 M | 37 MB | from-scratch BC on 375,509 Tenhou houou games (2024–2026), rank-weighted labels |
| `riichi_dagger_v4.onnx` | 1012 × 34 (v4) | 9.46 M | 37 MB | DAgger distillation from Mortal + SP features |

SHA-256 in `SHA256SUMS`.

## Architecture

```
obs [B, rows, 34]
  → Linear(34 → 288)  + tile-type embedding (34 types) + row embedding (1012/934)
  → 9 × pre-LN Transformer block (d=288, 4 heads, FF 1152, GELU)
  → masked mean + max pool (288×2)
  → Linear(576 → 512) → GELU → LayerNorm
  ├─ value head:  Linear(512 → 1)
  └─ action head: Linear(512 → 46)
```

No BatchNorm, no recurrent state, fully stateless per decision — safe for batched inference.

## Input contract

- `obs`: `float32[B, rows, 34]`, row-major, values normalised as in Mortal v3/v4
  (see `docs/ARCHITECTURE.md`, section “观测布局”).
- Output: `float32[B, 46]` q-values (unnormalised, roughly in [-15, +5]).
- **Always** apply the 46-dim legal mask: set illegal entries to `-inf` (or subtract a
  large constant) before argmax. The mask comes from `rp_ps_encode_obs(..., mask)`.
- Actions that need a tile target (`42` kan, `38–40` chi, `41` pon): the engine reports the
  candidate tile set via `rp_cans.target`.

## Action ids

| id | meaning |
|---|---|
| 0–36 | discard (tile type; aka fives have their own ids 34–36 in the encoder) |
| 37 | riichi |
| 38–40 | chi (three consumption patterns) |
| 41 | pon |
| 42 | kan (daiminkan / ankan / kakan; engine disambiguates) |
| 43 | agari (ron / tsumo) |
| 44 | ryukyoku (nine terminals, etc.) |
| 45 | pass |

## Evaluation

- 1v3 vs Mortal v3 teacher, 4000 games, seat-cycled, 8 processes:
  `riichi_bc_weighted_v3` → **avg rank 2.500** (SE 0.018); teacher's own expectation is 2.500.
  Baseline (unweighted CE) is 2.529.
- Heterogeneous 4-engine table (200 games): v4 network 2.075–2.125, Mortal 20240308 2.12–2.18.

## Limitations

- Trained only on Tenhou **houou** (7-dan+) 2024–2026 logs; no Majsoul data.
- v4 network requires SP (single-player) expected-value tables at inference — the C library
  computes them (`src/sp.c`, `data/uradora.raw`); a bare ONNX runner must supply the 78 extra
  rows itself, or use the v3 network.
  With the bundled tools: `./build/selfplay --model release/riichi_dagger_v4.onnx
  --obs-version 4 --nonce 0 --key 0 --out /tmp/g.json.gz`.
- No riichi-declaration probability calibration; kan decisions are the weakest class
  (~1% of samples).
- Not tested against human players; strength is measured only against Mortal-family bots.

## Licence / provenance

Weights are trained from public Tenhou replay logs; the code is AGPL-3.0-or-later, derived
from Mortal. Mortal's own released weights are **not** included. Check the legal terms of
any platform before using these models in live play.
