# MIAI (Mikiri) 4p model — PyTorch/CUDA forward

Standalone PyTorch reimplementation of the Mikiri 4-player mahjong model forward
(`build/miai/riichi-4p-2613.safetensors`, release `Miai-4p-2613`) for fast batch
label generation on the RTX 4080.  Loads the `.safetensors` package directly
(no `safetensors` package needed, no dependency on the Mikiri source tree), and
exposes the same tensor-level API as the native engine's
`MikiriModelHandle.advance` / `advance_batch`:

```
cells [B,T,39,72] int (absent = -1) + legal_masks [B,T,684] -> logits, probabilities
with_outcome=True -> outcome_action_probs [B,T,684,32], outcome_value_probs [B,T,64],
                    outcome_temperature [B,T], outcome_tile_danger [B,T,37,3,7]
```

Feature projection (mjai event -> cells/masks) stays on the native C++ mjai
projector (`MikiriProjector`); it is fast (~46k frames/s, see `REPORT.md`) and
does not need the GPU.  See `REPORT.md` for the architecture description,
verification numbers, benchmark tables and limitations.

## Files

| file | purpose |
| --- | --- |
| `miai_gpu_model.py` | model: safetensors reader, `MikiriGpuModel`, `GpuRing`, `advance`/`advance_batch` |
| `verify.py` | numerical comparison against the native CPU engine on real game logs (`build/rh_miai_1000/p0`) |
| `bench.py` | throughput benchmark (GPU vs native CPU; incremental T=1 and prefill T=64) |
| `verify_report.json`, `bench_gpu_report.json`, `bench_cpu_report.json` | saved numbers referenced by `REPORT.md` |
| `REPORT.md` | architecture / params / verification / benchmark / limitations |
| `tests/test_miai_gpu.py` | 4 small offline tests (param count, fp32 vs native, batched padding, temporal-window regression) |

## Requirements / import order

Use `~/.venvs/riichienv/bin/python` (torch 2.12.1+cu130, CUDA available on the
RTX 4080).  Paths are resolved relative to the repo root
`projects/game/mortal-c`.

**Important:** load `libmikiri_c.so` (via the `mikiri` binding) *before*
`import torch` in a process that uses both.  If torch is imported first,
`ctypes.CDLL` picks the system `/lib/x86_64-linux-gnu/libstdc++.so.6` and fails
with `GLIBCXX_3.4.29 not found`.  `verify.py`, `bench.py` and the test already
follow this order.

## Usage

```python
import sys
sys.path.insert(0, "build/miai/bindings/python")   # native projector / model handle (optional here)
sys.path.insert(0, "tools/miai_gpu")
from mikiri import MikiriLibrary                     # load BEFORE torch
from miai_gpu_model import MikiriGpuModel, GpuRing
import torch

model = MikiriGpuModel("build/miai/riichi-4p-2613.safetensors",
                       device="cuda", compute="bf16")  # "fp32" | "tf32" | "bf16"
ring = model.new_ring(batch=4)                         # [B,6,2,39,2,127,64] bf16 + positions[B]

# ... one frame per event, from the native mjai projector (see verify.py: build_hands):
#   cells: [B,T,39,72] int64/int16,  legal_masks: [B,T,684] bool/uint8
cells = torch.from_numpy(cells_np).cuda()              # e.g. B=4, T=1 or T=64
masks = torch.from_numpy(masks_np).cuda()
with torch.inference_mode():
    out = model.advance(ring, cells, masks, with_outcome=True, max_batch_frames=512)
# out["logits"] [B,T,684] fp32, out["probabilities"] [B,T,684] fp32,
# out["outcome_action_probs"], out["outcome_value_probs"],
# out["outcome_temperature"], out["outcome_tile_danger"]

# padded batch of independent sessions with different lengths:
out = model.advance(ring, cells, masks, with_outcome=True, lengths=[64, 40, 12, 0])
ring.reset()          # or ring.reset([0, 2]) to reset selected sessions
```

* `advance(ring, cells, masks, with_outcome=False, lengths=None, max_batch_frames=512, return_logits=True)`:
  `cells` may be `[T,39,72]` for `B=1`.  Long sequences / large batches are
  split internally into ring chunks of at most `max_batch_frames` frames
  (`B*T`), applying each chunk's causal+ring window in order; the KV ring is
  updated after every chunk.  `lengths` is the number of real frames per
  sample in this call (padding at the tail is computed but not written to the
  ring and does not advance positions).
* `GpuRing`: `rings [B,L,2,K,Hkv,cap,d]` in the package's ring dtype (bf16) and
  `positions [B]` (absolute frames since reset; cap = window-1 = 127).  Ring KV
  values are rounded to bf16 exactly like the native engine before attention
  and before the outcome-decoder taps.  `new_ring(batch)`, `reset(indices)`,
  `clone()`.
* Precision: `fp32` keeps BF16 weights upcast to fp32 and runs all matmuls in
  fp32 (closest to native, which uses fp32 compute with bf16 weight values);
  `tf32` enables TF32 Tensor Cores for those fp32 matmuls; `bf16` casts
  activations to bf16 for linear/attention matmuls while norms, softmax,
  residuals and outputs stay fp32 (fastest, see error table in `REPORT.md`).
  The KV ring stays bf16 in all modes.
* The legal mask must have at least one legal action for every non-padded
  frame (same requirement as the native engine); padded frames with an
  all-false mask return zero probabilities.
* `model.describe()` prints the loaded dims; `python tools/miai_gpu/miai_gpu_model.py --info`
  prints dims, param groups and param count.

## Exact commands

```bash
cd /home/process/dsh_Workspace/projects/game/mortal-c
PY=~/.venvs/riichienv/bin/python

# model info
$PY tools/miai_gpu/miai_gpu_model.py --info

# numerical verification vs native CPU engine (6 hands / 586 frames / 88 decision frames)
$PY tools/miai_gpu/verify.py --games 3 --hands-per-game 2 --seat 0 \
    --compute fp32 bf16 --chunk 64 --batch 4 --json tools/miai_gpu/verify_report.json

# GPU benchmark (bf16 / tf32 / fp32), incremental T=1 and prefill T=64
$PY tools/miai_gpu/bench.py --engine gpu --compute bf16 tf32 fp32 \
    --incremental-batches 1 8 32 --prefill-batches 1 8 32 --repeat 3 \
    --json tools/miai_gpu/bench_gpu_report.json

# CPU native benchmark (keep this short; the CPU engine is ~50 frames/s)
$PY tools/miai_gpu/bench.py --engine cpu --compute bf16 \
    --incremental-batches 1 4 --prefill-batches 1 4 --repeat 1 \
    --json tools/miai_gpu/bench_cpu_report.json

# small offline tests (CUDA + build/miai artifacts required)
$PY -m unittest tests.test_miai_gpu -v
```

`verify.py` reads only real logs under `build/rh_miai_1000/p0` (other seats
masked with `?` exactly like `tools/riichienv_miai.py`), projects frames with
the native C++ projector, and uses the native engine one frame at a time with
a caller-owned ring as ground truth.  `bench.py` times the native projector
separately and reports ms/step (incremental) or ms/call (prefill), frames/s
and derived decisions/s (decision-frame ratio from the same logs: 0.148).

## GPU labeler (`tools/miai_label_gpu.py`)

`tools/miai_label_gpu.py` produces the same per-game `.npz` labels as the CPU
labeler `tools/miai_label.py` (fields `name/seat/ev/probs/mask/src`, rows
seat-major then event order):

```bash
cd /home/process/dsh_Workspace/projects/game/mortal-c
MORTAL_SRC=/home/process/repo/Mortal/Mortal ~/.venvs/riichienv/bin/python -u \
    tools/miai_label_gpu.py build/rh_miai_1000/p0 \
    --out build/miai_labels_gpu --limit 8 --seed 0 --workers 4 --compute fp32
```

Frames come from one `MikiriProjector` per seat (other seats masked) and each
hand's frame sequence goes through `MikiriGpuModel.advance` with a fresh ring
(B=1, full sequence split at `--chunk`, default 1024 frames).  `--compute fp32`
matches the native CPU labeler: on the 8-game pilot (35,716 frames / 5,650
decisions) all keys match, probs max abs diff 7.7e-4 (float16 rounding),
argmax diffs 0, 0 missing/fallback; 8 games took 8.1 s with 4 workers (~4,420
frames/s).

Full run (all 10 shards `build/rh_miai_1000/p0..p9`, output per shard in
`build/miai_labels_gpu/p0..p9`): **1000 games, 716,808 decisions** (direct
710,107 / synth 6,633 / fallback 68 / missing 0 / errors 0), **4,548,988
frames in 745.7 s (~12.4 min) at 6,100 frames/s** with 4 fp32 workers, 16 MB
of `.npz` labels.  The CPU pilot did 8 games in 100.4 s (12.5 s/game; 56
decisions/s) vs GPU 0.75 s/game (960 decisions/s) — about **17x** faster
with the same 4 workers.  Precision trade-off on shard p0 (100 games,
71,213 decisions) vs fp32: `tf32` 66.1 s (+9%), probs max abs 0.009,
17 argmax flips; `bf16` 63.5 s (+16%), max abs 0.067, 270 argmax flips.
`fp32` stays the default for training labels; the GPU forward is not the
bottleneck once projection/IO are included.

**Temporal-window bug fixed 2027-01-01:** `_temporal_mask` previously allowed
new-chunk keys older than the 128-frame window whenever a single chunk was
longer than the window (`T > 128`), which silently corrupted probs ~0.01–0.16
for late frames of long hands.  It now requires `t - W < t' <= t` for new
keys; `tests/test_miai_gpu.py::test_temporal_window_long_hand` covers it
(single-chunk vs chunk=8 on a >128-frame hand).  Earlier `verify.py` runs used
`--chunk 64` and therefore never hit the bug.

## Headline results (RTX 4080, 16-core host, torch 2.12.1+cu130)

* Native CPU engine: ~50 frames/s (~7.5 decisions/s), flat with batch size.
* GPU `bf16` prefill (B hands x T=64 frames in one call): 4,539–5,898
  frames/s (674–876 decisions/s) for B=1–32, ~100x the CPU engine.
* GPU `fp32`/`tf32` prefill: 4,133–5,684 frames/s; `bf16` fastest.
* GPU incremental (T=1 per call): 68–82 frames/s at B=1 (kernel-launch /
  Python-overhead bound), 519–652 at B=8, 1,220–1,504 at B=32.
* Accuracy vs native (586 frames, 88 decision frames, all argmax actions
  identical in every mode): `fp32` logits max abs 4.0e-3, probs 6.9e-4;
  `tf32` logits 1.5e-2 (2 hands only); `bf16` logits 0.20, probs 0.021 and
  7/586 outcome value-bin argmax flips.  Full tables in `REPORT.md`.
