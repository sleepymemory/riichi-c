# MIAI / Mikiri 4p GPU port — report

Package: `build/miai/riichi-4p-2613.safetensors` (51,487,700 bytes, schema
`mikiri_v1`, encoding `riichi-4p-2612`, `matrix_dtype: bf16`, release
`Miai-4p-2613`).  Implementation: `tools/miai_gpu/miai_gpu_model.py`
(standalone PyTorch, loads the safetensors header/payload itself).  Native
reference: `build/miai/native/libmikiri_c.so` via
`build/miai/bindings/python/mikiri`.

## 1. Architecture and parameters

Parameter count: **24,585,091** (actor 19.65 M, outcome 4.93 M; matrix weights
BF16, norms/biases/embeddings F32).  The 51.5 MB file size is 2 bytes per BF16
parameter plus F32 tensors.

Actor (from the package manifest and `src/mikiri/core/runtime.cpp`):

* width 512, **6 layers**, FFN width 512 (`relu2`, no bias), RMSNorm eps 1e-6,
  RoPE base 10000.
* State: **39 keys x 72 slots** cells; cell vocab **1451** (absent = -1 -> zero
  embedding row).  Entry embedding = cell table (per-slot learned key table
  added) then entry RoPE with angle `log(0.003) * inv_freq` (split-half
  rotation).
* Per layer, in order:
  1. **pre_spatial MHA**: spatial heads 4 x head_dim 64; per-head Q/K RMSNorm
     (gain 64); output projection 256 -> 512.
  2. **pre_ffn** (`relu2`).
  3. **temporal GQA**: 6 query heads, 2 KV heads, head_dim 64 (group 3),
     per-head Q/K RMSNorm + RoPE, causal sliding window **128** over a
     **BF16 sliding KV ring** of capacity `window-1 = 127` per layer (new K/V
     rounded to BF16 before attention, ring and outcome taps), output 384 -> 512.
  4. **mid_ffn** (`relu2`).
  5. **post_spatial MHA** (same shape as pre_spatial); its normalized K and raw
     V are kept as taps for the outcome decoder.
  6. **post_ffn** (`relu2`).
* Readout: RMSNorm + gain, then a learned linear 512 -> 20 families applied to
  each of the 34 tile keys, plus a 512 -> 4 linear on the global key
  (`keys-1`), concatenated as **684 actions** (34x20 + 4; PASS 680, KYUUSHU
  681, DUMMY 682, NOOP 683).  Illegal actions are masked to -1e30; probs are
  `softmax` of FP32 logits, illegal probs set to exactly 0.

Outcome decoder (optional `with_outcome=True`):

* Own entry embedding, width 256, **6 layers**, FFN width 768 (`relu2`),
  `qk_norm: true`.
* Per layer: temporal cross-attention (query from outcome state -> 6x64 with
  Q-Norm + RoPE; keys/values are the actor temporal taps of the same layer,
  already BF16-rounded, plus that layer's previous ring entries), spatial
  cross-attention (query 256 -> 4x64; keys/values are the actor post_spatial
  taps), then FFN.  An actor residual is not added; the decoder has its own
  residual stream.
* Readouts from the outcome state at the global key:
  - `value_probs`: softmax over **64 bins** with support [-6, 9].
  - `temperature`: `exp(logit) * 1/512` (scalar per frame).
  - `outcome_action_probs`: 684 actions x **32 ending classes**, masked with
    the same legal mask and softmax over actions per class.
  - `outcome_tile_danger`: **37 physical tiles** (34 normal + 3 red rows
    4/13/22) x **3 opponents** x **7 classes**, softmax over the 7 classes.

What is covered:

* Full actor forward and outcome decoder in PyTorch, BF16 KV ring with native
  BF16 rounding, ring wrap-around, chunked long-sequence prefill,
  batched independent sessions, per-sample `lengths` padding, `ring.reset`,
  FP32/TF32/BF16 compute modes.
* Tensor-level parity with `MikiriModelHandle.advance` / `advance_batch`
  (cells + masks in; logits/probs/outcome out).

What is **not** covered (stays in the existing native C++ / binding code):

* mjai event -> cells/legal-mask projection (native C++ projector; benchmarked
  separately below and fast enough to stay on CPU).
* Sampling / temperature / top-k/top-p / action selection, the mjai session
  state machine and legal-move generation, export/import cache, "H" model
  variant (`riichi-4p-H-2613.safetensors`, untested), 3-player game support.
* No custom CUDA kernels, CUDA graphs or `torch.compile` (see limitations).

## 2. Verification vs native CPU engine

Method (`tools/miai_gpu/verify.py`): real logs `build/rh_miai_1000/p0/*.jsonl`
(seat 0 unless noted), other seats masked to `?` exactly like
`tools/riichienv_miai.py`; frames projected with the native C++ projector;
each kyoku split into its own hand (fresh ring at `start_kyoku`).  Ground truth
is the native engine advanced **one frame at a time** with a caller-owned ring
(586 frames = 13.45 s native).  GPU forward: fresh ring per hand, chunk=64
frames per internal GPU call; batched path pads 4 hands to max length and
passes `lengths`.  Metrics over legal actions only; "decision frames" are
frames with more than one legal action (for example 23 of the 151 frames in
the first hand; 88 decision frames in the 586-frame set; the rest are forced
NOOP frames).  The dataset includes a 151-frame hand, so the 127-slot ring
wrap-around is exercised.

**B=1, chunk=64, outcome decoder on — 3 games x 2 hands, seat 0 (586 frames,
88 decision frames, 1185 legal entries):**

| metric | fp32 | bf16 | tf32 (2 hands: 226 frames, 37 decisions) |
| --- | --- | --- | --- |
| logits max abs (legal) | 3.96e-3 | 0.2005 | 1.49e-2 |
| logits max rel, where \|ref\|>1 | 1.34e-3 | 0.0666 | 3.33e-3 |
| logits mean abs | 1.33e-4 | 0.0193 | 1.13e-3 |
| probs max abs | 6.92e-4 | 0.0213 | 6.81e-4 |
| argmax action mismatch (all frames / decision frames) | 0 / 0 | 0 / 0 | 0 / 0 |
| decision argmax mismatch when top-2 margin > 1e-4 / 1e-3 / 1e-2 | 0/88, 0/88, 0/88 | 0/88, 0/88, 0/88 | 0/37, 0/37, 0/37 |
| outcome action max abs (legal) | 9.42e-5 | 6.87e-3 (decision 4.03e-3) | 1.97e-4 |
| outcome action mean abs | 1.01e-6 | 9.65e-5 | 7.61e-6 |
| outcome value max abs | 4.08e-5 | 2.65e-3 | 3.85e-4 |
| outcome value argmax mismatch frames | 0 / 586 | 7 / 586 | 2 / 226 |
| outcome temperature max abs / max rel | 1.20e-6 / 2.5e-4 | 4.92e-5 / 1.0% | 3.32e-6 / 1.1e-3 |
| outcome tile-danger max abs | 8.28e-5 | 4.01e-3 | 8.00e-4 |
| outcome tile-danger argmax mismatch frames | 0 | 0 | 0 |

Batched path (B=4 padded with `lengths`, chunk=64): fp32 logits max abs
5.67e-3, probs 7.47e-4, argmax mismatches 0; bf16 logits max abs 0.15, probs
0.0171, argmax mismatches 0; tf32 (B=2) logits max abs 0.0149, probs 6.57e-4.
B=2 vs B=1 GPU differences from cuBLAS reduction order are up to ~2.6e-3 on
logits (fp32), checked by `tests/test_miai_gpu.py`.

Seat-2 sanity check (1 hand, 151 frames, 25 decision frames): fp32 logits max
abs 2.81e-3, probs 1.09e-4, argmax 0 mismatch, value max abs 8.7e-6; bf16
logits max abs 0.171, probs 9.86e-3, argmax 0 mismatch.

Reading of the numbers:

* `fp32` is essentially exact: argmax identical everywhere, probabilities
  within ~7e-4; residual differences come from FP32 GEMM/attention summation
  order versus the native engine (the native engine also computes in FP32 with
  BF16 weight values and a BF16 ring).
* `bf16` rounds activations to BF16 for each linear/attention matmul, giving
  logits off by up to 0.20 and probabilities up to 0.021 in these frames, with
  the top-1 action still identical in all 88 decisions (all had top-2 margin
  > 0.01 in the native logits) and ~1.2% (7/586) of outcome value-bin argmax
  flips.  Use `tf32` or `fp32` when output probabilities or outcome bins
  matter; `bf16` is safe for argmax action labels on this sample but keep the
  tie/margin caveat in mind.
* `tf32` sits in between on logits (1.5e-2) and matches `fp32`-like
  probabilities (6.8e-4) on the 2-hand sample.

## 3. Benchmark

Machine: RTX 4080 (torch 2.12.1+cu130), host x86_64 16 cores; interpreter
`~/.venvs/riichienv/bin/python`.  Dataset: 8 hands from the first 4 p0 logs x2
hands, 815 frames, 121 decision frames (decision ratio 0.1485).  Prefill uses
T=64 frames; `max_batch_frames=512` (GPU internally chunks larger B*T).
Outcome decoder on.  Times are best of repeats with warm-up; native CPU
engine timed through `advance_batch` (its own batch API).  Commands are in
`README.md`; raw numbers in `bench_gpu_report.json` / `bench_cpu_report.json`.

Feature projection (native C++ mjai projector, CPU): 4,367 frames in 0.093 s =
**46,173–47,193 frames/s** (includes JSON parse + sanitize); kept on CPU, it
costs ~10-12% of the GPU model time at prefill throughput if run
single-threaded/serial, so it can be overlapped or parallelized, but it does
not bottleneck the GPU prefill itself.

**Prefill: B hands x T=64 frames in one call (frames/s and decisions/s):**

| engine | B=1 | B=8 | B=32 |
| --- | --- | --- | --- |
| native CPU `advance_batch` | 51.6 fps / 7.7 dps (1,240 ms) | ~56 fps* | — |
| GPU bf16 | 4,539 fps / 674 dps (14.1 ms) | 5,898 fps / 876 dps (86.8 ms) | 5,724 fps / 850 dps (357.8 ms) |
| GPU tf32 | 4,581 fps / 680 dps (14.0 ms) | 5,684 fps / 844 dps (90.1 ms) | 5,065 fps / 752 dps (404.3 ms) |
| GPU fp32 | 4,134 fps / 614 dps (15.5 ms) | 5,035 fps / 748 dps (101.7 ms) | 4,541 fps / 674 dps (451.0 ms) |

CPU B=4 measured 50.4 fps / 7.5 dps (5,084 ms/call); *CPU B=8 was measured in
an ad-hoc probe at 9.16 s for 512 frames (~56 fps); CPU throughput is flat in
batch size (the engine is ~50 frames/s regardless of B).  The GPU `bf16`
prefill gives **~88x (B=1) to ~114x (B=8 vs CPU B=1) / ~117x (vs CPU B=4)**
speedup over the native CPU engine; `fp32` still gives ~80-100x.

**Incremental: B independent sessions, one event frame per call (T=1):**

| engine | B=1 | B=8 | B=32 |
| --- | --- | --- | --- |
| native CPU (B=4 measured) | 43.4 fps / 6.4 dps (23.1 ms/step) | 48.4 fps (B=4, 82.6 ms/step) | — |
| GPU bf16 | 68.2 fps / 10.1 dps (14.7 ms) | 519 fps / 77.1 dps (15.4 ms) | 1,504 fps / 223 dps (21.3 ms) |
| GPU tf32 | 78.7 fps / 11.7 dps (12.7 ms) | 588 fps / 87.2 dps (13.6 ms) | 1,220 fps / 181 dps (26.2 ms) |
| GPU fp32 | 82.5 fps / 12.3 dps (12.1 ms) | 652 fps / 96.8 dps (12.3 ms) | 1,200 fps / 178 dps (26.7 ms) |

Incremental calls are dominated by per-call launch overhead: a B=1 single-frame
step launches ~1,525 tiny kernels (112 linear matmuls, ~500 copies, ~294 muls,
~197 adds, ~454 allocations, ~104 RMSNorm means/pows, ~451 casts per step in
the profiler window) and costs ~12-15 ms/step independent of batch size up to
B=8.  Throughput scales with batch size, so **batch label generation should
use the prefill/chunked path** (many hands x many frames per call), while
single-event online use is only ~1.5-2x faster than the native CPU engine at
B=1 unless CUDA graphs/`torch.compile` are added.

## 4. Limitations / notes

* **Coverage limits**: verified on 3 logs x2 hands seat 0 (+1 hand seat 2
  sanity) for fp32/bf16, and 2 hands for tf32.  The first hand alone is
  151 frames (>127 ring capacity), so ring wrap-around is covered.  The "H"
  package was not tested; only the `Miai-4p-2613` manifest was exercised.
* **bf16 probabilities**: max prob abs error 0.021 and 7/586 outcome value
  argmax flips on this sample.  `fp32`/`tf32` are recommended if downstream
  label generation consumes probabilities/outcome distributions rather than
  argmax actions.  (Top-1 action matched native on all tested decision
  frames; margins were > 0.01, no near-tie decisions were present.)
* **Incremental latency**: T=1 per call is kernel-launch bound (~12-15 ms/step
  at B=1..8).  Optional future work: CUDA-graph capture of a fixed-shape
  chunk, `torch.compile`, or fusing the elementwise/norm ops; not done here.
* **GPU memory**: `advance(..., max_batch_frames=512)` bounds frames per
  internal chunk (B*T); temporal attention also caps score memory via
  `attn_score_budget=16M` entries.  Prefill B=32, T=64 (4 chunks) runs within
  the 16 GB card without issue.
* **Import order**: `libmikiri_c.so` must be loaded before `import torch` in a
  mixed process (see README).  Pure GPU usage doesn't need the native library.
* **Not ported**: event/feature tokenization (native C++ projector stays on
  CPU), sampling/args, session state, cache export/import, H model, 3p.
* All files are left uncommitted; no existing tracked files were modified.
  Temporary files outside the repo: `/tmp/miai_gpu_verify.log` (empty leftover,
  removed).

## 5. Tests

```bash
cd /home/process/dsh_Workspace/projects/game/mortal-c
~/.venvs/riichienv/bin/python -m unittest tests.test_miai_gpu -v
# Ran 3 tests in 3.0s -- OK
```

Tests: param count/dims (24,585,091; 6 layers; width 512), fp32 GPU vs native
sequential on the first 24 frames of `0000.jsonl` (argmax equal, logits
< 2e-2, probs < 5e-3, outcome tolerances), and batched-with-padding vs single
hand on GPU.
