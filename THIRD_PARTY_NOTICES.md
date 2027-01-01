# Third-party notices

`riichi-c` is an independent C11 reimplementation derived from the open-source
project **Mortal** (<https://github.com/Equim-chan/Mortal>), which is licensed
under **AGPL-3.0-or-later**. The upstream `LICENSE` text is reproduced verbatim
in [`LICENSE`](LICENSE).

The following components are involved. Nothing here grants rights beyond what
their own licenses grant; items marked ⚠️ should be re-verified before any
redistribution or commercial use.

## Ported code / algorithms

| Component | Origin | License |
|---|---|---|
| Environment state machine, observation encoder, arena scheduling, mjai I/O | `Equim-chan/Mortal`, `libriichi` (Rust) | AGPL-3.0-or-later |
| Shanten-number tables (`shanten_suhai`, `shanten_jihai`) and lookup algorithm | tomohxx's C++ shanten implementation, via Mortal | ⚠️ as distributed by upstream; verify independently |
| Agari decomposition table (`agari.bin`) and yaku/fu logic | EndlessCheng (Go) / 山岡忠夫 (Java) ports, via Mortal | ⚠️ as distributed by upstream; verify independently |
| `uradora_prob_table.txt` single-player probabilities | Mortal (`algo/sp`) | AGPL-3.0-or-later |
| SHA3-256 | FIPS 202, independent implementation | public standard |
| ChaCha12 + `rand 0.9` shuffle semantics | `rand` / `rand_chacha` crates (Rust) | MIT / Apache-2.0 (algorithm reimplemented) |

## Runtime / toolchain

| Component | License | Notes |
|---|---|---|
| ONNX Runtime 1.20.1 | MIT | headers vendored in `third_party/onnxruntime/include`; `.so` downloaded by `scripts/fetch_onnxruntime.sh`, not committed |
| zlib (`libz.so.1`) | zlib License | dynamically linked for gzip log output |
| PyTorch | BSD-3-Clause | training only (`train/`) |
| NumPy | BSD-3-Clause | training / tooling |

## Model weights

No model weights are distributed in this repository.

Community checkpoints of Mortal that may be used as distillation teachers are
published by third parties on Hugging Face and carry their own terms. Verify the
license and provenance of any checkpoint before use; they are **not** covered by
this repository's license.

## MIAI native engine (optional, local-only)

The optional live-advisor path (`tools/advisor/miai_engine.py`, `--engine miai|shadow`)
can call **Miai Mahjong by nanomena** (<https://riichi.miai.moe/>) through the
`nanomena/mikiri` native library (`build/miai/native/libmikiri_c.so`, MIT,
Copyright 2026 nanomena) and the `riichi-4p-2613.safetensors` weights. The weights
are **not** distributed in this repository and are governed by the **Miai Model
License 1.0** (<https://riichi.miai.moe/>). That license allows use, copying,
research, modification, fine-tuning, distillation and commercial use; private/local
use does not require publication. Redistributing the weights, or distilled/derived
weights, requires keeping the same license with its full text and copyright notice,
crediting "Miai Mahjong by nanomena" with a link to <https://riichi.miai.moe/>, and
stating what was modified and whether distillation was used. This integration is a
modification (mjai event sanitization, incremental session sync with snapshot
rollback, and MIAI policy → live advice payload mapping); no MIAI weights are
committed. Earlier `distill_miai_v*` student checkpoints (v1–v4) are trained by
distilling MIAI and therefore count as MIAI-derived weights: do not redistribute
them without that license, attribution and modification/distillation notice.

## Trademark

"Mortal" is used only to describe the upstream project this work derives from.
This project is unofficial and is not affiliated with or endorsed by the Mortal
authors.
