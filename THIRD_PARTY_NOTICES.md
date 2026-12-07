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

## Trademark

"Mortal" is used only to describe the upstream project this work derives from.
This project is unofficial and is not affiliated with or endorsed by the Mortal
authors.
