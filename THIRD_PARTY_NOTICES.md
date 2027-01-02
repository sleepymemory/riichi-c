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

## External model adapters (optional, local-only)

`tools/rh_table.py` can call external mahjong engines through adapter modules
(`tools/ext_*.py`, prefix `p:` PXR, `t:` TanyaoDojo, `e:` Epsilon, `l:` RiichiLM,
`g:` hongdp; MIAI uses the native path above). **No third-party weights or
external repositories are distributed in this repository**; weights and
runtimes (venvs, JDK, jars) live outside git (for example under `/tmp` or the
gitignored `build/`). The registry with paths, environment variables, measured
latency and status is [`tools/ext_models.json`](tools/ext_models.json), documented
in [`docs/EXT_MODELS.md`](docs/EXT_MODELS.md). Licences of the engines:

- **PXR** (`tools/ext_pxr.py`): code MIT, Copyright 2026 Shintaro Minami; v1.3
  weights MIT (`pxr_v1.3.pt`). Earlier v1.0–v1.2 weights are CC BY-NC-4.0 and are
  not covered by the MIT path. Upstream: <https://github.com/ShintaroMinami/pxr-mahjong>.
- **TanyaoDojo LeanACNet** (`tools/ext_tanyao.py`, when present on the branch):
  model weights and core training code MIT; the upstream evaluation bridge
  `jax_rl/mjai_bot/` links libriichi and is AGPL-3.0 — it is **not** imported or
  copied here. Upstream: <https://huggingface.co/Twu31/TanyaoDojo>. The measured
  parameter count of `bc_lean_g402.pkl` is 6,240,184 (not the 12.4M in its card).
- **Epsilon Prism v4.0** (`tools/ext_epsilon.py`): upstream code GPL-3.0
  (<https://github.com/eq-y/epsilon>), weights MIT. `EpsilonBridge.java` under
  `tools/ext_epsilon_bridge/` is our own bridge, provided under
  GPL-3.0-or-later; it talks to the upstream jar over stdin/stdout JSON lines in
  a separate JVM process. No Epsilon source, jar or weights are included;
  redistributing jar+weights+bridge requires complying with GPL-3.0 (source
  offer) and the MIT notice.
- **RiichiLM** (`tools/ext_riichilm.py`): code Apache-2.0
  (<https://github.com/DRAFT12138/RiichiLM>), weights CC-BY-NC-4.0,
  non-commercial research only (<https://huggingface.co/Draft12138/RiichiLM-Base>).
- **hongdp LLM_Mahjong** (`tools/ext_hongdp.py`): no licence file (all rights
  reserved) and no publicly obtainable weights; only an unavailable skeleton is
  present, with no upstream source or weights copied.
- **RiichiAudit** (`tools/riichiaudit_offline.py`): code MIT, Copyright 2026
  feierbuqiu; model weights under the RiichiAudit Model Weights License
  (`weights/LICENSE-WEIGHTS`), which forbids analysis of in-progress matches
  (offline review of finished logs only; host exception in section 4). No
  weights are included.
- **MIAI**: see the section above (engine MIT by nanomena; weights under the
  Miai Model License 1.0 with attribution "Miai Mahjong by nanomena").

The evaluation tooling (`tools/eval_stats.py`, `tools/ext_tournament.py`) is
part of this project and introduces no third-party code. Research notes under
`build/research/` (not tracked, e.g. `literature_landscape.md` and the
`ext_*_feasibility.md` records) are background only and are not a licence
basis.

## Trademark

"Mortal" is used only to describe the upstream project this work derives from.
This project is unofficial and is not affiliated with or endorsed by the Mortal
authors.
