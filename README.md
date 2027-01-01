# riichi-c

Unofficial C11 reimplementation of [Mortal](https://github.com/Equim-chan/Mortal)'s
`libriichi` environment — state machine, observation encoder, hand calculator and
lock-step self-play arena — plus the Python/PyTorch tooling to train a policy on
top of it.

> **Unofficial.** Not affiliated with or endorsed by the Mortal authors.
> Derived from `Equim-chan/Mortal` @ `0cff2b5`, licensed AGPL-3.0-or-later.

## What's inside

- **Bit-exact environment** — mjai in/out, shanten / agari / yaku / fu / points,
  single-player (SP) tables, observation v1–v4, deterministic wall generation.
  Every path is checked against the Rust implementation row by row.
- **Self-play at scale** — lock-step N-game arena, streaming gzip logs, ONNX Runtime
  inference, multi-process by design (≈1,000 games/s on 8 processes).
- **Training toolchain** (experimental) — behavior distillation from a Mortal
  checkpoint into a 9.4 M transformer, DAgger loop, offline CQL, one-command rounds.
- **No Rust or PyTorch in the hot path** — `build/librp.a` / `librp.so`, optional
  ctypes binding, ONNX Runtime loaded with `dlopen`.

## Status

| check | result |
|---|---|
| wall reproduction vs Rust | 4,523 / 4,523 |
| state machine (cans / mask) | 98,479 / 98,479 |
| observation v1–v4 | 0 diffs |
| mjai JSON round-trip | 703,329 lines, 0 mismatch |
| self-play vs Rust (same seed) | 200 / 200 games byte-identical |
| soak test | 100,000 games, 0 failures |
| distilled student (v6) 1v3 vs teacher | avg rank 2.500 (400 g) |
| heterogeneous table, 200 g/engine | **2.075** (v6) · 2.155 (20240308 best) · 2.205 (v4 student) |
| **from-scratch BC (375 k human games)** | **avg rank 2.500** vs teacher (4000 g, SE 0.018) |
| from-scratch BC + winner weighting | **2.500** (two seeds; baseline 2.529) |

How each number was produced: [docs/VERIFICATION.md](docs/VERIFICATION.md).
Throughput: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
Experiments (RL / distillation / external models): [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Quick start

```bash
export MORTAL_SRC=/path/to/Mortal      # upstream clone, used to generate lookup tables
make -j8 && make tools && make test

bash scripts/fetch_onnxruntime.sh      # optional: ONNX Runtime shared library
```

Tables under `data/` are generated from the upstream clone (`scripts/prep_tables.py`)
and are not committed, as are logs, golden vectors, checkpoints and the ORT `.so`.
Everything missing can be regenerated with the scripts in `scripts/` and `oracle/`.

Run a self-play game:

```bash
./build/selfplay --policy script --nonce 0 --key 0 --out /tmp/game.json.gz
```

## Using a trained model

Two ready-to-run networks live in `release/` (binaries are git-ignored; SHA-256 in
`release/SHA256SUMS`):

| file | obs | params | strength |
|---|---|---|---|
| `release/riichi_bc_weighted_v3.onnx` | 934×34 | 9.44 M | from-scratch BC, 1v3 avg rank 2.500 vs teacher (4000 g) |
| `release/riichi_dagger_v4.onnx` | 1012×34 | 9.46 M | DAgger + SP, heterogeneous table 2.075 |

Contract: `float32[N, rows, 34]` in, `float32[N, 46]` q-values out, always argmax under
the 46-dim legal mask. Action ids, observation rows and the C ABI are written down in
`include/rp.h` and `docs/ARCHITECTURE.md`; `release/example_onnx.py` runs a batch.

```bash
python3 release/example_onnx.py release/riichi_bc_weighted_v3.onnx
./build/selfplay --model release/riichi_bc_weighted_v3.onnx --games 4 --policy onnx \
  --nonce 0 --key 0 --out /tmp/game.json.gz
```

Capture / replay viewer / live OCR / Mortal review tooling (read-only tools; use at your own risk): [tools/advisor/README.md](tools/advisor/README.md).

## Layout

```
include/rp.h      public C ABI
src/              environment, arena, ONNX, mjai I/O, logging
tools/            diff / bench / selfplay binaries
python/           ctypes binding (no Rust needed)
train/            distillation + offline RL
oracle/           golden-vector generators (Rust baseline)
docs/             architecture, design, verification, benchmarks
third_party/      ONNX Runtime headers
```

## Documentation

| doc | contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | layering, data flow, state machine, memory model |
| [docs/DESIGN-C-PORT.md](docs/DESIGN-C-PORT.md) | why and how the Rust port was designed |
| [docs/VERIFICATION.md](docs/VERIFICATION.md) | golden vectors, differential suite, milestones |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | state machine, observation, self-play, scaling |
| [docs/MODEL-ANALYSIS.md](docs/MODEL-ANALYSIS.md) | Mortal's model, small-transformer sizing |
| [docs/RL-IMPLEMENTATION.md](docs/RL-IMPLEMENTATION.md) | CQL / self-play training design |
| [docs/TRAINING-PLAN.md](docs/TRAINING-PLAN.md) | save interval, batch, monitoring, tuning ladder |
| [tools/advisor/README.md](tools/advisor/README.md) | capture, replay viewer, OCR, advisor / review setup |
| [train/README.md](train/README.md) | distillation & DAgger results, commands |

## Training (experimental)

A 9.44 M transformer distilled from Mortal v3 reaches **89.8% top-1 agreement** with
the teacher and **avg rank 2.545** in 200-game 1v3 evaluation (teacher 2.500).
Eating and kan are still the weak classes; `kan_select` samples are not in the
training set yet. Full results, data pipeline and commands: [train/README.md](train/README.md).

One RL round:

```bash
bash train/rl/run_round.sh 1 4096 12000
```

## Monitoring

A read-only dashboard (GET only, no control endpoints) serves live training state:
running processes, DAgger generation, distillation curves, 1v3 / heterogeneous-table
results and the round pipeline.

```bash
bash scripts/serve_forever.sh      # monitor + reverse tunnel, self-healing
```

On this machine it is reachable at `http://100.71.179.101:3081` (NUC Tailscale).
The training container opens `ssh -R 0.0.0.0:3081:127.0.0.1:3081 deploy@192.168.50.108`,
so the page does not depend on any DSH session: the tunnel reconnects itself after a
drop. After a container rebuild, run `serve_forever.sh` once (or add it to the
container entrypoint) to bring the page back.

## License

AGPL-3.0-or-later, same as upstream. See [LICENSE](LICENSE).
Third-party algorithms, tables and runtime dependencies are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

No model weights are distributed here. Community Mortal checkpoints carry their own
terms; obtain and verify them yourself before use.

The optional live-advisor MIAI path (`tools/advisor/miai_engine.py`,
`--engine miai|shadow`) uses **Miai Mahjong by nanomena**
(<https://riichi.miai.moe/>) and its native `mikiri` runtime; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the
**Miai Model License 1.0** reference, attribution, modification and distillation
notes. MIAI weights (`riichi-4p-2613.safetensors`) and MIAI-distilled student
weights are local-only and must not be redistributed without that license.
