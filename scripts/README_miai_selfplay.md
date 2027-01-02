# MIAI self-play teacher-state pipeline

Generates 4×MIAI (Mikiri 4p-2613, bot B) self-play logs, labels them with the
MIAI GPU teacher (`tools/miai_label_gpu.py`), and merges the result into a new
`logs/`+`labels/` dataset tree for `train/distill_miai.py`.

```
HAND1 (CPU):  scripts/gen_miai_selfplay.sh
                 -> build/rh_miai_selfplay1000/p0..p7/*.jsonl  (mjai logs)
                 -> build/research/miai_selfplay1000.DONE
HAND2 (GPU):  scripts/label_miai_selfplay.sh
                 -> build/miai_labels_selfplay1000/p0..p7/*.npz
                 -> build/research/miai_selfplay_labeled.DONE
HAND3:        scripts/merge_miai_dataset.py --base build/distill_miai_v4/data \
                 --add-logs build/rh_miai_selfplay1000 \
                 --add-labels build/miai_labels_selfplay1000 \
                 --out build/distill_miai_v5/data \
                 --val build/distill_miai_v4/val_v1.txt
                 -> build/distill_miai_v5/{data/{logs,labels},manifest.json,val_v1.txt}
```

## Generation (CPU, 4×MIAI B)

```bash
cd <worktree>   # build/ must symlink to the shared main-checkout build/
GAMES=540 SHARDS=6 SEED_BASE=10000 OUT=build/rh_miai_selfplay540 \
  nohup setsid bash scripts/gen_miai_selfplay.sh \
  >> build/research/miai_selfplay_gen.log 2>&1 &
```

Defaults: `GAMES=1000 SHARDS=8 SEED_BASE=10000 OUT=build/rh_miai_selfplay1000`
(125 games/shard). Each shard is one `tools/rh_table.py` process with
`nice -n 10`, `OMP_NUM_THREADS=2`, seed `SEED_BASE + i`, logs at
`$OUT/p{i}.log`, pids in `$OUT/pids.txt`. Re-running resumes: shards that
already have the target number of `.jsonl` files are skipped. `DRY_RUN=1`
prints the plan without writing. Marker: `build/research/<dataset>.DONE`
(here `miai_selfplay540`, i.e. `OUT` basename minus the `rh_` prefix).

Measured cost on the shared box (load ~5): ~75–95 s/game with 4×MIAI B, so
540 games over 6 shards ≈ 2.3 h. Each game adds ~55–80 KB of jsonl.

## Labeling (GPU, MIAI teacher)

```bash
cd <worktree>
nohup setsid bash scripts/label_miai_selfplay.sh \
  >> build/research/miai_selfplay_label.log 2>&1 &
```

Set `LOGS=build/rh_miai_selfplay540 OUT=build/miai_labels_selfplay540` when
using a non-default dataset name. The script waits for
`build/research/<dataset>.DONE`, waits until the GPU has
`MIN_FREE_MB` (2000) free — via `nvidia-smi` or `torch.cuda.mem_get_info`
when `nvidia-smi` is not on PATH — then labels **one shard directory at a
time** (`tools/miai_label_gpu.py $LOGS/pN --out $OUT/pN --workers 2
--compute fp32 --chunk 1024` with `nice -n 10`). One-shard-at-a-time matters:
the labeler derives names relative to its input directory, so a whole-tree
argument would flatten `p0/0000` into `p0__0000`.

Resumable: existing `.npz` files are skipped. On success it writes
`$OUT/manifest.json` (per-shard log/label pairing) and
`build/research/miai_selfplay_labeled.DONE`; failure writes
`build/research/miai_selfplay_label.FAILED` and exits non-zero (3 = GPU busy
past `GPU_WAIT_MAX`, 4 = generation marker missing past `WAIT_GEN_TIMEOUT`).
`DRY_RUN=1` waits for DONE and prints the plan without touching the GPU.
Observed cost for the older 1000-game set: 716,808 decisions in ~12–16 min
on the RTX 4080 with 3 workers; npz ≈ 16 KB/game.

## Merge

`scripts/merge_miai_dataset.py` reads `--base` (old `data/` with `logs/` and
`labels/`) plus `--add-logs`/`--add-labels` (new shard roots), and writes a new
tree where old shards keep their names and added shards get `--add-prefix`
(default `sp_`, so `p0 -> sp_p0`). Shard dirs are symlinked by default
(`--mode copy` copies instead). Nothing is ever written into the inputs;
`--out` overlapping an input or a non-empty `--out` without `--force` is
refused (exit 2).

The script verifies per-shard log/label pairing, scans for duplicate log
content by md5 (identical bytes, compressed or not), and checks every
`--val` entry (`shard/name`) resolves to both a log and a label. The old val
list is copied to `<out parent>/val_v1.txt` (override with `--val-out`) and a
summary to `<out parent>/manifest.json` (override `--manifest`). Exit codes:
0 clean, 1 written with errors recorded in the manifest, 2 refused.

Then train (without overwriting v4):

```bash
python -m train.distill_miai \
  --logs build/distill_miai_v5/data/logs --labels build/distill_miai_v5/data/labels \
  --val-list build/distill_miai_v5/val_v1.txt ...
```

## Tests

```bash
pytest tests/test_miai_selfplay_scripts.py -q      # hermetic, no games/GPU
bash -n scripts/gen_miai_selfplay.sh scripts/label_miai_selfplay.sh
```
