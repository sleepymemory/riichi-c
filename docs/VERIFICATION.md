# Verification

所有数字都是「与 Rust 上游逐条比对」的结果，不是抽样通过。

## 黄金向量（oracle）

```bash
export MORTAL_SRC=/path/to/Mortal
PY=python3

$PY oracle/gen_logs.py     --out corpus/logs --seeds 96          # 96 seed × 4 局
$PY oracle/dump_vectors.py --logs corpus/logs --out vectors --per-game 64
for v in 1 2 3 4; do
  $PY oracle/dump_vectors.py --logs corpus/logs --out vectors_v$v --obs-version $v
done
$PY oracle/verify_vectors.py --vectors vectors --logs corpus/logs --replay-games 4
$PY oracle/verify_walls.py   --logs corpus/logs --games 24
```

语料：**384 局 / 4,523 个 kyoku**（96 seed × 4 种打法），日志 9.6 MB。
向量：**98,479 条决策记录**（101 B/条）、4,523 条牌山（156 B/条）、24 条完整 obs。
两次独立 dump 的 `hashes.bin` / `walls.bin` SHA-256 相同（确定性已验证）。

格式见 [`oracle/FORMAT.md`](../oracle/FORMAT.md)；不一致时用 `obs_debug.bin`
里的完整张量定位。

## 差分套件

```bash
make tools
./build/check_deal  --dir .                       # 牌山
./build/replay_diff --dir . --check-agari         # 状态机 cans/mask
./build/obs_diff    --dir . --obs-dir vectors_v3  # 观测 v1–v4
./build/mjai_roundtrip --dir corpus/raw           # JSON 往返
```

| 检查 | 结果 |
|---|---|
| `check_deal`（walls.bin） | 4,523 / 4,523 |
| `replay_diff`（cans + mask，384 局） | 98,479 条，0 / 0 |
| `obs_diff` v1 / v2 / v3 / v4 | 各 98,479 条，0 差异 |
| `mjai_roundtrip` | 703,329 行，0 parse error，0 mismatch |
| 自对弈 vs Rust（同 seed） | tsumogiri 24/24、script 200/200 逐字节相同 |
| ctypes 回接（`python/test_binding.py`） | 1,539 条记录 cans/mask/sha256 全等 |
| soak（8 进程 × 12,500 局） | 100,000 局 / 98.4 s，0 失败 |

## 实现里程碑

- **M0** Rust 基线 + 黄金向量管线：`libriichi.so` 构建、384 局语料、98,479 条记录。
- **M1** C 骨架：ABI 1、ctx/错误码、obs_shape、Makefile、smoke。
- **M2a** 状态机 + 动作掩码：全部事件路径；差分 cans 0 差异。
- **M2b** 观测编码 + 牌山：SHA3-256 → ChaCha12 → rand 0.9 shuffle，4,523 条牌山全等；
  v1/v2/v3 逐段移植。
- **M3** 和牌分解 + 役种/符/点数：9,362 条 `agari.bin` 查表、全部役种、立直后暗杠；
  cans/mask/obs 全 0。
- **M3b** v4 的 SP 段（78 行）：巡目概率表、draw/discard 递归、里宝概率、缓存；
  v4 全量对齐。
- **M4** mjai JSON 读写 + gzip 日志：16 种事件字段顺序对齐 serde，往返 703,329 行 0 错。
- **M5** ONNX Runtime：dlopen 加载，输入 `[N,obs_h,34]`、输出最后一维 46；
  合成模型 `max_abs_diff=2.98e-08`。
- **M6** 锁步自对弈 arena：和牌/流局/连庄/供托/pao/四风连打/四杠散了/流局满贯；
  与 Rust 同 seed 逐字节一致。
- **M7** 性能与调优：多进程 ~1,000 games/s（8 进程）；ctypes 回接；100k 局 soak。

## 修掉的真实 bug（有差分才暴露）

1. `intermediate_kan` 被覆盖而非累积（连续杠时 kawa 丢牌）。
2. 赤五结果没有并回普通五（无条件听牌行漏判）。
3. v1 的别家河多写 3 行 turn 通道（越界写坏堆）。
4. 一色判定在七对子时遍历空面子数组，误判字一色役满。
5. `n_left > 122` 时概率表越界写坏 SP 缓存。

## 数据集对接

C 产出的 `.json.gz` 可直接被上游 `libriichi.dataset.GameplayLoader` 读取：

```python
loader = libriichi.dataset.GameplayLoader(version=3, oracle=False)
files = loader.load_gz_log_files([...])   # 每文件展开 4 局（每座位一个视角）
game = files[0][0]
obs = game.take_obs()      # float32 (934,34)，v4 为 (1012,34)
mask = game.take_masks()   # (46,) bool
```

实测 `obs/actions/masks/at_kyoku/dones/apply_gamma/grp/player_id` 字段齐全，
含 tobi 的终局分数也能正确取出。

## 已知缺口

- `oracle` 观测（`encode_oracle_obs`）未移植，分布式训练需要时再补。
- v4 在「还没摸牌」的状态走 `agari_points` fallback（`n_left > 122`）。
- 社区权重不在仓库内，真实权重的端到端复测需自行提供 `.pth`。
