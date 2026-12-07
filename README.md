# riichi-c

Unofficial C11 reimplementation of [Mortal](https://github.com/Equim-chan/Mortal)'s
`libriichi` environment: bit-exact state machine, observation encoding v1–v4,
self-play arena, ONNX Runtime inference, and the PyTorch distillation / offline-RL
toolchain used to train a small policy on top of it.

> **Unofficial.** Not affiliated with or endorsed by the Mortal authors.
> "Mortal" is referenced only to describe the upstream work this is derived from.

- License: **AGPL-3.0-or-later** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- Upstream baseline: `Equim-chan/Mortal` @ `0cff2b5`
- Design: [docs/DESIGN-C-PORT.md](docs/DESIGN-C-PORT.md)
- Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Model / RL notes: [docs/MODEL-ANALYSIS.md](docs/MODEL-ANALYSIS.md), [docs/RL-IMPLEMENTATION.md](docs/RL-IMPLEMENTATION.md)

## Status

| check | result |
|---|---|
| wall reproduction vs Rust | 4,523 / 4,523 |
| state-machine cans / mask vs Rust | 98,479 / 98,479 exact |
| observation v1–v4 (SHA-256) | 0 diffs each |
| mjai JSON round-trip | 703,329 lines, 0 mismatch |
| self-play vs Rust (same seed) | 200 / 200 games byte-identical |
| soak test | 100,000 games, 0 failures |
| distilled student (9.44M) 1v3 vs teacher | avg rank 2.545 vs 2.500 |

## Quick start

```bash
make -j8 && make tools
make test

# tables are generated, not committed
export MORTAL_SRC=/path/to/Mortal      # default: /home/process/repo/Mortal/Mortal
python3 scripts/prep_tables.py --src "$MORTAL_SRC/libriichi/src/algo/data"
make -j8

# optional: ONNX Runtime shared library (headers are vendored)
bash scripts/fetch_onnxruntime.sh
```

Logs, checkpoints, golden vectors and the ONNX Runtime `.so` are **not** committed
(see `.gitignore`); `scripts/` and `oracle/` regenerate all of them.

以下命令默认在仓库根目录执行。

## 目录

```
include/rp.h  C11 公共 API（唯一契约：错误码/维度/上下文/PlayerState）
src/          C 实现
  ctx.c             上下文、错误缓冲、obs_shape 表、全局锁
  ps.c              PlayerState 生命周期 + update 入口
  update.c          状态机（mjai 事件 → 状态迁移）
  mjai.c / json.c   事件解析（自写 JSON DOM）
  shanten.c         向听数（普通形/七对/国士）
  obs.c             动作掩码 + 观测编码（v1/v2/v3/v4）
  sp.c              单机期望值（v4 观测尾部的 SP 表，移植 algo/sp）
  agari.c           和牌分解 / 役种 / 符（agari.bin 查表）
  point.c           点数计算（符翻 → 荣和/自摸点数）
  tile.c            牌编号/牌名/赤五/老头牌
  deal.c            牌山复现（SHA3-256 → ChaCha12 → rand 0.9 shuffle）
  sha3.c / rng.c    SHA3-256 与 ChaCha12 + rand 0.9 的洗牌复现
  mjaiw.c / jsonw.c 事件 → mjai JSON 序列化（字段顺序对齐 serde）
  log.c             gzip JSONL 日志写出（直接声明 zlib 的 gzopen/gzwrite）
  arena.c           锁步自对弈：Board/Game 状态机 + 日志流（移植 arena/*.rs）
  ort.c             ONNX Runtime 推理（dlopen，模型 [N,obs_h,34] → [N,46]）
docs/ARCHITECTURE.md  架构文档
tools/replay_diff.c   状态机差分（cans/mask）
tools/obs_diff.c      观测张量差分（sha256 + 可 --dump 逐行对拍）
tools/check_deal.c    牌山复现差分（walls.bin）
tools/sha256.c        测试用 SHA-256
tools/bench.c         吞吐/并发基准（--parse / --batch / --mode shared）
tools/obs_bench.c     观测编码基准（--version / --decision / --threads）
tools/sp_one.c        单局面调试：打印 SP 候选与 ev/tenpai/win
tools/mjai_roundtrip.c 全语料 JSON 往返逐字节比对
tools/selfplay.c      自对弈（tsumogiri / script / onnx 三种策略）
tools/ort_test.c      ONNX 推理对拍（与 Python onnxruntime 比 max_abs_diff）
tests/smoke.c         冒烟测试（make test）
python/mortal_c.py    ctypes 回接（PlayerState/编码/发牌，无需 Rust 绑定）
python/test_binding.py 用 ctypes 回放向量语料并与 golden 比对
Makefile      CC=/usr/bin/cc，-std=c11 -ffp-contract=off -mfpmath=sse
oracle/       Rust 基线导出的「黄金向量」生成器（Python 调 libriichi 绑定）
  gen_logs.py       随机策略 self-play → mjai 日志（corpus/logs/）
  dump_vectors.py   日志回放 → hashes.bin / walls.bin / obs_debug.bin / deals.json
  verify_vectors.py 独立校验：文件结构 + obs_debug + 抽样重放
  verify_walls.py   逐张核对牌山（起手/自摸/岭上/宝牌）
  FORMAT.md         向量二进制格式（C 侧按此解析）
corpus/logs/  生成的对局日志（.json.gz），向量的源头
vectors/      golden 向量产物（hashes/walls/obs_debug，约 40MB）
corpus/raw/   解压后的明文日志（差分工具直接读）
scripts/
  env.sh                    工具链/路径统一入口
  make_toy_onnx.py          导出合成 ONNX 模型（验证推理接线）
  export_mortal_onnx.py     把 Mortal 的 .pth 导出成 C 侧单输入/单输出 ONNX
third_party/onnxruntime/    头文件 + 1.20.1 .so（API v20，dlopen 使用）
  rust-build.sh             构建 Rust 基线（只建 lib）
  upstream-oracle-export.patch  上游 libriichi 的本地补丁（导出 full wall）
```

## 上游补丁（必需，只影响本地 clone）

`libriichi` 把 `Board` / `init_from_seed` 藏在私有 `mod arena` 里。为了让 oracle
能导出完整 136 张牌山，加了一个**只读**补丁：

- `mod arena;` → `pub mod arena;`
- 新增 `libriichi/src/oracle_export.rs`（`#[pyfunction] oracle_wall(nonce,key,kyoku,honba)`）
- `pymodule` 里注册

应用/重打：

```bash
REPO=$(pwd)                      # riichi-c 仓库根目录
cd "$MORTAL_SRC"
git apply "$REPO/scripts/upstream-oracle-export.patch"
bash "$REPO/scripts/rust-build.sh"
```

补丁不改变任何原有行为，不参与 `stat`/`dataset` 路径。

## 环境（2026-12-07 已装好）

| 项 | 值 |
|---|---|
| Rust | rustup + stable 1.100.1（`~/.cargo`、`~/.rustup`），crates 源走 rsproxy 镜像 |
| C 编译器 | `/usr/bin/cc` = gcc 9.4.0（**不要用 conda 的 `x86_64-conda-linux-gnu-cc`**，会混入 conda sysroot） |
| Python | `/home/process/repo/Mortal/miniconda3/bin/python3.13`（带 numpy，能 import 构建出的 `libriichi.so`） |
| 磁盘 | `/` 余 ~562G |

构建 Rust 基线：

```bash
bash scripts/rust-build.sh          # 等价 cargo build --release --lib
# 产物: /home/process/repo/Mortal/Mortal/target/release/libriichi.{so,rlib}
```

> 注意：`cargo build --release`（不带 `--lib`）会连带编译 `src/bin/{stat,validate_logs}`，
> 这两个 bin 需要链接 libpython 而默认 feature 是 `extension-module`，会链接失败。
> 与本迁移无关，忽略即可。

## 黄金向量

```bash
PY=/home/process/repo/Mortal/miniconda3/bin/python3.13
$PY oracle/gen_logs.py     --out corpus/logs --seeds 96          # 96 seed × 4 局
$PY oracle/dump_vectors.py --logs corpus/logs --out vectors --per-game 64
for v in 1 2 3; do
  $PY oracle/dump_vectors.py --logs corpus/logs --out vectors_v$v --obs-version $v
done
$PY oracle/verify_vectors.py --vectors vectors --logs corpus/logs --replay-games 4
$PY oracle/verify_walls.py   --logs corpus/logs --games 24
```

Rust 侧是唯一真值。C 侧复现后与 `vectors/hashes.bin` 逐条比对（格式见
`oracle/FORMAT.md`）；不一致时用 `obs_debug.bin` 里的完整 obs 定位。

## 进度

- [x] **M0** Rust 基线可构建 + 黄金向量管线跑通（2026-12-07）
  - Rust: `libriichi.so` 23M / `.rlib` 39M，`cargo build --release --lib` 18.7s
  - 语料: **384 局 / 4523 个 kyoku**（96 seed × 4 打法），日志 9.6MB
  - 向量: **98,479 条记录**（101B/条）、4,523 条牌山（156B/条）、24 条完整 obs；
    确定性已验证（两次 dump 的 `hashes.bin` / `walls.bin` sha256 均相同）
  - 覆盖: hora 82、reach 39、chi 17,088、pon 11,745、daiminkan 306、ankan 352、
    kakan 979、dora 1,636（随机策略仍以流局为主，和牌/符翻覆盖靠 M3 手写用例补）
  - 自校验: `verify_vectors.py` 抽 4 局重放 1035 条，cans/target/mask/sha256 全等；
    `verify_walls.py` 24 局全部 kyoku 的起手/每次自摸/岭上/宝牌逐张一致
- [x] **M1** C 骨架（2026-12-07）：`include/rp.h`（ABI 1）、ctx/错误码、obs_shape 表、
  `Makefile`（`/usr/bin/cc`，C11，`-ffp-contract=off -mfpmath=sse`）、`tests/smoke.c` 全过
- [x] **M2a** 状态机 + 动作掩码（2026-12-07）
  - `update.c` 移植 `start_kyoku`/`tsumo`/`dahai`/`chi`/`pon`/`daiminkan`/`kakan`/
    `ankan`/`reach`/`reach_accepted`/`dora` 全路径；`obs.c` 移植 46 维掩码
  - 差分：**384 局 / 98,479 条记录，cans 0 差异**；mask 仅 2 处不同（都在 bit45，
    因 `can_ron_agari` 依赖的役种判定属 M3）
  - 性能：单线程重放 95MB 日志约 2s，约 **140 万次 update/秒**
  - `sizeof(struct rp_ps)=2960`，热路径零 malloc；ctx 全局锁保证线程安全
  - 新增 `rp_ps_update_n()`：一次解析喂多个座位，单线程 1.31→3.42M updates/s
- [x] **M2b** 观测编码 + 牌山复现（2026-12-07）
  - `rp_deal_from_seed`：SHA3-256(LE64 nonce‖LE64 key‖[kyoku,honba]) → ChaCha12 →
    rand 0.9 的 `IncreasingUniform` 洗牌 → 136 张。**4,523/4,523 条 walls.bin 全等**
  - `rp_ps_encode_obs`：v1/v2/v3 逐段移植 `obs_repr.rs`（938/942/934 行 × 34）
  - v4（1012 行）的尾部 78 行当时留空（SP 段未就绪）；M3b 已补齐
- [x] **M3** 和牌分解 + 役种/符翻/点数（2026-12-07）
  - `agari.c`：9,362 条 `agari.bin` 二分查表、`get_tile14_and_key` 位编码、符计算、
    全部役种（平和/七对/二盃口/九莲/断幺/对对/一色/一盃口/一气/三色/四暗刻/四杠子/
    绿一色/役牌/三元/四喜/全带系/国士/九莲）、立直后暗杠检查
  - `point.c`：`base=min(fu·2^(2+han),2000)` + 满贯以上封顶，荣和/自摸/庄闲公式化
    （与 `point.rs` 穷举表逐项核对）
  - 接线：`tsumo` / `dahai` 的 `has_yaku`、立直后暗杠、观测的 agari 行与
    「无条件听牌」行（红五并入普通五）
  - 差分（384 局 / 98,479 条）：**cans 0、mask 0、v1/v2/v3 观测各 0**
  - 期间修掉 3 个真 bug：`intermediate_kan` 覆盖 → 累积；赤五判定并入；v1 的别家河
    多写 3 行（v1 没有 v3/v4 的 turn 通道）
- [x] **M3b** v4 观测的 SP 段（2026-12-07）
  - `sp.c`（31.9KB）：移植 `algo/sp` 的 `single_player_tables` 固定路径
    （`calc_tegawari=false`、`calc_shanten_down=false`、`maximize_win_prob=false`）：
    巡目概率表、draw/discard 递归、无役过滤、里宝概率（精确算 + `uradora_prob_table`）、
    开放寻址缓存（FNV-1a 键 75B，上限 2^20）
  - `obs.c`：v4 尾部 78 行（EV 2 + 进张 2×34+2 + SP 表 3×17），含
    `agari_points` fallback 路径
  - 差分（384 局 / 98,479 条）：**v1/v2/v3/v4 观测各 0 差异**（四个版本全量 SHA-256）
  - 期间修掉 2 个真 bug：一色判定在七对子时漏了七对牌（误判成字一色役满）；
    `n_left > 122` 时概率表越界写坏后面的缓存
- [x] **M4** mjai JSON 读写 + 对局日志输出（2026-12-07）
  - `jsonw.c`/`mjaiw.c`：16 种事件逐字段对齐 serde 顺序；`meta`（q_values /
    mask_bits / is_greedy / batch_size / shanten / at_furiten / kan_select）可嵌套
  - `log.c`：gzip 9 级 JSONL，写 `.json.gz` 与上游 `dump_json_log` 行序一致
  - 往返差分：**703,329 行、0 parse error、0 mismatch**（0.37s）
  - `tests/smoke.c` 增加 gzip 日志用例
- [x] **M5** ONNX Runtime 推理接入（2026-12-07）
  - `third_party/onnxruntime`：1.20.1 头文件 + `.so`（API v20），`src/ort.c` 用
    `dlopen`，`librp.a` 不硬依赖 ORT
  - 约定：输入 `[N,obs_h,34]` f32，输出中最后一维 46 的张量即 q_values
  - 对拍：合成模型 3 条观测，`max_abs_diff=2.98e-08`
  - 真实 Mortal 权重需自行导出（brain ResNet + dqn GRP → 单输出 wrapper），
    见下文「ONNX 模型」
- [x] **M6** 自对弈调度（锁步 BatchGame）（2026-12-07）
  - `arena.c`：Board/Game 全流程（起手/摸打/鸣牌/杠/立直/和牌/流局/连庄/终局、
    宝牌与里宝、供托、本场、pao、四风连打、四杠散了、九种九牌、流局满贯）
  - 日志流式写 gzip，与 Rust 版同 seed 逐字节比对
  - **tsumogiri 24/24、script（含吃碰杠立直和牌）200/200 全等**
  - `selfplay --policy onnx` 已可把 ONNX q_values 跑成完整半庄，并写出带
    `meta` 的训练日志（合成模型冒烟通过）
- [x] **M7** 性能对比与调优（2026-12-07）
  - 环境吞吐（单进程单线程，含 gzip 日志）：tsumogiri v3 166.8 games/s、
    script v3 153.0 games/s；Rust 同机参照 tsumogiri 608 / script 271（不含 gzip）
  - 多进程：8 进程 **1,003 games/s（6.6×）**、16 进程 1,447 games/s（9.5×）；
    ONNX 合成模型 8 进程 162 games/s（6.3×）
  - `scripts/export_mortal_onnx.py`：`.pth → ONNX`，v1–v4 四个版本随机初始化自检
    `max_abs_diff < 1e-7`，并用真实结构模型跑通完整半庄（2,069 行日志 + meta）
  - 数据集对接：C 日志可被 `GameplayLoader(version=3/4)` 直接读取（每文件 4 局）
  - 现实约束：上游作者 2022-08-19 明确表示**不公开训练权重**
    （[gist](https://gist.github.com/Equim-chan/cf3f01735d5d98f1e7be02e94b288c56)），
    真实权重的端到端对比需自备 `.pth`；导出脚本与多进程调度已就绪
  - C ABI 回接：新增 `build/librp.so`（`-fPIC`）与 `python/mortal_c.py`（ctypes），
    回放 6 局 1,539 条记录的 cans/mask/obs-sha256 全部一致（v3 同样通过）
  - 稳定性：8 进程 × 12,500 局 = **100,000 局 / 98.4s（约 1,016 局/s）零失败**
  - 纯 C 证据：`make clean && make -j8` 0.38s；`ldd` 仅 libc/libm/libz/libdl/
    libpthread；`nm` 无 pyo3/rust 符号；C 源码 **9,153 行**（含头文件）

## 性能（2026-12-07 实测，Ryzen 7 7700X / 8 核 16 线程）

### 观测编码（`tools/obs_bench.c`，不含 SHA-256 / 读盘）

`tools/bench.c`，384 局 / 98.5 MB 日志 / 98,479 个决策点（每事件喂 4 个座位）：

| 模式 | 1 线程 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 逐个 update（每座位各解析一次） | 1.31 | 2.60 | 4.82 | 7.72 | 10.51 M updates/s |
| `rp_ps_update_n`（一次解析、4 座位共享） | 3.42 | 6.34 | 12.29 | 18.46 | 26.92 M updates/s |

- 单线程 1.31M updates/s（763 ns/update）；其中 JSON 解析占 **约 69%**（528 ns/条），
  因此批量入口直接提速 **2.6×**。
- 每线程独立 ctx 时 8 线程 5.4×、16 线程 7.9×（8 物理核 + SMT，受内存/调度限制）。
- **不要跨线程共享一个 ctx**：v1 全局锁下 2/4/8 线程吞吐反而降到 0.94/0.65/0.50M/s。
  自对弈的正确用法是「每线程一个 ctx，线程内用 `rp_ps_update_n` 喂 4 个座位」。

| 编码 | 单线程 | 8 线程 |
|---|---|---|
| v3 全部事件 | 3.9 µs（258,928 obs/s） | — |
| v3 仅决策点 | 11.3 µs | — |
| v4 全部事件 | 846 µs（1,182 obs/s） | 154.7 µs（6,462 obs/s） |
| v4 仅决策点 | **1,623.9 µs**（616 obs/s） | 290.5 µs（3,442 obs/s） |

- SP 是 v4 的主要成本（约 1.6 ms/决策点/线程）；训练走 v4 时按「每 worker 线程独占
  ctx + 批量 update」配置，8 线程约 3.4k 决策点/s。
- v3 的编码开销可以忽略（决策点 11 µs），自对弈用 v3 观测时瓶颈仍在推理与状态机。

## 自对弈吞吐（M7，2026-12-07 实测）

### 同口径对比（单核，都不写 gzip）

`--no-log` 只序列化 JSON 不压缩；Rust 侧 `oracle_*_logs` 也只生成字符串。两边跑同一
script 策略、同一 v1 观测、同样每决策编码一次观测：

| 策略 | 观测 | C games/s | C decisions/s | Rust games/s |
|---|---|---|---|---|
| script | v1 | **293.5** | 274,420 | **274.0** |
| tsumogiri | v1 | 509.1 | 526,899 | 612.1 |
| script | v3 | 245.4 | 229,430 | — |
| tsumogiri | v3 | 517.6 | 535,690 | — |

结论：在两边做同样工作的口径下，C 的 script 路径比 Rust 快约 **7%**。
tsumogiri 那行 C 仍会计算 46 位掩码（策略按掩码选牌），Rust 的 Tsumogiri 只读
`can_discard`，所以那行不是完全同口径。

### 含 gzip 日志（真实训练产物）

`--gzip-level` 控制压缩级别（1 最快、9 最小；**selfplay 默认 1**）：

| 策略 | 观测 | 级别 | C games/s | 单局日志 |
|---|---|---|---|---|
| script | v1 | 1 | **252.1** | 12.1 KB |
| script | v1 | 3 | 240.5 | 9.5 KB |
| script | v1 | 6 | 229.9 | 7.4 KB |
| script | v1 | 9 | 158.8 | 6.7 KB |
| script | v3 | 1 | 208.9 | — |
| tsumogiri | v3 | 1 | 199.8 | — |
| onnx（合成模型） | v3 | 9 | 25.5 | — |
| onnx（合成模型） | v4 | 9 | 0.5 | — |

- gzip 9 是单核最大的开销（script v1 从 293.5 降到 158.8）；级别降到 1 后
  恢复到 252.1，只比完全不压缩慢 14%。
- 体积完全不是问题：v1 单局 12 KB，100 万局约 12 GB；v4 带 SP 也只大几倍。
  训练生成日志一律建议 `--gzip-level 1`，需要长期归档时再降级重压。
- 之前把压缩记成「6%」是错的（那次写 `/dev/null` 仍在压缩，只省了落盘）。
- v3 决策点编码约 11 µs；v4 的 SP（约 1.6 ms/决策点）使吞吐降到 458 决策点/s，
  训练走 v4 时建议每 worker 独占 ctx 并多线程/多进程。

### 多进程扩展（每个 worker 独立 ctx + 独立 ORT session）

| 进程数 | 策略 | 局数 | 墙钟 | 聚合吞吐 | 相对单进程 |
|---|---|---|---|---|---|
| 1 | script v3 | 400 | 2.63 s | 152 games/s | 1.0× |
| 8 | script v3 | 400 | 0.399 s | 1,003 games/s（0.93M 决策/s） | 6.6× |
| 16 | script v3 | 800 | 0.553 s | 1,447 games/s | 9.5× |
| 8 | onnx 合成 v3 | 80 | 0.495 s | 162 games/s | 6.3× |

8 个进程已接近 8 个物理核的线性扩展；16 进程收益递减（SMT + 内存带宽）。
部署建议：**每进程一个 `rp_ctx` + 一个 ORT session，进程内 4 座位批量推理**，不要跨线程共享 ctx。

### 数据集对接

C 产出的 `.json.gz` 已直接喂通上游 `libriichi.dataset.GameplayLoader`：

```python
loader = libriichi.dataset.GameplayLoader(version=3, oracle=False)
files = loader.load_gz_log_files([...])   # 每个文件展开 4 局（每座位一个视角）
game = files[0][0]
obs = game.take_obs()      # list of float32 (934,34)，v4 为 (1012,34)
mask = game.take_masks()   # (46,) bool
```

实测 5 个 C 日志 → 5 个文件 × 4 局，`obs/actions/masks/at_kyoku/dones/
apply_gamma/grp/player_id` 字段齐全，v4 观测同样可读。

## 已决策（2026-12-07）

1. 语料规模：128 局不够，已扩到 **384 局 / 4523 kyoku**；仍以流局为主，和牌/符翻
   靠 M3 手写用例补。
2. 完整牌山导出：**已加**上游只读补丁（见上），`walls.bin` 已逐张校验通过。
3. 进入 M1：已开工，骨架完成并 `make test` 全绿。
4. M2a 差分口径：暂忽略 `can_tsumo_agari`/`can_ron_agari` 两个 bit 与 `mask` 的
   bit43，和牌判定整体推迟到 M3。
5. v1 并发模型：每个 worker 线程持有自己的 `rp_ctx`，同一批事件用
   `rp_ps_update_n` 一条解析喂 4 个座位；不跨线程共享 ctx。
6. 观测版本：先交 v1/v2/v3；v4 等 M3 的 SP/役种接上再补（自对弈若只用 v3 可先行）。
7. `intermediate_kan` 必须**累积**（Rust 是 `Vec::push`）：先大明杠再抢杠时两张牌都挂到
   下一张打出的 kawa 项里；C 最初每次覆盖成 1 张，导致 v3 obs 有 10 条 kawa 差异。
8. 观测版本：v1/v2/v3 已全量对齐（各 98,479 条 0 差异）；v4 只差尾部 78 行 SP 段，
   等 `algo/sp` 移植完再开。
9. SP 只实现上游 `single_player_tables()` 实际用到的固定路径（不算 tegawari / shanten
   down），排序与平手规则逐条照抄；`n_left > 122`（还没摸牌的状态）直接走 fallback，
   不越界访问概率表。
10. v4 全量对齐后，四个观测版本都可用于训练；默认仍用 v3（编码快 ~140×），
    需要 SP 特征时再切 v4。
11. 自对弈的 ONNX 推理按「同一轮最多 4 个座位打包成一次 Run」实现；合成模型上
    提升不明显（拷贝成本占比高），真实 ResNet 下批推理收益更大。
12. 横向扩展用**多进程**：每进程独立 ctx + 独立 ORT session；实测 8 进程 6.6×、
    16 进程 9.5×（8 物理核）。

## 自对弈与差分

```bash
make tools
# 与 Rust 逐字节比对（同 nonce/key）
./build/selfplay --nonce 0 --key 0 --out /tmp/c.json.gz --policy script
# ONNX 策略（合成模型冒烟；真实权重替换 --model 即可）
./build/selfplay --nonce 0 --key 0 --out /tmp/o.json.gz --policy onnx \
    --model build/toy.onnx --obs-version 4
```

Rust 侧对应入口：`libriichi.oracle_tsumogiri_logs([(0,0),...])` /
`oracle_script_logs(...)`（本地补丁 `oracle_export.rs`）。两边的策略规则一致，
且都不写 meta，所以可以直接 `diff`。

## ONNX 模型

真实 Mortal 权重不在上游仓库里（作者 gist 2022-08-19 明确说不公开），但社区有
几个流出检查点（v3 45MB、v4 130MB），本机放在 `build/models/`。导出：

```bash
python3 scripts/export_mortal_onnx.py --checkpoint build/models/mortal_v3.pth \
    --out build/models/mortal_v3.onnx            # 自动识别 v3/v4 的 config
# 单输入 obs [N,H,34] → 单输出 q_values [N,46]（不做 mask/-inf，C 侧 argmax_masked）
```

导出脚本支持 `--random-init` 自检；实测 v1–v4 与 Python onnxruntime 的
`max_abs_diff < 1e-7`。注意社区权重多是 **obs+mask 双输入** 的 ONNX，
C 侧用 `rp_ort_q_values_masked`（自动检测 mask 输入）。

## 模型蒸馏（实验，2026-12-07）

目标：不满足于“能跑的环境”，再验证一条「小模型 + C 环境」的可用路线。
做法是行为蒸馏 + 三轮 DAgger——教师 Mortal v3（11.3M）→ 学生 Transformer
（2.97M → 6.72M → 9.44M），暂未接 CQL / 自对弈微调。细节、命令和完整数据表见
[`train/README.md`](train/README.md)。

| 学生 | 参数 | 训练步 | 与教师 top-1 | 1v3 avg_rank | avg_pt |
|---|---|---|---|---|---|
| v3a | 2.97M | 13k | 82.7%（script 状态） | 3.100 | −46.8 |
| student_v1 | 6.72M | 60k | 82.4%（教师状态） | 2.815 | −24.5 |
| student_v2 | 6.72M | 90k | 86.3% | 2.775 | −17.8 |
| big3 | 9.44M | 60k | 87.3% | 2.740 | −17.6 |
| student_v3 | 9.44M | 85k | 89.1% | 2.575 | −6.5 |
| **student_v4** | **9.44M** | **105k** | **89.8%** | **2.545** | **−2.9** |

参照：教师 ONNX 对教师 pth = 2.500（100 局，名次分布 25/25/25/25）；随机 ≈ 3.0；
200 局 SE≈0.08。**student_v4 只比教师低 0.045 名，基本打平**，能打完整半庄、
规则全对。吃/杠仍是短板（75%/60%），根因是 `kan_select` 两阶段视角没进训练集。
产物：`build/models/student_v4.onnx`（37MB）。下一步：补 kan_select 样本、
继续 DAgger，再转 CQL/1v3 微调。

## Python 回接（ctypes）

```bash
make lib    # 产出 build/librp.a 和 build/librp.so
python3 python/test_binding.py 6 4   # 6 局、v4，与 golden 逐条比对
```

```python
from mortal_c import MortalC
env = MortalC(version=4)
with env.player(0) as ps:
    cans = ps.update('{"type":"start_game","names":[],"seed":[0,0]}')
    obs, mask = ps.encode_obs()       # (1012,34) float32 + (46,) bool
```

不需要 Rust 绑定；`rp_deal_from_seed`、`rp_ps_update_n`（4 座位共享一次解析）也在
绑定里。注意：一个 `rp_ctx` 只在一个线程里串行用。

## 状态

M0–M7 全部完成，仓库现在是「纯 C11 环境 + 自对弈 + 日志」，可替换上游 `libriichi`
的 arena/state 用于数据生产。

后续可选（不阻塞迁移目标）：

- 拿到 `.pth` 后跑真实权重的端到端吞吐（`export_mortal_onnx.py` → `selfplay`）；
- `dataset → train.py` 的最小训练循环联调；
- 需要 oracle/invisible 观测（分布式训练）时再补 `encode_oracle_obs`。
