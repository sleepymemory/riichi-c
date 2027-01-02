# 外部模型登记与评测接入（EXT_MODELS）

更新日期：2027-01-02（Asia/Shanghai）。本文件登记 `tools/rh_table.py` 通过外部适配器接入的所有非 Mortal 模型，以及离线分析工具。机器可读版本见 [`tools/ext_models.json`](../tools/ext_models.json)（字段：adapter、spec 前缀/示例、权重路径、环境变量、设备、实测延迟、许可/署名、状态/限制）。

> 权重、外部仓库、JDK/venv 一律放在仓库外（`/tmp/...`、`build/...`，均 gitignore）；**不要提交进 git**。本仓库只包含适配器源码，不包含任何第三方权重或外部仓库源码（Epsilon 桥除外，见下）。

## 1. 快速开始

### 1.1 `--agents` spec 语法

每个座位一个 spec，逗号分隔；`rh_table.py` 按座位轮换（每局把 spec 列表循环移位）。可用前缀：

| 前缀 | 引擎 | 适配器 | 示例 spec |
|---|---|---|---|
| `p:` | PXR v1.3 | `tools/ext_pxr.py` | `p:/tmp/io_repos/weights/pxr_v1.3.pt` |
| `t:` | TanyaoDojo LeanACNet | `tools/ext_tanyao.py`（见 §4，main 可能尚未合入） | `t:/tmp/io_repos/weights/bc_lean_g402.pkl` |
| `e:` | Epsilon Prism v4.0 | `tools/ext_epsilon.py` + `tools/ext_epsilon_bridge/` | `e:/tmp/io_repos/weights/eps4/epsilon-prism-v4.0-balance` |
| `l:` | RiichiLM | `tools/ext_riichilm.py` | `l:/tmp/io_repos/weights/riichilm-base-1m.pt` |
| `g:` | hongdp LLM_Mahjong | `tools/ext_hongdp.py`（仅骨架，不可用） | `g:<checkpoint.pt>`（无公开权重） |
| `x:` | 内置：ONNX /归档 / MIAI 等 | `tools/riichienv_miai.py` 等 | `x:build/miai/riichi-4p-2613.safetensors:B` |

MIAI 的 `x:<path>:<tag>` 中 tag 为模型变体（`B` 基线 / `H` 人类数据微调 / `A`、`C`）；省略 tag 时适配器默认 `B`。

### 1.2 评测与统计工具链

- `tools/rh_table.py`：按局跑一桌 4 人并输出 `summary.json`、`games.jsonl`（一局一行，含每局 seed 与 4 座位 engine/rank/score）；`--per-game-seed` 时第 `gi` 局 seed = `--seed + gi`，每局新建环境并 `random.seed` / `np.random.seed`。`summary.json` 若外部适配器有计数器会附带 `engines_debug: {label: {unmatched, errors, ...}}`。
- `tools/eval_stats.py`：从 `summary.json` / `games.jsonl` / shard 目录读结果，输出每引擎 `avg_rank`、`avg_score`、1–4 位率，以及**按局配对差值**（引擎 − 基线）的均值、SE、t、95% CI。配对单位是"局"（同一局里引擎在该局的均值 vs 基线的值），不是座位，天然按游戏 cluster；只有 summary 没有逐局数据时给出告警且不计算配对差。
  ```bash
  ~/.venvs/riichienv/bin/python tools/eval_stats.py DIR [DIR...] [--baseline LABEL] [--pairwise] [--json]
  ```
  函数接口：`load_results(paths)`、`aggregate(rows, summaries=None, engine_order=None)`、`compute_pairs(rows, engine_order)`、`paired_stats(diffs)`、`summarize(paths, baseline=None, engine_order=None)`、`format_report(report, show_pairwise=False)`。
- `tools/ext_tournament.py`：多 shard 锦标赛。把总 games 均分到 K 个 shard（各 shard 独立 `tools/rh_table.py` 子进程，带 `--per-game-seed`；seed 连续且可由 manifest 追溯），等待后调用 eval_stats 合并，打印每引擎指标 + 两两配对差矩阵 + 缺失/失败告警。任一 spec 的适配器/权重不可用会在启动任何评测前打印 `[不可用]` 并退出 2（不静默跳过）。输出目录要求不存在或为空。
  ```bash
  ~/.venvs/riichienv/bin/python tools/ext_tournament.py \
    --agents 'p:/tmp/io_repos/weights/pxr_v1.3.pt,x:build/miai/riichi-4p-H-2613.safetensors:H,x:build/miai/riichi-4p-2613.safetensors:B,x:build/miai/riichi-4p-2613.safetensors:B' \
    --games 40 --shards 4 --seed-base 1 --out build/tournament_pxr --keep-log --nice 10 --omp 2
  ```
  每个 shard 目录为 `s0000/`、`s0001/`…，含 `summary.json`、`games.jsonl`、`logs/`（`--no-log` 时省略牌谱）；根目录 `manifest.json` 记录总 games、各 shard seed 区间、命令、preflight 结果、缺失引擎与覆盖率告警。**每个引擎在每个 shard 内坐遍 4 个座位需要 shard 内 games ≥ 4（或 ≥ spec 数）**；少于 4 局会有覆盖告警（例如 2 局冒烟），但不会失败。
- 统计冒烟示例（只验证工具链路）：`--shards 2 --games 2 --no-log` 约 4 局；结果在 `build/` 下（gitignore）。

### 1.3 环境变量速查

| 变量 | 适用 | 说明 |
|---|---|---|
| `PXR_SITE` | PXR | 默认 `/tmp/pxr_env`（fallback `/tmp/pxr_ext_site`）；指向含 `pxr_mahjong`/`yamawake` 的 site 目录 |
| `PXR_DEVICE` / `PXR_SAMPLE` / `PXR_SEED` / `PXR_THREADS` | PXR | 设备（默认 CUDA→MPS→CPU）、确定性/随机采样、采样种子、CPU 线程数 |
| `EPSILON_JAVA`/`JAVA_HOME` | Epsilon | JDK 21；本机 `JAVA_HOME=/tmp/epsbridge/jdk-21.0.13.1+2` |
| `EPSILON_JAR` | Epsilon | 补丁 jar：`/tmp/epsbridge/epsilon-prism-linux.jar` |
| `EPSILON_CACHE_DIR` | Epsilon | 解压权重/桥类缓存，默认 `~/.cache/ext_epsilon` |
| `EPSILON_MODEL` / `EPSILON_BRIDGE_CP` / `EPSILON_STATS=1` / `EPSILON_KEEP_LOG=1` / `DJL_CACHE_DIR` | Epsilon | 默认模型/预编译桥类/调试计数/保留 JVM 日志/DJL libtorch 缓存 |
| `RH_RIICHILM_PYTHON` / `RH_RIICHILM_REPO` | RiichiLM | 默认 `/tmp/venv-riichilm/bin/python`、`/tmp/io_repos/RiichiLM` |
| `RH_RIICHILM_DEVICE` / `RH_RIICHILM_TIMEOUT` / `RH_RIICHILM_TEMPERATURE` / `RH_RIICHILM_TOP_P` / `RH_RIICHILM_SEED` / `RH_RIICHILM_END_TIMEOUT` | RiichiLM | 默认 `auto` / 300s / 0 / — / 20261204 / 30s |
| `RH_RIICHILM_LIVE=1` | 测试 | 允许真实权重整局测试（默认 skip） |
| `TANYAO_*` | TanyaoDojo | 见 `tools/ext_tanyao.py` docstring（该适配器在 feat/ext-tanyao） |
| `RIICHIAUDIT_ROOT` | RiichiAudit | 默认 `/tmp/io_repos/RiichiAudit` |
| `OMP_NUM_THREADS` | 全部 | `ext_tournament` 用 `--omp`（默认 2）注入子进程 |
| `EPSILON_LIVE_MODEL=1` | 测试 | 仅 live 桥测试用 |

## 2. 模型登记

<!-- 以下字段与 tools/ext_models.json 一一对应；表格中“延迟”均为本机实测，引用 build/research/ext_* 报告（gitignore，不入库）。 -->

### 2.1 MIAI（Miai Mahjong）B / H

| 项 | 内容 |
|---|---|
| spec | `x:build/miai/riichi-4p-2613.safetensors:B`、`x:build/miai/riichi-4p-H-2613.safetensors:H` |
| 适配器 | `tools/riichienv_miai.py`（内置 x: 路径） |
| 权重 | `build/miai/riichi-4p-2613.safetensors`、`build/miai/riichi-4p-H-2613.safetensors`（gitignored） |
| 环境变量 | 无（可选 `RH_MIAI_*` 见适配器；native 库 `build/miai/native/libmikiri_c.so`） |
| 设备/GPU | CPU native 库，无 GPU 路径 |
| 实测延迟 | CPU 原生约 23 ms/步（另加整手重放 1.2–1.5 s/次）；事件路径 p50 约 17 ms，决策帧增量 p95 30–38 ms |
| 许可/署名 | 引擎 MIT（nanomena，2026）；权重 **Miai Model License 1.0**：可研究/修改/蒸馏/商用，但再分发权重或蒸馏权重须保留同许可全文、署名 "Miai Mahjong by nanomena" + https://riichi.miai.moe/，并说明修改与是否蒸馏 |
| 示例 | `~/.venvs/riichienv/bin/python tools/rh_table.py --agents 'x:build/miai/riichi-4p-2613.safetensors:B,x:build/miai/riichi-4p-H-2613.safetensors:H,x:build/miai/riichi-4p-2613.safetensors:B,x:build/miai/riichi-4p-2613.safetensors:B' --games 4 --seed 1 --out build/rh_table_miai` |
| 状态/限制 | 可用；B 与 H 均已跑通（H 做过加载+合成起手 smoke；`build/research/ext_miai_h_smoke`）。E11：1×MIAI B vs 3×学生 v4，1000 局 2.090 vs 2.637；1×MIAI B vs 3×Mortal，500 局 2.366 vs 2.545 |

### 2.2 PXR v1.3

| 项 | 内容 |
|---|---|
| spec | `p:/tmp/io_repos/weights/pxr_v1.3.pt` |
| 适配器 | `tools/ext_pxr.py` |
| 权重 | `/tmp/io_repos/weights/pxr_v1.3.pt`（约 7M 参数网络；不入库） |
| 环境变量 | `PXR_SITE`（默认 `/tmp/pxr_env`）、`PXR_DEVICE`、`PXR_SAMPLE`（deterministic 默认/stochastic）、`PXR_SEED`、`PXR_THREADS` |
| 设备/GPU | PXR 默认 CUDA（可用时）→MPS→CPU；本机延迟数据为 CPU（release wheel：pxr 1.1.0 + yamawake 0.21.1 + riichienv 0.4.8，torch 2.12.1；上游声明 torch>=2.15） |
| 实测延迟 | CPU 单次 act：median 24.1 ms、p90 31.1 ms、max 110.8 ms |
| 许可/署名 | 代码 **MIT (c) 2026 Shintaro Minami**；v1.3 权重 **MIT**（v1.0–v1.2 权重为 CC BY-NC-4.0，仅 v1.3 走 MIT 适配器路径） |
| 示例 | `PXR_SITE=/tmp/pxr_env ~/.venvs/riichienv/bin/python tools/rh_table.py --agents 'p:/tmp/io_repos/weights/pxr_v1.3.pt,x:build/miai/riichi-4p-H-2613.safetensors:H,x:build/miai/riichi-4p-H-2613.safetensors:H,x:build/miai/riichi-4p-H-2613.safetensors:H' --games 4 --seed 1 --out build/rh_table_pxr` |
| 状态/限制 | 可用；8 局冒烟（1×PXR vs 3×MIAI H）PXR avg_rank 2.875，H 2.375（`build/research/ext_pxr_smoke`）。依赖 `/tmp/pxr_env`，权重不入库 |

### 2.3 TanyaoDojo LeanACNet（bc_lean_g402）

| 项 | 内容 |
|---|---|
| spec | `t:/tmp/io_repos/weights/bc_lean_g402.pkl`（或 `t:bc_lean_g402.pkl`，按适配器搜索路径） |
| 适配器 | `tools/ext_tanyao.py` —— **目前只在 `feat/ext-tanyao` 分支，main 尚未合入**；适配器不静态 import，缺文件时预检/运行报明确提示 |
| 权重 | `/tmp/io_repos/weights/bc_lean_g402.pkl`（24,965,407 B，92 个 float32 数组；**实测 6,240,184 参数**，模型卡标称 12.4M 与实际不符，以文件为准）；不入库 |
| 环境变量 | 见 `tools/ext_tanyao.py` docstring（JAX/Flax；本机 riichienv venv 无 jax/flax） |
| 设备/GPU | JAX/Flax（权重为 pickle 数组）；未做 GPU 验证 |
| 实测延迟 | 未测单步延迟；仅有分支上的 8 局冒烟 |
| 许可/署名 | 权重与核心训练代码 **MIT**（模型卡：MIT for these weights and the core training code）；上游 `jax_rl/mjai_bot/` 评测桥链接 libriichi、为 **AGPL-3.0**——**本仓库未引入/复制该桥**。署名 TanyaoDojo / Twu31 |
| 示例 | 合入后：`~/.venvs/riichienv/bin/python tools/rh_table.py --agents 't:/tmp/io_repos/weights/bc_lean_g402.pkl,x:build/miai/riichi-4p-2613.safetensors:H,x:build/miai/riichi-4p-2613.safetensors:H,x:build/miai/riichi-4p-2613.safetensors:H' --games 4 --seed 1 --out build/rh_table_tanyao` |
| 状态/限制 | 分支冒烟：8 局（1×Tanyao vs 3×MIAI H）Tanyao avg_rank 2.25，H 2.583（`build/research/ext_tanyao_smoke`）。需要 87 槽观测（34×20 planes + 26 scalars）并用 KyokuTracker 重建状态；JAX 环境未装在宿主 venv；**main 上 `ext_tournament` 会报“适配器 tools/ext_tanyao.py 不存在（该引擎尚未合入当前检出）”并退出 2**，合入后无需改工具即可自动可用 |

### 2.4 Epsilon Prism v4.0（attack / balance / defence）

| 项 | 内容 |
|---|---|
| spec | `e:/tmp/io_repos/weights/eps4/epsilon-prism-v4.0-balance` 或 `e:/tmp/io_repos/weights/v4balance.zip` |
| 适配器 | `tools/ext_epsilon.py` + 进程边界桥 `tools/ext_epsilon_bridge/EpsilonBridge.java`（GPL-3.0-or-later，default 包，486 行；首次运行由适配器 `javac` 编译到缓存） |
| 权重 | `/tmp/io_repos/weights/eps4/epsilon-prism-v4.0-{attack,balance,defence}/`（`policy.json` + `m0/model.json` + `m0/weights.bin`，约 9.4M 参数；zip 17,333,081 B；不入库） |
| 环境变量 | `JAVA_HOME=/tmp/epsbridge/jdk-21.0.13.1+2`（或 `EPSILON_JAVA`）、`EPSILON_JAR=/tmp/epsbridge/epsilon-prism-linux.jar`（官方 jar + 自建 Linux `libdjl_torch.so`）、`EPSILON_CACHE_DIR`（默认 `~/.cache/ext_epsilon`）、`EPSILON_MODEL`、`EPSILON_BRIDGE_CP`、`EPSILON_STATS`、`EPSILON_KEEP_LOG`、`EPSILON_LD_PRELOAD`/`EPSILON_LIBSTDCXX`、`EPSILON_LIBSTDCXX_SEARCH`、`DJL_CACHE_DIR` |
| 设备/GPU | **CPU**（DJL/PyTorch 2.11.0 CPU JNI 的补丁 jar）；GPU（CUDA/ROCm）未测，需要自建对应 flavor JNI |
| 实测延迟 | CPU JSON-RPC 往返（含推理）avg 13.43 / 11.41 ms/决策（2 局暖缓存冒烟，fallbacks=0）；JVM 暖启 0.77 s、同进程第二 seat 0.000 s；首次若 DJL 缓存为空会下载/解压约 741 MB（约 5 分钟）；冷启整局 359 s，暖启 2 局分别 14 s / 80 s（大部分时间是对手 MIAI H 与环境） |
| 许可/署名 | **代码 GPL-3.0**（上游 `eq-y/epsilon`，commit 1332c80，v4 PR）；**权重 MIT**（`epsilon-prism-v4.0-balance/LICENSE`）；桥 `EpsilonBridge.java` 为 GPL-3.0-or-later，仅通过 stdin/stdout JSON 行协议与 Python 交互；仓库不含 Epsilon 源码/jar/权重，再分发 jar+权重+桥需遵守 GPL-3.0（提供对应源码）与 MIT |
| 示例 | `JAVA_HOME=/tmp/epsbridge/jdk-21.0.13.1+2 EPSILON_JAR=/tmp/epsbridge/epsilon-prism-linux.jar ~/.venvs/riichienv/bin/python tools/rh_table.py --agents 'e:/tmp/io_repos/weights/eps4/epsilon-prism-v4.0-balance,x:build/miai/riichi-4p-2613.safetensors:H,x:build/miai/riichi-4p-2613.safetensors:H,x:build/miai/riichi-4p-2613.safetensors:H' --games 2 --seed 1 --out build/rh_table_epsilon` |
| 状态/限制 | 可用（CPU；4 人天凤 TENHOU_4P 已验证）；live 桥测试 0.92 s 通过；3 人（NUKI）未测；`java` 不在 PATH，需设 `JAVA_HOME`/`EPSILON_JAR`（`ext_tournament` 在默认路径存在时自动补这两个变量） |

### 2.5 RiichiLM（Base 1M）

| 项 | 内容 |
|---|---|
| spec | `l:/tmp/io_repos/weights/riichilm-base-1m.pt` |
| 适配器 | `tools/ext_riichilm.py`（每座位一个 `python -m mahjong serve-mjai` 子进程，mjai-standard 严格 1:1 锁步；每局开始自动重拉） |
| 权重 | `/tmp/io_repos/weights/riichilm-base-1m.pt`（409,112,985 B；SHA256 `521b374e0804fe0a251c760ece3e41bc164ca5e702dd2259c8b065e2a4a1ae1e`；不入库）。500k 权重（sha `1ed015d4…`）未下载 |
| 环境变量 | `RH_RIICHILM_PYTHON`（默认 `/tmp/venv-riichilm/bin/python`）、`RH_RIICHILM_REPO`（默认 `/tmp/io_repos/RiichiLM`）、`RH_RIICHILM_DEVICE`（auto）、`RH_RIICHILM_TIMEOUT`（300）、`RH_RIICHILM_TEMPERATURE`（0）、`RH_RIICHILM_TOP_P`、`RH_RIICHILM_SEED`（20261204）、`RH_RIICHILM_END_TIMEOUT`（30） |
| 设备/GPU | GPU 强烈推荐（RTX 4080 CUDA）；CPU 可用但约 15× 慢 |
| 实测延迟 | GPU：单局 11.8 s，106 决策，mean 0.040 s / p50 0.035 / p90 0.048 / max 0.736 s，加载 5.31 s；CPU（OMP=2）：单局 183.7 s，182 决策，mean 0.847 s / p50 0.426 / p90 0.786 / max 10.257 s，加载 4.53 s；vs 3×MIAI H 1 局 seat0 2 位、总 71 s |
| 许可/署名 | 代码 **Apache-2.0**（`github.com/DRAFT12138/RiichiLM` commit c74c6b0）；权重 **CC-BY-NC-4.0**（仅非商用研究；HF `Draft12138/RiichiLM-Base` revision 400dd2de…）；署名 Draft12138/RiichiLM 并保留许可说明 |
| 示例 | `~/.venvs/riichienv/bin/python tools/rh_table.py --agents 'l:/tmp/io_repos/weights/riichilm-base-1m.pt,x:build/miai/riichi-4p-H-2613.safetensors:H,x:build/miai/riichi-4p-H-2613.safetensors:H,x:build/miai/riichi-4p-H-2613.safetensors:H' --games 4 --seed 1 --out build/rh_table_riichilm` |
| 状态/限制 | 可用；GPU 冒烟 unmatched=0；测试 12 项（默认 11 过 + 1 live skip）。环境在 `/tmp/venv-riichilm`（Python 3.13 + 自带 riichienv 0.4.10；宿主 riichienv 0.4.11 缺 `live_remaining` 会崩）；需 `/tmp/io_repos/RiichiLM` 源码；`--game-mode` 仅默认 2；整局/决策延迟较高 |

### 2.6 hongdp LLM_Mahjong

| 项 | 内容 |
|---|---|
| spec | `g:<checkpoint.pt>`（当前不可用） |
| 适配器 | `tools/ext_hongdp.py` —— 仅研究性骨架，`create_agent()` 抛 `HongdpUnavailableError` 并附取证说明 |
| 权重 | **不可得**：GCS 桶私有（匿名 curl 403 / AccessDenied）、GitHub Releases 为空、HF 无匹配；上游 `experiments/` 被 gitignore；无任何公开镜像 |
| 环境变量 | 无 |
| 设备/GPU | n/a |
| 实测延迟 | 未实测；仅上游说明约 4.6 ms/决策（CPU，torch+numpy+mahjong；本机未验证，仅供记录） |
| 许可/署名 | **无 LICENSE/COPYING → 默认保留所有权利**；未复制其源码/权重；不要再分发 |
| 示例 | 不可运行。`rh_table --agents g:...` 会得到明确的不可用错误 |
| 状态/限制 | 不可用（2027-01-02 复查取证）。观测 56×34+29，动作 46/83 槽。除非作者公开权重并给出许可，否则不要接入 |

### 2.7 RiichiAudit（离线）

| 项 | 内容 |
|---|---|
| 入口 | `tools/riichiaudit_offline.py`（**不是** `rh_table` spec，无对局动作） |
| 适配器/工具 | `tools/riichiaudit_offline.py`：读已结束 MJAI 日志，输出每时点危险牌/待牌/听牌；只接受以 `end_game` 结束的牌谱，未结束日志在加载模型前即被拒绝（exit 2） |
| 权重 | `/tmp/io_repos/RiichiAudit/weights/our_reader.safetensors`（83,233,560 B，约 20.8M 参数）+ habits 模型；不入库 |
| 环境变量 | `RIICHIAUDIT_ROOT`（默认 `/tmp/io_repos/RiichiAudit`） |
| 设备/GPU | CPU |
| 实测延迟 | 约 10–25 ms/时点（CPU，离线；adapter docstring 记 20–30 ms 量级） |
| 许可/署名 | 代码 **MIT (c) 2026 feierbuqiu**；权重 **RiichiAudit Model Weights License**（`weights/LICENSE-WEIGHTS`）：可免费使用/修改/分发（含商用），但**第 3 条禁止用于进行中对局的实时分析**（仅赛会/平台主机有第 4 条例外）；再分发须附许可全文、署名、说明修改并保留第 3–4 条 |
| 示例 | `~/.venvs/riichienv/bin/python tools/riichiaudit_offline.py build/rh_table_x/logs/<completed>.mjai.jsonl` |
| 状态/限制 | 可用（离线复盘/统计）；**禁止 live/进行中对局/在线对手/实时辅助**；输出为分析结果，不产生对局动作；2 份完成日志跑通 |

## 3. 许可与署名总表

| 模型 | 代码 | 权重 | 本仓库是否含第三方代码/权重 | 再分发/引用要求 |
|---|---|---|---|---|
| MIAI | MIT (nanomena) | Miai Model License 1.0 | 否 | 署名 "Miai Mahjong by nanomena" + 链接；权重/蒸馏权重同许可、说明修改 |
| PXR v1.3 | MIT (c) 2026 Shintaro Minami | MIT（v1.3；v1.0–v1.2 CC BY-NC-4.0） | 否 | 保留 MIT 版权与许可；旧版权重不要按 MIT 路径再分发 |
| TanyaoDojo | 核心 MIT；上游 `mjai_bot` 桥 AGPL-3.0 | MIT | 否（桥未引入） | 署名 TanyaoDojo/Twu31，保留 MIT；不要引入 AGPL 桥 |
| Epsilon v4.0 | GPL-3.0（桥 GPL-3.0-or-later） | MIT | 仅自写桥源码（GPL-3.0-or-later） | 再分发 jar+权重须提供对应源码；保留 MIT 声明 |
| RiichiLM | Apache-2.0 | CC-BY-NC-4.0 | 否 | 署名 + Apache 声明；权重仅非商用 |
| hongdp | 无许可（保留所有权利） | 不可得 | 否 | 不复制、不再分发 |
| RiichiAudit | MIT (c) 2026 feierbuqiu | Model Weights License（禁实时进行中对局） | 否 | 附 LICENSE/LICENSE-WEIGHTS 全文、署名、说明修改；禁止 live |

完整第三方声明见仓库根 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。

## 4. 未完成接入与已知限制

- **TanyaoDojo**：`tools/ext_tanyao.py` 在 `feat/ext-tanyao` 分支，main 尚未合入；本分支 `rh_table` 的 `t:` 走动态 import，`ext_tournament` 预检会报告“适配器不存在/该引擎尚未合入当前检出”并退出 2。合入后无需改动即可使用 `t:<weights>`；若还需把 `t:` 加入 `EXT_MODULES`/文档测试，合入时一并检查。权重实测 6,240,184 参数（不是模型卡 12.4M）。
- **hongdp**：无权重、无许可，保持 `g:` 骨架；不要尝试绕过（403/私有桶）。
- **Epsilon**：仅 CPU 验证；3 人 NUKI 未测；首次运行 DJL 会下载/解压 libtorch（约 5 分钟）；JNI 需系统 gcc 9.4 构建（conda gcc 15 产物需要 GLIBCXX_3.4.29，本机 libstdc++ 只有 3.4.28）。
- **PXR**：本机用 `/tmp/pxr_env`（pxr 1.1.0 + yamawake 0.21.1 + riichienv 0.4.8，torch 2.12.1），上游声明 torch>=2.15；未做 GPU 延迟实测。
- **RiichiLM**：必须用 `/tmp/venv-riichilm`（自带 riichienv 0.4.10）；宿主 riichienv 0.4.11 缺 `live_remaining` 会 AttributeError；整局/决策明显慢于 PXR/MIAI；权重 CC-BY-NC，禁止商用。
- **RiichiAudit**：禁止任何进行中对局/实时辅助；只做已完成牌谱离线复盘。
- 所有模型/外部环境仅位于本机 `/tmp`、`build/`（gitignore）；换机需按 `tools/ext_models.json` 的路径/环境变量重新准备。

## 5. 文献与研究文档关联

本仓库 `docs/AI-LANDSCAPE.md`（2026-12-08 版）与 `docs/EXTERNAL-MODELS.md` 是早期调研，曾漏掉 MIAI、PXR、Epsilon、TanyaoDojo、RiichiLM 等（当时多无公开权重）；2027-01-02 的调研笔记在 `build/research/literature_landscape.md`（**gitignored，非许可依据，仅供追溯**），原始快照在 `build/research/sources/`。研究笔记与各适配器实现记录（`build/research/ext_*_feasibility.md`、`ext_*_smoke/`）之间用来源链接关联；本文档的许可信息以各上游仓库 `LICENSE`/`weights/LICENSE*` 与上表为准，不依赖 gitignored 笔记作许可依据。上游链接：MIAI https://riichi.miai.moe/ 与 https://github.com/nanomena/mikiri ；PXR https://github.com/ShintaroMinami/pxr-mahjong ；TanyaoDojo https://huggingface.co/Twu31/TanyaoDojo ；Epsilon https://github.com/eq-y/epsilon ；RiichiLM https://github.com/DRAFT12138/RiichiLM 与 https://huggingface.co/Draft12138/RiichiLM-Base ；hongdp https://github.com/hongdp/LLM_Mahjong ；RiichiAudit https://github.com/feierbuqiu/riichiaudit 。
