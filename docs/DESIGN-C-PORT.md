# Mortal 环境器（libriichi）迁移到 C 的设计方案

- 日期：2026-12-07
- 目标场景：**高性能自对弈**，用 C 替换 Python 侧的对局循环
- 源码基线：`/home/process/repo/Mortal/Mortal`，commit `0cff2b5`（2025-09-28），AGPL-3.0-or-later
- 结论一句话：**可做，建议只迁"环境 + 自对弈调度"（约 9.6k 行），训练仍留在 Python；推理走 ONNX Runtime C API。**

---

## 1. 目标与非目标

### 1.1 目标

1. 用纯 C11 实现麻将环境，行为与 Rust 版 **逐位可对照**：
   - 同一 mjai 事件序列 → 同一 `ActionCandidate` / action mask / 观测张量；
   - 同一 `(nonce, key)` 种子 → 同一牌山、同一局结果。
2. 单进程多线程跑自对弈，**吞吐显著高于现有 Python 路径**（以 M0 实测基线为准）。
3. 推理后端可插拔：v1 接 ONNX Runtime C API；保留空实现/随机策略用于跑通流程。
4. 输出与现有 `OneVsThree / TwoVsTwo` 兼容的 mjai 对局日志（`.json.gz`），Python 训练侧 `dataset` 不改。
5. 提供稳定 C ABI，Python 可用 `ctypes` 回接（便于 A/B 和渐进替换）。

### 1.2 非目标

- **不迁移 PyTorch 训练**：`mortal/train.py`、`train_grp.py`、`model.py` 留在 Python。
- 不迁移 `dataset` / `stat` / `viewer` / `log-viewer`。
- 不追求跨平台（先 Linux x86-64 + gcc/clang）。
- 不重写规则为"更优雅"的版本；**以 Rust 行为为唯一标准**，包括它的怪癖。

---

## 2. 现状基线（已核对）

| 项 | 事实 |
|---|---|
| 语言/构建 | Rust 2024 edition，pyo3 0.25；`crate-type = ["cdylib", "rlib"]` |
| 是否构建过 | **否**：无 `.so`、无 `target/`，机器上没有 `cargo` |
| 环境核心 | `libriichi/src` 合计约 9.6k 行（不含 `state/test.rs` 1418 行测试） |
| 分组行数 | `state/` 4558、`arena/` 1826、`algo/` 3206、`mjai/` 438 |
| Python 侧 | `mortal/*.py` 2078 行（含 PyTorch 模型与训练） |
| 预计算表 | `shanten_suhai.bin.gz` 190KB、`shanten_jihai.bin.gz` 5.7KB、`agari.bin.gz` 43KB、`uradora_prob_table.txt` 0.4KB |
| 观测 | v4 = `1012 × 34` f32；v1/2/3 = 938/942/934 × 34 |
| 动作空间 | 46：0–33 弃牌、34–36 赤五弃牌、37 立直、38–40 吃、41 碰、42 杠、43 和、44 九种九牌、45 pass |
| 牌编码 | `Tile(u8)`：0–33 普通、34–36 赤五、37 未知 |
| 发牌 | `SHA3-256(nonce, key, kyoku, honba)` → `ChaCha12Rng` → 136 张 Fisher-Yates |
| 关键入口 | `state/update.rs:14`、`arena/board.rs:131`、`arena/game.rs:222`、`state/obs_repr.rs:126` |

> 注意：`shanten.rs` 自称是 tomohxx C++ 实现的 Rust 移植，`agari.rs` 是 EndlessCheng Go 版移植。**原版就是 C/C++/Go，表格式有公开出处**，这是本项目最大的有利条件；移植时优先复用上游实现而不是硬翻译 Rust。

---

## 3. 总体架构

```
┌──────────────────────────── c_riichi 进程 ────────────────────────────┐
│                                                                        │
│  main: 解析参数 / 载入 .onnx / 建线程池                                  │
│                                                                        │
│  ┌── arena 调度器（1 个主线程）──────────────────────────────────┐      │
│  │  for cycle:                                                  │      │
│  │    1. 对每个活跃 game 调 board_poll() → 收集需要行动的 seat     │      │
│  │    2. 把所有 (obs, mask) 打包成一个 batch                      │      │
│  │    3. 推理（ONNX Runtime，一次 forward）                       │      │
│  │    4. 把 action 填回各 game，继续                            │      │
│  └──────────────────────────────────────────────────────────────┘      │
│                                                                        │
│  ┌── per-game 状态（纯数据，无堆分配）───────────────────────────┐      │
│  │  rp_board { rp_player_state st[4]; ... }                      │      │
│  └──────────────────────────────────────────────────────────────┘      │
│                                                                        │
│  输出：mjai .json.gz 日志 + 结果统计                                    │
└────────────────────────────────────────────────────────────────────────┘
```

**关键决策：v1 用"全局锁步"（lockstep）而不是每局一线程。**
现有 Rust 版是"每批 game 轮询 → 4 个 seat 各自编码 → 一次 `react_batch`"。C 版沿用同一节奏：主线程推进所有对局到"有人要行动"，把 N 局 × 最多 4 个 seat 的观测拼成一个 batch 推理，再统一写回。好处：

- 不需要跨线程 barrier，天然 deterministic；
- 推理 batch 更大，CPU/GPU 利用率高；
- 验证时 game 之间互不影响，便于定位。

v2 若单线程调度成为瓶颈，再改成 `pthread` 游戏线程 + 推理线程 + 双缓冲队列。

---

## 4. Rust → C 模块映射

| Rust 文件 | 行数 | C 文件 | 迁移方式 | 风险 |
|---|---:|---|---|---|
| `tile.rs` | 292 | `tile.c/h` | 直接照搬：u8 + 字符串映射表 | 低 |
| `hand.rs` | 201 | `hand.c` | 纯函数，照搬 | 低 |
| `consts.rs` | ~60 | `consts.h` | 宏/常量 | 低 |
| `algo/shanten.rs` | 202 | `shanten.c` | **改用上游 C++ 实现**，表格式核对 | 中 |
| `algo/agari.rs` | 1380 | `agari.c` | 照搬算法；`BoomHashMap` → 排序数组二分 | **高** |
| `algo/point.rs` | 154 | `point.c` | 纯查表，机械翻译 | 低 |
| `algo/sp/*` | 1396 | `sp.c` | 单机期望值，逻辑复杂 | **高** |
| `state/player_state.rs` | 264 | `player_state.c` | 结构体 + 初始化 | 低 |
| `state/update.rs` | 973 | `update.c` | 26 个 handler，逐事件翻译 | **高** |
| `state/action.rs` | 228 | `action.c` | 位域 + 校验 | 中 |
| `state/agent_helper.rs` | 594 | `helper.c` | 弃牌候选/规则和牌/点数 | 中 |
| `state/obs_repr.rs` | 799 | `obs.c` | f32 数组填充，机械但量大 | 中 |
| `state/getter.rs` / `item.rs` / `sp_tables.rs` | ~300 | 合并 | 访问器/小结构 | 低 |
| `state/test.rs` | 1418 | `tests/` | **转成 C 黄金用例** | — |
| `arena/board.rs` | 826 | `board.c` | 发牌/轮转/结算 | **高** |
| `arena/game.rs` | 373 | `game.c` | 局/半庄流程、连庄、终局 | 中 |
| `arena/one_vs_three.rs` / `two_vs_two.rs` | 550 | `arena.c` | 自对弈 API | 中 |
| `mjai/event.rs` | 338 | `mjai.c` | JSON 解析/序列化 | 中 |
| `mjai/bot.rs` / `mod.rs` | ~100 | 合并 | 协议封装 | 低 |
| `py_helper.rs` / pyo3 注解 | — | **删除** | 改为 C ABI | — |
| `dataset/` / `stat/` | ~2.6k | **不迁** | 训练/统计留 Python | — |

---

## 5. C API 草案（`include/riichi.h`）

设计原则：**定长结构 + 调用方给缓冲 + 无隐藏全局状态**（表除外，只读）。

```c
#ifndef RIICHI_H
#define RIICHI_H
#include <stdint.h>
#include <stddef.h>

#define RP_ACTION_SPACE 46
#define RP_MAX_OBS_DIM  1012
#define RP_OBS_COLS     34
#define RP_PLAYERS      4

typedef uint8_t rp_tile;   /* 0..33 normal, 34..36 aka, 37 unknown */

typedef struct {
    uint8_t can_discard;
    uint8_t can_chi_low, can_chi_mid, can_chi_high;
    uint8_t can_pon, can_daiminkan, can_kakan, can_ankan;
    uint8_t can_riichi, can_tsumo_agari, can_ron_agari, can_ryukyoku;
    uint8_t target_actor;
} rp_action_candidate;

typedef struct {
    uint8_t  type;          /* 0 discard,1 riichi,2 chi,3 pon,4 kan,5 agari,6 ryukyoku,7 pass,... */
    uint8_t  actor;
    uint8_t  pai;
    uint8_t  consumed[2];
    uint8_t  tsumogiri;
} rp_action;

/* 不透明句柄，内部布局不暴露 */
typedef struct rp_player_state rp_player_state;
typedef struct rp_board        rp_board;

/* --- 初始化（进程级，只读表） --- */
int  rp_init(const char *shanten_dir);   /* v1 允许内嵌表，参数可留空 */
void rp_shutdown(void);
const char *rp_last_error(void);

/* --- 单座位状态机 --- */
rp_player_state *rp_ps_new(uint8_t player_id);
void             rp_ps_free(rp_player_state *ps);
int  rp_ps_update(rp_player_state *ps, const char *mjai_json, rp_action_candidate *out);
int  rp_ps_update_ev(rp_player_state *ps, const rp_event *ev, rp_action_candidate *out);
const rp_action_candidate *rp_ps_last_cans(const rp_player_state *ps);

/* 观测：out 由调用方分配，至少 RP_MAX_OBS_DIM * RP_OBS_COLS 个 float */
int  rp_ps_encode_obs(const rp_player_state *ps, uint32_t version,
                      float *out_obs, uint8_t out_mask[RP_ACTION_SPACE]);

/* --- 牌桌 --- */
rp_board *rp_board_new(uint8_t kyoku, uint8_t honba, uint8_t kyotaku,
                       const int32_t scores[4], uint64_t nonce, uint64_t key);
void rp_board_free(rp_board *b);

/* 推进到"有人可行动"或本局结束；返回需要行动的座位位掩码 */
typedef enum { RP_POLL_INGAME = 0, RP_POLL_END = 1 } rp_poll;
rp_poll rp_board_poll(rp_board *b,
                      const rp_action reactions[4],   /* 无反应填 {0} */
                      uint8_t *out_actor_mask);

const rp_player_state *rp_board_ps(const rp_board *b, int seat);
int  rp_board_end(const rp_board *b, rp_kyoku_result *out);

/* --- 自对弈 --- */
typedef struct rp_selfplay_cfg {
    uint32_t num_games;        /* 同时进行的局数 */
    uint32_t length;           /* 8=半庄, 4=东风 */
    uint64_t nonce, key;
    const char *log_dir;       /* 可 NULL */
    int        num_threads;    /* 预留 */
} rp_selfplay_cfg;

typedef struct rp_selfplay_stats {
    uint64_t games, cycles, actions;
    double   elapsed_sec;
} rp_selfplay_stats;

int rp_selfplay_run(const rp_selfplay_cfg *cfg, rp_selfplay_stats *out);
#endif
```

Python 回接示例（可选）：

```python
import ctypes
lib = ctypes.CDLL("libriichi_c.so")
lib.rp_ps_update.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(RpActionCandidate)]
```

---

## 6. 数据结构与内存模型

### 6.1 定长化

Rust 里大量 `Vec` / `ArrayVec` / `TinyVec`，C 版统一成：

- 手牌/振听/已见/宝牌因子：`uint8_t[34]`；
- 河：`struct { rp_kawa_item items[28]; uint8_t len; } kawa[4]`（Rust 注释说 24 可能不够，取 28）；
- 副露：`rp_fuuro fuuro[4][4]`，每个最多 4 张；
- 暗杠/加杠候选：`uint8_t[3]`；
- 事件日志：环缓冲或按局增长（v1 用可增长数组 + arena 分配器，v2 改 slab）。

单局内存估算：`rp_player_state` 约 8–12KB × 4 ≈ 40KB；`rp_board` 加日志约 20KB；N=64 局约 4MB，可忽略。观测 batch：`64×4×1012×34×4B ≈ 35MB`，可接受；可改用 `float16` 或按需编码。

### 6.2 动作表示

`ActionCandidate` 用 14 个 `uint8_t` 的普通结构（不必位域，AArch64 上位域反而慢），与 Rust 字段一一对应，便于 memcmp 对照。

### 6.3 错误处理

Rust `anyhow::Result` → C：

```c
int rp_ps_update(...);            /* 0 成功，负数错误码 */
const char *rp_last_error(void);  /* 线程局部（_Thread_local）缓冲区 */
```

错误码枚举：`RP_ERR_INVALID_EVENT = -1`、`RP_ERR_ILLEGAL_ACTION = -2`、`RP_ERR_NO_MEM = -3`、`RP_ERR_INTERNAL = -4`。

---

## 7. 关键子系统移植要点

### 7.1 牌 / 手牌 / 赤五

- 严格沿用 0–37 的编号；`deaka()` / `akaize()` 是 3 个 `switch`。
- 注意 `5mr/5pr/5sr` 的排序与"弃牌优先级"表，影响 `discard_candidates` 顺序。
- 字符串解析（`"5mr"`、`"E"`）只出现在 mjai 边界，内部一律 u8。

### 7.2 向听表（`shanten.c`）

- 表规模：`SUHAI 1,940,777 × [u8;10]`（解压后约 19.4MB）、`JIHAI 78,032 × [u8;10]`。
- Rust 的加载方式：gzip 解压 → 每字节拆成两个 4-bit 数 → 每 5 字节组成一个 `[u8;10]` 条目（`shanten.rs:29-42`）。**C 版必须逐字节复现这个解码**，否则向听全错。
- 建议：构建时把 `.bin.gz` 解压成 `.bin`，用 `xxd -i` 生成 `const uint8_t[]`，或运行时用 zlib 解压；两者都行，v1 用运行时 zlib 可减小二进制。
- 表来自 tomohxx 的 C++ 实现，**优先直接拿上游 C++ 的 `calc` 逻辑**对照，而不是硬翻 Rust。

### 7.3 和牌表（`agari.c`）

- `AGARI_TABLE_SIZE = 9362`，每条：`u32 key` + `u8 value_size` + `value_size × u32`，小端序，gzip 压缩（`agari.rs:25-56`）。
- Rust 用 `BoomHashMap`（最小完美哈希）。C 版**不需要完美哈希**：9362 条用 `qsort` 后二分，或开放寻址表，查找成本可忽略。
- `Div` 结构解包成位域/小结构：`pair_idx`、`kotsu_idxs[4]`、`shuntsu_idxs[4]`、5 个 bool。
- 役种判定逻辑（`agari.rs` 1000+ 行）是全项目最密的部分，必须配黄金用例。

### 7.4 点数（`point.rs`）

纯 `match (fu, han, is_oya)` 查表，机械翻译即可。注意 `Point::calc` 对非法组合会 panic，C 版返回错误码。

### 7.5 单机期望值（`algo/sp/*`）

- `calc.rs` 1008 行，遍历河/副露/自摸可能，算"打这张牌的期望得点"。
- `uradora_prob_table.txt` 是 `[[f32;13];5]`，直接 `#include` 成 C 数组。
- 这是**观测特征的一部分**，也是性能热点；v1 可以先返回 0（`single_player_tables()` 失败时 Rust 也会跳过），但那样 obs 与 Rust 不一致，**不能用于对照**。建议 M3 再补。

### 7.6 观测编码（`obs.c`）

- 入口 `state/obs_repr.rs:126`，按版本填充不同通道；v4 共 1012 行 × 34 列。
- 用 `memset` + 行填充；注意 `Simple2DArray<34, f32>` 是行主序 `[feature][34]`。
- mask 是 `bool[46]`，映射见 §2；`at_kan_select` 时 mask 语义会切换（0–33 表示杠的选择），必须照搬。
- **对照方法**：同一事件序列下，把 Rust 与 C 的 `float` 按 `memcmp` 比较（或逐位 `uint32_t` 比较），不要用容差。若 C 编译器引入 FMA 差异，编译加 `-ffp-contract=off`。

### 7.7 mjai JSON

- 只支持 Rust 定义的那些 `type`；未知字段忽略，未知 type 报错（与 Rust 行为一致）。
- 建议 v1 直接嵌 `cJSON`（MIT）或写 ~300 行递归下降解析器；事件都是扁平对象，手写更快。
- 序列化必须与 Rust 输出格式一致（字段顺序、`5mr` 写法），否则日志对照会假阳性。
- `EventExt` 的 metadata（如 `meta`）也要保留，Rust 日志里有。

### 7.8 发牌与随机

- `sha3_256`：用公有领域实现（如 tiny_sha3）。
- `ChaCha12`：Rust `rand_chacha` 的 32 字节 seed + 12 轮；必须确认 nonce/计数器布局，建议直接用 Rust 版的测试向量校验前 16 个输出。
- `UNSHUFFLED` 136 张序列要与 Rust 完全一致（`board.rs` 里定义）。
- `shuffle` 用 Fisher-Yates，注意 Rust `SliceRandom::shuffle` 的取模方式（rejection sampling），**不能用 `% n` 近似**。

### 7.9 牌桌流程（`board.c`）

20 个函数，重点：

- `poll` / `step`：循环直到有 `can_act` 或本局结束；
- 荣和优先级、双响/三响（Rust 注释：不支持三响流局）；
- 立直 → 一发 → 里宝牌；
- 杠 → 岭上 → 新宝牌 → 四杠散了；
- 流局：九种九牌、四风连打、四家立直、四杠散了、流局满贯；
- 包牌（pao）、西入连庄、连庄条件；
- 终局结算（`result.rs`）。

建议：**先做"东风局 + 无杠 + 无流局"的最小闭环**跑通，再逐条加规则；每条规则配一个 mjai 用例。

### 7.10 自对弈调度

- v1 锁步：`for each cycle { for each game: poll → collect scenes } → batch infer → write back`。
- batch 上限可配（如 256），超过就分块推理。
- 每局结束写日志，回收 `rp_board` 到对象池。
- 推理接口抽象成 `rp_infer_batch(obs, mask, n, out_action)`，v1 用 ONNX Runtime，v2 可换 TensorRT/自研。

---

## 8. 推理与模型

- 模型来自 `mortal/model.py` 的 `Brain + DQN`；导出 ONNX 后由 C 加载。
- 输入：`obs [N,1012,34] float32`、`mask [N,46] bool`；v1/v2/v3 另有 `invisible_obs`，**自对弈默认 `is_oracle = false`**，可不支持。
- 输出：`q_values [N,46]`；C 侧做 `argmax(masked)` 或 boltzmann/top-p（训练用 challenger 需要采样）。
- 线程配置：`intra_op_num_threads=1`、`inter_op_num_threads=1`，一个 session 全局共享，靠 batch 提吞吐；若用 GPU，需把 batch 放大到 512+。
- 量化：先 FP32 保证与 Python 对齐；性能不够再试 INT8/FP16，并单独验收胜率。

---

## 9. 确定性与测试策略

这是整个项目成败的关键，**没有对照测试的 C 移植不可信**。

### 9.1 黄金向量（golden vectors）

1. 先构建 Rust 基线（M0），加一个导出程序：
   - 输入：`player_id` + 一串 mjai JSON；
   - 输出：每步的 `ActionCandidate`（14 字节）、mask（46 字节）、obs（1012×34 个 `uint32_t` 位模式）、`last_cans` 的 repr。
2. 用例来源：
   - `state/test.rs` 里的全部内嵌日志（1418 行，覆盖吃碰杠立直流局）；
   - 另外用随机种子生成 10,000 局，抽取每局前 200 个事件。
3. C 版跑同一输入，**逐字节比较**；任何差异打印首个不同的 (event_idx, feature, tile)。

### 9.2 差分测试（differential testing）

- 同一 `(nonce, key)` 下，Rust 与 C 各跑 10,000 局"四家都打摸切"或"固定策略"，比较：
  - 每局最终点数、顺位、连庄数；
  - 完整事件日志（归一化后 md5）。
- 通过标准：10,000 局 0 差异；再跑 100,000 局做长尾（四杠、九种九牌概率低）。

### 9.3 单测

- `shanten`：对每个 34 维手牌抽样 1e6 组，与 Rust 比；
- `agari`：对 9362 个 key 全量遍历，比较 `Div` 解包与役种结果；
- `point`：全 (fu,han) 组合穷举；
- `obs`：按通道分组比较，便于定位。

### 9.4 模糊测试

- 用 libFuzzer 喂随机 mjai JSON，要求不崩溃、不越界；与 Rust 的"报错但不崩"对齐。

---

## 10. 性能设计目标

**先测基线，再定目标**（M0 产出）：

| 指标 | 测法 |
|---|---|
| 纯环境吞吐 | 四家摸切，`games/s`（Rust，16 线程） |
| 环境+推理 | 现有 Python 路径 `games/s` |
| 单步成本 | `poll`、`encode_obs`、`infer` 分别计时 |

优化点（按收益排序）：

1. 去掉 Python/GIL/numpy/torch 调用开销（预计最大收益）；
2. 大 batch 推理（256–1024）；
3. 观测编码向量化（每行 34 个 float，可 AVX2 一次写 8 个）；
4. 对象池，避免每局 malloc；
5. 表放 `.rodata`，避免首次访问 page fault；
6. `-O3 -march=native -flto`，`-ffp-contract=off` 保确定性。

不承诺具体倍数，M0 后给出"目标 = 基线 × 2"的验收线。

---

## 11. 里程碑

| 阶段 | 内容 | 验收 |
|---|---|---|
| **M0** | 装 Rust 工具链，构建 libriichi；写黄金向量导出器；测基线吞吐 | `import libriichi` 成功；导出 100 条用例；基线数字入库 |
| **M1** | `tile/hand/shanten/agari/point` + 单测 | 1e6 手牌向听、9362 和牌 key 全对 |
| **M2** | `player_state` + `update`（不含 sp） | `state/test.rs` 全部用例的 `ActionCandidate` 逐字节一致 |
| **M3** | `obs.c`（v1–v4）+ mask + sp | 观测逐位一致；mask 一致 |
| **M4** | `board.c` + 单局跑通（东风、无杠） | 1000 局固定策略与 Rust 结果一致 |
| **M5** | 全规则（杠/流局/包牌/西入）+ `mjai.c` | 10,000 局差分 0 差异 |
| **M6** | 自对弈调度 + ONNX 推理 + 日志输出 | 能跑 `1v3`，日志可被 Python `dataset` 读取 |
| **M7** | 性能调优 + 压测 | 达到 M0 定的目标；24h 稳定性 |

粗估：M0 2–3 天；M1–M3 2 周；M4–M5 2 周；M6–M7 1–2 周。**单人 5–8 周**，其中 M2/M3 占一半。

---

## 12. 风险清单

| 风险 | 等级 | 缓解 |
|---|---|---|
| 和牌/役种判定细节多，翻译错不易发现 | **高** | 9362 key 全量 + 役种用例 + 差分 |
| 单机期望值 `sp` 复杂，且是 obs 一部分 | **高** | M3 单独做；先不接 sp 跑通其余，最后补 |
| 规则边界（振听/食替/包牌/四杠） | **高** | 以 `state/test.rs` 为准；每条规则一个用例 |
| 浮点不一致（FMA/优化等级） | 中 | `-ffp-contract=off`；按 `uint32_t` 比较；固定 clang 版本 |
| 表格式/字节序理解错 | 中 | 先写解码自检（长度/重复 key/尾部无剩余） |
| JSON 字段顺序/格式与 Rust 不同 | 中 | 日志归一化后比对；用 Rust 的序列化做基准 |
| 多线程 data race | 中 | v1 锁步单线程；v2 用 TSan |
| 许可 | 中 | Mortal 是 AGPL-3.0；上游 shanten/agari 许可需逐一核实（⚠️ 待核） |
| 范围蔓延（顺手迁 dataset/stat） | 中 | 严守非目标 |

---

## 13. 建议的下一步

1. **M0 先做**：装 `rustup`，`cargo build --release`，跑通 `state/test.rs`，导出黄金向量。没有这一步，后面全是盲写。
2. **先做最小垂直切片**：`tile → shanten → agari → point → player_state.update(仅摸打) → obs(v4) → 单局`，用 100 条用例打通，再铺规则。
3. **不要先写 `board` 全规则**：先用"四家摸切"验证发牌和轮转，再逐步加吃碰杠。
4. **保留 Python 回接**：C 版先以 `ctypes` 形式接进 `one_vs_three.py`，能在同一套脚本里 A/B，比单独写 runner 更快发现问题。
5. 若中途发现目标其实是"让 C 调 Rust"，立刻切回 **C ABI 包装**（1–2 天），不要继续重写。

---

## 14. 参考

- 源码：`/home/process/repo/Mortal/Mortal/libriichi/src/`
- 观测编码：`libriichi/src/state/obs_repr.rs:126`
- 状态机：`libriichi/src/state/update.rs:14`
- 牌桌：`libriichi/src/arena/board.rs:131`
- 自对弈：`libriichi/src/arena/game.rs:222`
- Python 入口：`mortal/one_vs_three.py`、`mortal/two_vs_two.py`
- 上游：`github.com/tomohxx/shanten-number-calculator`、`github.com/EndlessCheng/mahjong-helper`
- 官方文档：`https://mortal.ekyu.moe`
