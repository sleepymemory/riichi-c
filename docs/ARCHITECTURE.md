# riichi-c 环境器架构

> 本文描述 C 实现（`riichi-c`）的分层、数据流、状态机语义与设计取舍。
> 对应 Rust 基线：`/home/process/repo/Mortal/Mortal/libriichi`（commit `0cff2b5`）。
> 进度数字随里程碑更新；截至 2026-12-07 完成 M0–M2a。

## 1. 目标与边界

**要做的**：把 libriichi 的"环境"部分（状态机、动作掩码、观测编码、算牌、自对弈调度）
用纯 C11 重写，供自对弈循环以百万级 update/秒 的速度跑，推理侧通过 ONNX Runtime C API 接。

**不做的**：

- PyTorch 模型与训练循环（`mortal/*.py`，2078 行）——留在 Python；
- 数据集/日志后处理工具（`src/bin/stat`、`dataset`）；
- Web 服务（`server.py`）与 mjai 协议代理。

C 侧自对弈的产物仍是与现在完全一致的 `.json.gz` mjai 日志，训练管线无需改动。

## 2. 分层

```
             调用方（自对弈驱动 / 推理 / 测试工具）
                          │  rp_*.h ABI
┌─────────────────────────┴──────────────────────────┐
│ 公共层   ctx.c      rp_init/rp_free、错误缓冲、obs 维度表  │
│          ps.c       rp_ps_new/free/update（生命周期+锁）  │
├────────────────────────────────────────────────────┤
│ 转换层   mjai.c     JSON 行 → rp_event（16 种事件）       │
│          json.c     自写递归下降 JSON DOM                │
├────────────────────────────────────────────────────┤
│ 状态机   update.c   rp_ps_apply：事件 → 状态迁移         │
│                    相对座位换算、河/副露/宝牌/振听维护     │
├────────────────────────────────────────────────────┤
│ 算法层   shanten.c  向听数（普通形/七对/国士）            │
│          obs.c      动作掩码 + 观测编码（v1–v4）           │
│          sp.c       v4 的 SP 表（单机期望值）              │
│          agari.c / point.c  和牌分解、役种、符、点数        │
│          deal.c     牌山复现（SHA3-256→ChaCha12）         │
│ 调度层   arena.c    锁步自对弈 Board/Game + 日志流         │
│          mjaiw.c / jsonw.c / log.c  输出 mjai JSONL(gzip) │
│          ort.c      ONNX Runtime 推理（dlopen，可选）      │
├────────────────────────────────────────────────────┤
│ 基础设施 tile.c     牌编号/牌名/赤五/老头牌              │
└────────────────────────────────────────────────────┘
```

设计原则：

1. **一个座位一个 `rp_ps`**。四个座位各持一份，喂相同的事件流；每份只保存"该座位视角"
   能看到的公开信息 + 自家手牌。没有共享可变状态，天然可并行（v2 按 ps 拆锁即可）。
2. **事件驱动、无内部循环**。`rp_ps_update` 只处理一条 mjai 事件，不推演未来、不抽牌；
   牌山由调用方（自对弈调度）按 `rp_deal_from_seed` 预先算好并驱动。
3. **定长、零 malloc**。`rp_ps` 一次性分配后所有字段定长（河上限 40、宝牌指示 5、
   副露 4 组 × 4 张……），热路径上没有分配，也没有引用计数。
4. **逐位可复现**。观测是 `float` 数组，编译强制 `-ffp-contract=off -mfpmath=sse
   -fno-fast-math`，与 Rust 侧 SSE 标量路径逐位一致；否则差分测试无从谈起。

## 3. 数据流

```
mjai 日志一行 JSON
      │  rp_ps_update(ps, line, &cans)
      ▼
 rp_mjai_parse        ──→ rp_event{ type, actor, target, pai, consumed[], ... }
      │                      （未知 type → RP_EV_NONE，静默忽略）
      ▼
 rp_ps_apply          ──→ 修改 struct rp_ps：手牌/河/副露/宝牌/立直/振听/候选动作
      │
      ├── rp_ps_mask → uint8_t[46]      动作掩码（合法动作）
      └── rp_ps_encode_obs → f32[1012×34]  观测张量（M2b）
```

`cans`（`rp_cans`，13 字节）是"该座位此刻能否做某类动作"的粗粒度快照，与 Rust
`ActionCandidate` 的 12 个 `can_*` + `target_actor` 一一对应；真正的 46 维合法掩码由
`rp_ps_mask` 从状态现算（打牌要看去重/赤五/振听，吃要看去向，等等）。

## 4. 状态机

### 4.1 事件表

| 事件 | 关键字段 | 主要副作用 |
|---|---|---|
| `start_game` | `names`, `seed` | 仅记录，无状态重置 |
| `start_kyoku` | `bakaze`, `kyoku`, `honba`, `kyotaku`, `oya`, `scores[4]`, `dora_marker`, `tehais[4][13]` | **全量重置**本局状态；按 `(seat - oya + 4) % 4` 定自风；记起手、宝牌、牌数 70 |
| `tsumo` | `actor`, `pai` | 摸牌入手；清本巡立直/杠候选；置 `last_self_tsumo`；`tiles_left--` |
| `dahai` | `actor`, `pai`, `tsumogiri` | 打牌入河（含摸切标记）；更新振听/同巡振听；算下一动作 |
| `chi` | `actor`, `target`, `pai`, `consumed[2]` | 手牌 −2、副露 +1（吃）；河尾补位 |
| `pon` | 同上 | 手牌 −2、副露 +1（碰）；河补位 |
| `daiminkan` | `consumed[3]` | 手牌 −3、明杠 +1；翻新宝牌；`tiles_left--` |
| `kakan` | `pai`, `consumed[3]` | 加杠；抢杠机会（`chankan_chance`） |
| `ankan` | `consumed[4]` | 暗杠 +1；翻新宝牌；`tiles_left--` |
| `reach` | `actor` | 宣言立直（未成立） |
| `reach_accepted` | `actor` | 立直成立；扣 1000 点；清一发标记 |
| `dora` | `dora_marker` | 追加宝牌指示牌（最多 5） |
| `hora` | `actor`, `target`, `deltas`, `ura_markers` | 和牌（M2a 只记录，不结算） |
| `ryukyoku` | `deltas` | 流局（M2a 只记录） |
| `end_kyoku` / `end_game` | — | 本局/本场结束 |

### 4.2 相对座位

mjai 事件里的 `actor`/`target` 是绝对座位 0–3；每个 `rp_ps` 只关心"相对自己"的位置：

```
rel(seat) = (seat + 4 - player_id) % 4     // 0=自家 1=下家 2=对家 3=上家
```

河 `kawa[rel]`、副露 `fuuro[rel]`、立直标记 `riichi_declared[rel]` 等全部按相对座位存。
自风 `jikaze` 由 `(seat - oya + 4) % 4` 推得（0=东 1=南 2=西 3=北），配合 `bakaze`
即可算役牌。

### 4.3 每局重置清单（`start_kyoku`）

手牌/摸牌、河与副露、宝牌指示与已见宝牌、立直与振听、一发/海底/岭上、杠候选、
`tiles_left=70`、`tehai_len_div3=4`、`is_menzen=1`、`shanten` 与 `waits`、点数与顺位。
重置后立刻算一次向听和打牌候选，保证 `start_kyoku` 之后就能编码观测。

### 4.4 打牌后的"三件套"

`dahai` 之后按固定顺序更新，缺一不可：

1. `update_shanten` / `update_shanten_discards`：向听数与"打哪张能进张"的缓存；
2. `update_waits_and_furiten`：听牌张、振听（自家弃牌/他家和牌见逃）；
3. `update_doras_owned`：宝牌计数与赤五计数，供观测使用。

### 4.5 关键缓存字段

| 字段 | 含义 | 何时失效 |
|---|---|---|
| `shanten` | 当前向听数 | 手牌变化 |
| `waits[34]` | 听牌张（0/1） | 手牌变化 |
| `next_shanten_discards[34]` | 打出后向听数不变的牌 | 手牌变化 |
| `keep_shanten_discards[34]` | 维持当前向听的牌 | 手牌变化 |
| `forbidden_tiles[34]` | 振听禁打 | 河中新增自家牌 |
| `ankan_candidates[3]` / `kakan_candidates[3]` | 可暗杠/加杠的牌 | 摸牌、副露变化 |
| `last_cans` | 最近一次可行动作 | 每个事件开头清零 |

## 5. 牌与编号

`Tile(u8)`：`0–33` 普通牌（万 0–8、筒 9–17、索 18–26、字 27–33），`34–36` 赤五
（万/筒/索），`37` 表示未知牌。`deaka()` 把赤五映射回普通五，`next/prev` 在同花色内
移动，`is_jihai`/`is_yaokyuu` 判定字牌/老头牌。

动作编号（与 `RP_ACTION_SPACE=46` 对应）：

```
0–33   打普通牌          34–36  打赤五
37     立直              38–40  吃（低/中/高）
41     碰                42     杠（明杠/暗杠/加杠，语义随 at_kan_select 切换）
43     和牌              44     九种九牌        45     pass
```

`at_kan_select=1` 时掩码语义整体切换为"选哪张牌开杠"：暗杠/加杠候选按牌 id 置位，
明杠把 `last_kawa_tile` 的 `deaka` 置位。

## 5A. 牌山：从 seed 到 136 张

`rp_deal_from_seed(ctx, nonce, key, kyoku, honba, wall[136])` 完全复刻
`libriichi/src/arena/board.rs:init_from_seed`：

```
seed32 = SHA3-256( LE64(nonce) ‖ LE64(key) ‖ [kyoku, honba] )
rng    = ChaCha12，key=seed32[0..32]，nonce=0，block 计数器从 0
seq    = 规范顺序的 136 张（m/p/s 各 1–9 各 4 张；每种花色五的第 1 张是赤五，id=34+suit）
shuffle(seq)                     用 rand 0.9 的 IncreasingUniform，不是经典 Fisher-Yates
haipai = seq[0..52)   rinshan = seq[52..56)   dora = seq[56..61)
ura    = seq[61..66)  yama    = seq[66..136)
```

各段都从**尾部**弹：岭上从 `wall[55]` 起、宝牌指示牌从 `wall[60]` 起（不是 56）、
牌山从 `wall[135]` 起。`kyoku` 是 0–15（东 1 = 0），`dump_vectors.py` 里按
`BAKAZE*4 + kyoku - 1` 传。

两个必须照抄的细节（`src/rng.c`）：

1. `IncreasingUniform::next_index` 一个 `chunk` 里连续取多个下标（`chunk % next_n`、
   `chunk /= next_n`），用尽才重新抽；bound 是 `next_n … next_n+remaining-1` 连乘到
   u32 不溢出的最大前缀。
2. `random_range(..bound)` 是 Lemire 乘法 + **只补偿一次**的拒绝采样，偏差极小但存在，
   照抄即可。

验证：`./build/check_deal --dir .` 对比 `walls.bin` 的 **4,523 / 4,523** 条牌山，全等。

## 5B. 观测张量

`rp_ps_encode_obs(ps, at_kan_select, obs, mask)` 写 `rows × 34` 的 f32 行主序张量，
同时给出 46 维掩码。行数：v1=938、v2=942、v3=934、v4=1012。v3 的分段（累计行号）：

| 段 | 行数 | 结束行 |
|---|---|---|
| 自家手牌（每种牌 count 行，最多 4） | 4 | 4 |
| 赤五在手的 3 个 flag | 3 | 7 |
| 四家点数：1 行 raw + v2/3 rbf(10) 9 行（v4 改 1 行 clamp/30000） | 40 | 47 |
| 顺位 one-hot | 4 | 51 |
| 场次（kyoku）one-hot（v1 是 fill_rows） | 4 | 55 |
| 本场 / 供托：cap=6（v1/v4=10）+ rbf(3) 2 行 | 4 | 59 |
| 场风 / 自风（值 = tile id） | 2 | 61 |
| 场风×场次组合（v2+，rescale） | 1 | 62 |
| 宝牌指示牌 tile set（每种牌出现次序 + 赤五 3 行） | 7 | 69 |
| 自家河最近 6 张 × 4 通道 | 24 | 93 |
| 自家河倒序 18 张 × 4 通道 | 72 | 165 |
| v3+：自家河 turn 衰减 `exp(-0.2*(max_len-1-turn))` | 1 | 166 |
| 三家河：6 张 × 8 + 18 张 × 8 + 3 行 turn（v2 是 6 行） | 585 | 751 |
| 剩余牌数 /69 | 1 | 752 |
| 自家宝牌数 × 4（rescale + rbf(3)） | 12 | 764 |
| 未见宝牌数（rescale + rbf(4)） | 4 | 768 |
| 四家河概览 tile set（各 7 行） | 28 | 796 |
| 四家副露 4 组 × 5 行（组内 4 行 one-hot + 赤 1 行） | 80 | 876 |
| 四家暗杠概览 | 4 | 880 |
| 可见牌计数 /4 | 1 | 881 |
| 三家最后手切 3 行 × 3 | 9 | 890 |
| 三家立直宣言牌 3 × 3 | 9 | 899 |
| 三家立直宣言 / 成立 flag | 6 | 905 |
| 自家听牌张 one-hot | 1 | 906 |
| 振听 flag | 1 | 907 |
| 向听数 one-hot（cap 6） | 7 | 914 |
| 自家立直成立 | 1 | 915 |
| at_kan_select | 1 | 916 |
| pass（打出牌 / 赤 / 宝牌 3 行） | 3 | 919 |
| can_discard 5 行（候选 / keep 向听 / next 向听 / 无条件听牌 / 自家立直中） | 5 | 924 |
| 立直 / 吃 3 / 碰 / 明杠 / 暗杠 / 加杠 / 和 / 流局 | 15 | 934 |
| **v4 追加**：SP 期望值 2 行 + 需求牌 2×34+2 + SP 表 3×17 | 78 | 1012 |

要点：

- `assign(row, col, v)` 只写一个格子，`fill(row, v)` 写**整行 34 列**，`fill_rows` 按
  牌数写前 n 行整行——三者不要混用。
- 整数编码器 v1 是 `fill_rows(idx, n, 1.)` 后前进 cap；v2/3 支持 one_hot（+cap+1）、
  rescale（+1）、rbf(k)（k−1 行，x 用**未 clamp** 的 n）；v4 只支持 one_hot/rescale。
- 河项 8 通道：吃/碰消耗牌（min/max）、杠牌、打出牌、赤、宝牌、手切、立直。
  杠牌不是记在杠发生时，而是挂在**该玩家下一次打出的牌**的 kawa 项上；连续多个杠会
  累积（`intermediate_kan` 是 Vec，C 侧对应 `intermediate_kan[] + len`）。
- 自家 3 行 `pass` 里第 3 行是"打出牌是否宝牌"，用 `dora_factor` 而非赤五。
- v4 的 SP 段（第 889–1011 行）由 `sp.c` 的 `rp_sp_tables()` 提供：EV 2 行、
  进张 2×34+2 行、SP 表 3×17 行；算不出 SP（如未摸牌、无候选）时走
  `agari_points` fallback，只写 2 行 EV。v4 前半段比 v3 少 45 行（点数/场次编码更短），
  所以 SP 段起点是 889 而不是 934。

## 6. 算牌

### 6.1 向听表

Rust 侧把 tomohxx 的 C++ 查表实现移植过来，表是**预计算 + gzip** 的：

- `shanten_suhai.bin.gz` → 1,940,777 条 × **5 字节**；
- `shanten_jihai.bin.gz` → 78,032 条 × 5 字节。

每字节装两个 4-bit 值（低半字节在前），一条 = 10 个数：前 5 个"不做将"，后 5 个
"做将"。索引由手牌编码成 5 进制（9 张数位，首张最高位）得到；越界返回全 0。
`add_suhai` 对两段做 min-plus 合并，`add_jihai` 只合并"做将"那半。

### 6.2 表的嵌入方式

系统没有 zlib 开发头，C 侧**不做运行时解压**：

```
libriichi/src/algo/data/*.bin.gz
      │ scripts/prep_tables.py（Python 解压 + 校验尺寸/sha256）
      ▼
data/shanten_suhai.raw (9,703,885 B)   data/shanten_jihai.raw (390,160 B)
      │ Makefile: cd data && ld -r -b binary ...
      ▼
_binary_shanten_suhai_raw_start/_end   _binary_shanten_jihai_raw_start/_end
```

`ld -r -b binary` 必须在 `data/` 目录下执行，否则符号名会带目录前缀。`shanten.c`
启动时用 `rp_shanten_tables_ok()` 校验字节数，防止装错表。

### 6.3 七对/国士

```
chitoi  = 7 - pairs + max(0, 7 - kinds) - 1
kokushi = 14 - kinds - (有对子 ? 1 : 0) - 1
```

`calc_all` 在 `len_div3 < 4` 或已和牌（shanten ≤ 0）时只返回普通形，与 Rust 一致。

## 7. 内存模型

| 结构 | 尺寸 | 说明 |
|---|---|---|
| `struct rp_ps` | **2,960 B** | 单座位全部状态 |
| `rp_kawa_item` | 14 B | 河牌：牌 + 摸切/立直/宝牌标记 + 被吃碰的副露信息 |
| `rp_cans` | 13 B | 12 个 bool + target_actor |
| `rp_event` | 104 B | 解析后的事件 |

64 局 × 4 座位 = 256 个 `rp_ps` ≈ 758 KB；观测 batch（64 局 × 4 座 × 1012×34×4B）
才是大头（约 35 MB），由调用方按需分配、复用。

`struct rp_ctx` 持有 `obs_version`、256 字节错误缓冲和一把 `pthread_mutex_t`。

## 8. 错误与线程

- 所有入口返回 `enum rp_errno`（0 成功，负值失败），人读信息用 `rp_last_error(ctx)`
  取；`rp__fail()` 同时写错误缓冲并返回错误码。
- v1 线程模型：**一个 ctx 一把全局锁**，`rp_ps_update` / `rp_ps_encode_obs` 串行。
  调用方可以多线程调度，但同一 ctx 内实际是串行的——这是"正确性优先"的过渡方案。
- v2 计划：锁下沉到 `rp_ps`（每个座位独立），自对弈的 4 个座位即可真正并行。
- 实测（Ryzen 7 7700X，384 局 / 98.5 MB 日志）：每线程独立 ctx 时 1/2/4/8/16 线程
  为 1.31 / 2.60 / 4.82 / 7.72 / 10.51 M updates/s；共享同一 ctx 时 2/4/8 线程降到
  0.94 / 0.65 / 0.50M updates/s（锁竞争），所以**共享 ctx 只用于单线程或调试**。
- `rp_ps_update_n()` 把「4 个座位吃同一条事件」合并成一次解析：单线程 3.42M
  updates/s（2.6×），16 线程 26.92M updates/s。JSON 解析占总耗时约 69%，是当前
  最大的单项开销，后续如仍不够可再优化解析器。

## 9. 构建

产物：`build/librp.a`（静态）与 `build/librp.so`（`-fPIC`，供 ctypes/其它语言）。
`python/mortal_c.py` 是参考回接：`MortalC` 持有 ctx，`PlayerState.update/encode_obs`，
`update_batch` 对应 `rp_ps_update_n`。

```bash
cd riichi-c
make table     # 解压向听表 → data/*.raw → ld -b binary 生成 table.o
make lib       # 静态库 build/libmortalc.a
make tools     # build/replay_diff（差分工具）
make test      # smoke + （有语料时）replay_diff --limit 8
```

编译选项固定为 `-std=c11 -O2 -g -Wall -Wextra -Wpedantic -Wshadow -Wconversion
-Iinclude -pthread -ffp-contract=off -mfpmath=sse -fno-fast-math`。
`CC` 必须显式写 `/usr/bin/cc`（gcc 9.4），否则会被环境变量/conda 的 gcc 15 覆盖。

## 10. 性能基准

`tools/bench.c`（`make tools` 后 `./build/bench --dir . --threads N --batch`）：

- `--parse`：只解析，量化 JSON 开销；
- 默认逐个 `rp_ps_update`（每座位各解析一次）；
- `--batch`：`rp_ps_update_n`，一条事件解析一次喂 4 座；
- `--mode shared`：共用 ctx，用于验证锁竞争假设。

计时不含读盘（语料在计时前读入内存），reps 可重复多轮取稳定值。

`tools/obs_bench.c` 单独量观测编码（含 v4 的 SP 计算，不含 SHA-256 与读盘）：
`--version 1..4`、`--decision`（只编码 `last_cans` 任一为真的决策点）、`--threads N`。
实测（Ryzen 7 7700X）：

| 编码 | 单线程 | 8 线程 |
|---|---|---|
| v3 全部事件 | 3.9 µs/obs | — |
| v3 决策点 | 11.3 µs/obs | — |
| v4 全部事件 | 846 µs/obs | 154.7 µs/obs |
| v4 决策点 | 1,623.9 µs/obs | 290.5 µs/obs |

v4 的 SP 递归是主要成本；训练走 v4 时需要每 worker 线程独占 ctx。

## 11. 正确性验证

真值唯一来源是 Rust 构建出的 `libriichi.so`：

```
corpus/logs/*.json.gz   (384 局随机自对弈，9.6 MB)
      │ oracle/dump_vectors.py（Python 绑定回放）
      ▼
vectors/hashes.bin   98,479 条 × 101 B：每条的 cans/target/mask + obs 的 SHA-256
vectors/walls.bin     4,523 条 × 156 B：每局完整 136 张牌山
vectors/obs_debug.bin 24 条完整 f32 观测（调试用）
```

三条差分工具，全部以 Rust 为真值：

```
./build/replay_diff --dir .        games=384 checked=98479 cans_diff=0 mask_diff=0
./build/obs_diff  --dir . --obs-dir vectors_v1   version=1 checked=98479 obs_diff=0
./build/obs_diff  --dir . --obs-dir vectors_v2   version=2 checked=98479 obs_diff=0
./build/obs_diff  --dir . --obs-dir vectors_v3   version=3 checked=98479 obs_diff=0
./build/obs_diff  --dir . --obs-dir vectors      version=4 checked=98479 obs_diff=0
./build/check_deal --dir .         checked=4523 bad=0
```

- `replay_diff`：cans 与 mask 全部一致（含 `--check-agari`）。
- `obs_diff`：v1/v2/v3/v4 各 98,479 条全部一致（逐条 SHA-256 比对；浮点按
  `-ffp-contract=off -mfpmath=sse` 逐位一致）。v4 的 SP 段与 Rust
  `single_player_tables()` 在 98,479 个决策点上逐位相同。
- `check_deal`：4,523 条牌山逐字节相同。
- 曾出现的真 bug：`intermediate_kan` 被覆盖（应为累积）；「无条件听牌」行没有把
  赤五结果并回普通五（`ret[5m] |= full[5mr]`）；v1 的别家河多写了 v3/v4 的 3 行 turn
  通道（v1 该段为空）；一色判定在七对子时用了空的面子数组（误判字一色役满，应取
  `tile14[..7]`）；SP 概率表在 `n_left > 122` 时越界写坏缓存（未摸牌状态应走 fallback）。
- 全库 98,479 条里只有 5 条带和牌位（4 ron + 1 tsumo），tsumo 已判对。
- 单线程重放 384 局（95 MB 日志）约 2 秒，约 **140 万次 update/秒**；obs 编码后全量
  对比约 38 秒。

### 11.1 自对弈整局差分（M6）

`arena.c` 的 Board/Game 与上游 `arena/{board,game}.rs` 做整局逐字节对比：同一
(nonce,key)、同一策略，比较完整 `.json.gz` 解压后的文本。

```
策略        局数   结果
tsumogiri   24     bad=0（每局约 1718 行，全流局）
script      200    bad=0（吃 11,388 / 碰 6,955 / 明杠 488 / 暗杠 216 /
                   加杠 553 / 立直 47 / 和牌 131 / 宝牌翻 1,256）
```

200 局覆盖 2,145 个 kyoku，含四杠散了、四风连打、流局满贯、多家荣和、供托与连庄。
Rust 侧 oracle：`oracle_tsumogiri_logs` / `oracle_script_logs`。

### 11.2 mjai 往返

`tools/mjai_roundtrip.c` 对 703,329 行语料做「解析 → 重写 → 逐字节比较」：
0 parse error、0 mismatch（0.37s）。这保证 C 侧产出的训练日志字段顺序与 serde 一致。

### 11.3 数据集对接

C 产出的 `.json.gz` 直接喂上游 `libriichi.dataset.GameplayLoader`（`version=3/4`）：
每个文件展开 4 局（每座位一个视角），`take_obs()` 为 list of `float32 (934|1012, 34)`，
`take_masks()` 为 `(46,)`，`at_kyoku/dones/apply_gamma/grp/player_id` 均可用。
这保证 C 侧可以直接替换上游 `arena` 做自对弈数据生产。

### 11.4 ONNX 推理

合成模型（`scripts/make_toy_onnx.py`）对拍 Python onnxruntime：
`n=3 max_abs_diff=2.98e-08 bad=0`。真实权重用 `scripts/export_mortal_onnx.py`
从 `.pth` 导出（v1/v2/v3/v4 四版随机初始化自检 max_abs_diff < 1e-7）。
上游作者明确不公开训练权重（gist 2022-08-19），真实权重的端到端数字需自备 ckpt。`selfplay --policy onnx` 已跑通完整半庄并写出带
`meta` 的日志（q_values 压紧、mask_bits、is_greedy、batch_size、shanten、at_furiten）。

### 11.5 自对弈吞吐（M7）

**同口径（无 gzip、同 script 策略、同 v1 观测、每决策都编码观测）**：
C 293.5 games/s（274.4k 决策/s）vs Rust 274.0 games/s —— C 快约 7%。
tsumogiri 行 C 509.1 vs Rust 612.1，但 C 仍计算 46 位掩码而 Rust 只读
`can_discard`，不是严格同口径。

**含 gzip 写日志**：script v1 在级别 9 下 158.8 games/s，级别 1 下 **252.1**；
v3 级别 1 为 208.9、tsumogiri 199.8 games/s；合成模型 onnx v3 25.5 games/s，
v4 因 SP 降到 0.5 games/s。gzip 9 占 script v1 墙钟的 **46%**（293.5→158.8），
级别 1 只占 14%。体积可忽略：v1 单局约 12 KB（100 万局 ≈12 GB），
`selfplay` 默认 `--gzip-level 1`，归档时再重压。

横向扩展走多进程（每进程独立 ctx + ORT session）：8 进程 1,003 games/s（0.93M
决策/s，6.6×）、16 进程 1,447 games/s（9.5×）；ONNX 合成模型 8 进程 162 games/s（6.3×）。

### 11.6 ctypes 回接与稳定性

`python/test_binding.py` 用 ctypes 回放语料，对 6 局 1,539 条记录比对
cans/mask/obs-sha256：0 差异（v3/v4 都跑过）。
稳定性压测：8 进程 × 12,500 局 = 100,000 局，98.4s（约 1,016 局/s），零失败。

## 12. 当前缺口（按里程碑）

| 缺口 | 归属 | 说明 |
|---|---|---|
| v4 的 SP 只在「已摸牌」状态计算 | — | `n_left > 122` 或 `tiles_left < 4` 时走 fallback（上游同样只在摸牌后调用） |
| `intermediate_kan` 上限 4 | — | Rust 是 Vec 无上限；实际规则最多 2 张，够用 |
| mjai JSON 输出 / 日志写出 | — | 已完成（16 种事件 + meta + gzip） |
| 自对弈调度 | — | 已完成（Board/Game 全流程，200 局逐字节对齐） |
| ONNX 接入 | — | 已完成（dlopen + 合成模型对拍）；真实权重需自行导出 |
| `kan_select` 的嵌套 meta | — | 推理时已支持 kan 视角；日志暂未写二层 meta |
| oracle 观测（invisible state） | 未排期 | 分布式训练才需要，M6 不用 |

## 13. 与 Rust 的对应关系

| Rust | C |
|---|---|
| `state/update.rs` `update_inner` | `update.c` `rp_ps_apply` |
| `state/player_state.rs` | `internal.h` `struct rp_ps` + `ps.c` |
| `state/item.rs` | `internal.h` `rp_kawa_item` / `rp_set` |
| `state/action.rs` `ActionCandidate` | `obs.c` `rp_ps_mask` + `rp.h` `rp_cans` |
| `algo/shanten.rs` | `shanten.c` + `scripts/prep_tables.py` |
| `mjai/event.rs` | `mjai.c` + `json.c` |
| `arena/board.rs` `init_from_seed` | `deal.c` + `sha3.c` + `rng.c` |
| `arena/board.rs` `BoardState::step/poll` | `arena.c` `b_step` / `b_poll` |
| `arena/game.rs` `Game/BatchGame` | `arena.c` `rp_game_*` |
| `mjai/event.rs` 序列化 | `mjaiw.c` / `jsonw.c` / `log.c` |
| `arena/result.rs` `dump_json_log` | `arena.c` `g_finalize` + `log.c` |
| `agent/mortal.rs` action→Event | `tools/selfplay.c` `apply_action` |
| `state/obs_repr.rs` `encode_obs` | `obs.c` `rp_ps_encode`（v1–v4 全对齐） |
| `algo/agari.rs` / `algo/point.rs` | `agari.c` / `point.c` |
| `algo/sp/{calc,state,candidate}.rs` | `sp.c` `rp_sp_tables`（只移植固定路径） |
| `agent/py_agent.rs` 推理侧 | `ort.c`（ONNX Runtime，替代 PyTorch） |
