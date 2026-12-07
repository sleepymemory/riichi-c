# 强化学习实施方案（v1）

> 状态：待实现。目标是把已经蒸馏到教师水平的 `student_v4`（9.44M，v3 观测）
> 继续往上推，超越行为克隆的天花板；评分机制先做成可替换的，等用户定稿。
> 时间基准：2026-12-07 晚设计，2026-12-08 开始实现。

---

## 0. 现状与目标

| 项 | 当前值 |
|---|---|
| 学生 | `build/models/student_v4.onnx`，9.44M（d288×9），v3 观测（934×34） |
| 行为一致率 | 90.3%（教师状态留出集） |
| 1v3 vs v3 教师 | **2.545**（200 局，SE≈0.08），教师自对弈 2.500 |
| 训练吞吐 | 5.4k samples/s（batch 192，bf16，4080） |
| 显存占用 | 1.3GB / 16GB |

行为克隆的上限就是教师。RL 的目标不是"再拟合得像一点"，而是用**对局结果**
作为信号，允许策略偏离教师、走到教师没走过的状态上去。

第一版验收标准（先定，避免无限调参）：

1. 1v3 vs v3 教师 500 局，`avg_rank < 2.45`（即比教师好 0.05 以上，约 1 个 SE）；
2. 行为上不是退化策略：和牌率、立直率、鸣牌率与教师同一量级；
3. 训练管线可重复：固定 seed 重跑，曲线可复现。

不追求一步到 S42/20240308 的水平。

---

## 1. 三个关键决策

### 1.1 GPU 只做神经网络，规则留在 CPU

麻将规则是强顺序、带分支的整数运算，单决策几微秒；搬到 GPU 要处理
不规则控制流，得不偿失。正确分工：

```
CPU: C 环境（发牌/状态机/编码/日志）    GPU: 策略前向 + 反向 + 优化器
        │                                      ▲
        └──── 批量 obs (64~256 决策) ──────────┘
              ◀──── 批量动作/概率 ────────────
```

关键是**批量**：一次 GPU 前向处理一整轮所有并行对局的决策，而不是一局一次。
按实测，C 环境单核可跑 250 局/s（script 策略，约 23 万决策/s），而 9.4M 模型
在 4080 上批量推理约 4–6 万决策/s——CPU 规则 1–2 核就能喂饱 GPU。

### 1.2 不用 ONNX 导出做 RL

RL 中权重每次更新都变，导出 ONNX + 重载 session 的延迟不可接受。
改为 **Python 进程内直接持有 torch 模型**：C 环境通过 ctypes 暴露给 Python，
Python 用 torch 做 batch 推理，同一份权重直接用于训练。ONNX 只保留给
"部署/对局评测"用。

### 1.3 奖励可替换

用户明确说可能改评分机制。因此奖励不写死在 C 里，而是：

- C 只负责输出**每局/每巡目的原始增量**（`kyoku_deltas`、终局 `scores`）；
- Python 的 `reward.py` 按配置把原始量映射成 reward；
- 支持自定义 Python 函数（不改 C、不重编译）。

---

## 2. C 侧需要实现的部分

### 2.1 `src/arena.c` / `src/arena.h`：暴露每局增量

现状：`rp_game_poll` 在 END 时把 `kyoku_deltas` 加进 `scores`，但外部拿不到
单局增量，只有最终 `rp_game_scores`。RL 需要稠密奖励，新增两个只读访问器：

```c
/* 本局已经结束的 kyoku 数（每次 b_poll 返回 END 时 +1）。 */
int rp_game_kyoku_count(const rp_game *g);

/* 最近一个结束的 kyoku 的四家点数增量；count 为 0 时返回 0 且 out 清零。 */
int rp_game_last_kyoku_deltas(const rp_game *g, int32_t out[RP_PLAYERS]);
```

实现位置：`struct rp_game` 增加 `int kyoku_count; int32_t last_deltas[4];`，
在 `b_poll` 的 END 分支（写 end_kyoku、累加 scores 的地方）同时记录。
**注意**：`rp_game_start` 后清零；被 abort（九种九牌/四风/四杠）时同样记录。

### 2.2 `src/action.c`：把"动作下标 → 事件"抽出来

现在这段逻辑在 `tools/selfplay.c` 的 `apply_action()` 里（吃/碰/杠的赤五规则、
`kan_select` 的牌匹配）。RL 的 Python 只应该传 `(game, seat, action, kan_tile)`，
不该在 ctypes 里拼 `rp_event`。

```c
/* 把 0..45 的动作映射成 mjai 事件。返回 1 表示事件有效，0 表示该动作
 * 在当前状态下不合法（调用方应视为 bug）。 */
int rp_action_to_event(const rp_decision *d, int action, int kan_tile,
                       rp_event *out);
```

从 `tools/selfplay.c` 原样搬移，`selfplay.c` 改为调用它；行为必须逐字节不变
（用现有的 200 局差分回归验证）。

### 2.3 `src/session.h` / `src/session.c`：向量化环境（核心）

一个 session 持有 N 个 `rp_game`，锁步推进；对局结束后可选择补充新局
（训练）或停止（评测）。

```c
#define RP_SESSION_MAX_GAMES 256

typedef struct rp_session rp_session;

/* n_games: 并行局数；version: 观测版本；refill: 1=局结束后用新 seed 补满。 */
rp_session *rp_session_new(int n_games, int obs_version, int refill,
                           char names[4][32], char *err, size_t errlen);
void rp_session_free(rp_session *s);

void rp_session_set_need_obs(rp_session *s, int need);
void rp_session_set_gzip_level(rp_session *s, int level);

/* 起始 seed：第 i 局用 (nonce_base + i, key_base)，与 selfplay 一致。
 * log_template 为 NULL 不写日志；含 "%d" 时按局号展开。 */
int rp_session_start(rp_session *s, uint64_t nonce_base, uint64_t key_base,
                     const char *log_template, char *err, size_t errlen);

/* 推进到下一批决策点。返回决策数（可能为 0，表示本批全部局结束）。
 * 决策缓冲在 s 内部，下次 poll 前有效。 */
int rp_session_poll(rp_session *s, char *err, size_t errlen);

const rp_decision *rp_session_decisions(const rp_session *s, int *n);
/* 第 i 个决策属于哪个 game（0..n_games-1）。 */
int rp_session_game_of(const rp_session *s, int i);

/* 提交动作。n 必须等于上一轮 poll 返回的决策数。 */
int rp_session_commit(rp_session *s, const rp_action *acts, int n,
                      char *err, size_t errlen);

typedef struct rp_action {
    int game;      /* 来自 rp_session_game_of */
    int seat;      /* 来自 rp_decision.seat */
    int action;    /* 0..45 */
    int kan_tile;  /* action==42 且走 kan 视角时用；否则 -1 */
} rp_action;

/* 所有局都已结束且 refill=0 时返回 1。 */
int rp_session_done(const rp_session *s);

/* 已完成局数、以及每局终局分数（按完成顺序）。 */
int rp_session_finished(const rp_session *s);
int rp_session_result(const rp_session *s, int idx, int32_t scores[4]);

/* 取走某局自上次调用以来的 kyoku 增量（训练奖励用）。返回本次条数。 */
int rp_session_take_logs(rp_session *s, int game,
                         int32_t deltas[][4], int max);
```

实现要点：

- 每局独立 `rp_game_start`，日志各写一个文件；`refill=0` 时初始 seed 即评测 seed。
- `poll` 内部：先对每个未结束局调用 `rp_game_poll`；`END` 则
  `rp_game_commit(NULL,0)` 收尾、记录分数与 kyoku 数、按需补新局；
  `IN_GAME` 则把该局的 `dec[0..n_dec)` 追加到 session 的扁平数组，
  同时记录 `game_of` 与每局待提交的 reaction 数。
- `commit` 按 game 分组，逐局 `rp_game_commit`。
- 所有 `rp_decision` 的 `obs/mask` 指针直接指向对应 game 的缓冲，
  **不复制**，减少 127KB/决策的搬运。
- 错误信息统一走 `rp_last_error(ctx)`。

预计 300~400 行，不改动已验证的 `b_step` / PlayerState 逻辑。

### 2.4 构建与绑定

- `Makefile`：SRCS 加 `session.c`、`action.c`；`librp.so` 自动包含。
- `python/mortal_c.py` 或新文件 `python/rl_bind.py`：声明
  `rp_decision`（含 cans 与各字段）、`rp_session_*` 的 ctypes 签名；
  obs 用 `np.ctypeslib.as_array(ptr, shape=(934,34))` 零拷贝。

---

## 3. Python 侧需要实现的部分

目录：`train/rl/`

### 3.1 `vec_env.py` —— 批量环境

```python
class VecEnv:
    def __init__(self, n_games=64, version=3, refill=True, log_dir=None,
                 gzip_level=1, names=("rl",)*4): ...
    def reset(self, nonce_base, key_base=0) -> BatchObs
    def step(self, actions: np.ndarray, kan_tiles: np.ndarray) -> StepOut
    # StepOut: obs [n_dec,H,34] float32, mask [n_dec,46] bool,
    #          game [n_dec] int32, seat [n_dec], done [n_games] bool,
    #          scores [n_games,4] int32, kyoku [n_games, k, 4] int32
    def close(self)
```

实现细节：

- `step` = `rp_session_commit` → `rp_session_poll` → 组装 numpy；
- 返回的 obs 是 C 缓冲的视图，调用方在下一步前必须复制/消费（文档写死）；
- 提供 `snapshot()` 把当前所有局的 obs/mask 复制成可跨线程的张量。

### 3.2 `policy.py` —— Actor-Critic 封装

复用 `train/model.py` 的 `TransformerQ`，但 RL 需要三样东西：

```python
q = model(obs)                    # [B,46]，dueling
logits = q / temperature         # 可选：直接对 q 做 softmax 当策略
logp = log_softmax(logits.masked_fill(~mask, -inf))
v = model.value(obs)             # 复用后接一个 V 头（新增 1 维输出）
```

改动：`TransformerQ` 增加 `forward_value(obs)->[B]`（或让 `v_head` 可单独取）。
策略分布先直接用 **masked softmax(q/τ)**，不额外加 policy head——Mortal 的
Q 本身就是策略，省一个头、也便于和 CQL 共用。

### 3.3 `reward.py` —— 可替换的奖励

输入：每局每 kyoku 的 `deltas[4]`、终局 `scores[4]`。输出：每个决策的 reward。

已支持的配置：

| 名称 | 定义 | 用途 |
|---|---|---|
| `uma`（默认） | kyoku 末按累计点数估计顺位，Δuma `[90,45,0,-135]` | 顺位导向 |
| `score` | `Δscore / 1000` | 打点导向 |
| `kyoku_pts` | kyoku 末 `deltas / 1000` | 稠密、与顺位无关 |
| `custom` | 用户传入 `f(deltas, scores, ctx) -> float` | 评分机制定稿后 |

训练时把 kyoku 级 reward 按决策数摊到该 kyoku 的每个决策上；终局再补
一次顺位奖励（`uma` 模式）。

**注意**：Mortal 的 GRP 势函数塑形需要 GRP 权重；我们暂时用"实际终局顺位"
或"累计点数估计顺位"替代，接口留好，等评分机制确定后再接 GRP。

### 3.4 `rollout.py` / `train_rl.py` —— 采样 + 更新

第一版推荐 **离线 CQL + 新数据迭代**（Mortal 路线），而不是 PPO：

```
初始化：加载 student_v4 权重
循环：
  1. 用当前策略跑 N 局（VecEnv + torch 批量推理），得到 (s,a,r,s') 
  2. 混合 2~4 倍历史数据（replay buffer，避免灾难遗忘）
  3. CQL 更新若干步
  4. 每 K 次更新：500 局 1v3 评测（固定 seed 集），记录 avg_rank/avg_pt
  5. 保留最优 checkpoint，按需回滚
```

CQL 目标（沿用 Mortal 的离线目标，先不做 TD 自举）：

```
y = reward_to_go（按 kyoku 折扣，γ≈0.99 或 1）
L = 0.5 * MSE(q(s,a), y)
  + β * (logsumexp(q(s,·), mask) - q(s,a))      # CQL，β 从 1.0 退火到 0.1
  + λ * KL(π_old || π_new)                       # 防漂移，λ≈0.01~0.1
  + 0.05 * CE(aux, 最终顺位)
```

如果后面用户想要 on-policy 的 PPO，接口已经具备（policy 分布 + value + GAE），
只需换 loss，不改环境。

### 3.5 `eval_rl.py` —— 固定评测

复用 `train/play_vs.py`，但：
- 固定 500 局 seed 集（`(10000,0)` 起），避免每次评测方差；
- 对比三个基线：v3 教师、student_v4、当前 RL checkpoint；
- 输出 avg_rank / avg_pt / 和牌率 / 立直率 / 鸣牌率。

---

## 4. 性能预算

| 环节 | 预估 | 依据 |
|---|---|---|
| C 环境（64 局并行，不开日志） | 200+ 局/s | script 单核 250 局/s |
| GPU 批量推理 | 40–60k 决策/s | 9.4M 模型、batch 64–256 |
| 单轮采样 10k 局 | ~2–4 分钟 | 两端取小 |
| 训练 1M 样本 | ~3 分钟 | 5.4k samples/s |
| 500 局评测 | ~4 分钟 | 学生 ONNX 约 2.5 局/s CPU；GPU 更快 |
| 一次完整迭代（采样+训练+评测） | ~10 分钟 | |
| 一天（10 小时） | ~60 次迭代 | 约 600M 决策 |

首版先用 64 局并行、batch 64–128；跑通后再加并行局数直到 GPU 吃满。

---

## 5. 验证与回归（每次改动都跑）

1. **规则回归**：`make test`、`replay_diff --check-agari`（384 局 98,479 条
   cans/mask 全 0）、`obs_diff` v1–v4 全 0、`check_deal` 4523/4523。
2. **session 等价性**：同 seed 下，`rp_session`（N=1，refill=0，script 策略）
   产出的日志与 `selfplay` 逐字节相同；N=8 时各文件也与单局一致。
3. **动作映射等价性**：`rp_action_to_event` 搬移后，重跑 200 局 script 差分
   （vs Rust oracle）仍 0 差异。
4. **奖励单测**：`uma` 模式下四家 reward 之和为 0；`score` 模式下终局
   reward 总和为 0（含供托）。
5. **吞吐基准**：记录 局/s、决策/s、GPU 利用率（`nvidia-smi dmon`）、
   单步 poll/commit 耗时。

---

## 6. 明天的执行顺序

| 时间 | 内容 | 产物 |
|---|---|---|
| 09:00–10:30 | `action.c` 抽离 + `arena` 增量访问器 + 回归 | 代码 + 差分仍 0 |
| 10:30–12:30 | `session.c` + ctypes 绑定 + N=1/N=8 日志一致性测试 | `build/librp.so` |
| 13:30–15:00 | `vec_env.py` + `policy.py` + 单步吞吐测试 | 报 games/s |
| 15:00–17:30 | `rollout.py` + CQL 首轮（先用 student_v4 权重 + 现有日志热身） | 首个 RL checkpoint |
| 17:30–19:00 | 500 局评测 + 曲线对比（vs student_v4/教师） | 结果表 |
| 19:00 | 汇报，决定是否继续 / 换评分 / 加并行 | |

如果 session 或 ctypes 出问题，回退方案：先用现有 `selfplay --policy onnx`
+ 进程池采样（慢 20 倍，但能验证奖励/更新逻辑是否正确）。

---

## 7. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 4 人麻将 terminal reward 方差大 | 学不动 | 用 kyoku 增量稠密奖励 + 顺位势函数 + 大 batch |
| CQL 只模仿数据、不探索 | 不涨 | 混入当前策略数据；β 退火；必要时加 entropy 正则 |
| ctypes 每步拷贝 127KB obs | 带宽瓶颈 | 只在需要时复制；batch 传指针；未来可共享内存 |
| 评测方差 0.08 | 看不出 0.02 的提升 | 固定 500 局 seed 集；报告 SE |
| 日志写盘拖慢 | 采样吞吐掉一半 | 训练默认 `--no-log`；只在评估/复盘时写 |
| 评分机制改动 | reward 失效 | 已抽成 `reward.py` 配置，改函数即可 |
| ONNX/CUDA 版本冲突 | GPU 推理不可用 | RL 用 torch 进程内推理，不依赖 ORT GPU |

---

## 8. 明确不做的事

- 不把规则/状态机搬到 GPU；
- 第一版不做 MCTS/搜索（成本高，Mortal 路线不需要）；
- 不改已验证的 `b_step`、`PlayerState`、观测编码路径——所有新增都是外层包装；
- 不引入分布式训练（单卡先跑通；需要时再考虑 DDP）。

---

## 实现状态（2026-12-07 夜，已跑通冒烟）

C 侧：

- `src/action.c`：`rp_action_to_event()`（0..45 → mjai 事件），自对弈工具与 session 共用；
- `src/session.h` / `src/session.c`：N 局锁步向量环境，`poll` 返回决策、`commit` 写回动作，
  `refill=1` 时局结束自动补新局；
- 修了一个真实 bug：所有活跃局恰好在同一 `poll` 里结束并 refill 时，旧实现会
  返回 0 个决策（调用方误以为采样结束）；现在会重试一次直到新局开牌。

Python 侧（`train/rl/`）：

| 文件 | 状态 |
|---|---|
| `bind.py` | ctypes 绑定；`python3 -m train.rl.bind` 已自检 |
| `vec_env.py` | `VecEnv.poll()/commit()` 批量接口 |
| `policy.py` | 加载蒸馏 ckpt、掩码采样/贪心、杠视角选牌 |
| `gen.py` | 自对弈生成日志；64 并发实测 5.4 局/s（3.7k 决策/s） |
| `data_rl.py` | 日志 → (obs, mask, action, reward, rank)；实测 1.7 万样本/s |
| `train_rl.py` | 离线 CQL；冒烟 20 步通过，约 2.4k 样本/s（6 workers） |
| `run_round.sh` | 一键“生成 + 训练” |

冒烟命令与结果见 `train/rl/README.md`。第一次正式训练建议：

```bash
bash train/rl/run_round.sh 1 4096 12000
```

预计生成 10–15 分钟（128 并发）、训练 40–60 分钟。训练完用
`train/export_onnx.py` 导出，再用 `train/play_vs.py` 对 v3 教师做 200 局评测。
第一轮的目标是**验证链路和超参**，不保证立刻超过 student_v4（2.545）。
