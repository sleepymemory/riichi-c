# RL 路线规划（从 BC 到在线自我对弈）

> 创建：2026-12-09。对象：human_logs 纯模仿（6.72M Transformer）已到 80.6% val 平台之后的下一步。
> 本文件是"怎么做"的唯一口径；实验记录追加到 `docs/EXPERIMENTS.md`。

## 0. 背景与判断

- BC 在 500k 局人类牌谱、6.72M 参数下，val acc 80.59%、对 Mortal v3 的 1v3 avg_rank 2.54（老师自己 2.50）
- 400k→768k 每 20k 平均 acc 只 +0.15pp，lr 已到 1e-5 地板；P0 focal 对照（A 80.05% / B 80.17%）无收益
- 结论：纯模仿的瓶颈是**人类标签噪声 + 多峰分布**，不是优化或容量；要继续只能引入 RL

## 1. 三条 RL 路线与取舍

| 路线 | 做法 | 现实上限 | 单卡 4080 可行性 |
|---|---|---|---|
| 离线 RL（Mortal 路线） | 人类牌谱上 CQL + BC 正则，不自我对弈 | 略高于 BC，难超人类平均 | 高，几小时一轮 |
| 在线自我对弈（Suphx 路线） | 4 座联赛 + 策略梯度 | 可超人类，需百万级对局 | 中，1–2 周见信号 |
| 从规则零开始 | tabula rasa + 向量化环境（Mahjax 类） | 研究级 | 低，暂不做 |

**选择**：BC 初始化 → 离线 RL 验证 → 在线自我对弈；不从规则零开始。

## 2. 分阶段与门槛

### Stage 0：离线 CQL（2–3 天）

- 初始化：`build/bc_train/cycle-0000.pt`（552k，val 80.59%）
- 数据：同一 500k 局人类牌谱（`build/human_logs`）
- 目标：`q_target = GRP 势函数 kyoku reward`（与教师 q 同量纲，`train/rl/reward.py`）
- 损失：`0.5*MSE(q_a, target) + cql_w*(logsumexp(q_masked)-q_a) + bc_w*(-logπ(a)) + aux_w*CE(rank)`
- 评测：val 一致率 + 500 局 1v3 vs Mortal v3
- **GATE**：1v3 avg_rank 至少改善 0.15（500 局标准误 ~0.064），否则转 Stage 1

### Stage 1：在线自我对弈（1–2 周）

- 环境：C arena + `vector_env`（32–64 局并行、批量前向）
- 网络：共享 Transformer 主干 + 策略头(46) + 价值头(1)，BC 初始化
- 算法：PPO（clip 0.2、GAE λ=0.95、γ=1 每局重置、entropy 0.01）+ KL 锚定 BC(0.02–0.05)
- 对手池：50% 历史快照、25% BC、25% Mortal v3
- 奖励：GRP 势差，裁剪 ±2；终局用实际顺位点
- **GATE**：200k 局后对 Mortal v3 的 avg_rank 显著低于 2.50

### Stage 2：联赛演化

- 快照池 20–30 个、按 ELO 采样；加针对型对手；熵下限防塌缩

## 3. 网络层改动（现在做 / 以后做）

**现在做**

- value head（与策略共享主干，PPO 需要）
- EMA 权重（评估/导出用，RL 曲线更稳）
- policy 输出接口：logits + mask → 概率（不改结构）

**以后做（先做 BC 消融，再决定是否进 RL）**

- 层级动作头（动作类型 → 具体牌），预期 val +0.5–1pp
- 9M/15M 大模型：等 loop 跑通后再放大
- v4 观测：先用 v3（934）保吞吐

## 4. 速度优化（Stage 1 之前）

1. `vector_env`：一个进程 32–64 局并行，每步 batch 一次前向（预计 3–5x）
2. C 侧 `rp_ps_encode_obs_batch`，减少 ctypes 往返
3. 训练侧 bf16 + `torch.compile`（已实测 +50%）；ONNX 只用于纯推理

离线 CQL 不做这些：瓶颈是日志回放/数据搬运，GPU 基本闲置。

## 5. 已知的坑

1. 奖励尺度必须用 GRP：点数/1000 比教师 q 大 7 倍，会把策略打崩
2. 必须有 BC 锚（KL/CE）：纯自我对弈会塌到"打自己有效、打人类无效"
3. 评估噪声：500 局标准误 ~0.064，别用 100 局决策
4. 座位偏差：`rank_of` 平局按座位破平，必须轮换座位
5. 训练稳定性：监控 grad norm，连续异常步跳过；lr 到地板后继续训会轻微掉点

## 6. 现实预期

- 3 周内：对 Mortal v3 的 avg_rank 2.35–2.45（与老师同档、略强于 BC）
- 稳定超过 Mortal 20240308（2.44–2.45）：1–2 个月单卡
- Suphx 级（人类顶尖）：不在单卡范围

## 7. 当前状态

- [x] Stage 0：CQL 脚本 + 50k 文件 / 20k 步跑通 → **GATE 未过**
  - val（128 文件 / 4,096 样本）：agree 77.25% → 78.10%，cql 0.596 → 0.588，mse 10.57 → 0.70
  - 1v3 vs Mortal v3（500 局）：**avg_rank 3.118**（BC 552k 基线 2.544）→ 明显变差
  - 诊断：`logsumexp(q)-q(a)` 在 masked softmax 下恒等于 `-log π(a)`，所以这套“CQL”实际只是 BC 的 CE，没做 OOD 保守惩罚；TD 只拟合人类动作的局末收益，argmax 会挑到数据里少见的“高收益”动作 → 乐观外推
- [x] Stage 0b：AWR/CRR（`train/rl/awr.py`）→ **也未过 gate**
  - val agree 77.25% → 77.56%，vmse 0.425（target 方差 0.43，R²≈2%，V 基本没学到）
  - 1v3 vs Mortal v3（500 局）：**avg_rank 3.154**
  - 行为统计：chi 18.5/局（BC 6.9）、pon 16.3（11.1）、杠 1.3（0.4）、reach 6.3（8.0）
  - 诊断：奖励是“局末结果”，V 又几乎学不动（R²≈2%），`A=R-V` 退化成 `A≈R` 的噪声；按 `exp(R/β)` 加权等于“哪局赢得多就多学那步”，而副露/杠与高波动强相关 → 策略被推向多副露、多杠
- 结论：**离线 RL（CQL / AWR）在这份数据和 20k 步规模上都没有正向，放弃 Stage 0 系**
- [x] Stage 1 基础设施：`train/rl/vec_env.py`（48 局并行、向量化 poll/commit、批量前向）
  - 吞吐：~905 学生决策/s（≈2,800 决策/s，含三家用同一策略采样的自对弈）
  - `train/rl/ppo.py`：PPO(clip 0.2) + value head + KL 锚 BC + 单批 KL 早停
- [x] PPO 首轮（120 iter / 414k 步，无 KL 早停、ent 0.01）：熵 0.74→1.25、KL 0.48，**avg_rank 3.295**（崩）
- [x] PPO 二轮（200 iter / 688k 步，KL 1.0、ent 0）：2.592（BC 2.544，**中性**）
- 诊断：`vf` 从 23 到 19 几乎不降（局末点数标准差 ~4.2，/3000 后），V 在 <1M 样本下学不动 →
  `A=R−V≈R` 的噪声；与 AWR 的 R²≈2% 一致。**样本量是硬瓶颈**
- [ ] PPO 长跑：48 env × 5000 iter ≈ 24M 决策（~7h），v_head 单独 lr 8e-5；明早评估各 checkpoint
