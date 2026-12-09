# 日麻 AI 前沿调研（2026-12-09）

> 目的：在 BC/9M Transformer 下一轮训练前，盘点公开的日麻 AI 论文与工程实现，挑出**值得试、能量化收益**的技术点。
> 结论先行：有正式论文的只有 Suphx 和 Tjong 等少数；NAGA、Mortal、TanyaoDojo、Kanachan 都只有博客/仓库。Transformer 路线已被 Tjong 和 2026 年的复现论文验证“够用”，差距主要在**数据、训练目标、采样吞吐**，不在架构本身。

---

## 0. 一句话结论

| 问题 | 结论 |
|---|---|
| 除了 Suphx，还有哪些前沿模型？ | NAGA（无论文）、Mortal（无论文）、TanyaoDojo（无论文，公开权重最强）、Kanachan（无论文）、RiichiLM（2026，LLM） |
| 有值得抄的吗？ | Tjong 的**层级动作头 + fan-backward 奖励**；Suphx 的 **GRP / oracle guiding**；NAGA 的**置信度加权**；Mahjax 的**GPU 向量化环境** |
| Transformer 有人做过吗？ | 有：Tjong（15M，2024）、复现论文（4.9M，94.7% 一致率）、RiichiLM（101M LLM）；我们自己的 2.97M/9.44M 介于其间 |
| 纯模仿能到哪？ | 天花板≈老师。复现论文和我们自己的实验都指向同一结论：一致率小幅提升不转化为牌桌强度 |

---

## 1. 模型与论文一览

| 模型 | 机构/作者 | 年份 | 类型 | 公开材料 | 核心做法 | 水平（论文/作者口径） |
|---|---|---|---|---|---|---|
| **Suphx** | 微软亚洲研究院 | 2020 | 深度 RL | 论文 [arXiv:2003.13590](https://arxiv.org/abs/2003.13590) | 全局奖励预测（GRP）、oracle guiding、运行时策略适配 | 天凤特上/凤凰，官方排名前 0.01% |
| **NAGA** | Dwango | 2019 | 监督 CNN | [技术博客](https://dmv.nico/ja/articles/mahjong_ai_naga)，无正式论文 | 4 个策略网络（打牌/副露/立直/杠）；置信度估计；Guided Backprop 可解释性 | 天凤八段（2019） |
| **Tjong** | 中科院等 | 2024 | **Transformer** | 论文 [DOI 10.1049/cit2.12298](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/cit2.12298) | 15M Transformer；层级决策（动作类型→具体牌）；fan-backward 番种奖励反向分配 | 论文报告动作准确率 94.63%、切牌 81.51%，超过 CNN/ResNet/ViT 基线 |
| **Mortal** | Equim（开源） | 2023 | 监督 CQL | GitHub + 权重（[Equim-chan/Mortal](https://github.com/Equim-chan/Mortal)），无论文 | ResNet-40×192；GRP reward shaping；CQL 离线训练 | 天凤凤凰安定段位 10+（作者/社区口径） |
| **TanyaoDojo** | Twu31 | 2026 | JAX/Flax | [HF 权重](https://huggingface.co/Twu31/TanyaoDojo)，无论文 | JAX 实现，具体训练细节未公开 | 凤凰 10.47 段（模型卡口径） |
| **Kanachan** | Zhang Zhangfei | 2021+ | 工程 | [GitHub](https://github.com/ZhangZhangfei/kanachan)，无正式论文 | 雀魂牌谱监督 + RL | 仓库自述，未独立评测 |
| **RiichiLM** | SleepyYue | 2026-12 | LLM SFT | [HF](https://huggingface.co/SleepyYue/RiichiLM) | Qwen3-0.6B/1.7B + LoRA（101M 可训练参数），纯 SFT | 作者自述，无独立评测 |
| **Hydra** | 社区 | 2026-12 | 深度 RL | 仅文档，未发布权重 | Mortal 系训练配方改进（离线 RL） | 暂无 |
| **Text Is the Bottleneck**（复现） | Mingge Xu | 2026-10 | 研究 | [arXiv:2610.34791](https://arxiv.org/abs/2610.34791) | 小预算复现 2509.01328 的日麻赛道 | 4.9M Transformer 对 Mortal 一致率 94.7%，与三个 Mortal 冠军统计打平 |
| **Mahjax** | 东京大学等 | 2026-05 | 环境 | [arXiv:2605.20577](https://arxiv.org/abs/2605.20577) | JAX 全向量化日麻环境 | 8×A100 上 200 万/100 万 steps/s（无赤/有赤） |
| **Mortal-S42 / 20240308** | 社区 | 2024 | Mortal 系 | HF 权重 | Mortal 架构的强 checkpoint | 我们实测 1v3 约 2.44–2.45（对 v3 老师） |
| **mortal-rl-run（2026）** | shinkuan | 2026-12 | Mortal 系续训 | HF `pilot/mortal.pth` | 在 582500 基础上继续离线 RL | 我们实测 1v3 约 2.60 |

> 说明：不同论文的“准确率/一致率”测试集与口径不同，不能直接横比；上表数字只作方向参考。

---

## 2. 技术点拆解与收益评估

### 2.1 Tjong：层级动作头（hierarchical action）

- **做法**：网络先输出动作类型（切牌/吃/碰/杠/立直/和/过），再在类型内选具体牌；砍掉了 47 类平铺 softmax 的类间干扰。
- **证据**：论文报告 94.63% 动作准确率、81.51% 切牌准确率，优于 ResNet/ViT 基线。
- **对我们的收益**：中等。我们的错例集中在吃/碰/杠（Diag 早期 chi 15%、kan 12.5%），分层后这部分可能 +1–2pp；切牌本来就占大头，提升有限。
- **成本**：中（改模型输出头、改数据集标签、重训一轮 BC，约 2–3 天）。
- **风险**：改变了 action 分布，和现有 C 环境/掩码/ONNX 导出的接口都要改；如果最终用 46 类平铺推理，还要再合并。
- **验证**：同一验证集上分层 vs 平铺的 top-1 一致率、以及 500 局 1v3。

### 2.2 Tjong：fan-backward 番种奖励

- **做法**：和牌时把总番数/点数按贡献反向分配给副露、听牌、立直等中间决策，缓解稀疏奖励。
- **证据**：论文用它做 RL，声称 3 天打到 Botzone 前 1%。
- **对我们的收益**：只对**从零 RL**有意义，BC/蒸馏阶段用不上。若做 RL，这是比“只用最终顺位”更密的信号。
- **成本**：中高（需要设计番种归因规则、改 reward、跑 RL，约 1–2 周）。
- **风险**：归因规则本身有偏；不保证比 GRP reward 更好。
- **验证**：RL 训练的样本效率、最终 1v3。

### 2.3 Suphx：GRP（全局奖励预测）

- **做法**：用模型预测“当前局最终顺位概率”，再换算期望点数作为 reward shaping。
- **证据**：Suphx 的核心组件之一；Mortal 也沿用（我们已实现 `train/rl/reward.py` 的 GRP）。
- **对我们的收益**：已经从 Mortal 权重里拿到 GRP，蒸馏/RL 都在用；自训 GRP 的增量有限（我们数据只有天凤，标签是全桌顺位，可训）。
- **成本**：低（已有 ONNX GRP，可直接用于 RL）；自训约 1 天。
- **风险**：如果 GRP 与目标规则（天凤 vs 雀魂）的 pts 不一致，reward 会有偏。
- **验证**：RL 前后 1v3；reward 与真实点差的相关系数。

### 2.4 Suphx：oracle guiding（神谕引导）

- **做法**：训练时额外给模型“能看见暗牌/未来”的辅助信号，再逐步撤掉；属训练期课程，不是推理期外挂。
- **证据**：Suphx 论文消融显示有效。
- **我们的尝试**：E5 把 SP 在**推理时**喂给同一 backbone，结果牌桌不变（2.775→2.738，噪声内）——这和 Suphx 不是一回事。
- **收益**：不确定。作为**训练期 auxiliary head** 重试成本中等（复用 SP 编码器，约 3–5 天）。
- **风险**：可能学成“依赖神谕”的捷径，撤掉后崩。
- **验证**：先做小规模 BC 消融，看 held-out 一致率和撤掉神谕后的掉幅。

### 2.5 NAGA：置信度加权 / 难例挖掘

- **做法**：用模型置信度（或 teacher-student KL）给样本加权，把算力集中在“模型犹豫”的局面。
- **证据**：NAGA 博客明确说用它挑“迷った局面”；DeVries 置信度估计是通用手段。
- **对我们的收益**：**最高性价比**。当前 BC 均匀采样，loss 已压到 0.62，继续压收益递减；按 KL/entropy 加权可能 +0.5–1.5pp 一致率。
- **成本**：低（数据侧加权重，1 天内可跑）。
- **风险**：权重过激会放大噪声标签（我们刚被 label smoothing 坑过）。
- **验证**：同一 epoch、同一 held-out；加权的 agreement/KL 与 1v3。

### 2.6 NAGA：Guided Backprop / 可解释性

- **收益**：不直接涨牌力，但能定位“模型为什么打错”，对调数据/特征有用。
- **成本**：低（离线工具）。
- **建议**：放进诊断工具箱，不占训练轮次。

### 2.7 Mahjax：GPU 向量化环境

- **做法**：把整局状态机搬到 GPU，批量 rollout。
- **证据**：8×A100 上 200 万 steps/s。
- **对我们的收益**：从零 RL 的**采样瓶颈**解药。我们 C 环境 v4 编码约 850µs/决策（CPU），比推理还慢；要做百万局级 RL，这是绕不过去的基建。
- **成本**：高（重写环境或 JAX 化，数周）。
- **风险**：和现有 C/Rust 校验链脱节；只适合“大规模从零训练”这一条线。
- **建议**：先做可行性 spike（单机 4080 上 JAX 环境吞吐），再决定是否投入。

### 2.8 复现论文：一致率 ≠ 牌桌强度

- **证据**：4.9M Transformer 94.7% 一致率，仅与 Mortal 打平；+2.5pp 一致率对应 +0.02±0.12 顺位（不显著）。
- **对我们的意义**：解释了为什么我们 89.8% 一致率、2.545 顺位，和老师 2.500 只差 0.045；也说明 9M 模型继续堆参数/堆一致率的边际收益很低。
- **建议**：下一轮的门槛不应只看 agreement，必须用**同对手、500 局**的顺位差做 gate。

---

## 3. Transformer 在日麻上的进展

| 工作 | 规模 | 路线 | 关键结论 |
|---|---|---|---|
| Tjong（2024） | 15M | Transformer encoder + 层级动作头 | 论文口径优于 CNN/ResNet/ViT |
| 复现论文（2026） | 4.9M | Transformer（token = 34 种牌） | 94.7% 一致率，与 Mortal 冠军打平；纯模仿上限≈老师 |
| RiichiLM（2026） | 101M 可训练 | Qwen3 + LoRA，文本接口 | 工程可行，但推理成本高，无 RL |
| 我们（2026-12） | 2.97M / 9.44M | 34 token + pre-LN Transformer | 蒸馏 89.8% 一致率、1v3 2.545；搜索/神谕实验未涨牌力 |
| STS2（工作区 AlphaDefect） | ~10.8M | 日麻 Transformer 工程 | 无公开论文，可作架构参考 |

**结论**：Transformer 不是瓶颈。真正的杠杆是（a）数据质量/加权，（b）训练目标（fan-backward、GRP），（c）采样吞吐（GPU 环境）。

---

## 4. 下一轮候选改进队列（待本轮 BC 结束后一起定）

> 原则：先做**便宜且可量化**的，再做贵的；每项都要有 held-out 一致率 + 500 局 1v3 双指标。

| 优先级 | 改进 | 预期收益 | 成本 | 依赖 | 备注 |
|---|---|---|---|---|---|
| **P0** | 难例/置信度加权（KL 或 entropy） | +0.5–1.5pp 一致率，牌桌不确定 | 低（<1 天） | 无 | 先做，风险最小 |
| **P0** | 层级动作头 | +1–2pp 吃碰杠决策 | 中（2–3 天） | 改模型/数据/导出 | 与 46 类平铺对比 |
| P1 | oracle guiding（训练期 auxiliary） | 不确定，Suphx 有正证据 | 中（3–5 天） | SP 编码器复用 | 先小规模消融 |
| P1 | fan-backward 奖励 | 仅 RL 阶段有意义 | 中高（1–2 周） | RL 管线 | 与 GRP 对比 |
| P2 | GPU 向量化环境（Mahjax 思路） | 吞吐 10–100× | 高（数周） | 独立基建 | 先做 spike |
| P2 | 9M Transformer 正式训练 | 边际收益低（见 §2.8） | 高（数天/轮） | 以上 gate | 等 P0/P1 结果再决定 |

**Gate 建议**：单项改进只有在“同对手 500 局、顺位改善 ≥0.06（约 1σ）且一致率不降”时才进入下一轮全量训练；否则回滚。

---

## 5. 参考链接

- Suphx：https://arxiv.org/abs/2003.13590
- NAGA 技术博客：https://dmv.nico/ja/articles/mahjong_ai_naga
- Tjong 论文：https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/cit2.12298
- Mortal：https://github.com/Equim-chan/Mortal
- TanyaoDojo：https://huggingface.co/Twu31/TanyaoDojo
- Kanachan：https://github.com/ZhangZhangfei/kanachan
- RiichiLM：https://huggingface.co/SleepyYue/RiichiLM
- 复现论文：https://arxiv.org/abs/2610.34791
- Mahjax：https://arxiv.org/abs/2605.20577
- 日麻 LLM 综述（2509.01328）：https://arxiv.org/abs/2509.01328
