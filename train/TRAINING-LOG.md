# Training log

跨轮次的成绩单。由 `train/tracker.py` 在每次 run 结束时自动追加一行；
历史（蒸馏阶段）是手工回溯的，作为基线。

## 评测口径

- `avg_rank`：1v3（学生 1 席 + 教师 3 席）200 局的名次均值，低者强。
  教师自对弈 = 2.500，随机 = 2.500（4 人局均值 2.5）。
- 200 局的 SE ≈ 0.08；差 0.05 以内视为噪声。
- `avg_pt`：uma 顺位点（[90,45,0,-135] 人均），仅供参照，不是麻将对局点数。

## 蒸馏阶段（历史）

| 模型 | 参数 | 训练步数 | 动作一致率 | avg_rank | avg_pt |
|---|---|---|---|---|---|
| student_v1 | 6.72M | 60k | 83.4% | 2.815 | −24.5 |
| student_v2 | 6.72M | +30k | 86.3% | 2.775 | −17.8 |
| big3 | 9.44M | 60k | 87.3% | 2.740 | −17.6 |
| student_v3 | 9.44M | +25k | 89.1% | 2.575 | −6.5 |
| student_v4 | 9.44M | +20k | 89.8% | 2.545 | −2.9 |
| 教师 v3（hhim8826） | — | — | — | 2.500 | 0 |
| 20240308 mortal_min | 26M | — | — | 2.450 | +6.9 |
| S42 | 10.8M | — | — | 2.520 | — |
| v4 582500 | — | — | — | 2.610 | — |

## RL 阶段

| date | run | steps | best avg_rank | note |
|---|---|---|---|---|
| 2026-12-08 | smoke_val | 105020 |  | init=build/distill_big5/final.pt games=/tmp/rlv |
| 2026-12-08 | smoke2 | 105020 |  | init=build/distill_big5/final.pt games=/tmp/rlv |
| 2026-12-08 | smoke3 | 105005 |  | init=build/distill_big5/final.pt games=/tmp/rlv |
| 2026-12-08 | rl1 | 12000 | 3.21 | eval recorded from build/rl_run1/vs/result.json |
| 2026-12-08 | rl1probe | 107000 |  | init=build/distill_big5/final.pt games=build/rl_logs/iter1 |
| 2026-12-08 | rla | 105500 |  | init=build/distill_big5/final.pt games=build/rl_logs/iter1 |
| 2026-12-08 | rlb | 107000 |  | init=build/distill_big5/final.pt games=build/rl_logs/iter1 |
| 2026-12-08 | rlc | 106000 |  | init=build/distill_big5/final.pt games=build/rl_logs/iter1 |
| 2026-12-08 | rl2 | 8000 | 2.735 | eval recorded from build/rl_run2/vs/result.json |
| 2026-12-08 | smoke_grp | 105020 |  | init=build/distill_big5/final.pt games=build/teacher_self |
| 2026-12-08 | rl3 | 8000 | 3.11 | eval recorded from build/rl_run3/vs/result.json |
| 2026-12-08 | sweep_a1 | 8000 | 3.042 | anchor=1.0 lr=1e-5 |
| 2026-12-08 | sweep_a2 | 8000 | 2.808 | anchor=2.0 lr=5e-6 |
| 2026-12-08 | sweep_a05 | 8000 | 2.817 | anchor=0.5 lr=3e-6 |
| 2026-12-08 | soup_b345 | — | 2.650 | big3/big4/big5 权重平均 |

## RL 阶段结论（2026-12-08）

**结论：在当前数据量级（4096 局 ≈ 230 万样本/轮）下，离线 CQL 微调无法超过蒸馏基线，且只要 TD 权重足够大就会损伤策略。**

证据：

| 配置 | reward | anchor | lr | avg_rank |
|---|---|---|---|---|
| student_v4（基线） | — | — | — | **2.545**（同批 120 局 2.575） |
| rl2 | points/1000 | 0.5 | 1e-5 | 2.735 |
| a2 | GRP | 2.0 | 5e-6 | 2.808 |
| a05 | GRP | 0.5 | 3e-6 | 2.817 |
| a1 | GRP | 1.0 | 1e-5 | 3.042 |
| rl3 | GRP | 0.2 | 1e-5 | 3.110 |
| rl1 | points/1000 | 0 | 1e-4 | 3.210 |
| soup（big3/4/5 平均） | — | — | — | 2.650 |

根因（同批状态实测）：

- 教师 q（按实际动作）std 只有 **0.31**，单局 GRP reward std **0.88**，两者相关系数 **0.097**；
  学生 q std 0.76，相关 0.107 —— 单条 MC 回报里几乎全是噪声。
- 每个 (状态, 动作) 平均只有 **1 条**样本；要测出 0.05 量级的动作优势，需要约
  `(0.88/0.05)² ≈ 300` 条/状态，差距约 300×。
- 伤害发生得很早：rl3 第 2000 步检查点单独评测已掉到 3.17。
- 加强 anchor 只是把策略拉回基线（anchor 2.0 → 2.808），并不能带来正收益。

要走通 RL，需要 100× 以上的数据（数十小时生成 + 数十小时训练）或换成带自举的
低方差目标（需要额外工程），在当前单卡预算下不划算。下一步优先级见
`docs/TRAINING-PLAN.md` 的「后续路线」。
| 2027-01-02 | rl_offline_v4_smoke | 12020 |  | init=build/distill_miai_v4/final.pt games=build/rl_offline_v4/logs |
| 2027-01-02 | rl_offline_v4_cql1 | 24000 |  | init=build/distill_miai_v4/final.pt games=build/rl_offline_v4/logs |


## 2027-01-02 MIAI 蒸馏与替代方案实验轮（v2–v4 / 容量 / 历史 / outcome-aux / 离线 CQL）

验证集口径：旧 val 为 v1 的 98 局 / 68,667 样本（`build/distill_miai_v4/val_v1.txt`，hash 0.1/seed 42，与 v1 同口径）；另设 dagger-val 100 局（v1-vs-Mortal 对局）与 hr-val 100 局（天凤留出）。

- **v2**（MIAI 数据 1000→4000 局：+500 mp MIAI-vs-Mortal、+2500 h 天凤、+500 p 留出；init v1 final，20000 步）：旧 val CE .60627 / KL .27311 / acc 81.18%（v1：.64543 / .31226 / 79.71%）；对 Mortal best_min 800 局 avg_rank **2.679±.040**（同桌 Mortal 2.440±.023；v1 2.715）→ 离线 +1.47pp 未带到线上（v2−v1 = −.036±.056，p=.52）。产物 `build/distill_miai_v2/`（REPORT.md、duel_vs_mortal/REPORT.md）。
- **v3**（+1000 局 MIAI 标签：500 局 v1-vs-Mortal 强对局 dg + 100 dgval + 500 杏杏；init v2 final，10000 步）：旧 val CE .60280 / acc 81.30%；dagger-val .59682 / 81.67%（v2：.60053 / 81.53%）。`build/distill_miai_v3/`。
- **v4**（+795 局：500 h1 + 95 hr1 + 100 hrval + 100 dg6/7；init v3 final，12000 步，lr 1.5e-5→1.5e-6）：旧 val CE **.59837** / KL .26521 / acc 81.58%；dagger-val .59273 / 81.79%；hr-val .59414 / 81.71%。`build/distill_miai_v4/`（含 model.onnx，parity 6.7e-6）。
- **容量探测**（同数据 5197 train / 98 val、同 6000 步 from scratch）：small 9.46M CE 1.1266；big 21.92M（d384/h6/L12/ff1536）1.0978 → big 好 0.029（弱信号）。老师一致率严格协议（eval_games=64 n=12800 / 敏感子集 k=16 n=6912）：big30k .8592 / .7672 vs v4_best .8803 / .8534 → 容量非瓶颈，大模型路线关闭。`build/distill_miai_v4/cap_*/`、`cap_big_mortal/`。
- **历史行原型 A**（hist_k=16，每事件 2 行，obs_h 1012→1044）vs 同配方对照（各 12000 步，init v4 final）：净效应 ≈0（旧 val CE Δ+0.00002、acc +0.00005pp；dagger/hr Δ−0.00001 / −0.00004）→ 放弃历史 A/B。`build/distill_miai_v4/{HISTORY_FEATURES.md,hist_ab/,ctrl_ab/,eval_ab_*.json}`。
- **outcome/value/ending/danger aux 蒸馏 4 臂**（p 1000 局 MIAI 标注含 64-bin value、32-class ending/动作、37×3×7 danger，716,808 决策；init v4 final，6000 步，902 train/98 val）：旧 val policy CE：ctrl .60591、w001 .60613、w005 .60655、w02 .61026（v4 .59837；ctrl 变差源于只在 p 1000 局上续训）。outcome 头明显学到（value KL .246/.183/.118，ending KL .277/.256/.221，danger KL .034/.026/.023；对照 teacher_H 2.477/2.323/0.035、uniform 4.16/3.47/1.95），但 **policy 无增益**（vs ctrl +0.0002~+0.0044 CE）→ “离线可学、实战未证”，不扩 12k、不跑对决。`build/distill_miai_aux/`（eval_arms.json、label_gpu_aux.py、train_aux.py、eval_aux.py）。
- **离线 CQL pilot**（3000 局强对手日志，init v4 final，12k 步，lr 1e-5，td .2 / cql .3 / anchor .5，reward points）：旧 val CE .69603 / acc 77.36%（v4 .59837 / 81.58%）；对 Mortal 200 局 avg_rank **2.825±.077**（Mortal 2.392±.045，差 +.433，t=2.87）→ 显著更差，CQL/RL 路线关闭。`build/rl_offline_v4/`。
- **结论**：数据（v1→v4 每 1000 局约 −0.004 CE）、容量、历史特征、outcome aux 均无法再带来可观 policy 提升，离线 val 与线上 rank 脱钩 → 当前 9.46M 蒸馏学生已见顶；后续若再投入需换路线（MIAI 原生引擎/搜索接入 live，由 `miai-live` 并行验证）。本轮除本文件外无 tracked 改动，产物都在 `build/`。