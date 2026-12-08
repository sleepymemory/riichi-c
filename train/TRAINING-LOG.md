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
