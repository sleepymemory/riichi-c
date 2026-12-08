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
