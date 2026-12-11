# 蒸馏训练（实验）

把 Mortal 的 Q 网络蒸馏到一个 3–10M 参数的 Transformer，用于验证“小模型 + C 环境”的可行性。
当前是**纯行为蒸馏 + DAgger**（离线、教师标注），还没有接 CQL / 自对弈微调。

## 1. 结构

```
C selfplay (tools/selfplay)  ──►  mjai .json.gz  (12KB/局, gzip -1)
                                      │
                     train/data.py    │  流式回放，ctypes 调 librp.so
                                      ▼
                     obs [B,34,1012] / mask [B,46] / seat / rank
                                      │
              teacher (torch, GPU) ───┤  Brain(v3, 192×40) + DQN → q_teacher
                                      ▼
              student (TransformerQ) ── q_student
                   loss = Huber(q_s/5, q_t/5) + 0.3·CE + 0.3·KL + 0.05·CE(aux)
```

- 教师：`build/models/mortal_v3.pth`（社区流出的 v3 检查点，10.74M + 0.54M 参数，
  obs 934×34，107k 训练步）。实测过另外两个：S42（v4，1.1M 局）对它是 2.520，
  v4 582k 步权重是 2.610 —— 都不比它强，所以继续用它。
- 学生：`train/model.py::TransformerQ`。obs `[B,H,34]` → transpose 成 `[B,34,H]`
  → `Linear(H,d) + LayerNorm + pos_emb(34)` → N×pre-LN Block
  （heads=4，ff=4d，GELU，LayerScale=1e-4）→ `concat(mean,max) → Linear(2d,256)`
  → dueling `V(1)/A(46)` + `aux_rank(4)`。
  - d=192,L=6,ff=768：2.97M（第一版）
  - d=256,L=8,ff=1024：6.72M（student_v1/v2）
  - d=288,L=9,ff=1152：**9.44M（当前最好，student_v3/v4）**
- 标签只取“轮到该玩家且有合法动作”的状态（`last_cans.can_act()`）。

## 2. 数据

| 目录 | 来源 | 局数 | 说明 |
|---|---|---|---|
| `build/teacher_logs` | C selfplay + script 策略 | 20,025 | 分布偏“见牌就鸣”，但覆盖广、生成快（~130 局/s） |
| `build/student_logs` | C selfplay + student_v3a | 240 | 第一轮 DAgger 状态 |
| `build/teacher_self` | C selfplay + 教师 ONNX | 239 | 教师自己的状态分布 |
| `build/dagger4` | C selfplay + student_v1 | 840 | 第二轮 DAgger（已按 1x 混入） |
| `build/dagger5` | C selfplay + student_big3 | 1,000 | 第三轮 DAgger（2x 混入） |
| `build/dagger6` | C selfplay + student_v3 | 1,000 | 第四轮 DAgger（2x 混入） |
| `build/mix_v4` | 上述合并 | 25,465 | 最终训练集（约 14M 样本） |

每局约 560 个决策样本。20k 局 ≈ 11.3M 样本；9.44M 学生在 RTX 4080、
batch 192、fp32 教师 + bf16 下约 5.4–5.7k 样本/s，一个 epoch 约 35 分钟。

## 3. 命令

```bash
# 生成日志（script 策略，8 进程）
for k in 0 1 2 3 4 5 6 7; do
  ./build/selfplay --nonce $((k*1000)) --key 1 --games 2500 --policy script \
    --obs-version 3 --out "build/teacher_logs/s_$k_{nonce}.json.gz" --gzip-level 1 &
done; wait

# 生成 DAgger 状态（用当前学生，10 进程）
for k in $(seq 0 9); do
  ./build/selfplay --nonce $((6000+k*200)) --key 0 --games 100 --policy onnx \
    --model build/models/student_v3.onnx --obs-version 3 \
    --out "build/dagger6/i${k}_{nonce}.json.gz" --gzip-level 1 &
done; wait

# 训练（--resume 可续，注意 max-steps 要设得比旧 checkpoint 的步数大）
python3 -m train.distill --logs build/mix_v4 --teacher build/models/mortal_v3.pth \
  --version 3 --epochs 2 --batch 192 --workers 8 --max-steps 105000 \
  --resume build/distill_big4/final.pt \
  --d 288 --layers 9 --heads 4 --ff 1152 --out build/distill_big5

# 评估：与教师 top-1 一致率 / 按动作类别拆分
python3 -m train.eval_ckpt --ckpt build/distill_big5/final.pt \
  --logs build/mix_v4 --teacher build/models/mortal_v3.pth --games 64 --by-action

# 导出 ONNX（单输入 obs、单输出 q_values，C 侧 argmax_masked 过滤）
python3 -m train.export_onnx --ckpt build/distill_big5/final.pt \
  --out build/models/student_v4.onnx

# 1v3 实战：学生（ONNX/CPU） vs 教师（torch/CUDA）
python3 -m train.play_vs --student build/models/student_v4.onnx \
  --teacher build/models/mortal_v3.pth --version 3 --games 200 \
  --log-dir build/vs_v4_final
```

## 4. 结果（2026-12-07）

| 学生 | 参数 | 训练步 | 与教师 top-1 一致率 | 1v3 avg_rank | avg_pt |
|---|---|---|---|---|---|
| v3a | 2.97M | 13k | 82.7%（script 状态） | 3.100 | −46.8 |
| v3b | 2.97M | 26k | 74.0%（学生状态） | 3.050 | −42.0 |
| big | 6.72M | 22k | 77.1%（教师状态） | 2.983 | −35.2 |
| student_v1 | 6.72M | 60k | 82.4%（教师状态） | 2.815 | −24.5 |
| student_v2 | 6.72M | 90k | 86.3% | 2.775 | −17.8 |
| big3 | 9.44M | 60k | 87.3% | 2.740 | −17.6 |
| student_v3 | 9.44M | 85k | 89.1% | 2.575 | −6.5 |
| **student_v4** | **9.44M** | **105k** | **89.8%** | **2.545** | **−2.9** |

参照：**教师 ONNX vs 教师 pth = 2.500**（100 局，名次分布 25/25/25/25，说明
1v3 评测没有座位偏差）；200 局 avg_rank 的标准误约 0.08。student_v4 已经
只比教师低 0.045 个名次，基本在同一水平线上。

student_v4 的按动作留出一致率（64 局 / 40,867 样本，总体 90.3%）：

| 类别 | 样本 | 一致率 |
|---|---|---|
| 弃牌 | 31,659 | 88.8% |
| 立直 | 446 | 91.9% |
| 吃 | 459 | 75.4% |
| 碰 | 681 | 90.9% |
| 杠 | 40 | 60.0% |
| 和牌 | 535 | 100% |
| pass | 7,034 | 97.2% |

吃/杠从第一版的 44.7%/46.7% 提升到 75.4%/60.0%，主要来自 DAgger 数据。

## 5. 已知问题 / 下一步

1. **已做**：四轮数据（script 20k + DAgger 3k 学生状态）+ 容量 6.72M→9.44M
   + 105k 步，1v3 从 3.100 到 2.545。每轮 DAgger 的收益明显大于单纯加容量。
2. **kan_select 未建模**：C 侧在可暗杠/加杠时会用 `at_kan_select=True` 再编码
   一份观测（动作 0..33 选杠牌），但蒸馏数据只采了普通视角，学生没见过这批
   分布。杠一致率 60% 低的直接原因。修法：replay 时对 `can_ankan/can_kakan`
   的状态额外采一条 `encode_obs(version, True)` 样本，教师给 q，掩码用杠视角。
3. **DAgger 还可以继续**：每轮 1000 局 + 20k 步约 25 分钟，边际收益在变小
   （0.03–0.17/轮），但还没到零。
4. **v4 教师不划算**：实测更强的社区权重不存在（S42 ≈ 打平，v4 582k 更弱），
   换 v4 只会增加观测维度和数据重生成成本。
5. **RL 阶段**：蒸馏已基本贴上教师（2.545 vs 2.500）。要超过教师只能靠
   CQL / 1v3 league 微调，奖励用 GRP 势函数（`hhim8826` 的 `grp.onnx` 或
   自己训练）。按算力估算，1B 决策的 CQL 在 4080 上约 2–3 天。
6. **吃/杠类别加权**：可以给 CE 做类别加权，或独立训一个“是否鸣牌”头。

## 6. 许可提醒

教师权重来自社区（`hhim8826/mortal3-b40c192` 等），上游 Mortal 是 AGPL-3.0；
自用没问题，对外分发/商用前需要确认权重来源与许可。


## RL（自对弈微调）

见 [`train/rl/README.md`](rl/README.md)：`bind.py`（ctypes session）→ `gen.py`（自对弈日志）
→ `data_rl.py`（reward/rank 样本）→ `train_rl.py`（离线 CQL）→ `run_round.sh`（一键）。
冒烟已通过；正式第一轮：

```bash
bash train/rl/run_round.sh 1 4096 12000
```

## 从零训练（2026-12-10/11 定稿）

不使用 Mortal 教师，只用 37.5 万局天凤凤凰人类牌谱（2024–2026）做行为克隆：

```bash
# 数据：build/houou_logs + build/houou_index.txt（转换脚本 scripts/convert_houou.sh）
python3 -m train.bc \
  --index build/houou_index.txt --out build/arm_weighted --games 375509 \
  --version 3 --d 288 --layers 9 --heads 4 --ff 1152 --batch 128 \
  --lr 1e-4 --min-lr 5e-5 --total-steps 2200000 --stop-step 2200000 \
  --warmup 0 --label-smoothing 0.05 --gn-skip 5 --cool-loss 2.5 \
  --rank-weights 1,0.7,0.35,0.15 --resume build/bc_9m/last.pt --compile
```

| 配置 | 1v3 avg rank（4000 局） |
|---|---|
| 裸 CE | 2.5285 |
| + 名次权重（1/.7/.35/.15） | **2.5002 / 2.5038**（两套种子） |
| + 只学第一名 | 2.5003 |
| + point_beta5 | 2.5078 |
| + 组合 / + 60 万步 | 2.5250 / 2.5170（无增益） |

结论：**名次加权是唯一可复现的改进（-0.026），与老师（理论 2.5）同档**；组合与长训不叠加。
完整实验记录见 `docs/EXPERIMENTS.md` E10 节，结论表见 `build/arms_report.md`。
