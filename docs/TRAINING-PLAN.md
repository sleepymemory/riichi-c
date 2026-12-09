# 训练计划（RL 微调）

> 基线：`student_v4.onnx`，1v3 对 v3 教师 **avg_rank 2.545**（200 局，SE≈0.08），教师自对弈 2.500。
> 目标：先到 **2.40–2.45**（与教师统计上打平），再靠自对弈继续压到 2.3x。

## 1. 一轮训练的定义

`bash train/rl/run_round.sh <round> [games] [steps]` 四个阶段：

| 阶段 | 内容 | 默认参数 | 耗时（RTX 4080） |
|---|---|---|---|
| 1 生成 | 当前模型自对弈 | 4096 局 / 128 并发 / T=1.0 | 12–15 min |
| 2 训练 | 离线 CQL | 12k 步 / batch 256 | 35–45 min |
| 3 导出 | ONNX | — | <1 min |
| 4 评测 | 1v3 200 局 | 对 `mortal_v3.pth` | 10–15 min |

**一轮 ≈ 1–1.2 小时**。第一轮不要加 `EXTRA_LOGS`，先看纯本轮数据的表现；第二轮起建议
`EXTRA_LOGS=build/rl_logs/iter1` 并进来，稳定分布。

## 2. 保存与 batch

- **保存间隔：2000 步**（≈8–10 分钟一个检查点；9.44M 参数 fp32 ≈ 38MB/个）。
  保留最近 3 个 + `last.pt` + `final.pt`，旧检查点自动删，单轮磁盘 <200MB。
- **batch：默认 256**。显存实测约 1.3GB/192，256/512 都很宽松；只有出现
  “GPU 利用率 <60% 且样本/s <1500” 才升到 512（`BATCH=512`），否则没必要——
  瓶颈通常在 dataloader/环境，不在显存。
- **CQL 权重：1.0** 起步；如果 `[val]` 的 `cql` 项长期 >2 而 td 不降，降到 0.3。
- **学习率：3e-4 余弦到 10%**（沿用蒸馏配置）；RL 阶段如果 loss 剧烈震荡，改 1e-4。

## 3. 监控：三层

1. **每 1000 步（离线）**：`runs/<run>/metrics.jsonl` 里的 `event:"val"`，
   看 `loss/td/cql/aux`。这里只判断“有没有发散/过拟合”，不代表棋力。
2. **每 2000 步（保存时）**：`runs/<run>/saves.md` 追加一行
   （time/step/loss/td/cql/aux/lr/样本/检查点），人眼扫一眼即可。
3. **每轮结束（1v3 200 局）**：`runs/<run>/card.md` 与仓库里的
   `train/TRAINING-LOG.md`，记录 `avg_rank/avg_pt`。

判读规则（很重要）：

- 200 局 1v3 的 SE ≈ 0.08；**差 0.05 以内当噪声**，别为一次波动改参数。
- 要确认 0.05 的提升，至少 400 局；要确认 0.02，得 2000 局以上。
- `td` 下降但 1v3 不变 = 在拟合旧策略，不是变强；优先看 1v3。

## 4. 调参阶梯（按顺序，不要一次改多个）

| 轮次 | 目的 | 改动 |
|---|---|---|
| rl1 | 基线 | 全默认，12k 步 |
| rl2 | 数据 | `EXTRA_LOGS=iter1`，12k 步 |
| rl3 | 探索 | `TEMPERATURE=1.3`（生成更多样），12k 步 |
| rl4 | 稳定性 | lr 1e-4 + `BATCH=512` |
| rl5 | CQL | `--cql-weight 0.3`（手工改脚本） |

每轮只改一个变量；结果记进 `TRAINING-LOG.md`。连续两轮 1v3 不升，先扩生成量
（4096→8192 局）再谈调参。

## 5. “子项目管控”的建议

**不建议**为训练单独开仓库或 git submodule——检查点和日志不该进 git，模型代码和
C 引擎又必须同版本，拆开只会制造版本错配。推荐：

- 训练代码留在本仓库 `train/`；`runs/`、`build/` 全部 `.gitignore`。
- 每次“代码/参数变更”一次 commit；`runs/<name>/config.json` 自动记录
  `git` 短 SHA 和 `git_dirty`，能追到是哪版代码跑出来的。
- `train/TRAINING-LOG.md` 随仓库提交，作为跨轮次的成绩单。
- run 命名：`rl1`、`rl2`…；同一轮试参数用 `RUN_NAME=rl2b`，**不要覆盖旧 run**。
- 需要长期保存的检查点，手动拷到 `build/keep/` 或网盘，不要塞 git。

## 6. 明早开机命令

```bash
cd ~/dsh_Workspace/projects/game/mortal-c
bash train/rl/run_round.sh 1 4096 12000
```

中途看：

```bash
tail -f runs/rl1/train.log          # 训练进度
tail -f runs/rl1/saves.md           # 每次保存的指标
cat runs/rl1/metrics.jsonl | tail   # 机器可读
```

跑完后把 `runs/rl1/card.md` 发我，或直接说“继续”，我按结果决定下一轮。

## 7. 回退

- 基线始终保留：`build/models/student_v4.onnx`（2.545）。
- 若 rl1 的 1v3 > 2.60（明显变差）：回退到 `student_v4`，检查
  `--temperature` 是否过高、CQL 权重是否过大。
- 检查点都在 `build/rl_run1/step-*.pt`，随时可 `--init` 回去。

## 后续路线（2026-12-08 更新）

离线 RL 在当前数据量级（每轮 ~230 万样本）已经证伪：任何足够强的 TD 权重都会把策略
带坏，加强 anchor 只能拉回基线。详见 `train/TRAINING-LOG.md` 的「RL 阶段结论」。

按投入产出排序的候选方向：

1. **推理期搜索（1-ply lookahead）**：用价值网络对候选动作做一层展开，直接提升强度，
   不依赖 RL 数据量。工程量大，但收益最确定。
2. **特权信息蒸馏**：训练时让教师/学生看到对手手牌（oracle 观测），再蒸馏回正常观测。
   需要 C 引擎补 oracle 观测编码，约 1–2 天。
3. **教师集成蒸馏**：把 20240308 mortal_min（2.450）、best_min、S42、298k 的 q 做集成，
   再蒸馏到 9.4M 学生。预期 +0.03～0.08，但 v4 观测编码约 1.6 ms/样本，
   20k 局的数据 pipeline 需要数小时，收益有限。
4. **大规模 RL**：100× 以上数据（数十小时生成 + 训练），且仍不保证超过教师；
   只有在换更强算力后才值得。

## 性能优化 backlog（训练 9.44M 之前必须做，2026-12-09 实测）

当前 BC（6.72M / bs256 / 12 workers / v3 obs）实测：

| 项 | 数值 |
|---|---|
| 实际训练吞吐 | **~11k samples/s** |
| 纯 GPU 单步（空卡） | 14.9 ms → **17.2k samples/s** |
| 纯 GPU 单步（与训练共享卡） | 25.5 ms → 10k samples/s |
| 数据管线稳态 | **~16k samples/s**（6 和 12 workers 几乎同速 → CPU 饱和） |
| 单局数据成本 | 13.7 ms：`read_events` 1.7 + 4 家 `update` 4.3 + `encode_obs` 7.7 |
| 每样本 obs | 127 KB（float32 934×34），11k/s 时 IPC ≈ 1.4 GB/s |

结论：JSON 解析只占数据侧 44%，`encode_obs` 才是数据侧大头；但数据侧和 GPU 侧速度接近，
实际 11k 是两边叠加，不是单一瓶颈。batch 128→1024 吞吐基本平，加 worker 6→12 也不涨。

优化项（按预期收益排序，9.44M 前一次性加上）：

1. **`torch.compile(mode="reduce-overhead")`**：旧模型族实测 +50%；
   注意 checkpoint 要剥 `_orig_mod.` 前缀，DataLoader 需要 `drop_last=True`。
2. **obs 以 bf16 传给 DataLoader**：IPC 1.4 → 0.7 GB/s，GPU 侧再 cast。
3. **`nn.MultiheadAttention` → `F.scaled_dot_product_attention`**：34 token 的小 attention 用融合 kernel。
4. **`torch.profiler` 定位 kernel 热点**：确认是 launch 开销还是访存，再决定是否融合线性层。
5. 目标：9.44M 上 ≥20k samples/s；若达不到，先测 pure GPU 上限再回头调数据侧。

## 训练稳定性（2026-12-09 事故记录）

- 05:35 启动的 6.72M BC run 在 step 220k 后发散：lr 1.79e-4，loss 0.76 → 5.9，acc 79% → 67%。
- 数据侧已排除：随机 400 局 / 257,425 样本扫描 obs，`max_abs=1.0`，无 nan/inf。
- 处置：回滚到 step 157,725 checkpoint（`build/bc_train/good-backup.pt`）；lr 2e-4 → 1.2e-4；
  `train/bc.py` 增加 `gn>100 跳过该步` 的发散保护，resume 时恢复 `samples` 计数。
- 新 run 07:06 起，`--total-steps 1,150,000`（约 0.98 epoch），预计 13:25 结束。
- 若 200k–230k 同一区间再次抬头：先降到 lr 8e-5，仍不稳则关闭 bf16 autocast 用 fp32。

### 2026-12-09 第二次发散（07:28）与 A 方案

- 07:06 从 157,725 续训、lr 1.2e-4，step 211.5k 起 loss 0.77→2.0、acc 79%→73%、gn 5–6，07:28 手动止损。
- 数据侧复查：发散区间（1,560 文件 / 102 万样本）逐样本 CE，mean 0.537、p99 4.16、无 NaN、无脏标签 → 判为优化不稳定，不是坏数据。
- 处置（A 方案，07:42 生效）：
  - 回滚 `build/bc_train/last.pt`（step 157,725）；
  - lr 8e-5、aux 权重 0.1；
  - `gn > 8` 跳过该步；连续 3 步 loss > 1.5 则 `lr_scale ×= 0.5`（下限 0.05，写进 state/ckpt，resume 恢复）；
  - `--compile`（reduce-overhead）+ `drop_last=True`。
- 实测吞吐 14.5k samples/s（原 11k，+31%）；resume 后 loss 0.63、gn 0.8。
- 重启脚本：`bash scripts/bc_start.sh`（会自动查重、resume last.pt；可加 `--lr 4e-5` 等额外参数）。

### 2026-12-09 08:30 第三次发散与 label smoothing 事故

- lr 4e-5 那轮平稳穿过 211k/217k，但在 **254k** 又抬头（loss 0.65→1.5，acc 79%→72%，gn 4.5），说明不是单一数据段，更像“loss 压到 0.62 后对噪声标签过度自信”。
- 处置：kill 保住 last.pt=157,725；改用 lr 3e-5 + label smoothing 0.05 + snapshot 5 分钟。
- **踩坑**：`F.cross_entropy(..., label_smoothing=0.05)` 把平滑质量也分给被 `masked_fill(-1e9)` 的非法动作，单样本损失约 1e6，第一步 loss=2.04e7，触发连续降温。
  修复：改为手动 CE，均匀项只在 `mask=True` 的列上求和（`uni = logp.masked_fill(~mask,0).sum(-1)/n_valid`）。
- bc_test 验证：loss 0.80、acc 80%、gn 0.55、14.9k samples/s。

### 当前稳定配方（2026-12-09 08:39 起）

- `lr 3e-5` + **masked label smoothing 0.05** + gn-skip 5 + lr 冷却 + `snapshot-min 5` + bf16/compile
- 已平稳穿过 215k / 229k / 254k 三个历史发散点；step 262k 时 loss 0.793、gn 0.66、skipped 0、cooled 0
- val（10,240 样本，无 smoothing 口径）：step 157,725 → 78.69%/0.6499；259,914 → 80.03%/0.6418；**343,754 → 80.39%/0.6386**
- 评估命令：`python3 scripts/eval_bc.py --ckpt build/bc_train/last.pt`

- 2026-12-09 09:48：BC step 350k，500 局 1v3 vs v3 老师 **avg_rank 2.502 / avg_pt -1.4**（rankings [129,123,116,132]），与 100 局的 2.510 一致；对照老师 2.500、蒸馏学生 2.545。

- 2026-12-09 10:47：BC step 552k（cycle-0000），500 局 **2.544 / -4.7**（[123,122,115,140]）；对比 350k 的 2.502。val 80.59% 仍在小涨，但 1v3 已进入 2.50–2.55 平台。

## 下一轮候选改进（2026-12-09 调研，待本轮结束评审）

详见 `docs/AI-LANDSCAPE.md`（Suphx/NAGA/Tjong/复现论文/Mahjax 等）。候选队列：

- **P0 难例/置信度加权**：按 teacher-student KL 或 entropy 给 BC 样本加权；成本 <1 天，预期 +0.5–1.5pp 一致率。
- **P0 层级动作头**：先动作类型、再具体牌；成本 2–3 天，预期改善吃碰杠决策 +1–2pp。
- **P1 oracle guiding**：训练期 auxiliary（区别于 E5 的推理期外挂）；3–5 天，先小规模消融。
- **P1 fan-backward 奖励**：仅 RL 阶段；1–2 周。
- **P2 GPU 向量化环境**：Mahjax 思路，先做吞吐 spike。
- **P2 9M Transformer 全量训练**：等上面 gate 结果再决定。

**Gate**：同一对手 500 局，顺位改善 ≥0.06（约 1σ）且 held-out 一致率不降，才进入下一轮全量训练。
