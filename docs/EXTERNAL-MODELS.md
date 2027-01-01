# 外部麻将模型调研与同台测试（2026-12-08）

> 目的：回答“除了 Mortal 家族，还有没有能直接拿来对局的模型？”
> 结论先说：**有，但绝大多数要么不公开权重、要么是另一套状态/观测格式。**
> 本轮把其中唯一“权重公开 + 规则引擎公开 + 能跑”的 **riichippo 2025** 接进了
> riichienv，并用我们的 C 环境做桥，和我们自己的学生模型同台打了 20 局。

## 1. 清单（截至 2026-12-08）

| 项目 | 年份 | 技术栈 | 权重 | 能否直接对局 | 备注 |
|---|---|---|---|---|---|
| Mortal（原版） | 2022–2023 | PyTorch + libriichi | 作者未发布正式权重；社区有 20240308 / S42 / 582500 等 | 是（本仓库已支持） | 我们蒸馏的老师 |
| Mortal-S42 | 2024 | PyTorch/ONNX | 社区转存（43.7MB） | 是 | 来源与许可存疑 |
| mortal-rl-run | 2026-12 | Mortal 续训（v4, 192×40） | `pilot/mortal.pth` 125MB | 是（本仓库已支持） | 2026 新权重，实测 2.600 |
| **riichippo** | 2025 | 自研 ResNet（74ch→82 动作）+ riichienv | `model_50.pth` 28.4MB（另有 2024 CQL/GRP） | **是（本轮接入）** | 有训练代码，但规则引擎是另一套 |
| TanyaoDojo / Mahjax | 2026 | JAX/Flax | 只公开较弱自研线（-4.66），主强模型不公开 | 否 | 格式是 JAX pickle |
| Kanachan | 2022 | PyTorch（Transformer） | 无公开权重 | 否 | 只公开训练框架 |
| RiichiLM | 2026-12 | Qwen3 风格 101M + SFT | base 1M/500K（390MB，CC-BY-NC） | 否 | 需 Python 3.14/CUDA13/FA；RL 权重未发布 |
| Epsilon-Prism | 2026-11 | Java 21 + DJL | 权重 MIT（`weights.bin` 7.7MB） | 未接 | 二进制 DJL 格式，需移植特征编码 |
| Hydra | 2026-12 | C++23 + CUDA | 明确不发布 | 否 | MahJax 对齐 |
| Suphx / NAGA | — | 闭源 | 无 | 否 | — |

## 2. riichippo 2025 接入

- 环境：`RiichiEnv` 0.4.11（Rust 规则引擎，wheel 直接装 `~/.venvs/riichienv`）。
- 模型：`ActorCriticNetwork(in=74, actions=82, conv=192, blocks=16, fc=512)`，权重 `zangjiucheng/riichippo` 2025 `model_50.pth`，**missing=0 unexpected=0**。
- 观测：`obs.encode()` → `(74,34) float32`；动作：`obs.legal_actions()` / `obs.find_action(idx)`（82 维）。

## 3. 跨引擎桥（`tools/riichienv_ours.py`）

把我们的 C `rp_ps` 当作 riichienv 的一个座位：

1. 每步把 `env.mjai_log` 新增的事件逐条喂给 `rp_ps`（和 libriichi `PlayerState` 同语义）；
2. 轮到自己时 `encode_obs()` → ONNX 打分 → mask 内 argmax（46 动作）；
3. 46 动作翻译成 mjai 事件（含赤五、吃/碰/杠的 consumed），再 `obs.select_action_from_mjai()` 换成 riichienv `Action`；
4. 统计 `unmatched`/`mask_bad` 作为桥接正确性信号。

实测 1 局：`unmatched=0, mask_bad=0`（即我们的动作 100% 能被 riichienv 接受）。

用法：

```bash
export MORTAL_C_SO=build/librp.so
~/.venvs/riichienv/bin/python tools/riichienv_ours.py \
  --model build/models/student_v4.onnx --version 3 \
  --games 20 --opp riichippo --opp-model build/models/riichippo_2025.pth \
  --out build/rh_vs_riichippo_s0
```

## 4. 结果（贪心策略，同一种子，CPU）

| 对局 | 局数 | 平均顺位 | 平均点数 |
|---|---|---|---|
| 我们 vs 3×riichippo 2025（座位 0） | 20 | **1.30**（19 个一位） | **42,930**（+17,930） |
| 我们 vs 3×随机（座位 0） | 20 | 1.00 | 72,540 |
| riichippo 2025 vs 3×随机 | 20 | 1.00 | 56,725 |
| riichippo 2025 vs 3×随机（早前 3 局） | 3 | 1.00 | 64,467 |

结论：在我们搭的这个“随机对手”尺子上两家都能全胜（天花板效应），
但**直接对打时我们的学生模型明显更强**（20 局 19 个一位，平均 +1.8 万点）。
注意 riichippo 是 74 通道单网络 + 贪心，2025 版本未必是其最新/最强配置；
20 局样本也偏小，只作为“能不能打、谁更强”的方向性结论。

## 5. 没接的部分

- **Epsilon-Prism**：DJL 二进制权重 + Java 特征编码，要接得重写 74/136 特征管线，本轮只验证了权重文件结构。
- **RiichiLM**：Python 3.14 + CUDA 13 + FlashAttention，环境成本高；权重是 SFT base，不是对局级策略。
- **TanyaoDojo/Mahjax**：公开的是较弱自研线，且 JAX 格式。
- **Hydra/Kanachan/Suphx/NAGA**：无公开权重。

## 5. 500 局正式对比（2026-12-08）

统一口径：riichienv 半庄（东南战），英雄座位每局按 0→1→2→3 轮换，
3 个对手是**同一份权重的三份拷贝**，双方都贪心（mask 内 argmax），
每模型 **504 局**（8 进程 × 63 局，随机种子互不重叠）。

### 5.1 英雄 vs 3×riichippo-2025（model_50）

| 英雄模型 | 局数 | 平均顺位 | 平均点数 | 备注 |
|---|---|---|---|---|
| Mortal 582500（v4, 192×40） | 504 | **1.246** | **46,303** | 本轮最强 |
| Mortal 20240308 best_min（v4） | 504 | 1.258 | 45,469 | 2024 社区权重 |
| mortal-rl-run 2026（v4） | 504 | 1.276 | 44,640 | 2026 续训 |
| Mortal 20240308 mortal_min（v4） | 504 | 1.284 | 45,462 | |
| 我们的 student_v4（9.44M, d288×9, v3 观测） | 504 | 1.323 | 42,684 | 蒸馏学生 |

对照：学生 vs 3×完全随机 20 局 = 1.00 / 72,540（天花板）。

### 5.2 对手换成 riichippo 各变体（英雄固定为 student_v4）

顺位越低说明对手越强；表里是**我方**的 504 局成绩。

| 3×对手 | 我方平均顺位 | 我方平均点数 |
|---|---|---|
| riichippo 2024 CQL | **1.202** | 44,523 |
| riichippo 2025 CQL | 1.230 | 43,584 |
| riichippo 2025 model_50 | 1.323 | 42,684 |
| riichippo 2024 model_80 | 1.329 | 43,077 |
| riichippo 2025 SFT-2026-KLD | **1.518** | 39,045 |
| riichippo 2024 SFT-2025-KLD | 1.526 | 39,615 |

解读：
- riichippo 内部最强的是 `achieve/ppo_*_sft_*_kld`（把 PPO 模型蒸馏到新教师），
  明显强于 CQL 与 2024/2025 的普通 actor；CQL 反而最弱。
- 我们的学生（1.32）在这个尺子上介于 riichippo 普通 actor（1.32）与
  CQL（1.20–1.23）之间，但**比自己当英雄的 1.32 对照组**要更接近上限；
  真正的强敌是 `achieve` 系列（把我们的顺位压到 1.52）。

### 5.3 结论

1. **我们的蒸馏学生和 Mortal-20240308 是同一档**（1.32 vs 1.28），
   落后最强公开权重 582500 约 0.08 个顺位（≈1 个 SE 量级）。
2. **riichippo 全家都比我们弱**：最强的 achieve-SFT 也只能把三倍人数的
   我们压到 1.52，而我们把它们打到 1.20–1.33。
3. **不能在引擎外直接比较英雄行**：5.1 的对手是 3×riichippo-2025，
   5.2 的对手是不同变体；两表只能各自读。
4. 未测：Epsilon-Prism（Java/DJL 二进制 + libtorch 依赖，接入成本高）、
   RiichiLM（SFT 权重无 RL，且需要 Py3.14/CUDA13）、TanyaoDojo（无强权重）。

### 5.4 局限

- 双盲不成立：3 个对手共享同一份权重，行为高度相关；真实比赛的异质牌桌更难。
- 贪心、无搜索、无对手建模；只反映“策略网络本身的强度”。
- riichienv 的规则/立直/赤五与天凤一致，但累计役满/流局满贯等细节未逐条对拍。
- 504 局/格，平均顺位 SE ≈ 0.05；0.05 以内的差异不要当结论。

## 6. 教师竞技场上的 500 局复核

同一套 C/ONNX 学生与教师 v3（`mortal_v3.pth`）在上游 libriichi arena 里
1v3、每 seed 四座各一局：

| 模型 | 局数 | 平均顺位 | 平均打点 | 来源 |
|---|---|---|---|---|
| 教师 v3 自身 | — | 2.500 | 0 | 定义 |
| student_v4 | **500** | **2.611** | -7.5 | 本轮 |
| student_v4 | 200 | 2.577 | -6.5 | 早前 |
| Mortal 20240308 min | 200 | 2.450 | +6.5 | 早前 |
| 20240308 双模型集成 | 200 | 2.440 | +6.9 | 早前 |

结论：学生与教师相差 0.11 个顺位（500 局，SE≈0.05），即“学生已经基本追平自己的老师”；
20240308（比我们老师更强的权重）在 200 局上仍领先学生 ~0.13，和 5.1 的 0.04–0.08 同量级。
（500 局的 20240308 基线没有跑完：`py_vs_py` 多进程大批次会挂住，单进程 125 局可以跑，
但时间成本不值得；200 局数字足够支撑结论。）

## 7. 怎么复现

```bash
# riichippo 6 个变体 × 504 局（英雄固定为我们的学生）
bash scripts/run_riichippo_tournament.sh

# 跨家族 4 个 Mortal 权重 × 504 局（英雄换成它们）
bash scripts/run_cross_family.sh

# 汇总
python3 scripts/agg_tour.py            # riichippo 表
python3 scripts/agg_tour.py build/tour_cross   # 跨家族表
python3 scripts/agg_vs500.py           # 教师竞技场 500 局
```

## 8. MIAI（Mikiri v2613）：开源 RL 引擎（已接入，2027-01-01）

- **项目**：Miai Riichi，作者 nanomena —— 四麻/三麻立直麻将 AI，从零自对弈 RL 训练。
  推理引擎 [nanomena/mikiri](https://github.com/nanomena/mikiri)（v2613，C++，MIT），
  模型权重 `riichi-4p-2613.safetensors`（另有 H/C 等 bot 权重），网页/桌面查看器
  <https://riichi.miai.moe/>、[miai-riichi-viewer](https://github.com/nanomena/miai-riichi-viewer)。
- **许可**：引擎 MIT；模型权重为 **Miai Model License 1.0** —— 允许使用、复制、研究、
  修改、微调、蒸馏、商用；**分发权重或蒸馏/衍生权重**须：沿用本许可 1.0、附许可全文与版权、
  署名 "Miai Mahjong by nanomena" 并附 https://riichi.miai.moe/、注明修改及是否用蒸馏。
  私有使用无须公开，仅提供推理服务而不分发权重不算分发。普通对局/分析输出不是衍生模型。
- **本机部署**（gitignored，`build/miai/`）：GitHub release 的 Linux 二进制需要
  GLIBC ≥ 2.32，本机较旧 → 从源码编译得到 `build/miai/native/libmikiri_c.so`，
  复制 release 的 `bindings/python`（`py_mikiri`）和模型，`tools/riichienv_miai.py`
  用 ctypes 加载并逐事件 feed MJAI；模型/库路径可用 `MIAI_DIR` / `MIAI_LIB` / `MIAI_MODEL` 覆盖。
- **接入牌桌**：`tools/rh_table.py` 新增引擎规格 `x:<safetensors 路径>[:bot]`（bot 默认 B，
  可选 A/B/C/H）；每局新建 session（MIAI 会话按局状态），`sanitize_event()` 把非本人
  手牌/摸牌掩成 `?`，鸣牌 `consumed` 不掩（Mikiri 要求公开的鸣牌牌可见）。
- **结果**：1000 局（1 席 MIAI vs 3×学生 v4）MIAI 平均名次 **2.090** vs 学生 **2.637**，
  吃 1 率 42.1% vs 19.3%，详见 `docs/EXPERIMENTS.md` E11。
- **对当前 Mortal 教师**：500 局（1 席 MIAI vs 3× `m20240308_best_min`）MIAI 平均名次 **2.366**
  vs Mortal **2.545**（平均点数 26,787 vs 24,405，吃 1 率 31.6% vs 22.8%，SE(MIAI)=0.051），
  MIAI 仍更强；详见 `docs/EXPERIMENTS.md` E11.1。
- **复现**：
  `~/.venvs/riichienv/bin/python tools/rh_table.py --agents 'x:build/miai/riichi-4p-2613.safetensors:B,m:release/riichi_dagger_v4.onnx:v4,m:release/riichi_dagger_v4.onnx:v4,m:release/riichi_dagger_v4.onnx:v4' --games 1000 --out build/rh_miai`
