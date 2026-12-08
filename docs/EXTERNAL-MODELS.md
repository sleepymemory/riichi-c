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
