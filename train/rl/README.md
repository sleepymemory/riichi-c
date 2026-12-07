# train/rl —— 在 C 引擎上做自对弈 RL（离线 CQL 起步）

目标：不依赖 Python 的 `libriichi` 绑定做采样，用 `build/librp.so` 的
**向量化 session** 跑 N 局锁步自对弈；GPU 只负责策略前向。

```
   C:  rp_session_poll()  ──►  一批 (obs, mask, 可行动座位)
                                   │  torch: q = Q(obs)
                                   ▼
   C:  rp_session_commit(actions)  ──►  推进；日志落盘 .json.gz
```

## 文件

| 文件 | 作用 |
|---|---|
| `bind.py` | `librp.so` 的 ctypes 绑定（`Session` / `Decision` / `Action`）；`python3 -m train.rl.bind` 可跑 2 局自检 |
| `vec_env.py` | 在 Session 上包一层 numpy 批量：`poll()` 返回 `Batch`，`commit(actions, kan_tiles)` |
| `policy.py` | 加载蒸馏检查点、带掩码采样/贪心、杠视角选牌 |
| `gen.py` | 用当前策略自对弈生成 mjai 日志（供训练/评测） |
| `data_rl.py` | 回放日志出 (obs, mask, action, reward, rank)；`--probe` 统计样本速度/动作分布 |
| `train_rl.py` | 离线 CQL：`smooth_l1(q(s,a), reward) + β·(logsumexp(q)−q(s,a)) + 0.05·CE(rank)` |

## 前置

```bash
cd /home/process/dsh_Workspace/projects/game/mortal-c
make -j8 && make tools           # 需要 build/librp.so
python3 -m train.rl.bind          # 自检：几秒内应打印 rounds/results
```

## 冒烟（已实测）

```bash
# 4 局，约 4 秒（4 并发）
python3 -m train.rl.gen --model build/distill_big5/final.pt \
    --out build/rl_logs/smoke --games 4 --n-games 4

# 回放
python3 -m train.rl.data_rl --logs build/rl_logs/smoke --version 3 --games 4

# 20 步训练（约 20 秒）
python3 -m train.rl.train_rl --logs build/rl_logs/smoke \
    --init build/distill_big5/final.pt --out build/rl_smoke \
    --smoke --batch 64 --workers 0
```

## 明早一键

```bash
bash train/rl/run_round.sh 1        # 4096 局 + 12k 步，产出 build/rl_run1/final.pt
```

脚本内容见 `run_round.sh`：先 `gen`（128 并发，约 1.5–2 小时视磁盘而定），
再 `train_rl`（约 40–60 分钟），最后打印日志路径。

## reward / 数据口径

- `reward = 本局点数增减 / 1000`（来自 hora/ryukyoku 的 `deltas`），同一 kyoku
  内所有决策共享该 kyoku 的最终增减（Monte-Carlo 回报，不做 TD 自举）。
- `rank` 用累计得分稳定排序得出，供 aux head 学习。
- 只有**事件 actor** 的决策被采样；日志里没有“pass”事件，所以 pass 不参与训练，
  推理时仍由 mask 的 45 位保留。
- 杠（ankan/kakan）统一记为动作 42，不训练“杠哪张”；C 侧 `rp_action_to_event`
  在没给 `kan_tile` 时退回候选第一张。

## 已知边界

1. 这是**离线** CQL：数据由当前策略生成一次，训练中不更新数据。第二轮起会做
   DAgger 式迭代（`gen` → `train_rl` → `gen`），或改成半在线（buffer 混新数据）。
2. 9.44M 模型 + batch 256 在 4080 上显存约 4–6GB，GPU 不是瓶颈；瓶颈在
   ctypes 回放（单进程约 1k 样本/s，6 workers 约 6k 样本/s）和日志 IO。
3. 生成吞吐（实测 4 并发 0.94 局/s；128 并发会更高）受 GPU 每次 poll 的小
   batch 影响；改成“一次前向吞多轮”可再快，但会抬高实现复杂度。
4. 许可：训练数据的来源（社区权重）与上游 AGPL 的关系需自行确认。
