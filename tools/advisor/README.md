# 对局采集 / 纠错工具（骨架）

目标：用**截图 + 人工纠错**的方式，为 200 场真人对局建立「局面 → 人类动作 → 模型建议 → 结果」数据集，
并在此之上训练牌面识别网络（OCR/分类器）。全程只读屏、只写本地文件，不注入客户端、不点击、不碰网络。

## 两阶段工作流

**打牌时（零打断）**

```bash
# 在跑客户端的那台机器上，仓库根目录：
# 推荐：按窗口标题抓客户区（窗口移动/改大小会自动跟随）
python3 -m tools.advisor.capture --name 2026-12-11-a --window 对局
# 或者：直接指定牌桌区域
python3 -m tools.advisor.capture --name 2026-12-11-a --region 100,80,1600,1000
```

- 连续模式更省事：`--fps 2` 会每 0.5 秒抓一次，只在画面变化超过 `--diff` 时落帧；打完整局 `Ctrl-C` 结束。
- 每轮到你时按一次 `F8`（默认），只截一张图 + 写一个 json 侧车；不识别、不弹窗，延迟约几十毫秒。
- `F9` 结束。`--region` 是牌桌区域 `x,y,w,h`；`--window` 是窗口标题子串（Windows，取客户区）。
  先 `--once` 截一张，用系统看图工具确认区域对不对。
- `--window` 截的是屏幕上的窗口矩形：窗口被其他窗口盖住时会截到遮挡物，建议保持牌桌可见；
  最小化/后台抓取（WGC/PrintWindow）暂未实现。
- 没装 `pynput` 时退化为「终端回车截图」。

**一局打完后（批量纠错）**

```bash
python3 -m tools.advisor.review --session tools/advisor/data/2026-12-11-a
```

- 左侧看截图，右侧改字段；`S` 保存并下一张，`A` 上一张，空格跳过，`Esc` 退出。
- 手牌/牌河/副露都是文本：`1m 1m 5mr 3p`、`1m 2p* 3s!`（`*` 摸切，`!` 立直宣言牌）、
  `chi:1m2m3m; pon:5p5p5p`。
- 全部过完后打印/写入 `accuracy.json`：自动识别与人工标签的逐字段一致率、整帧全对率。
- `auto` 为空时是纯手填；如果这一局有对局牌谱，先跑下面的「牌谱预填」把 auto 填好，review 只改错的地方。

**牌谱自动预填（推荐，先跑这个）**

```bash
# 1) 获取这局牌谱 JSON（官方分享链接 → 原始 JSON；只走 9222 小号 Edge）：
#    /home/process/repo/Mortal/miniconda3/bin/python3 -u tools/advisor/fetch_paipu_edge.py --check
#    /home/process/repo/Mortal/miniconda3/bin/python3 -u tools/advisor/fetch_paipu_edge.py '<分享URL 或 UUID>'
#    校验：9222 监听进程带 --user-data-dir=C:\Users\Guoch\dsh_edge_prof，
#    且页面 localStorage.webgl_crash_user_v1 == "121709"；不读凭据、不用主号。
#    标签页：win_ws3.ps1 优先复用已打开的 game.maj-soul.com 标签页并导航到牌谱页
#    （没有才新建；同一 profile 已有大厅页时不要新开第二个游戏 tab，容易卡「登入中」）；
#    抓完只关闭新建的 tab，复用的标签页保持打开，不要误关大厅/最后一个 tab。
#    只在抓牌谱时启动小号 Edge，抓完立即关闭该 profile（不常驻）。
#    完整启动流程/账号约束见 skill `majsoul-session`
# 2) --me 是你自己的座位（0=东起，按牌谱里的绝对座位）
python3 -m tools.advisor.pipeline paipu.json --session tools/advisor/data/2026-12-11-a --me 2
# 看对齐结果没问题后写入 sidecar
python3 -m tools.advisor.pipeline paipu.json --session ... --me 2 --apply
```

- 不需要识别网络：手牌/牌河/副露/宝牌/点数全部从牌谱解析，只在 review 里核对截图与标签是否一致。
- 时间对齐：`head.start_time + passed` 与每帧 sidecar 的 `ts` 做高斯核匹配；逐局估偏移，局间暂停也能吸收。
  对不上时加 `--offset -12.5` 手动指定，或 `--start <unix>` 覆盖牌谱起始时间。
- `--apply` 只写没有 `label` 的帧，不覆盖人工结果；置信度低的帧不写，打印在 summary 里。
- 牌谱也能导出 mjai：`python3 -m tools.advisor.paipu mjai paipu.json --me 2 --out game.jsonl`。

**批量抓取某玩家最近对局（牌谱屋 + 9222 小号 Edge）**

```bash
# 1) 牌谱屋列出玩家最近 100 局 4 人对局（读页面 DOM，无需登录；只要求 9222 是小号 profile）
python3 -u tools/advisor/amae_player_games.py list --player 33336 --count 100
#    → tools/advisor/data/amae_player_<player>_<count>.json（manifest，权限 600）
# 2) 逐局抓原始牌谱 JSON（先 --limit 5 试水；已存在且 >2000 字节的自动跳过；
#    局间 sleep 2.5s，最多 3 次连续失败即中止；抓完关闭 9222 小号 Edge）
python3 -u tools/advisor/amae_player_games.py fetch --limit 5
python3 -u tools/advisor/amae_player_games.py fetch          # 全部（可重复执行续抓）
# 一步完成：list + fetch
python3 -u tools/advisor/amae_player_games.py all --player 33336 --count 100 --limit 5
```

- 牌谱屋 4 人模式 id：502（天/HB）、16（王座/Thr）、15（王座东）；该玩家未打过的模式页面会
  重定向到默认模式，`list_games` 按最终 URL 路径判断并跳过。只取 4 人对局，不抓 3 人。
- 抓取前脚本会跑 `check_account`：9222 必须是 `dsh_edge_prof` 小号（121709），主号直接拒绝。
  若页面停在登录页（错误码 109「登入已過期」），抓帧会是 0 帧；此时需要用户在小号 Edge 窗口
  **手动重新登录**后再跑 fetch，脚本不会代输账号密码。
- manifest/牌谱都在 `tools/advisor/data/`（gitignore）。manifest 字段：
  `uuid/href/room/rank/target/players/date/ts_ms/mode`，按时间倒序、uuid 去重。

## 牌谱解析器

`paipu.py`：对局 paipu JSON → 事件流 + 每个决策点（打牌/立直/吃碰杠/和牌）的 FrameState。
支持的记录：NewRound/DealTile/DiscardTile/ChiPengGang/AnGangAddGang/Hule/NoTile/LiuJu；
旧版 `records` 格式明确报错。`--me` 指定自己座位后，输出统一旋转成相对座位（0=自家）。

`align.py`：帧时间戳 ↔ 牌谱时间轴对齐（粗搜 ±1h 覆盖录播回放，逐局细搜吸收暂停）。
`pipeline.py`：把两者串起来，dry-run 先看匹配率/置信度，再 `--apply` 写 sidecar。

## 数据

```
tools/advisor/data/<会话名>/
├── meta.json            # 平台、区域、缩放
├── frames/f0001.png     # 原始截图
├── frames/f0001.json    # {frame, ts, auto, label, action}
└── accuracy.json
```

`label` 是人工校正后的状态（schema 见 `schema.py`）：场风/自风/局/本场/供托/点数/手牌/赤/
四家牌河（含摸切与立直宣言）/副露/宝牌指示/壁牌数。

## 下一步（识别器）

1. 用第一批纠错帧标定**布局**：每个牌位中心坐标（手牌、牌河、副露、宝牌），按分辨率/缩放参数化。
2. 从 `label` 自动裁出每张牌的小图 → 34 类（+赤）分类器；先拿现成模型（如 `krmin/mahjong_vision`）打底。
3. 识别器接入 `infer.py`：`recognize(png) -> dict`，review 只改错的部分，准确率自动统计。
4. 准确率稳定（≥95% 整帧）后，再做实时悬浮建议与「模型 vs 人类」分歧分析。

## 复盘 / 实时建议

- 网页复盘：`python3 tools/advisor/replay_web/app.py --port 8765`，打开 `http://localhost:8765`。
  报告由 mjai-reviewer（v1.5.10）生成，默认学生引擎为 `vendor/student_engine.sh`；失败时回退到
  `vendor/mortal_review.sh`（Mortal 引擎）。牌谱列表提供两个入口：
  `/report?uuid=<uuid>` 用学生模型，`/report?uuid=<uuid>&model=mortal` 用本地 Mortal 模型
  （`build/models/model_v4_20240308_best_min.pth`），两份报告分开缓存。
- 每日分析页：`/analysis.html`，数据由
  `PYTHONPATH=. python3 tools/advisor/replay_web/build_analysis.py --date YYYY-MM-DD`
  生成到 `tools/advisor/data/games/analysis_<yymmdd>.json`；对比需要旧 advice 快照目录
  `tools/advisor/data/games/prev_<yymmdd>/`，逐局并排显示旧/新编码建议、改对/改错例子和
  老师一致率（离线实验数据来自同目录的 `analysis_notes_<yymmdd>.json`）。
- 安装 mjai-reviewer 二进制（仓库不提交，需要 Rust/cargo）：

  ```bash
  bash tools/advisor/mr_setup.sh           # 已有二进制时只打印版本
  bash tools/advisor/mr_setup.sh --force   # 重新构建
  ```

  需要本地上游模型：`build/models/model_v4_20240308_best_min.pth`（Mortal 回退）与
  `build/models/grp8a.pth`（顺位概率），以及 `release/riichi_dagger_v4.onnx`（学生引擎）。
- Mortal 回退使用的 `MORTAL_SRC` 默认是 `$HOME/repo/Mortal/Mortal`，可用环境变量覆盖。
- Windows/WSL 路径可用 `WIN_USER` / `WIN_TEMP` / `WIN_TEMP_WSL` / `PS_EXE` / `WIN_REC_BASE` /
  `WIN_REC_CTL` 覆盖；`live.py` 目前是 CLI，实时状态与建议见 `--help`。
- 牌谱抓取经 9222 小号 Edge：`win_ws3.ps1`（抓 WebSocket 帧）与 `win_cdp.ps1`（页面检查）
  在 `tools/advisor/`；`fetch_paipu_edge.py` 会在 Windows `%TEMP%` 缺少或副本不同步时从仓库
  覆盖复制，也可用 `WS_PS1`/`CDP_PS1` 覆盖。`win_ws3.ps1` 优先复用已打开的
  `game.maj-soul.com` 标签页并用 `Page.navigate` 导航到牌谱页，只有不存在时才新建 tab；
  `fetch_paipu_edge.py` 只关闭新建的 tab，复用的标签页保持打开（不新开第二个游戏 tab，
  避免卡「登入中」，也不误关可能是唯一 tab 的大厅页）。Edge 必须带
  `--user-data-dir=C:\Users\Guoch\dsh_edge_prof`、`--remote-debugging-port=9222`，窗口可见/前台
  并带防遮挡/防节流 flags；**只在抓牌谱时按需启动，抓完立即关闭该 profile 的全部 Edge 进程，
  不常驻**。启动、录制/悬浮窗与关闭流程见 skill `majsoul-session`。

### 模型输入（训练 / 复盘 / 实时统一）

- 训练用 Mortal 的 `libriichi.state.PlayerState.encode_obs(4, False)`。复盘（`advice.py`）、
  学生引擎（`student_engine.py`）和实时悬浮窗（`live_watch.py`）现在都通过
  `tools/advisor/model_state.py` 回放同一套 libriichi 状态，不再使用 C 引擎的
  `bridge.encode_state` 作为正常路径；`suggest.suggest_state` 仅保留作旧接口兼容。
- `advice.py` 直接回放 `paipu.mjai`；`live_model.py` 把 OCR `Tracker` 的可见状态增量重建成
  mjai 事件再喂给 libriichi。开局从空桌开始；若中途接入但当前局无副露/立直/杠，会用可见牌河
  合成无鸣牌历史；已有副露/立直/杠的中途局面等下一局再初始化（避免给出 OOD 建议）；已初始化的模型之后遇到单帧坏事件会回滚保留，不再整局失步。
- 已知视觉限制：
  * 摸切/手切（`tsumogiri`/`is_tedashi`）：单帧 OCR 看不到对手的弃牌是否摸切。当前实时填法为：
    自家按 `last_self_tsumo` 判断真实摸切/手切；对手及吃/碰后的弃牌一律按手切
    （`tsumogiri=False`）填，libriichi 没有“未知”通道。因此对手牌河的 `tedashi` 特征和
    `last_tedashis` 可能与训练态有差异。
  * 对手立直宣言牌的时机也无法从单帧精确还原。
  * 这是当前特征依赖视觉不可见信息导致的限制；`LiveModel.warnings` 会标记中途合成开局。
- 实时识别到自家中途吃/碰时，OCR 有时先看到自家后续弃牌、两帧后才识别出副露；
  `LiveModel._take_call_events` 会把这段 self 摸牌/弃牌移到鸣牌之后（弃牌改判手切），
  避免手牌计数与训练态错位。
- 模型所需 libriichi 来自 Mortal 的 `target/release/libriichi.so`，可用 `MORTAL_SRC` 指定
  Mortal 仓库；找不到时会抛出 `LibriichiUnavailable`，实时建议会停留在等待/错误状态而不是
  悄悄退回旧编码器。
- `compare_live.py` 也改为使用 `advice.compute` 的 libriichi 建议；`embed_session.py`/`review.py` 中仍保留 C bridge 编码，
  仅用于历史标注/编码校验，不参与训练、复盘或实时推理。
- 单元测试：`python3 -m unittest tests.test_advisor_live_model tests.test_advisor_live_phase tests.test_advisor_live_watch tests.test_advisor_paipu tests.test_advisor_fetch_edge -v`
  （其中 libriichi 用例在缺少 Mortal 构建时跳过）。

### 对手摸切/手切被全部 mask 时的切牌变化（反事实实验）

实时拿不到对手的 `tsumogiri`。`tools/advisor/mask_experiment.py` 在 `build/selfplay`
实际生成的对局日志上，对同一真实决策态分别用 truth / 对手全手切 / 对手全摸切重新编码，
比较 `riichi_dagger_v4` 的 greedy 动作；不改变对局轨迹，只改喂给模型的观测。

```bash
# 生成对局（--nonce 不同批次不重号）
./build/selfplay --model release/riichi_dagger_v4.onnx --policy onnx \
  --obs-version 4 --nonce 20000 --key 0 --games 60 --out '/tmp/mask_games/{nonce}.json.gz' --gzip-level 1
# 统计（可多进程分片后合并；--threads 2 控制 ORT 线程）
PYTHONPATH=. python3 -m tools.advisor.mask_experiment \
  --logs /tmp/mask_games --limit 60 --out tools/advisor/data/mask_experiment.json
```

60 局、40,009 个决策态、30,996 个“建议为打牌”的决策态上的结果：
- 当前口径（对手全手切）与真实 flags 相比：569/30,996 打牌建议改变 = **1.84%**；
  在观测确实不同的 25,599 个状态里为 2.22%。
- 对手全摸切：2,222/30,996 = **7.17%**（观测不同的 30,283 个状态里 7.34%）。
- 手切 vs 摸切两种极端口径互相比较：2,359/30,996 = **7.61%**。
- 所有变体的合法 mask 完全相同（mask_diff=0）；四个座位的变化率约为 1.7–2.0% / 6.9–7.3%。
- `all_tedashi` / `all_tsumogiri` 与对手口径等价：libriichi 的 obs 不编码自家弃牌的 flags。

这是同状态的反事实动作比较，不是重开整局后的得分/顺位比较；要评估后者需要改
`selfplay`，让它用 masked obs 重打整局。

### 外部监视 / 实时建议

只读录制帧，不注入客户端、不点击、不联网；建议由我们的 `riichi_dagger_v4` 给出。

```bash
# 一键：确保录制（新 session 目录）+ rec_watch + live_guard + Windows 悬浮窗都就绪
# 幂等：健康则不动；不完整/过期则停旧起新；--force 总是换新 session 重启
python3 -m tools.advisor.session_start            # 启动 / 检查
python3 -m tools.advisor.session_start --status   # 只读状态
python3 -m tools.advisor.session_start --stop     # 全停
# Windows 桌面 `C:\Users\Guoch\Desktop\雀魂一键启动.bat` 调用的就是上面的启动命令；
# 用户启动雀魂后双击它即可（脚本会先确认 Jantama_MahjongSoul.exe 在运行）。

# 后台看门狗：监督 live_watch，心跳/子进程失效会自动杀并重启
python3 -m tools.advisor.live_guard \
  --win-dir /mnt/c/Users/Guoch/dsh_sessions/ms-YYYY-MM-DD-HHMM \
  --out /mnt/c/Users/Guoch/dsh_sessions/live_advice.json \
  --jsonl tools/advisor/data/live/advice-live.jsonl
#（也可以直接跑 `python3 -m tools.advisor.live_watch --win-dir ... --out ...` 调试）

# 实验：MIAI 原生引擎（本地需要 build/miai/native/libmikiri_c.so +
# build/miai/riichi-4p-2613.safetensors，权重不随仓库分发）。
# 默认 onnx 与旧行为完全一致；shadow 仍显示 ONNX，只在 --jsonl 行里加 "miai" 对比块；
# miai 用 MIAI 出建议，失败/不可用时自动回退 ONNX。
# 追帧/回滚分片：每帧最多喂 rebuild_budget=3 个事件；首次同步超过
# catchup_budget=4 个事件时先 pending（该帧 advice=None → ONNX fallback），
# 避免 reset 后首帧喂 69–79 个事件卡住 OCR（单事件 ~17ms）。
python3 -m tools.advisor.live_guard --win-dir ... --out ... --jsonl ... \
  --engine shadow            # 或 --engine miai；--miai-topk 48

# 异质牌桌（tools/rh_table.py）：MIAI H 是人类微调权重，与 B 同引擎/同格式
# （684 动作、128 帧窗口），但权重和 bot id 不同：必须写 :H，不能加载 H 权重
# 却传 B（H 与 B 的顺位点/计分不同，见 lib.scoring）。H 权重
# build/miai/riichi-4p-H-2613.safetensors 不随仓库分发（Miai Model License 1.0）。
# 每局按座位轮换，H 会坐遍四个位置；下面四份规格为 H + 3×B。
~/.venvs/riichienv/bin/python tools/rh_table.py \
  --agents 'x:build/miai/riichi-4p-H-2613.safetensors:H,x:build/miai/riichi-4p-2613.safetensors:B,x:build/miai/riichi-4p-2613.safetensors:B,x:build/miai/riichi-4p-2613.safetensors:B' \
  --games 12 --out build/research/ext_miai_h_smoke --no-log
# 回归测试：~/.venvs/riichienv/bin/python -m unittest tests.test_ext_miai_h -v

# Windows 端：悬浮窗看门狗（窗口消失/无响应会自动重启；双击关闭写 .closed 后退出）
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/advisor/live_overlay_guard.ps1 \
  -Path 'C:\Users\Guoch\dsh_sessions\live_advice.json' ^
  -Script 'C:\Users\Guoch\AppData\Local\Temp\live_overlay.ps1'
# 单独调试悬浮窗：
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/advisor/live_overlay.ps1 \
  -Path 'C:\Users\Guoch\dsh_sessions\live_advice.json'
```

- 三层看门狗：
  1. `rec_watch.py` 每 10s 检查录制器，超过 12s 没新帧或进程消失就重启 Windows 录制；
  2. `live_guard.py` 监督 `live_watch`：子进程退出立即重启；心跳（`live_advice_heartbeat.json`）超过 12s 没更新就杀掉重启，覆盖 OCR 长时间卡死；
  3. `live_overlay_guard.ps1` 监督悬浮窗：窗口进程消失自动重启，连续 2 次 `Responding=False` 杀掉重启；用户双击关闭会写 `<json>.closed`，看门狗看到后退出。
- 硬超时与组合上限：`live_watch --frame-timeout 8` 单帧超时写 `error` 并重建 Tracker；副露分组若超过 4 张、或候选组合超过 60000 组直接跳过/回退，避免组合爆炸再次把单帧拖到 20 秒。
- 悬浮窗显示 JSON 时若时间戳超过 8s（`-StaleSec`）显示红色 `STALE - no fresh frame`，不再把旧建议当成实时建议；读取/显示异常只显示 `overlay error (retrying)`，不会让窗口退出。
- 只在「自己合计 14 张牌（含副露）」时显示一个最终建议（合法弃牌/立直/和了等里 q 最大者）；其余时刻显示 waiting / waiting_turn。悬浮窗不再列出 top-k 备选。
- `live.Tracker` 的 phase 仅保留作兼容/展示字段（14 张普通摸牌为 0，吃碰后直接出牌为 1）；实时决策已由 libriichi 的 `last_cans` 与合法动作 mask 决定，不再依赖 C 侧的 phase 规则。
- 识别到别家牌河新增一张弃牌后的 8 秒内、自己手牌 13 张且合计合法时，会显示 `call` 窗口。窗口显示模型对「碰/吃/杠/和了/过」的首选（过也是正常建议），`legal_calls` 附带当前合法鸣牌列表（吃/碰/杠/和了），悬浮窗的 CALL WINDOW 行也会显示；这是视觉触发的建议，不读取游戏按钮。可鸣牌时牌河里的弃牌会放大并带绿色光晕，牌河牌面检测用更窄的近白阈值避免把光晕并进 crop 导致把 6p 误读成 5s/F、进而识别不到碰。
- 自己立直（`state["riichi"][0]`）后仍照常出建议（libriichi 的 mask 会只留下摸切/暗杠，`live_watch` 不再暂停模型）；模型首选「立直」时，用已同步事件流追加一个 `reach` 事件重新 encode，选一步宣言舍牌并在悬浮窗显示 `立直宣言: 打 X`（`riichi_discard` 字段）。别家立直不影响自己的建议。立直标记只认“连续 3 帧稳定的分数向量 + 总分下降 1000（`SCORE_STABLE_FRAMES=3`）”，且只标分差 900–1100 的那一家；OCR 单帧 ±1000 闪烁不会再把别家立直/自家误判（2027-01-02 19:37/19:40 案）。
- 牌河偶尔被 OCR 提交成同一张牌的第 5 张（标签误读）时，`LiveModel` 跳过这一次弃牌事件（自家/对手都适用），从已成功的事件流重建模型并记录 `ignored duplicate river tile ...` warning。副露读到的牌在牌河历史里找不到唯一来源（如牌河同牌重复/被鸣走导致无法确定、或牌河历史里根本没有这张牌）时跳过这组副露并记 `ignored unverifiable meld ...` warning，不再让整个模型报错失步。
- 单帧事件错误回滚：`LiveModel.sync()` 对已启动的模型按本帧增量事件推进，若 libriichi 报错（如手牌/牌河不一致、`cannot determine called tile`），删除本帧新增事件、从上一帧已成功的事件流重建模型，保留模型可用（`ready` 不变）；这一帧的坏事件被跳过，下一帧继续对照 OCR 状态推进并清空 `error`。只有非增量错误才会重置模型并等待下一局。
- 录制默认 250ms/帧（原来 500ms），用于覆盖摸牌/弃牌动画；手牌从 14→13 时，如果牌河或副露还没变化，先保留上一帧的 14 张手牌，避免动画过渡帧让建议消失。
- 实时状态的牌河修改必须连续两帧一致才采纳（避免发牌/摸牌动画里的 `8s×4`、`F×4` 假牌河永久留在状态里）；副露变化和摸牌增加也按两帧确认，避免“手牌已减、副露/牌河尚未提交”的过渡帧把模型带偏。
- 吃/碰/杠的大动画会让人物、按钮被识别成牌河：整条牌河置信度低于 `RIVER_CONF_MIN=0.72` 的帧直接丢弃。自家牌河还必须等**实际写入 state 的手牌+副露**降到合计 13 张后才和手牌一起提交；副露读数闪烁期间不能用原始 OCR 张数提前提交，否则 `LiveModel` 会先弃牌、再把旧手牌多出的一张当成新摸牌，报“第五张同牌”。
- 左家副露只认牌桌最左侧（x<310）的框（`layout.left_meld_box_ok`）；左家的竖排手牌在其右侧（x≈310–540），只按斜线过滤会把竖排手牌底部误检成副露（f01477：四家都还没有副露却读出 5pr/6p/7p 的吃，`LiveModel` 找不到被鸣的牌报 `cannot determine called tile` 后整局失步）。真实左家副露（包括两组副露时上面一组、y≈892）均保留。
- 已提交的副露只在 `LiveModel` 也能接受的变化时提交（列表重排、新增副露、pon→4 张同牌的加杠）；OCR 在鸣牌动画里把旧副露读成另一组牌时保留旧副露，避免 `LiveModel` 报 `unmatched old meld` 后整局失去建议。
- 同一牌数的手牌变化必须有事件解释（新牌河/新增杠），不能只凭两帧 OCR 相同就换牌；14→13 张弃牌时按「旧手牌 − 新弃牌」校验，若只是单张赤五花色误读（如 `5pr` 读成 `5mr`）自动采用确定性结果。`LiveModel` 对牌河造成的任何缺失牌（包括正负相加为 0 的换牌）都会报错，不再静默接受。
- `LiveModel` 自愈：若同一帧里「自家摸牌/弃牌」叠加单张牌面 OCR 误读，导致手牌比模型多 1~2 张且正好缺 1 张（如 `3s` 读成 `5p`，同时多出摸牌 `C`），会把事件流中最近一次自家摸到缺牌的 `tsumo`（或起始手牌）替换成多出的牌并重放，让模型手牌与 OCR 对齐后继续，而不是报错重置整局；无法唯一修复时才报 `self hand/river ... delta`。
- 牌河按固定槽位号跟踪（`layout.river_slots(..., with_index=True)` → `recognize` 的 `river_indices`）。同一槽位的牌面标签只是读数：已提交槽位的标签抖动、漏检、被鸣走留空都不会被当新弃牌；只有紧接已提交最大槽位、连续（max+1、max+2…）出现的新槽位连续两帧一致才追加。槽位序列中间有空洞（例如 raw 只有槽位 0、1、4 而缺 2、3）时整段不提交——空洞是动画/高亮误检的幽灵框或漏读的旧槽位，若按“大于最大槽位”直接提交幽灵槽位 4，最大槽位会被推到 4，之后的真实弃牌槽位 2、3、4 全被当成旧槽位忽略，手牌也随之冻结，最终触发 LiveModel 同步报错（2027-01-02 19:13 案）。牌河变长换行后 raw 列表会丢槽位，不能再按列表子序列推断新增，否则整条 raw 会被重复追加（曾因此出现幽灵牌河和“第五张 N”）。 鸣牌会把被鸣走的牌从牌河**显示**中删掉，之后的显示槽位号整体左移：副露新增时按 `last_discard`/`last_discard_seat` 找到被鸣牌所在槽位，删除该槽位并把更大槽位号 -1，`st["rivers"]` 仍保留完整弃牌历史（含被鸣走的牌）。按槽位跟踪时不再用 `_pending_drop` 从手牌差值猜弃牌：鼠标悬停/高亮会让 OCR 少读一张手牌，猜出来的“弃牌”会破坏状态；真实弃牌等牌河新槽位两帧确认后再提交。
- 自风从桌面中央四角风标中“红色那枚=东家”反推；立直通过第一次单独 -1000 点的分数变化补标记；手牌/牌河/副露/宝牌保留赤五；摸牌会记录 `last_tsumo`/`hand_drawn`。
- 发牌时局数/本场/场风变化会清空牌河、副露、立直和手牌缓存；新一帧重新识别。局数/本场/场风变化必须连续两帧一致（`ROUND_CHANGE_CONFIRM_FRAMES=2`）才生效：单帧把局数读错（如東4 读成東1）时整帧忽略，不能立刻清空中局状态，否则已有副露/立直的中局无法重建模型，会一直卡到下一局（2027-01-02 21:38 案）。
- 局名牌的场风模板必须按真实 `state.bakaze` 标注：`build_templates` 原先用 `(kyoku-1)//4` 推场风，而 `kyoku` 只有 1..4，结果模板库只有“東”，南风场的“南”被最接近的“東”顶替，悬浮窗一直显示 E1–E4。现在 `kyoku_label()` 使用 `bakaze`（E/S/W/N）生成東/南/西/北，并从本日录制补入南1–4 的模板；`parse_kyoku()` 返回原始汉字，`live.py` 再映射为 E/S/W/N。重建模板库时要确保模板中包含南/西/北。
- 牌河读取对别家先用连通域找真实牌面（`_faces_in`），固定槽位只保留“吸附到真实牌面”的项；没吸附到牌面的空槽/高亮残影直接丢弃，不再拿槽位原图硬分类。否则左家牌河最后一个空槽在弃牌高亮时会被读成幽灵白板 `P`，`last_discard=P` 让 call 窗口的 mask 没有吃/碰动作而漏掉吃牌提示（2027-01-02 19:25/19:34/19:42 三处；整条河置信度 >0.9，`RIVER_CONF_MIN` 挡不住）。
- 立直宣言牌相对该家牌河再转 90°：左/右家牌河平时横躺（`w>h`），宣言牌竖起来后 `w<=h`。牌面不能按固定朝向过滤（否则宣言牌被丢弃 → 牌河不增长 → 对手立直宣言牌的吃/碰机会提示不出来；2027-01-02 22:29 左家 4m 案），现统一用 `min(w,h) < 40` 过滤。
- 对手刚弃牌的 8 秒窗口内，手牌 OCR 偶尔少认 1 张（12 张）而 `state` 手牌仍为 13 张、副露数一致时，`live_watch` 仍按 call 窗口判断（`short_hand_call_window`），不再落到 `hand+meld=12` 的 waiting；用于避免 0.25s 轮询跳过短暂恢复帧导致漏掉吃/碰窗口（2027-01-02 19:43:41 南3 8p）。
- 副露/杠识别仍依赖 OCR 分组，可能跳变；对家横排副露用 `layout.group_melds_horizontal_variants` 枚举 3/4 张切法（碰+加杠 vs 加杠+碰），`recognize` 按牌面置信度选最佳；`LiveModel` 从空桌按 mjai 事件重建（中途接入时有副露/立直/杠会等下一局），识别不到目标牌或中途接入的局会停留在等待/错误状态，不退回旧 C 编码器。已启动的模型遇到单帧坏事件会回滚保留，不会因此整局失步。
- `live_watch` 的日志在 `tools/advisor/data/live/live_watch.log`，建议历史可选写 `--jsonl`；看门狗日志在 `tools/advisor/data/live/live_guard.log` 和 `C:\Users\Guoch\dsh_sessions\live_overlay_guard.log`。

### MIAI live shadow 操作清单（下次开局）

目标：先用 `shadow` 在真实对局里并排跑 ONNX 与 MIAI，只记录不切换显示；确认可用率/一致率/延迟后再切 `miai`。以下命令在仓库根目录执行。

```bash
# 0) 前提：雀魂已启动（session_start 会检查 Jantama_MahjongSoul.exe）。
#    本地需要 build/miai/native/libmikiri_c.so 与
#    build/miai/riichi-4p-2613.safetensors（权重/动态库不随仓库分发）。
# 1) 开局前（--force 总是停旧服务并新开 session）
python3 -u -m tools.advisor.session_start --force --engine shadow

# 2) 运行中（只读）：status/age/heartbeat/overlay
python3 -m tools.advisor.session_start --status
#    观察 /mnt/c/Users/Guoch/dsh_sessions/live_advice.json 的 status 与 warnings
#    （shadow 下悬浮窗/该文件仍是 ONNX 建议；MIAI 对比只在 JSONL 行里）

# 3) 汇总当天 JSONL（聚合统计，不输出原始决策/牌谱）
PYTHONPATH=. python3 tools/advisor/shadow_report.py \
  tools/advisor/data/live/advice-live-YYYYMMDD.jsonl \
  --json tools/advisor/data/live/shadow-report-YYYYMMDD.json
#    多个文件可直接并列；旧 onnx 日志（无 engine/miai/timing）也能跑

# 4) 达标后切 MIAI（健康运行中的服务不带头 --force 不会切引擎）
python3 -u -m tools.advisor.session_start --force --engine miai

# 5) 回滚 ONNX
python3 -u -m tools.advisor.session_start --force --engine onnx
```

- 参数链路：`session_start --engine shadow|miai` 会把 `--engine` 追加到 `live_guard` 命令尾，`live_guard` 再原样传给 `live_watch`；`--miai-topk` 目前只在直接跑 `live_guard` 时可用（`session_start` 不暴露，默认 48）。健康运行中若只带 `--engine` 不带 `--force`，脚本会提示用 `--force` 重启，不会改引擎。
- shadow 模式不改变悬浮窗/`live_advice.json` 的显示（仍是 ONNX 建议）；只有 `--jsonl` 的决策行写入 `engine:"shadow"` 与 `miai` 对比块（`available/top1/onnx_top1/agree/top/special/sync_ms/advice_ms/fallback/used` 等），所有带 engine 的行也会写入 `timing`（无对应阶段时该键省略；旧 onnx 日志可能没有）。旧 onnx JSONL 没有这些字段，`shadow_report` 也能统计行数与 warnings。
- 切换门槛：≥10 局且 `shadow_report` 的 `decisions.rows`（advice+call 行数）≥500 后再切 `--engine miai`。同时看 `decisions.availability_rate`、`agree_rate`、`fallback.reasons`、`errors`、`latency.stats`（尤其 `miai_sync_ms`、`miai_adv_ms`、`total_ms` 的 p95/max）。JSONL 不记录局边界，`shadow_report` 只统计决策行、不统计局数；局数按自己对局记录/录制 session 目录核对。这些是操作门槛，不是自动放行判定。
- 线上 top-k vs 实际：`shadow_report` 的 `actual` 段只在 JSONL 行带 `actual/actual_action/truth` 或 `paipu` 对象（含动作）时计算；当前 `live_watch` JSONL 不写牌谱/实际动作，所以该段为 `skipped`。要评估 top1/3/5 命中，用 `compare_miai_live.py --live-jsonl ... --paipu ... --me ...`（需要官方牌谱 JSON 与自家座位）。shadow 决策行只保存 ONNX top1（`onnx_top1`）；ONNX top3/5 需行内额外有 `onnx_top`/`onnx_special` 才会计算。
- 延迟字段以 `live_watch.py` 为准：`timing` 含 `ocr_ms/lm_ms/miai_sync_ms/onnx_ms/miai_adv_ms/total_ms`（`total_ms` 到 `live_advice.json` 写完为止），`shadow_report` 另派生 `non_ocr_ms=total_ms-ocr_ms`。没有单独的 `feed_ms`：喂入量是 `miai.fed/events` 事件计数。旧行缺 `timing` 时，汇总会回退到 `miai.sync_ms/advice_ms`。
- JSONL 字段局限：非决策行（waiting/error 等）只写 `ts/status/session/frame/frame_ms/extra`，再加 `engine/miai/timing`，**不写 `warnings`**；因此 `shadow_report` 的 `errors.warning_rows/warnings_total` 只覆盖 advice/call 行，`error` 行另按 `status` 计数（`status_error_rows`）。引擎初始化失败时 `miai={"available":false,"fallback":"init_failed"}`，`shadow_report` 会把它计入 `fallback.init_failed_rows`。
- 数据纪律：`tools/advisor/data/` 是内部数据，不提交、不外传、不整行打印；`shadow_report` 只输出聚合值，fallback 只保留冒号前的分类（异常详情原文不落盘/不打印），测试只用合成 JSONL。
- 9222 小号 Edge：只在需要抓牌谱时按需启动，抓完（成功/失败/取消）立即关闭该 profile 的全部 Edge 进程，不常驻；主号 account id 19421607 严禁使用；不手动登录，不读/写/打印任何账号凭据；启动参数与账号校验按 `majsoul-session` 技能/仓库 `win_cdp*` 约定。live/录制其他约束（每次启动雀魂的三件套、换 session 时避免双看门狗等）不变。
- 模型与上线限制：MIAI 权重按 Miai Model License 1.0 使用，仅本地实验评估。按 m21339，线上最终模型必须做人类风格特调，不能直接上线 MIAI 原版或蒸馏原版；live `shadow`/`miai` 不改变这一点。
- 新增离线测试：`PYTHONPATH=. python3 -m unittest tests.test_advisor_shadow_report tests.test_advisor_session_start tests.test_advisor_live_guard -v`（不启动服务、不读真实数据）。

## 自检

```bash
python3 -m tools.advisor.selftest
```

不依赖显示器和模型，检查牌面解析、状态往返、牌河/副露文本、会话读写和一致率计算。
