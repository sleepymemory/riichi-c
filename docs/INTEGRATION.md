# 接入天凤 / 雀魂的路径与风险（2026-12-11）

> 结论先行：**用牌谱做离线验证是最安全的；天凤的 mjai / AI 部屋是唯一"官方允许"的活人对局渠道；
> 雀魂没有任何官方机器人接口，所有实时接入（代理抓包、视觉、协议客户端）都违反用户协议，有封号风险，
> 视觉网络只在"拿不到协议数据"时才需要。**

## 1. 先分清三件事

| 形态 | 做什么 | 数据从哪来 | 风险 |
|---|---|---|---|
| 离线分析 | 把已结束的牌谱逐手喂给模型，输出"模型会怎么打" | 天凤/雀魂牌谱文件 | 无 |
| 实时辅助 | 对局中把局面喂给模型，给你自己看建议 | 本机代理（MITM）或截图识别 | 违反 ToS，可能封号 |
| 自动打牌 | 模型直接替你在平台上出牌 | 协议客户端 / 视觉 / 代理 | 高封号风险，可能涉及法律问题 |

我们的模型（ONNX）本身只是"局面 → 46 个动作的 q 值"，上面三种形态都只是**喂数据的方式**不同。

## 2. 模型需要什么输入（接入契约）

- 观测：`float32[N, 934, 34]`（v3）或 `float32[N, 1012, 34]`（v4，多了 SP 期望值段）。
  34 列 = 34 种牌；934/1012 行 = 自家手牌、赤、点数、场况、河、副露、立直、向听、候选动作等（见 `docs/ARCHITECTURE.md` §obs）。
- 输出：`float32[N, 46]`，46 个动作 id 的 q 值；必须配合 **46 维布尔掩码**（非法动作置 `-inf` 后再 argmax）。
- 动作 id 约定（v3/v4 相同）：
  - `0..36`：打出手牌（34 种牌 + 3 种赤五），可重复 id 表示不同张；
  - `37`：立直；`38..40`：吃（三种取牌方式）；`41`：碰；`42`：大明杠/加杠/暗杠（看 `at_kan_select`）；
  - `43`：和；`44`：九种九牌/流局；`45`：pass（吃碰杠和/九种九牌都可 pass）。
- 状态机：`include/rp.h` 的 `rp_ps_update` 接受 mjai 事件，`rp_ps_encode_obs` 产出观测与掩码；
  Python 侧见 `python/mortal_c.py`（ctypes），C 侧见 `tools/selfplay.c`。

## 3. 天凤（Tenhou）

- **mjai 协议**：天凤 AI 部屋使用的一种 JSON-over-socket 协议，一行一个事件（`start_kyoku` / `tsumo` / `dahai` …），
  与我们解析的 mjai 日志格式同源。开源客户端如 [Equim-chan/mjai](https://github.com/Equim-chan/mjai) 可直接对 AI 部屋打牌。
- **接入方式**：写一个 mjai 客户端壳子，把收到的每一行喂给 `rp_ps_update`，在需要决策时 `rp_ps_encode_obs` →
  ONNX 推理 → 回一个 `dahai` / `chi` / `pon` / `reach` 动作。我们已有的 `tools/selfplay` 和 `python/mortal_c.py`
  就是这个流程的本地版，换成 socket 输入输出即可。
- **合法性**：AI 部屋是官方给 bot 用的，不影响段位；但把 bot 放进普通对局（段位战）同样违反天凤规约。
- **回放**：天凤牌谱（`tenhou.net/2/?log=`）可以离线喂给模型做逐手分析，零风险。

## 4. 雀魂（Mahjong Soul）

雀魂**没有公开的机器人/对局 API**，协议是 protobuf over WebSocket。现实中的三条路：

### 4.1 本机代理（MITM）——主流做法，不需要视觉
- 工具代表：[Akagi](https://github.com/shinkuan/Akagi)（本地代理 + mjai 桥 + Mortal 引擎 + 浏览器悬浮提示）。
- 原理：在本地起一个 WebSocket 代理，客户端连代理；代理解密/解析 protobuf，转成 mjai 事件流喂给 AI，
  再把建议回显。客户端本身不改，**所以不需要视觉网络**。
- 代价：要给客户端装 CA 证书/改代理设置；协议字段随版本变；维护成本高。
- 风险：用户协议明确禁止外挂/自动化（见[雀魂用户协议](https://mahjongsoul.game.yo-star.com/v0.8.1.w/user_xieyi/12.txt#1)），
  官方有[违规处理公告](http://mp.weixin.qq.com/s?__biz=MzkwOTUxMzgzMw==&mid=2247486823&idx=1&sn=96aafb886e769c0831ee8eb56388fd7f)；
  封号依据是行为特征（决策时延、命中率），不是"抓没抓包"。

### 4.2 视觉识别——只在拿不到协议时才需要
- 代表：[MahjongSoul-Vision-Advisor](https://github.com/guangjiaohuoqiubumingzhong/MahjongSoul-Vision-Advisor)、
  [cvmaj](https://github.com/yangruihan/cvmaj)（纯视觉自动打牌）。
- 原理：截屏 → 目标检测/OCR 识别手牌、副露、河、宝牌指示、点数、立直棒、剩余牌数 → 拼成局面 → 模型 → 模拟点击。
- 难点：皮肤/分辨率/动画/遮挡导致识别漂移；**隐藏信息**（宝牌指示、自风场风、供托）都要从 UI 读；延迟 200–500ms；
  还要做"点哪张牌"的坐标映射。工程量和维护成本都高于代理。
- 结论：**如果只是想让模型给建议，代理就够了；视觉是"客户端完全不可改"时的退路，不是更优解。**

### 4.3 协议客户端 / 自动代打
- 代表：`majsoul-login` 一类逆向客户端、Akagi 的 MjaiBot 模式。
- 直接以你的账号（或小号）登录并自动出牌，**封号风险最高**；账号行为与人类差异大，很容易被风控识别。

### 4.4 离线牌谱
- 雀魂牌谱可以在牌谱屋/游戏内导出，转成 mjai 后离线喂模型；零风险，适合评估"我的模型会怎么打这一手"。

## 5. 抓包/代理的风险，说清楚

1. **协议层风险**：雀魂客户端与服务端是 WSS + protobuf；MITM 要安装自签 CA、劫持流量。技术上可行（Akagi 就是这么做的），
   但这属于"修改客户端运行环境 + 自动化辅助"，**明确违反用户协议**。
2. **检测风险**：官方不需要"检测到代理"才能封号——行为特征（每手 0.3 秒内完美决策、长时间零失误）足以触发风控；
   封号通常连带设备/IP。
3. **法律风险**（中国大陆语境）：个人自用主要是违约/封号 + 民事责任；**制作、销售、传播**这类外挂，
   可能触及"提供侵入、非法控制计算机信息系统程序、工具"或不正当竞争，风险等级完全不同。
4. **账号风险**：主账号不要试；即使小号，封号也可能关联设备。
5. **建议**：
   - 想验证强度 → 用离线牌谱 + 自对弈，别上线；
   - 想真人对抗 → 天凤 AI 部屋（官方允许）、或和朋友开私人房（事先说明）；
   - 想做产品 → 走"离线复盘工具"路线，不要碰实时对战平台。

## 6. 我们现有的、可直接用的东西

| 需求 | 现成工具 |
|---|---|
| 逐手回放牌谱并对比 | `tools/replay_diff`（mjai 日志 → cans/mask/obs 对比） |
| 用模型打自对弈 | `tools/selfplay --model model.onnx --games N`（纯 C，无 Python） |
| Python 接入 | `python/mortal_c.py`（ctypes）+ `train/play_vs.py`（ONNX） |
| 模型导出 | `train/export_onnx.py`、`scripts/export_mortal_onnx.py` |
| 观测/动作规范 | `docs/ARCHITECTURE.md`、`include/rp.h` |
| 评估协议 | `scripts/eval_confirm.sh`（4000 局 1v3）、`tools/rh_table.py`（异质桌） |

如果之后要做天凤/雀魂桥接，最小改动是：**复用 `rp_ps_update` + `rp_ps_encode_obs`，把 mjai 事件源从文件换成 socket**；
雀魂代理侧可以直接借用 Akagi 的 mjai 桥（它输出的就是 mjai JSON），我们只负责模型推理那一段。

## 7. 现成的截图 / 浏览器扩展项目（2026-12 核查）

| 项目 | 形态 | 能拿到什么 | 能否喂我们的模型 |
|---|---|---|---|
| [MuYangv/mahjong-sight](https://github.com/MuYangv/mahjong-sight) | Windows 截图 + 牌面分类（`krmin/mahjong_soul_vision`） | **只有自家手牌 + 右侧副露**；给向听/有效进张建议 | 不够：缺牌河、宝牌、点数、立直、剩余壁牌 |
| [PaoPao1021/mahjong-jev-advisor](https://github.com/PaoPao1021/mahjong-jev-advisor) | 只读浏览器扩展（网页版）+ 实验性截图；PySide6 桌面顾问 | **完整公开局面**（手牌/牌河/副露/局况） | 可以：把它的“在线模型”调用换成我们的 ONNX 即可；需要自己写桥 |
| [MahjongSoul-Vision-Advisor](https://github.com/guangjiaohuoqiubumingzhong/MahjongSoul-Vision-Advisor) | 视觉识别 + 悬浮建议 | 手牌/场面（视版本） | 需按它的输出重新拼 obs |
| [cvmaj](https://github.com/yangruihan/cvmaj) | 纯视觉**自动打牌** | 全桌 + 自动点击 | 不建议：自动代打，风险最高 |
| `krmin/mahjong_vision`（HF） | 牌面分类模型 | 单张牌识别 | 可当 CV 组件 |

**“只给建议、人来点”的风险定位**：

- 技术面：服务器只看得到你的人类点击，没有协议注入、没有异常时延，**被检测的概率明显低于自动代打**；
  但浏览器扩展会注入页面脚本，客户端侧并非绝对不可见；平台仍可依用户协议处置。
- 协议面：仍然是“使用第三方辅助工具”，违反用户协议；后果从警告到封号，取决于平台执法力度。
- 法律面：个人自用主要是违约/封号风险；**分发、售卖**才可能触及更重的责任。
- 实操边界：小号、不直播/不录屏带悬浮层、不自动化、不传播，风险相对可控但**不为零**。

对我们的模型，最省事的“建议型”接入是 **jev-advisor 的浏览器扩展路线**：它已经能给出完整局面，
把它的决策调用替换成本地 ONNX（输入 934/1012×34 + 46 掩码）即可；截图路线要先补齐全桌识别，
工程量比代理/扩展大得多。
