# 雀魂画面识别（recognize）

输入一张 2586×1511 的客户端截图，输出整桌状态 JSON；纯 CPU，稳态约 60–150 ms/帧
（`tiles_v1.pt` 的 CNN 只占 3–5 ms，主要开销在牌面/牌河的图像扫描）。

```bash
PYTHONPATH=. python3 tools/advisor/recognize.py \
    --image tools/advisor/data/ms-2026-12-13-1218/frames/f0239.jpg \
    [--json out.json] [--debug out.png]
```

输出字段：

| 字段 | 说明 |
| --- | --- |
| `hand` | 自己手牌，按显示顺序（整理后）。赤五写成 `5mr/5pr/5sr`。有摸牌时会多一张（14 张） |
| `hand_drawn` | 摸的那张（`hand` 的最后一张），无法判定时为 `null` |
| `rivers` | 四家牌河，键 `self/right/top/left`（下/右/上/左），按打出顺序 |
| `melds` | 四家副露 `[{type: chi/pon/kan, tiles, confidence}]`；`left/right` 目前未标定，恒为空（TODO） |
| `dora_indicators` | 宝牌指示牌（副露区左侧的面朝上牌），可多张 |
| `scores` | 四家点数，键 `self/right/top/left`（下/右/上/左） |
| `round` | `{bakaze, kyoku, honba, wall_left, dealer}`，honba/dealer 暂为 null |
| `turn` | 当前行动方，暂为 `null`（TODO：计时条/高亮） |
| `table` | 画面是否是牌桌（菜单/结算画面为 false） |

## 模块

- `ocr/layout.py`：几何常量与牌面切分（手牌、牌河、副露、宝牌、中央圆盘、牌桌判定）。
- `ocr/tiles.py`：37 类牌 CNN（34 + 赤五），`prepare()` 做旋转/缩放/归一化，`Classifier.predict()` 批量推理。
- `ocr/glyphs.py`：中央圆盘的数字/场风 OCR（点数、局数、余牌、宝牌指示），模板库 `data/ocr/glyphs.npz`。
- `ocr/paipu_state.py`：把雀魂牌谱重放成“每帧可见状态”序列（手牌、四家河、副露、点数、局数、余牌）。
- `ocr/offset.py`：用识别结果 × 牌谱自校准 `delta = state_abs - frame_ts`；`pipeline --auto-offset` 用 `-delta`。
- `ocr/expand_dataset.py`：用「识别 + 牌谱一致性」自动给 session 打标签，产出 `hand_v1.npz/river_v1.npz/labels_v1.json`。
- `ocr/train_tiles.py`：训练 37 类牌 CNN（手牌 96×64 + 牌河 48×64 两种尺寸，数据增强 ±2px/亮度/对比度）。
- `ocr/eval_recognize.py`：对带 sidecar 的帧逐字段评测，报告 + 失败帧调试图存 `data/ocr/eval/`。

## 指标（game1，1 倍速 2s/帧，2026-12-13）

`eval_v1c.log`：278 帧通过「唯一状态对齐」，其余跳过（无桌面 1170、无状态 69、状态有歧义 8、无手牌 1）。

- hand：单张 99.94%，整手全对 96.03%，位置全对 92.78%
- rivers：单张 99.95%，单侧全对 99.82%
- scores：100%（帧级与座位级）
- round：100%
- offset：`delta=13.29s`，对唯一对齐真值中位 13.095s，**误差 +0.20s**，confidence 0.596

## 数据 / 训练

- `hand_v1.npz` 1736 张（手牌，13 张无副露的帧，标注顺序=显示顺序，摸牌单列）
- `river_v1.npz` 4241 张（四家牌河，按各自朝向旋转归正）
- `finetune_v1.npz` 1986 张（原 333 张人工标签 + 自动标签，用于 v1 微调）
- `tiles_v1.pt`：val 97.67%（按帧切分，含牌河小图）

## 已知风险 / TODO

- 逐帧 offset 有 ±2 s 抖动（采集端掉帧：帧间隔 2.07 s 而非 2.00 s，长录时累积）。
- 摸牌动画的中间帧会缺一张（淡入中的牌不可见），手牌“全对率”扣分主要来自这里。
- 副露：`self` 可用（吃/碰），`top` 只有左上角区域且只认出部分；`left/right` 没有样本，未标定，恒返回空。
  副露类型（吃/碰/杠）按张数 + 重复数猜，暗杠是否少显示一张尚未验证。
- `turn` 未实现；`honba`/`dealer` 未实现。
- 牌桌判定用中央青色文字像素计数（>200 判为牌桌），对角色的遮挡/特效可能误判。
