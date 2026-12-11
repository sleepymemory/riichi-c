"""自动识别接口（占位）。

下一步只需要实现 `recognize(png_path) -> dict`，返回 schema.FrameState.to_dict()
格式的 dict；review.py 会自动把它显示出来，你只改错的部分。

规划中的实现（按准确率从高到低）：
1. 牌面分类器：从纠正后的 label 自动裁出每张牌的小图 + 标签，训练 34(+赤) 类 CNN；
   牌位由布局配置（每张牌中心坐标）给出，不需要目标检测。
2. 手牌/牌河/副露区域定位：先按固定布局（1080p / 1440p / 缩放），
   再用边缘/投影做微调。
3. 时序：连续帧的去重与"摸牌/鸣牌"动作推断。

在那之前，recognize 返回 None，review 工具按空状态手填。
"""
from __future__ import annotations


def recognize(png_path: str) -> dict | None:
    return None


def available() -> bool:
    return False
