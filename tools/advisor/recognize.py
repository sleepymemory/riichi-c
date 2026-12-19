#!/usr/bin/env python3
"""整桌识别器：输入一张 2586x1511 的对局客户端截图，输出 JSON。

    python -m tools.advisor.recognize --image shot.jpg --json out.json

输出字段：
    hand            自家手牌（显示顺序，含摸牌，赤五 = 5mr/5pr/5sr）
    hand_drawn      摸的那张（抬起 / 最右侧）
    rivers          {"self": [...], "right": [...], "top": [...], "left": [...]}，按打出顺序
    melds           {"self": [{"type":"chi|pon|kan","tiles":[...]}], ...}
    dora_indicators 宝牌指示牌
    scores          {"self":24600,"right":19000,"top":22000,"left":33400}
    round           {"bakaze":"東","kyoku":3,"jikaze":"S","honba":null,"wall_left":25}
    turn            当前行动者（TODO：高亮/计时条）
    elapsed_ms      CPU 上单帧耗时

只依赖 tools.advisor.ocr.*，不碰 capture.py / 录制进程。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.advisor.ocr import layout as L
from tools.advisor.ocr.tiles import Classifier, prepare, red_five

OCR_DIR = Path(__file__).resolve().parent / "ocr"
DATA = Path(__file__).resolve().parent / "data" / "ocr"
# 各家牌面在画面上的朝向（PIL rotate 角度，逆时针为正）
ROT = {"self": 0, "right": 270, "top": 180, "left": 90}
SIDE_ORDER = ("self", "right", "top", "left")
SEAT_KEYS = ("self", "right", "top", "left")
RED_NAMES = {"5m": "5mr", "5p": "5pr", "5s": "5sr"}

# 中央桌框四角的自风标记。红色那枚是东家；红标位置 → 自家自风。
# 位置是 2586x1511 归一化坐标；已用 100 个有牌谱真值的帧校准（100/100 一致）。
SELF_WIND_BOXES = {
    "tl": (1050, 480, 1150, 535),
    "tr": (1410, 480, 1520, 535),
    "bl": (1050, 700, 1150, 785),
    "br": (1410, 700, 1520, 785),
}
SELF_WIND_BY_RED = {"tl": "N", "bl": "E", "br": "S", "tr": "W"}


def _ankan_backs(img, group) -> bool:
    """暗杠在截图里只有两张正面，两侧是大块橙色牌背；确认不是漏读的吃/碰。"""
    x0 = max(0, min(b[0] for b in group) - 120)
    x1 = min(img.shape[1], max(b[2] for b in group) + 120)
    y0 = max(0, min(b[1] for b in group) - 30)
    y1 = min(img.shape[0], max(b[3] for b in group) + 30)
    reg = img[y0:y1, x0:x1]
    if reg.size == 0:
        return False
    r = reg[..., 0].astype("int16")
    g = reg[..., 1].astype("int16")
    b = reg[..., 2].astype("int16")
    orange = (r > 175) & (g > 95) & (g < 210) & (b < 100)
    return int(orange.sum()) >= 8000


def _boxes(slots):
    """兼容 layout 的各种返回：4 元组 / (box, raised) / (box, area)。"""
    out = []
    for s in slots:
        if len(s) == 2 and isinstance(s[0], (tuple, list)):
            out.append((tuple(s[0])[:4], bool(s[1])))
        elif len(s) == 2:
            out.append(((s[0][0], s[0][1], s[0][2], s[0][3]), bool(s[1])))
        else:
            out.append((tuple(s[:4]), False))
    return out


class Recognizer:
    def __init__(self, model: str | Path | None = None, glyphs: str | Path | None = None,
                 tile_model: str | Path | None = None):
        if model is None:
            p1 = DATA / "tiles_v1.pt"
            model = (p1 if p1.exists() else DATA / "hand_cnn_v6.pt") if (p1.exists() or (DATA / "hand_cnn_v6.pt").exists()) else DATA / "hand_cnn.pt"
        self.clf = Classifier(model)
        self.tile_clf = Classifier(tile_model) if tile_model else self.clf
        self.ocr = None
        gp = Path(glyphs) if glyphs else DATA / "glyphs.npz"
        if gp.exists():
            from tools.advisor.ocr.glyphs import GlyphOCR
            try:
                self.ocr = GlyphOCR(gp)
            except Exception as exc:  # 模板库缺字段时不致命
                print(f"[recognize] glyphs disabled: {exc}")

    def _tile_names(self, crops):
        names, probs, _ = self.tile_clf.predict(crops)
        return names, probs

    def _names(self, crops):
        names, probs, _ = self.clf.predict(crops)
        fixed = []
        for n, c in zip(names, crops):
            if n in RED_NAMES and red_five(c, n[-1]):
                n = RED_NAMES[n]
            fixed.append(n)
        return fixed, probs

    # ---------- 手牌 ----------
    def _read_hand(self, img):
        slots = _boxes(L.hand_slots(img))
        if not slots:
            return [], None, 0.0
        crops = [prepare(img[y0:y1, x0:x1]) for ((x0, y0, x1, y1), _) in slots]
        names, probs = self._names(crops)
        order = sorted(range(len(slots)), key=lambda i: slots[i][0][0])
        tiles = [names[i] for i in order]
        tops = [slots[i][0][1] for i in order]
        drawn = None
        raised = [k for k in order if slots[k][1]]
        if len(raised) == 1:
            drawn = names[raised[0]]
        elif len(tiles) in (14, 11, 8, 5, 2) and tops:
            drawn = tiles[-1]
        conf = float(np.mean(probs.max(1))) if probs is not None and len(probs) else 0.0
        return tiles, drawn, conf

    # ---------- 牌河 ----------
    def _read_rivers(self, img):
        out, conf = {}, {}
        for side in SIDE_ORDER:
            slots = _boxes(L.river_slots(img, side))
            if not slots:
                out[side], conf[side] = [], 1.0
                continue
            rot = ROT[side]
            crops = [prepare(img[s[1]:s[3], s[0]:s[2]], rot=rot) for (s, _) in slots]
            names, probs = self._tile_names(crops)
            out[side] = names
            conf[side] = float(np.mean(probs.max(1))) if probs is not None and len(probs) else 0.0
        return out, conf

    # ---------- 副露 ----------
    def _read_melds(self, img):
        out = {}
        for side in SIDE_ORDER:
            if L.MELD_REGION.get(side) is None:
                out[side] = []      # TODO 缺样本，位置未标定
                continue
            slots = [tuple(int(v) for v in b[:4]) for b in L.meld_slots(img, side)]
            if side == "self":
                groups = L.self_meld_groups(img, slots)
            else:
                groups = L.group_melds(slots, min_size=3)
            melds = []
            for g in groups:
                names, probs = [], []
                for b in g:
                    crop = img[b[1]:b[3], b[0]:b[2]]
                    # 被鸣/副露的那张牌是横置的（宽>高），多朝向取置信度最高
                    rots = (ROT[side], ROT[side] + 180)
                    if crop.shape[1] > crop.shape[0] * 1.15:
                        rots = (ROT[side] + 90, ROT[side] - 90,
                                ROT[side] + 180, ROT[side])
                    best = None
                    for rr in rots:
                        n, pr, _ = self.tile_clf.predict([prepare(crop, rot=rr)])
                        v = float(pr.max(1)[0])
                        if best is None or v > best[1]:
                            best = (n[0], v)
                    name = best[0]
                    if name in RED_NAMES and red_five(crop, name[-1]):
                        name = RED_NAMES[name]
                    names.append(name)
                    probs.append(best[1])
                if not names:
                    continue
                probs = np.array(probs)
                # 暗杠只露出两张正面；四周大块橙背是识别它的依据，
                # 否则会被当成「只有 2 张的残缺副露」丢掉，整套手牌会少算 2 张。
                if len(names) == 2 and side == "self":
                    if names[0] == names[1] and _ankan_backs(img, g):
                        melds.append({"type": "ankan", "tiles": [names[0]] * 4,
                                      "confidence": round(float(probs.mean()), 3)})
                    continue
                if len(names) < 3:
                    continue
                cnt = {}
                for n in names:
                    cnt[n] = cnt.get(n, 0) + 1
                top = max(cnt, key=cnt.get)
                if len(names) >= 4:
                    kind = "kan"
                elif cnt[top] >= 3:
                    kind = "pon"
                else:
                    kind = "chi"
                conf = float(probs.mean())
                if conf < 0.5 or not (3 <= len(names) <= 4):
                    continue
                melds.append({"type": kind, "tiles": names,
                              "confidence": round(conf, 3)})
            out[side] = melds
        return out

    # ---------- 宝牌指示牌 ----------
    def _read_dora(self, img):
        slots = _boxes(L.dora_slots(img))
        if not slots:
            return []
        crops = [prepare(img[s[1]:s[3], s[0]:s[2]]) for (s, _) in slots]
        names, _ = self._names(crops)
        return names

    # ---------- 点数 / 场况 ----------
    def _read_self_wind(self, img):
        """中央四角的风标：红色那枚是东家，按红标位置推回自家自风。"""
        best, best_n = None, 0
        for key, (x0, y0, x1, y1) in SELF_WIND_BOXES.items():
            reg = img[y0:y1, x0:x1]
            r = reg[..., 0].astype(np.int16)
            g = reg[..., 1].astype(np.int16)
            b = reg[..., 2].astype(np.int16)
            n = int(((r > 120) & (g < 100) & (b < 100)).sum())
            if n > best_n:
                best, best_n = key, n
        return SELF_WIND_BY_RED.get(best) if best_n >= 100 else None

    def _read_round(self, img):
        round_info = {"bakaze": None, "kyoku": None, "jikaze": None,
                      "honba": None, "wall_left": None}
        scores = [None, None, None, None]
        if self.ocr is None:
            return scores, round_info
        try:
            ri = self.ocr.read_round(img)
            for k in ("bakaze", "kyoku", "wall_left"):
                round_info[k] = ri.get(k)
        except Exception:
            pass
        round_info["jikaze"] = self._read_self_wind(img)
        try:
            scs, _ = self.ocr.read_scores(img)
            if isinstance(scs, tuple):
                scs = scs[0]
            scores = [int(scs[i]) if scs.get(i) is not None else None for i in range(4)]
        except Exception:
            scores = [None, None, None, None]
        return scores, round_info

    # ---------- 汇总 ----------
    def recognize(self, img: np.ndarray) -> dict:
        t0 = time.perf_counter()
        if not L.is_table(img):
            return {"hand": [], "hand_drawn": None, "hand_confidence": 0.0,
                    "rivers": {k: [] for k in SIDE_ORDER}, "rivers_confidence": {},
                    "melds": {k: [] for k in SIDE_ORDER}, "dora_indicators": [],
                    "scores": [None] * 4,
                    "round": {"bakaze": None, "kyoku": None, "honba": None,
                              "wall_left": None, "dealer": None},
                    "turn": None, "table": False,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        hand, drawn, hconf = self._read_hand(img)
        rivers, rconf = self._read_rivers(img)
        melds = self._read_melds(img)
        dora = self._read_dora(img)
        scores, rnd = self._read_round(img)
        rnd["dealer"] = None  # TODO: 庄家需结合自风，暂留空
        return {
            "hand": hand,
            "hand_drawn": drawn,
            "hand_confidence": round(hconf, 3),
            "rivers": rivers,
            "rivers_confidence": {k: round(v, 3) for k, v in rconf.items()},
            "melds": melds,
            "dora_indicators": dora,
            "scores": scores,
            "round": rnd,
            "turn": None,  # TODO: 高亮/计时条
            "table": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def recognize_file(self, path: str | Path) -> dict:
        arr = np.asarray(L.norm_image(Image.open(path).convert("RGB")))
        return self.recognize(arr)


def draw_debug(arr, res, out_path):
    im = Image.fromarray(arr).convert("RGB")
    d = ImageDraw.Draw(im)
    for side in SIDE_ORDER:
        for s in _boxes(L.river_slots(arr, side)):
            d.rectangle(s[0], outline=(0, 255, 0), width=2)
        for s in _boxes(L.meld_slots(arr, side)):
            d.rectangle(s[0], outline=(255, 0, 255), width=2)
    for (b, raised) in _boxes(L.hand_slots(arr)):
        d.rectangle(b, outline=(0, 220, 255) if raised else (255, 180, 0), width=2)
    for b in _boxes(L.dora_slots(arr)):
        d.rectangle(b[0], outline=(255, 255, 0), width=2)
    im.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--glyphs", default=None)
    ap.add_argument("--debug", default=None, help="调试图输出路径（png）")
    a = ap.parse_args()
    rec = Recognizer(a.model, a.glyphs)
    arr = np.asarray(L.norm_image(Image.open(a.image).convert("RGB")))
    res = rec.recognize(arr)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    print(text)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(text, encoding="utf-8")
    if a.debug:
        Path(a.debug).parent.mkdir(parents=True, exist_ok=True)
        draw_debug(arr, res, a.debug)


if __name__ == "__main__":
    main()
