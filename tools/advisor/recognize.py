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
import itertools
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.advisor.ocr import layout as L
from tools.advisor.ocr.tiles import Classifier, canon, prepare, red_five

OCR_DIR = Path(__file__).resolve().parent / "ocr"
DATA = Path(__file__).resolve().parent / "data" / "ocr"
# 各家牌面在画面上的朝向（PIL rotate 角度，逆时针为正）
ROT = {"self": 0, "right": 270, "top": 180, "left": 90}
SIDE_ORDER = ("self", "right", "top", "left")
SEAT_KEYS = ("self", "right", "top", "left")
RED_NAMES = {"5m": "5mr", "5p": "5pr", "5s": "5sr"}

# 中央桌框四角的自风标记。红色那枚是东家（庄家）；红标位置 → 自家自风。
# 位置是 2586x1511 归一化坐标。庄家在自家（E）、左家（S）、对家（W）、右家（N）
# 分别对应 bl / tl / tr / br。注意旧校准把 paipu 的 (ju-me)%4 当成了真值，
# 而那个公式把 S/N 对调；此映射 2026-01-02 按牌谱座次/真实帧复核后修正。
SELF_WIND_BOXES = {
    "tl": (1050, 480, 1150, 535),
    "tr": (1410, 480, 1520, 535),
    "bl": (1050, 700, 1150, 785),
    "br": (1410, 700, 1520, 785),
}
SELF_WIND_BY_RED = {"tl": "S", "bl": "E", "br": "N", "tr": "W"}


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
    return int(orange.sum()) >= 6000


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
                 tile_model: str | Path | None = None, meld_model: str | Path | None = None):
        if model is None:
            p1 = DATA / "tiles_v1.pt"
            model = (p1 if p1.exists() else DATA / "hand_cnn_v6.pt") if (p1.exists() or (DATA / "hand_cnn_v6.pt").exists()) else DATA / "hand_cnn.pt"
        self.clf = Classifier(model)
        if tile_model is None:
            # 河/副露用当日样本微调后的分类器（若已生成）；手牌仍用主模型。
            p3 = DATA / "tiles_v3.pt"
            if p3.exists():
                tile_model = p3
        self.tile_clf = Classifier(tile_model) if tile_model else self.clf
        self.meld_clf = Classifier(meld_model) if meld_model else self.tile_clf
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
        out, conf, indices = {}, {}, {}
        for side in SIDE_ORDER:
            slot_items = L.river_slots(img, side, with_index=True)
            slots = _boxes([b for _, b in slot_items])
            idxs = [int(i) for i, _ in slot_items]
            if not slots:
                out[side], conf[side], indices[side] = [], 1.0, []
                continue
            rot = ROT[side]
            # 左右/对家牌河里的最后一张会转回正面显示（不是该家的固定朝向），
            # 且左家牌河随 y 有轻微斜移，固定格位裁到牌边会少字/读错。
            # 用连通域找到实际牌面，按最近格位吸附取 crop；数量仍由格位决定。
            faces = []
            if side != "self":
                for f in L._faces_in(img, L.RIVER_REGION[side], min_area=1200, min_side=20,
                                     strict=True):
                    b = tuple(int(v) for v in f[:4])
                    if side in ("left", "right"):
                        if b[2] - b[0] < 45 or (b[2] - b[0]) <= (b[3] - b[1]):
                            continue
                    else:
                        if b[3] - b[1] < 45:
                            continue
                    faces.append(b)
            used = set()
            crops = []
            kept_idx = []
            for (s, _), idx in zip(slots, idxs):
                box = s
                if faces:
                    c = ((s[0] + s[2]) / 2, (s[1] + s[3]) / 2)
                    best, bd = None, 1e9
                    for k, f in enumerate(faces):
                        if k in used:
                            continue
                        d = ((f[0] + f[2]) / 2 - c[0]) ** 2 + ((f[1] + f[3]) / 2 - c[1]) ** 2
                        if d < bd:
                            best, bd = k, d
                    if best is None or bd >= 45 * 45:
                        # 格位没吸附到真实牌面 = 空槽/高亮残影（例如左家牌河尾部
                        # 的幽灵白板 P，2027-01-02 19:25/19:34/19:42）。不能用
                        # 槽位原图硬分类，否则整条河的平均置信度反而正常（>0.9），
                        # 会被当作新弃牌提交给 Tracker/LiveModel。
                        continue
                    used.add(best)
                    box = faces[best]
                crops.append(box)
                kept_idx.append(idx)
            rots = (0,) if side == "self" else (rot, 0)
            best_names, best_probs = [], []
            for b in crops:
                crop = img[b[1]:b[3], b[0]:b[2]]
                best_name, best_score = "?", -1.0
                for rr in rots:
                    n1, p1 = self._tile_names([prepare(crop, rot=rr)])
                    sc = float(p1.max(1)[0]) if p1 is not None and len(p1) else 0.0
                    if sc > best_score:
                        best_name, best_score = n1[0], sc
                best_names.append(best_name)
                best_probs.append(max(0.0, best_score))
            out[side] = best_names
            conf[side] = float(np.mean(best_probs)) if best_probs else 0.0
            indices[side] = kept_idx
        return out, conf, indices

    # ---------- 副露 ----------
    def _read_melds(self, img):
        out = {}
        for side in SIDE_ORDER:
            if L.MELD_REGION.get(side) is None:
                out[side] = []      # TODO 缺样本，位置未标定
                continue
            slots = [tuple(int(v) for v in b[:4]) for b in L.meld_slots(img, side)]
            if side == "self":
                group_variants = [L.self_meld_groups(img, slots)]
            elif side in ("left", "right"):
                # 7/10 张竖排副露可能是 3+4 或 4+3（别家杠以 4 张正面显示），
                # 多给几个分组，让牌面分类器选最像合法副露的那个。
                group_variants = L.group_melds_vertical_variants(slots, img, min_size=3)
            else:
                # 对家副露横排在桌沿，相邻两组之间间隙很小，group_melds 会
                # 把 6/7/9/10 张并成一组；枚举所有 3/4 张切法，再交给牌面
                # 置信度选最佳（具体原因见 layout.group_melds_horizontal_variants）。
                group_variants = L.group_melds_horizontal_variants(slots, min_size=3)

            cand_cache = {}

            def box_candidates(b):
                if b in cand_cache:
                    return cand_cache[b]
                crop = img[b[1]:b[3], b[0]:b[2]]
                # 被鸣/副露的牌可能横置；左右两家的整组牌也会旋转，枚举四个方向。
                rots = (ROT[side], ROT[side] + 180)
                if crop.shape[1] > crop.shape[0] * 1.15:
                    rots = (ROT[side] + 90, ROT[side] - 90,
                            ROT[side] + 180, ROT[side])
                cand = {}
                for rr in rots:
                    _, pr, _ = self.meld_clf.predict([prepare(crop, rot=rr)])
                    probs = pr[0]
                    for j in np.argsort(-probs)[:12]:
                        nm = self.meld_clf.classes[int(j)]
                        sc = float(probs[j])
                        if sc > cand.get(nm, -1.0):
                            cand[nm] = sc
                res = sorted(cand.items(), key=lambda kv: -kv[1])[:12]
                cand_cache[b] = res
                return res

            def meld_valid(labels):
                bases = [canon(x) for x in labels]
                if len(set(bases)) == 1:
                    return True
                if len(labels) == 3 and all(
                        len(x) == 2 and x[1] in "mps" for x in bases):
                    nums = sorted(int(x[0]) for x in bases)
                    return (len({x[1] for x in bases}) == 1
                            and len(set(nums)) == 3 and nums[2] - nums[0] == 2)
                return False

            def decode_group(g):
                # 一张副露最多 4 张；超过 4 张说明区域/分组异常，宁可跳过也不做
                # 组合爆炸（历史上 7 张一组曾导致单帧 OCR 卡 20 秒）。
                if not (2 <= len(g) <= 4):
                    return None
                ranked = [box_candidates(b) for b in g]
                if not ranked or any(not r for r in ranked):
                    return None
                # 先取各牌在四个朝向中的候选，再在「整组必须是一组吃/碰/杠」
                # 的约束下解码；单张牌方向/置信度接近时不会拼出乱七八糟的牌型。
                # 组合数也设硬上限，防止将来区域变化再次拖死实时识别。
                combos = 1
                for r in ranked:
                    combos *= len(r)
                best = None
                if combos <= 60000:
                    for combo in itertools.product(*ranked):
                        labels = [c[0] for c in combo]
                        if not meld_valid(labels):
                            continue
                        conf = float(np.mean([c[1] for c in combo]))
                        bases = [canon(x) for x in labels]
                        # 候选表扩大后，凑出来的顺子明显多于刻子；用很小的先验抵消
                        # 这种组合数偏差（顺序仍由置信度主导）。
                        if len(set(bases)) == 1:
                            conf += 0.03
                        if best is None or conf > best[0]:
                            best = (conf, labels)
                if best is None:
                    names = [r[0][0] for r in ranked]
                    probs = np.array([r[0][1] for r in ranked])
                    conf = float(probs.mean())
                else:
                    conf, names = best
                    probs = np.ones(len(names)) * conf

                # 暗杠只露出两张正面；四周大块橙背是识别它的依据，
                # 否则会被当成「只有 2 张的残缺副露」丢掉，整套手牌会少算 2 张。
                if len(names) == 2:
                    if canon(names[0]) == canon(names[1]) and _ankan_backs(img, g):
                        # 暗杠在别家也只露出两张正面 + 两侧橙背；不要把它
                        # 当成 4 张正面的大明杠（否则实时模型会错误补摸牌）。
                        return {"type": "ankan",
                                "tiles": [names[0]] * 4,
                                "confidence": round(float(probs.mean()), 3)}
                    return None
                if len(names) < 3:
                    return None
                bases = [canon(n) for n in names]
                cnt = {}
                for n in bases:
                    cnt[n] = cnt.get(n, 0) + 1
                top = max(cnt, key=cnt.get)
                if len(names) >= 4:
                    kind = "kan"
                elif cnt[top] >= 3:
                    kind = "pon"
                else:
                    kind = "chi"
                if conf < 0.15 or not (3 <= len(names) <= 4):
                    return None
                return {"type": kind, "tiles": names,
                        "confidence": round(conf, 3)}

            best_melds, best_score = [], -1.0
            for groups in group_variants:
                cur, score = [], 0.0
                for g in groups:
                    m = decode_group(g)
                    if m is not None:
                        cur.append(m)
                        score += float(m["confidence"]) * len(m["tiles"])
                # 同分时优先覆盖更多副露、再用置信度；避免 3+4 分组丢掉一张杠。
                key = (len(cur), score)
                if key > (len(best_melds), best_score):
                    best_melds, best_score = cur, score
            out[side] = best_melds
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
                    "river_indices": {k: [] for k in SIDE_ORDER},
                    "melds": {k: [] for k in SIDE_ORDER}, "dora_indicators": [],
                    "scores": [None] * 4,
                    "round": {"bakaze": None, "kyoku": None, "honba": None,
                              "wall_left": None, "dealer": None},
                    "turn": None, "table": False,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        hand, drawn, hconf = self._read_hand(img)
        rivers, rconf, rindex = self._read_rivers(img)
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
            "river_indices": rindex,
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
