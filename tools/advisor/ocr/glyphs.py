"""中央圆盘文字 OCR：点数 / 局数 / 余牌。

做法：
- 颜色/亮度阈值得到“墨迹”二值图（青字、悬停白字、点数橙字各一路）；
- 按列投影切字，16x20 归一化；
- 模板库从“牌谱已知数值”的稳定帧自动标注后取均值附近的样本（build_templates）；
- 推理时 NCC 匹配，拼成字符串再按规则解析。

坐标（2586x1511，f0239 实测）：
  局数行  (1234,572)-(1360,622)   形如 東3局
  余牌行  (1234,626)-(1360,674)   形如 余25
  点数：self  (1232,682)-(1356,722) 正立
        right (1380,568)-(1436,676) 转 -90 读
        top   (1232,524)-(1356,564) 转 180
        left  (1112,566)-(1168,674) 转 90 读
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import layout as _L

BOX_KYOKU = _L.BOX_KYOKU
BOX_WALL = _L.BOX_WALL
BOX_SCORE = _L.BOX_SCORE
ROT_SCORE = _L.ROT_SCORE
SOURCES = ("kyoku", "wall", "score")


def ink_masks(arr: np.ndarray):
    """返回 dict: teal/bright/orange 三路墨迹。"""
    r = arr[..., 0].astype(np.int16)
    g = arr[..., 1].astype(np.int16)
    b = arr[..., 2].astype(np.int16)
    teal = (g > 105) & (b > 105) & (np.abs(g - b) < 50) & (r < 130) & (g - r > 50)
    bright = (r > 175) & (g > 175) & (b > 165) & (np.abs(r - g) < 30) & (np.abs(g - b) < 45)
    orange = (r > 165) & (g > 110) & (b < 160) & (r - b > 55) & (r - g > 25)
    return {"teal": teal, "bright": bright, "orange": orange}


def segment(mask: np.ndarray, min_w: int = 4, min_ink: int = 4):
    """按列投影切字；返回 [(x0,y0,x1,y1)]。"""
    cols = mask.sum(0)
    out = []
    s = None
    for i, v in enumerate(cols.tolist()):
        if v > 0 and s is None:
            s = i
        elif v == 0 and s is not None:
            if i - s >= min_w:
                out.append((s, i))
            s = None
    if s is not None and len(cols) - s >= min_w:
        out.append((s, len(cols)))
    glyphs = []
    for x0, x1 in out:
        sub = mask[:, x0:x1]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0 or len(xs) < min_ink:
            continue
        glyphs.append((x0, int(ys.min()), x1, int(ys.max()) + 1))
    return glyphs


def glyph_bitmap(mask: np.ndarray, box, size=(16, 20)) -> np.ndarray:
    x0, y0, x1, y1 = box
    sub = mask[y0:y1, x0:x1]
    im = Image.fromarray((sub * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    v = np.asarray(im, dtype=np.float32) / 255.0
    return (v - v.mean()) / (v.std() + 1e-6)


def _trim_cell(mask: np.ndarray, x0: int, x1: int, pad: int = 1):
    """在给定列区间内裁到墨迹 bbox（行/列都裁），避免等分切字带入空白。"""
    sub = mask[:, max(0, x0):max(0, x1)]
    ys, xs = np.nonzero(sub)
    if len(xs) == 0:
        return None
    return (max(0, x0) + max(0, int(xs.min()) - pad), int(ys.min()),
            max(0, x0) + int(xs.max()) + 1 + pad, int(ys.max()) + 1)


def score_candidates(mask: np.ndarray):
    """点数的候选切分：投影切字（宽字按中位宽再切）/ 等分 5 / 等分 4。"""
    w = mask.shape[1]
    cands = []
    segs = segment(mask, min_w=5)
    widths = [b[2] - b[0] for b in segs]
    narrow = [x for x in widths if x <= 20]
    mw = float(np.median(narrow)) if narrow else float(np.median(widths) if widths else 14)
    mw = max(9.0, mw)
    split = []
    for (x0, y0, x1, y1) in segs:
        k = max(1, int(round((x1 - x0) / mw)))
        step = (x1 - x0) / k
        for j in range(k):
            a, b = round(x0 + j * step), round(x0 + (j + 1) * step)
            t = _trim_cell(mask, a, b)
            if t:
                split.append(t)
    if 3 <= len(split) <= 6:
        cands.append(split)
    for n in (5, 4):
        xs = [(round(i * w / n), round((i + 1) * w / n)) for i in range(n)]
        boxes = [b for b in (_trim_cell(mask, a, b) for a, b in xs) if b]
        if len(boxes) == n and all((b[2] - b[0]) / max(1, b[3] - b[1]) < 0.85 and b[2] - b[0] < 32
                                   for b in boxes):
            cands.append(boxes)
    return cands


def read_raw(arr: np.ndarray, box, rot: float = 0, kind: str = "teal"):
    x0, y0, x1, y1 = box
    sub = arr[y0:y1, x0:x1]
    if rot:
        sub = np.asarray(Image.fromarray(sub).rotate(rot, expand=True))
    masks = ink_masks(sub)
    if kind == "auto":
        kind = max(masks, key=lambda k: masks[k].sum())
    mask = masks[kind]
    gl = segment(mask)
    return [glyph_bitmap(mask, g) for g in gl], mask


def parse_kyoku(text: str):
    """'東3局' -> ('東', 3)。牌谱 kyoku 从 1 开始（1=東1局）；返回原始场风汉字。"""
    if not text or len(text) < 2:
        return None
    kz = text[0]
    dig = "".join(c for c in text[1:] if c.isdigit())
    if kz not in "東南西北" or not dig:
        return None
    return kz, int(dig[0])


def parse_wall(text: str):
    dig = "".join(c for c in text if c.isdigit())
    if not dig:
        return None
    v = int(dig)
    return v if 0 <= v <= 70 else None


def kyoku_label(stt: dict, ky: int):
    """返回（场风汉字, 局数 1..4）。场风取状态里的 bakaze，不能用 kyoku 反推。"""
    bk = stt.get("bakaze") if isinstance(stt, dict) else None
    if bk in ("E", "S", "W", "N"):
        kz = "東南西北"["ESWN".index(bk)]
    else:
        kz = "東南西北"[((int(ky) - 1) // 4) % 4]
    return kz, (int(ky) - 1) % 4 + 1


def _norm_scores(v):
    """read_scores 的返回值归一成 [self, right, top, left]。"""
    if isinstance(v, tuple):
        v = v[0]
    out = [v.get(i) for i in range(4)] if isinstance(v, dict) else (list(v) if v else [None] * 4)
    return [int(x) if x is not None else None for x in out]


class GlyphOCR:
    """模板库：npz 里 labels(tag:source:char) + tpl(n,16,20)。"""

    def __init__(self, path: str | Path = "tools/advisor/data/ocr/glyphs.npz"):
        d = np.load(str(path), allow_pickle=True)
        raw = [str(x) for x in d["labels"]]
        self.tpl = d["tpl"].astype(np.float32)
        self.entries = []
        for tag in raw:
            src, ch = tag.split(":", 1) if ":" in tag else ("any", tag)
            self.entries.append((src, ch))
        self.by_src = {}
        for i, (src, ch) in enumerate(self.entries):
            self.by_src.setdefault(src, []).append(i)

    def classify_top(self, bm: np.ndarray, source: str, k: int = 3):
        idx = self.by_src.get(source) or []
        if not idx:
            return []
        t = self.tpl[idx]
        s = (t * bm[None]).sum((1, 2)) / bm.size
        out, seen = [], set()
        for i in np.argsort(-s):
            ch = self.entries[idx[int(i)]][1]
            if ch in seen:
                continue
            seen.add(ch)
            out.append((ch, float(s[int(i)])))
            if len(out) >= k:
                break
        return out

    def classify(self, bm: np.ndarray, source: str):
        top = self.classify_top(bm, source, 1)
        return top[0] if top else (None, 0.0)

    def read(self, arr, box, rot=0, source="auto", kind="auto"):
        bms, mask = read_raw(arr, box, rot, kind)
        if source == "auto":
            source = "wall"
        labels, scores = [], []
        for bm in bms:
            lab, sc = self.classify(bm, source)
            labels.append(lab)
            scores.append(sc)
        return "".join(x for x in labels if x), scores, mask

    def read_scores(self, arr):
        # 每个座位保留多个候选（切分方式/数字可能错，单靠置信度容易把 13000 读成
        # 73000）。四家点数加起来应等于 100000 减去场上立直棒，因此用总分约束做
        # 全局选择；分数都是 100 的倍数。
        cands, confs = [], []
        for seat in range(4):
            x0, y0, x1, y1 = BOX_SCORE[seat]
            sub = arr[y0:y1, x0:x1]
            if ROT_SCORE[seat]:
                sub = np.asarray(Image.fromarray(sub).rotate(ROT_SCORE[seat], expand=True))
            mask = ink_masks(sub)["orange"]
            best_by_val = {}

            def add_candidate(labels, scores):
                if len(labels) != len(scores) or len(labels) < 3:
                    return
                text = "".join(labels)
                if not text.isdigit():
                    return
                val = int(text)
                if not 0 <= val <= 100000:
                    return
                sc = float(np.mean(scores))
                if sc > best_by_val.get(val, (-2.0,))[0]:
                    best_by_val[val] = (sc, text)

            for cells in score_candidates(mask):
                tops = [self.classify_top(glyph_bitmap(mask, box), "score", 5)
                        for box in cells]
                if any(not t for t in tops):
                    continue
                base_labels = [t[0][0] for t in tops]
                base_scores = [t[0][1] for t in tops]
                add_candidate(base_labels, base_scores)
                # 单个数字最容易混淆（旋转后 1/7 的笔画很窄）；把每位第 2/3 候选
                # 也作为候选交给总分约束挑选。
                for i, t in enumerate(tops):
                    for lab, sc in t[1:]:
                        if lab is None or lab == base_labels[i]:
                            continue
                        labels = list(base_labels)
                        scores = list(base_scores)
                        labels[i], scores[i] = lab, sc
                        add_candidate(labels, scores)
            ranked = sorted(best_by_val.items(), key=lambda kv: -kv[1][0])[:16]
            cands.append([(v, t, s) for v, (s, t) in ranked])
            confs.append(ranked[0][1][0] if ranked else 0.0)

        out = {}
        conf = {}
        # 16 个候选/家直接 product 是 6.5 万组合，还要每组 np.mean；
        # 这里用 meet-in-the-middle，只查四家总分 98000/99000/100000
        # （100000 - 场上立直棒，必为 1000 倍数）。
        lists = [c or [(None, "", -2.0)] for c in cands]
        pairs23 = {}
        for a in lists[2]:
            if a[0] is None:
                continue
            for b in lists[3]:
                if b[0] is None:
                    continue
                v = a[0] + b[0]
                sc = a[2] + b[2]
                if v not in pairs23 or sc > pairs23[v][0]:
                    pairs23[v] = (sc, (a, b))
        best_combo = None
        best_obj = None
        for a in lists[0]:
            if a[0] is None:
                continue
            for b in lists[1]:
                if b[0] is None:
                    continue
                v01 = a[0] + b[0]
                s01 = a[2] + b[2]
                for total in (98000, 99000, 100000):
                    pair = pairs23.get(total - v01)
                    if pair is None:
                        continue
                    score = (s01 + pair[0]) * 0.25 + 10.0 - abs(total - 100000) * 1e-6
                    if best_obj is None or score > best_obj:
                        best_obj = score
                        best_combo = (a, b) + pair[1]
        if best_combo is not None:
            for seat, (v, _t, s) in enumerate(best_combo):
                out[seat], conf[seat] = int(v), float(s)
        else:
            for seat, c in enumerate(cands):
                if c:
                    out[seat], conf[seat] = int(c[0][0]), float(c[0][2])
        return out, conf

    def read_all(self, arr):
        """一次性读中央圆盘：局数/余牌/四家点数。"""
        info = {}
        try:
            info.update(self.read_round(arr))
        except Exception:
            info.setdefault("kyoku", None)
            info.setdefault("wall_left", None)
        try:
            info["scores"] = _norm_scores(self.read_scores(arr))
        except Exception:
            info["scores"] = [None] * 4
        return info

    def read_round(self, arr):
        info = {"bakaze": None, "kyoku": None, "wall_left": None}
        text, sc, _ = self.read(arr, BOX_KYOKU, 0, source="kyoku", kind="auto")
        ky = parse_kyoku(text)
        if ky:
            info["bakaze"], info["kyoku"] = ky
        info["kyoku_text"] = text
        info["kyoku_conf"] = float(np.mean(sc)) if sc else 0.0
        # 余牌行：青字“余 XX”，数字字体与点数相同（复用 score 模板），
        # “余”字比数字宽（33px vs ~24px）且模板分数很低，直接跳过。
        x0, y0, x1, y1 = BOX_WALL
        sub = arr[y0:y1, x0:x1]
        mask = ink_masks(sub)["teal"]
        cells = segment(mask, min_w=6)
        digits, scs = [], []
        for box in cells:
            w = box[2] - box[0]
            lab, s = self.classify(glyph_bitmap(mask, box), "score")
            if lab is None or w > 28 or s < 0.35:
                continue
            digits.append(lab)
            scs.append(s)
        wtext = "".join(digits)
        info["wall_left"] = int(wtext) if wtext and 0 <= int(wtext) <= 70 else None
        info["wall_text"] = wtext
        info["wall_conf"] = float(np.mean(scs)) if scs else 0.0
        return info


def build_templates(session: Path, paipu: Path, out: Path, offset: float = 9.0,
                    max_frames: int = 2000, stable: float = 1.2) -> None:
    """用牌谱已知值给稳定帧的文字打标签，聚合成模板库。"""
    import json

    from . import layout as L
    from .paipu_state import snapshots, state_at
    from .expand_dataset import _sig

    doc = json.loads(Path(paipu).read_text(encoding="utf-8"))
    start = int(doc["head"]["start_time"])
    snaps = snapshots(paipu, me=3)
    acc = {s: {} for s in SOURCES}
    seen = 0
    for jp in sorted((Path(session) / "frames").glob("*.json"))[:max_frames]:
        meta = json.loads(jp.read_text(encoding="utf-8"))
        ts = meta.get("ts")
        img_p = jp.with_suffix(".jpg")
        if not ts or not img_p.exists():
            continue
        content = ts - start + offset
        st = state_at(snaps, start + content)
        a = state_at(snaps, start + content - stable)
        b = state_at(snaps, start + content + stable)
        if st is None or a is None or b is None:
            continue
        if _sig(a["state"]) != _sig(st["state"]) or _sig(b["state"]) != _sig(st["state"]):
            continue
        arr = np.asarray(L.norm_image(Image.open(img_p).convert("RGB")))
        stt = st["state"]
        # 点数（橙字）
        for seat in range(4):
            sc = (stt.get("scores") or [None] * 4)[seat]
            if sc is None:
                continue
            text = str(abs(int(sc)))
            bms, _ = read_raw(arr, BOX_SCORE[seat], ROT_SCORE[seat], "orange")
            if len(bms) == len(text):
                for bm, ch in zip(bms, text):
                    acc["score"].setdefault(ch, []).append(bm)
        # 余牌（青字，去掉“余”）
        wall = stt.get("wall_left")
        if wall is not None:
            bms, _ = read_raw(arr, BOX_WALL, 0, "auto")
            text = str(int(wall))
            if len(bms) == len(text) + 1:
                acc["wall"].setdefault("余", []).append(bms[0])
                for bm, ch in zip(bms[1:], text):
                    acc["wall"].setdefault(ch, []).append(bm)
        # 局数：kyoku 从 1 开始；场风必须用状态里的 bakaze（E/S/W/N）。
        # 不能用 (kyoku-1)//4 反推——kyoku 只有 1..4，南场会被误标成東，
        # 导致模板库永远没有“南”，南风场被识别成东风场。
        ky = stt.get("kyoku")
        if isinstance(ky, (int, float)) and int(ky) >= 1:
            bakaze, ju = kyoku_label(stt, int(ky))
            bms, _ = read_raw(arr, BOX_KYOKU, 0, "auto")
            if len(bms) == 3:
                for bm, ch in zip(bms, (bakaze, str(ju), "局")):
                    acc["kyoku"].setdefault(ch, []).append(bm)
        seen += 1
    labels, tpls = [], []
    for src, dd in acc.items():
        for ch, arrs in dd.items():
            if len(arrs) < 3:
                continue
            a = np.stack(arrs)
            mean = a.mean(0)
            sc = (a.reshape(len(a), -1) @ mean.ravel()) / mean.size
            for j in np.argsort(-sc)[:3]:
                labels.append(f"{src}:{ch}")
                tpls.append(a[j])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, labels=np.asarray(labels), tpl=np.stack(tpls).astype(np.float32))
    print(f"glyph templates: {len(labels)} from {seen} stable frames -> {out}")
    for src in SOURCES:
        print(f"  {src}: " + "".join(sorted(ch for s, ch in (x.split(':', 1) for x in labels) if s == src)))
