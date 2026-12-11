"""打完后整体过一遍：逐帧纠错，保存 label，并统计自动识别的准确率。

用法：
  python3 tools/advisor/review.py --session tools/advisor/data/2026-12-11-a
  python3 tools/advisor/review.py --session ... --start 1

操作：
  S / 保存并下一张；A / 上一张；空格 / 跳过；Esc 退出。
  手牌、牌河、副露都是文本输入，格式见下方提示；保存时会做合法性校验。

后置：label 与 auto 对比生成 accuracy.json（每字段一致率 + 整帧一致率）。
"""
from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from tools.advisor import schema, session
from .schema import FrameState, Meld, River

_ENGINE = None


def _engine():
    """懒加载 librp.so；失败则返回 None（标注不因编码失败而中断）。"""
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE or None
    try:
        from tools.advisor import bridge
        so = Path(__file__).resolve().parents[2] / "build" / "librp.so"
        _ENGINE = bridge.Engine(str(so), 4) if so.exists() else False
    except Exception:  # noqa: BLE001
        _ENGINE = False
    return _ENGINE or None

RIVER_HINT = "1m 2p* 3s!（*摸切，!立直宣言牌）"
MELD_HINT = "chi:1m2m3m; pon:5p5p5p; ankan:7s7s7s7s"


def parse_river(text: str) -> list[River]:
    out = []
    toks = text.replace(",", " ").replace("，", " ").split()
    for tok in toks:
        tsumo = tok.endswith("*")
        riichi = tok.endswith("!")
        t = tok.rstrip("*!")
        if not t:
            raise ValueError(f"无法解析牌河 token: {tok!r}")
        out.append(River(schema.norm_tile(t), tsumo, riichi))
    return out


def format_river(river: list[River]) -> str:
    return " ".join(r.tile + ("*" if r.tsumogiri else "") + ("!" if r.riichi else "") for r in river)


def parse_melds(text: str) -> list[Meld]:
    out = []
    for chunk in [c.strip() for c in text.replace("；", ";").replace(",", ";").split(";") if c.strip()]:
        if ":" not in chunk:
            raise ValueError(f"副露缺少类型: {chunk!r}")
        typ, tiles = chunk.split(":", 1)
        typ = typ.strip().lower()
        if typ not in ("chi", "pon", "daiminkan", "ankan", "kakan"):
            raise ValueError(f"未知副露类型: {typ!r}")
        out.append(Meld(typ, schema.parse_tiles(tiles)))
    return out


def format_melds(melds: list[Meld]) -> str:
    return "; ".join(f"{m.type}:{' '.join(m.tiles)}" for m in melds)


class App:
    def __init__(self, root: tk.Tk, sess: Path, start: int | None):
        self.root = root
        self.sess = sess
        self.frames = session.list_frames(sess)
        if not self.frames:
            raise SystemExit(f"{sess} 下没有帧")
        self.pos = 0
        if start:
            while self.pos < len(self.frames) and self.frames[self.pos] < start:
                self.pos += 1
        self.state = FrameState()
        self.payload: dict = {}
        self.img = None  # ImageTk 引用

        root.title(f"review · {sess.name}")
        root.geometry("1500x920")
        self._build()
        self.load(self.pos)
        root.bind("<KeyPress-s>", lambda e: self.save_and_next())
        root.bind("<KeyPress-a>", lambda e: self.prev())
        root.bind("<KeyPress-space>", lambda e: self.skip())
        root.bind("<Escape>", lambda e: root.destroy())

    # ---------- UI ----------
    def _build(self):
        left = tk.Frame(self.root)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(left, bg="#222", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self._draw_image())
        self.status = tk.Label(left, anchor="w", justify="left", font=("Menlo", 10), bg="#f4f1ea")
        self.status.pack(fill=tk.X)

        right = tk.Frame(self.root, width=430)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        self.head = tk.Label(right, text="", anchor="w", font=("Menlo", 12, "bold"))
        self.head.pack(fill=tk.X, padx=8, pady=6)

        grid = tk.Frame(right)
        grid.pack(fill=tk.X, padx=8)
        self.vars = {}
        fields = [("bakaze", 3), ("kyoku", 3), ("honba", 6), ("kyotaku", 6),
                  ("jikaze", 3), ("wall_left", 9)]
        for i, (k, w) in enumerate(fields):
            tk.Label(grid, text=k, anchor="w").grid(row=i // 3, column=(i % 3) * 2, sticky="w")
            v = tk.StringVar()
            tk.Entry(grid, textvariable=v, width=w).grid(row=i // 3, column=(i % 3) * 2 + 1, padx=2, pady=1)
            self.vars[k] = v

        tk.Label(right, text="scores（自/下/对/上）", anchor="w").pack(fill=tk.X, padx=8, pady=(6, 0))
        self.scores_var = tk.StringVar()
        tk.Entry(right, textvariable=self.scores_var).pack(fill=tk.X, padx=8)

        tk.Label(right, text="手牌\n" + RIVER_HINT.split("（")[0], anchor="w", justify="left").pack(fill=tk.X, padx=8, pady=(6, 0))
        tk.Label(right, text="例：1m 1m 5mr 3p 3p 7s E", anchor="w", fg="#888").pack(fill=tk.X, padx=8)
        self.hand_var = tk.StringVar()
        tk.Entry(right, textvariable=self.hand_var).pack(fill=tk.X, padx=8)

        tk.Label(right, text="牌河（0=自家 1=下家 2=对家 3=上家）\n" + RIVER_HINT,
                 anchor="w", justify="left").pack(fill=tk.X, padx=8, pady=(6, 0))
        self.river_vars = []
        for seat in range(4):
            v = tk.StringVar()
            tk.Entry(right, textvariable=v).pack(fill=tk.X, padx=8, pady=1)
            self.river_vars.append(v)

        tk.Label(right, text="副露（每座位一组，分号分隔）\n" + MELD_HINT,
                 anchor="w", justify="left").pack(fill=tk.X, padx=8, pady=(6, 0))
        self.meld_vars = []
        for seat in range(4):
            v = tk.StringVar()
            tk.Entry(right, textvariable=v).pack(fill=tk.X, padx=8, pady=1)
            self.meld_vars.append(v)

        tk.Label(right, text="宝牌指示 / 本手动作（可选）", anchor="w").pack(fill=tk.X, padx=8, pady=(6, 0))
        self.dora_var = tk.StringVar()
        tk.Entry(right, textvariable=self.dora_var).pack(fill=tk.X, padx=8)
        self.action_var = tk.StringVar()
        tk.Entry(right, textvariable=self.action_var).pack(fill=tk.X, padx=8, pady=1)

        btns = tk.Frame(right)
        btns.pack(fill=tk.X, padx=8, pady=8)
        tk.Button(btns, text="保存并下一张 (S)", command=self.save_and_next).pack(side=tk.LEFT)
        tk.Button(btns, text="跳过 (空格)", command=self.skip).pack(side=tk.LEFT, padx=4)
        tk.Button(btns, text="上一张 (A)", command=self.prev).pack(side=tk.LEFT)

    # ---------- 数据 ----------
    def load(self, pos: int):
        if pos < 0 or pos >= len(self.frames):
            self.status.config(text="已到边界")
            return
        self.pos = pos
        idx = self.frames[pos]
        self.payload = session.load_sidecar(self.sess, idx)
        raw = self.payload.get("label") or self.payload.get("auto") or {}
        self.state = FrameState.from_dict(raw) if raw else FrameState()
        self._fill()
        self._draw_image()
        src = "label" if self.payload.get("label") else ("auto" if self.payload.get("auto") else "empty")
        self.head.config(text=f"帧 {pos+1}/{len(self.frames)}  f{idx:04d}  来源={src}  ts={self.payload.get('ts', 0):.0f}")
        self._update_status()

    def _fill(self):
        for k, v in self.vars.items():
            v.set(str(getattr(self.state, k)))
        self.scores_var.set(" ".join(str(x) for x in self.state.scores))
        self.hand_var.set(" ".join(self.state.hand))
        for seat in range(4):
            self.river_vars[seat].set(format_river(self.state.rivers[seat]))
            self.meld_vars[seat].set(format_melds(self.state.melds[seat]))
        self.dora_var.set(" ".join(self.state.dora))
        self.action_var.set(self.payload.get("action") or "")

    def _collect(self) -> FrameState:
        st = self.state
        st.bakaze = self.vars["bakaze"].get().strip() or "E"
        st.kyoku = int(self.vars["kyoku"].get())
        st.honba = int(self.vars["honba"].get())
        st.kyotaku = int(self.vars["kyotaku"].get())
        st.jikaze = self.vars["jikaze"].get().strip() or "E"
        st.wall_left = int(self.vars["wall_left"].get())
        sc = [int(x) for x in self.scores_var.get().split()]
        if len(sc) != 4:
            raise ValueError("scores 需要 4 个整数")
        st.scores = sc
        st.hand = schema.parse_tiles(self.hand_var.get())
        st.rivers = [parse_river(v.get()) for v in self.river_vars]
        st.melds = [parse_melds(v.get()) for v in self.meld_vars]
        st.dora = schema.parse_tiles(self.dora_var.get())
        st.validate()
        return st

    def _save(self) -> bool:
        try:
            st = self._collect()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("校验失败", str(e))
            return False
        idx = self.frames[self.pos]
        self.payload["label"] = st.to_dict()
        self.payload["action"] = self.action_var.get().strip()
        self._embed(idx, st)
        session.save_sidecar(self.sess, idx, self.payload)
        return True

    def _embed(self, idx: int, st: FrameState):
        eng = _engine()
        if eng is None:
            return
        try:
            import numpy as np
            from tools.advisor import bridge
            obs, mask, _ = bridge.encode_state(eng, st.to_dict())
            base = session.sidecar_path(self.sess, idx)
            np.save(base.with_suffix(".obs.npy"), obs)
            base.with_suffix(".mask.bin").write_bytes(mask)
        except Exception as e:  # noqa: BLE001
            self.status.config(text=f"obs 编码失败（不影响标注）: {e}")

    # ---------- 交互 ----------
    def save_and_next(self):
        if not self._save():
            return
        if self.pos + 1 >= len(self.frames):
            self._summary()
            return
        self.load(self.pos + 1)

    def skip(self):
        if self.pos + 1 < len(self.frames):
            self.load(self.pos + 1)

    def prev(self):
        if self.pos > 0:
            self.load(self.pos - 1)

    def _draw_image(self):
        img = session.image_path(self.sess, self.frames[self.pos])
        try:
            from PIL import Image, ImageTk
            im = Image.open(img)
            w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
            if w < 10 or h < 10:
                return
            scale = min(w / im.width, h / im.height, 1.0)
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))))
            self.img = ImageTk.PhotoImage(im)
            self.canvas.delete("all")
            self.canvas.create_image(w // 2, h // 2, image=self.img)
        except Exception:
            self.canvas.delete("all")
            self.canvas.create_text(20, 20, anchor="nw", fill="#ccc",
                                    text=f"{img}\n(未安装 Pillow，无法显示预览)")

    def _update_status(self):
        auto = self.payload.get("auto")
        msg = f"{session.load_meta(self.sess).get('name', '')}  区域={session.load_meta(self.sess).get('region')}"
        if auto:
            try:
                a = FrameState.from_dict(auto)
                lab = self.state
                ok = compare(a, lab)
                msg += f"\n自动识别一致: {ok:.0f}%（逐字段）"
            except Exception:  # noqa: BLE001
                pass
        self.status.config(text=msg)

    def _summary(self):
        n = len(self.frames)
        acc = summarize(self.sess)
        messagebox.showinfo("完成", f"{n} 帧已过完\n{sess_accuracy_path(self.sess)}\n" + acc)
        self.root.destroy()


def compare(a: FrameState, b: FrameState) -> float:
    """字段级一致率（手牌/牌河/副露按多重集合，整字段全对才算）。"""
    fields = ["bakaze", "kyoku", "honba", "kyotaku", "jikaze", "wall_left", "scores", "dora"]
    ok = [getattr(a, k) == getattr(b, k) for k in fields]
    ok.append(sorted(a.hand) == sorted(b.hand))
    for seat in range(4):
        ok.append(sorted((r.tile, r.tsumogiri) for r in a.rivers[seat]) ==
                  sorted((r.tile, r.tsumogiri) for r in b.rivers[seat]))
        ok.append([(m.type, tuple(sorted(m.tiles))) for m in a.melds[seat]] ==
                  [(m.type, tuple(sorted(m.tiles))) for m in b.melds[seat]])
    ok.append(a.riichi == b.riichi)
    return 100.0 * sum(ok) / len(ok)


def sess_accuracy_path(sess: Path) -> Path:
    return sess / "accuracy.json"


def summarize(sess: Path) -> str:
    rows = []
    for idx in session.list_frames(sess, only_labeled=True):
        p = session.load_sidecar(sess, idx)
        if not p.get("auto"):
            continue
        a = FrameState.from_dict(p["auto"])
        b = FrameState.from_dict(p["label"])
        rows.append(compare(a, b))
    if not rows:
        return "（本会话没有 auto 标签，无法统计识别准确率）"
    s = f"自动识别：{len(rows)} 帧有 auto，逐字段平均 {sum(rows)/len(rows):.1f}%，整帧全对 {100*sum(1 for x in rows if x>99.9)/len(rows):.1f}%"
    sess_accuracy_path(sess).write_text(str(rows), encoding="utf-8")
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--start", type=int, default=None)
    args = ap.parse_args(argv)
    root = tk.Tk()
    App(root, Path(args.session), args.start)
    root.mainloop()
    print(summarize(Path(args.session)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
