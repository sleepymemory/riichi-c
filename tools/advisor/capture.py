"""打牌时用：按热键截一张牌桌，落盘为 fNNNN.png + 侧车 json。

用法（在跑客户端的那台机器上）：
  python3 tools/advisor/capture.py --name 2026-12-11-a --region 100,80,1600,1000
  python3 tools/advisor/capture.py --name test --fullscreen
  python3 tools/advisor/capture.py --name test --region ... --once   # 只截一张，自检布局

热键默认 F8；每按一次 = 一个决策点的一帧。按 F9 结束。
没装 pynput 时退化为"终端里按回车截图、输入 q 退出"。

截图只写磁盘，不做识别、不碰客户端进程；识别/纠错在 review.py 里离线做。
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

from tools.advisor import session


def grab(region: tuple[int, int, int, int] | None) -> bytes:
    """返回 PNG 字节。依次尝试 PIL.ImageGrab、mss、scrot。"""
    errs = []
    try:
        from PIL import ImageGrab
        im = ImageGrab.grab(bbox=region) if region else ImageGrab.grab()
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
    except Exception as e:  # noqa: BLE001
        errs.append(f"PIL: {e}")
    try:
        import mss  # type: ignore
        with mss.mss() as sct:
            mon = {"left": 0, "top": 0, "width": sct.monitors[1]["width"], "height": sct.monitors[1]["height"]}
            if region:
                mon = {"left": region[0], "top": region[1], "width": region[2], "height": region[3]}
            shot = sct.grab(mon)
            from PIL import Image
            im = Image.frombytes("RGB", shot.size, shot.rgb)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()
    except Exception as e:  # noqa: BLE001
        errs.append(f"mss: {e}")
    raise RuntimeError("截图失败，请安装 Pillow（或 mss）：" + " | ".join(errs))


def parse_region(s: str) -> tuple[int, int, int, int]:
    parts = [int(x) for x in s.replace("x", ",").split(",") if x.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("region 需要 4 个整数：x,y,w,h")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("w/h 必须为正")
    return x, y, w, h


def run_continuous(args) -> int:
    """连续抓帧：fps 帧率、去重阈值 diff；Ctrl-C/F9 结束。返回 0。"""
    import numpy as np
    from PIL import Image
    sess = session.new_session(args.root, args.name, {
        "region": args.region, "scale": args.scale, "mode": "continuous",
        "fps": args.fps, "diff": args.diff,
    })
    print(f"[capture] session = {sess}")
    print(f"[capture] continuous fps={args.fps} diff={args.diff}; F9/Ctrl-C 结束")
    n_saved = n_grabbed = 0
    last = None
    stop = False
    try:
        while not stop:
            t0 = time.time()
            try:
                raw = grab(args.region)
            except Exception as e:  # noqa: BLE001
                print(f"[capture] grab failed: {e}")
                time.sleep(1.0 / max(1.0, args.fps))
                continue
            n_grabbed += 1
            im = Image.open(io.BytesIO(raw)).convert("L").resize((160, 90))
            arr = np.asarray(im, dtype=np.float32)
            changed = last is None or float(np.abs(arr - last).mean()) > args.diff
            last = arr
            if changed:
                n_saved += 1
                session.save_frame(sess, n_saved, raw, ts=time.time())
            dt = time.time() - t0
            time.sleep(max(0.0, 1.0 / max(1.0, args.fps) - dt))
    except KeyboardInterrupt:
        pass
    print(f"[capture] done: grabbed {n_grabbed}, saved {n_saved}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).parent / "data"), help="会话根目录")
    ap.add_argument("--name", default=time.strftime("%Y-%m-%d-%H%M%S"), help="会话名")
    ap.add_argument("--region", type=parse_region, default=None, help="截图区域 x,y,w,h；省略则全屏")
    ap.add_argument("--fullscreen", action="store_true", help="全屏截图（默认）")
    ap.add_argument("--hotkey", default="f8", help="截图热键，例如 f8")
    ap.add_argument("--once", action="store_true", help="只截一张后退出")
    ap.add_argument("--fps", type=float, default=0.0, help=">0 时进入连续抓帧模式（如 2）")
    ap.add_argument("--diff", type=float, default=2.0, help="连续模式去重阈值（灰度 0-255 均值差）")
    ap.add_argument("--scale", default="", help="客户端缩放，例如 100%% / 125%%，只写进 meta")
    args = ap.parse_args(argv)

    region = None if args.fullscreen else args.region
    if args.fps > 0:
        return run_continuous(args)
    sess = session.new_session(args.root, args.name, {
        "region": region, "scale": args.scale, "hotkey": args.hotkey,
    })
    print(f"[capture] session = {sess}")
    print(f"[capture] region = {region or 'fullscreen'}；截图只落盘，不识别")

    def shot() -> None:
        idx = session.next_index(sess)
        t0 = time.time()
        try:
            data = grab(region)
        except Exception as e:  # noqa: BLE001
            print(f"[capture] 截图失败: {e}")
            return
        session.save_frame(sess, idx, data)
        print(f"[capture] f{idx:04d}  {len(data)/1024:.0f} KB  {1000*(time.time()-t0):.0f} ms")

    if args.once:
        shot()
        return 0

    try:
        from pynput import keyboard  # type: ignore
        print(f"[capture] 按 {args.hotkey.upper()} 截图，F9 退出。")
        stop = {"v": False}

        def on_press(key):
            try:
                if getattr(key, "name", "") == args.hotkey.lower():
                    shot()
                elif getattr(key, "name", "") == "f9":
                    stop["v"] = True
                    return False
            except Exception:  # noqa: BLE001
                pass
            return None

        with keyboard.Listener(on_press=on_press) as listener:
            while not stop["v"]:
                time.sleep(0.1)
                if not listener.running:
                    break
    except ImportError:
        print("[capture] 未安装 pynput，退化为终端模式：回车截图，q 退出。")
        print("          （pip install pynput 可用全局热键，截图时不需要切窗口）")
        while True:
            line = input("回车截图 / q 退出> ").strip().lower()
            if line == "q":
                break
            shot()
    return 0


if __name__ == "__main__":
    sys.exit(main())
