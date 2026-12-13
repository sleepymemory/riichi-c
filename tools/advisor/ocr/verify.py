"""抽帧核对：画固定网格框 + 数据集标签 + 模型预测，输出 verify_*.png。

两种用法：
  1) 手动给标签：
     python3 -m tools.advisor.ocr.verify --model ... --session ... --frame f0222 \
         --labels "2m,3m,1p,..." --out .../verify_1.png
  2) 从数据集 npz 自动挑一帧（该 game/frame 的全部 slot 标签）：
     python3 -m tools.advisor.ocr.verify --model ... --npz .../hand_v5.npz \
         --game 719a4307 --out .../verify_3.png
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw

from tools.advisor.ocr.grid import crop, frame_slots, load_rgb
from tools.advisor.ocr.train import Net


def load_model(path):
    ck = torch.load(path, map_location='cpu')
    net = Net(len(ck['classes']))
    net.load_state_dict(ck['state'])
    net.eval()
    return net, ck['classes']


def draw_frame(img, slots, labels, pred, out, scale=1.4):
    ok = [p == l for p, l in zip(pred, labels)]
    y0, y1, x0, x1 = 1180, 1500, 270, 2170
    sc = scale
    band = img[y0:y1, x0:x1]
    im = Image.fromarray(band).resize((int((x1 - x0) * sc), int((y1 - y0) * sc)), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    for k, s in enumerate(slots):
        bx0, by0 = (s[0] - x0) * sc, (s[1] - y0) * sc
        bx1, by1 = (s[2] - x0) * sc, (s[3] - y0) * sc
        col = (0, 210, 0) if ok[k] else (255, 30, 30)
        dr.rectangle([bx0, by0, bx1, by1], outline=col, width=2)
        dr.text((bx0 + 2, max(0, by0 - 13)), f'{k}:{labels[k]}', fill=(255, 255, 0))
        dr.text((bx0 + 2, by1 + 1), f'pred {pred[k]}', fill=col)
    im.save(out)
    return ok


def tile_sheet(img, slots, labels, pred, out, per_row=7, cell=(120, 180)):
    ok = [p == l for p, l in zip(pred, labels)]
    rows = (len(slots) + per_row - 1) // per_row
    cw, ch = cell
    sheet = Image.new('RGB', (cw * per_row, (ch + 26) * rows), (18, 18, 18))
    dr = ImageDraw.Draw(sheet)
    for k, s in enumerate(slots):
        x0, y0, x1, y1 = s
        c = Image.fromarray(img[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6]).resize((cw - 10, ch - 10))
        px, py = (k % per_row) * cw + 5, (k // per_row) * (ch + 26) + 24
        sheet.paste(c, (px, py))
        col = (0, 220, 0) if ok[k] else (255, 40, 40)
        dr.rectangle([px - 1, py - 1, px + cw - 11, py + ch - 11], outline=col, width=2)
        dr.text((px, py - 20), f'{k}: {labels[k]}', fill=(255, 255, 0))
        dr.text((px, py - 9), f'pred {pred[k]}', fill=col)
    sheet.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--session', default=None)
    ap.add_argument('--frame', default=None)
    ap.add_argument('--labels', default=None, help='逗号分隔，屏幕顺序')
    ap.add_argument('--npz', default=None, help='从数据集自动取一帧')
    ap.add_argument('--game', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sheet', default=None, help='额外输出逐张 tile 核对图')
    ap.add_argument('--scale', type=float, default=1.4)
    a = ap.parse_args()

    if a.npz:
        d = np.load(a.npz, allow_pickle=True)
        m = d['game'] == a.game
        assert m.any(), f'no game {a.game}'
        idx_all = np.where(m)[0]
        fr = d['frame'][idx_all[0]]
        sel = idx_all[d['frame'][idx_all] == fr]
        sel = sel[np.argsort(d['slot'][sel])]
        labels = [str(d['names'][i]).split(':')[-1] for i in sel]
        # names 里 game 前缀 = tag；session 由调用者给
        a.frame = str(fr)
    else:
        labels = a.labels.split(',')

    img = load_rgb(f'{a.session}/frames/{a.frame}.jpg')
    slots = frame_slots(img, len(labels))
    assert slots is not None, 'grid slots failed'
    net, classes = load_model(a.model)
    x = np.stack([crop(img, s) for s in slots]).astype(np.float32) / 255.0
    with torch.no_grad():
        pr = net(torch.from_numpy(x).permute(0, 3, 1, 2)).argmax(1).tolist()
    pred = [classes[i] for i in pr]
    print('frame :', a.frame)
    print('label :', ' '.join(labels))
    print('pred  :', ' '.join(pred))
    print('match :', sum(p == l for p, l in zip(pred, labels)), '/', len(labels))
    draw_frame(img, slots, labels, pred, a.out, a.scale)
    if a.sheet:
        tile_sheet(img, slots, labels, pred, a.sheet)
    print('saved', a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
