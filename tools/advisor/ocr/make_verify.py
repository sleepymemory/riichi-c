"""从 hand_v5.npz 每个游戏抽一帧，画网格框 + 数据集标签 + tiles_v1 预测，人工核对用。"""
import os
import sys

import numpy as np
import torch

from tools.advisor.ocr.grid import crop, frame_slots, load_rgb
from tools.advisor.ocr.tiles import Classifier
from tools.advisor.ocr.verify import draw_frame, tile_sheet

SESS = {
    '045fe5c9': 'tools/advisor/data/sessions/ms2024',
    'd0810840': 'tools/advisor/data/sessions/ms2200',
    'f5f57da3': 'tools/advisor/data/sessions/ms2200',
    '719a4307': 'tools/advisor/data/sessions/ms2200',
    'ae5779f9': 'tools/advisor/data/sessions/ms2200',
}


def pick(d, game):
    idx = np.where(d['game'] == game)[0]
    # 优先 14 张（有独立摸牌位）且背景最干净的一帧
    for kind in ('dahai14', 'hand13'):
        cand = [i for i in idx if str(d['kind'][i]) == kind]
        if cand:
            fr = str(d['frame'][cand[0]])
            sel = [i for i in cand if str(d['frame'][i]) == fr]
            sel.sort(key=lambda i: int(d['slot'][i]))
            return fr, [str(d['names'][i]).split(':')[-1] for i in sel]
    raise SystemExit('no frame for ' + game)


def main():
    d = np.load('tools/advisor/data/ocr/hand_v5.npz', allow_pickle=True)
    clf = Classifier()
    for game in sys.argv[1:]:
        fr, labels = pick(d, game)
        img = load_rgb(os.path.join(SESS[game], 'frames', fr + '.jpg'))
        slots = frame_slots(img, len(labels))
        x = np.stack([crop(img, s) for s in slots])
        names, prob, _ = clf.predict(x)
        pred = [clf.classes[i] for i in prob.argmax(1)]
        print(game, fr, 'match', sum(a == b for a, b in zip(pred, labels)), '/', len(labels))
        print('  label', ' '.join(labels))
        print('  pred ', ' '.join(pred))
        out = f'tools/advisor/data/ocr/verify_{game}.png'
        draw_frame(img, slots, labels, pred, out)
        tile_sheet(img, slots, labels, pred, out.replace('.png', '_tiles.png'))
        print('  saved', out)


if __name__ == '__main__':
    main()
