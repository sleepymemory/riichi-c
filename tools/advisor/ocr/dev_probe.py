import glob
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

from tools.advisor.ocr.grid import Grid, crop, load_rgb, is_supported
from tools.advisor.ocr.labels import canon, screen_labels, sort_key, CLS
from tools.advisor.ocr.train import Net


def load_net(path='tools/advisor/data/ocr/hand_cnn.pt'):
    ck = torch.load(path, map_location='cpu')
    net = Net(len(ck['classes']))
    net.load_state_dict(ck['state'])
    net.eval()
    return net, ck['classes']


def predict(net, classes, img, slots):
    x = np.stack([crop(img, s) for s in slots]).astype(np.float32) / 255.0
    with torch.no_grad():
        idx = net(torch.from_numpy(x).permute(0, 3, 1, 2)).argmax(1).tolist()
    return [classes[i] for i in idx]


def main():
    net, classes = load_net()
    g = Grid()
    tot = defaultdict(lambda: 0)
    conf = Counter()
    per_frame = []
    for sess in ['ms2024', 'ms2045']:
        for jp in sorted(glob.glob(f'tools/advisor/data/sessions/{sess}/frames/*.json')):
            d = json.load(open(jp))
            a = d.get('auto')
            if not a:
                continue
            hand = [canon(t) for t in a['hand'] if canon(t) in CLS]
            if len(hand) not in (13, 14):
                continue
            img = load_rgb(jp[:-5] + '.jpg')
            if not is_supported(img):
                continue
            slots = g.slots(len(hand))
            pr = predict(net, classes, img, slots)
            A = screen_labels(hand, drawn_right=True)
            B = screen_labels(hand, drawn_right=False)
            # 全排列最优（上界）
            ca = sum(x == y for x, y in zip(pr, A))
            cb = sum(x == y for x, y in zip(pr, B))
            tot['n'] += len(hand)
            tot['A'] += ca
            tot['B'] += cb
            tot['ok2'] += sum(1 for x, y in zip(pr, A) if x != y) == 0
            tot['ok1'] += sum(1 for x, y in zip(pr, A) if x != y) <= 1
            for x, y in zip(pr, A):
                if x != y:
                    conf[(y, x)] += 1
            per_frame.append((jp.split('/')[-3], jp[-9:-5], len(hand), ca, cb,
                              ''.join('.' if x == y else 'X' for x, y in zip(pr, A))))
    print('tiles', tot['n'], 'accA %.3f' % (tot['A'] / tot['n']),
          'accB %.3f' % (tot['B'] / tot['n']),
          'exact0 %d exact<=1 %d' % (tot['ok2'], tot['ok1']))
    print('worst frames:')
    for r in sorted(per_frame, key=lambda r: r[3])[:12]:
        print(r)
    print('top confusions (true->pred):')
    for k, v in conf.most_common(15):
        print(k, v)


if __name__ == '__main__':
    main()
