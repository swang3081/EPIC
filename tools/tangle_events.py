"""Tangle events from eval_selfcol.py per-frame CSVs (paper Sec. 4.1, Tab. 4, Fig. 7).

An event is a maximal run of consecutive frames with more than `thr` non-adjacent intersecting pairs (mink_pairs).
Per method (one or several evaluation runs, e.g. roll-outs or checkpoints): events per run, mean / max duration
(frames), frames inside events per run, events lasting >= 10 frames per run.

Usage: python tools/tangle_events.py [--thr 20] [--garment longskirt] [--root outputs/eval_selfcol] \
           "<label>=<run>[,<run>...]" ...     (runs = directories under --root)
"""
import argparse
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def events(v, thr):
    out, n = [], 0
    for x in list(v) + [0]:
        if x > thr:
            n += 1
        elif n:
            out.append(n)
            n = 0
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--thr', type=int, default=20)
    ap.add_argument('--garment', default='longskirt')
    ap.add_argument('--root', default=os.path.join(ROOT, 'outputs', 'eval_selfcol'))
    ap.add_argument('arms', nargs='+')
    a = ap.parse_args()
    print(f'| method | events / run (> {a.thr} pairs) | mean duration (frames) | max duration | frames in events / run '
          f'| events >= 10 frames / run |')
    print('|---|---|---|---|---|---|')
    for arm in a.arms:
        label, runs = arm.split('=')
        runs = runs.split(',')
        ev = []
        for r in runs:
            rows = list(csv.DictReader(open(os.path.join(a.root, r, f'{a.garment}_frames.csv'))))
            for s in sorted({x['seq'] for x in rows}):
                ev += events([int(x['mink_pairs']) for x in rows if x['seq'] == s], a.thr)
        ev = np.array(ev) if ev else np.zeros(0)
        n = len(runs)
        print(f'| {label} | {len(ev) / n:.1f} | {ev.mean() if len(ev) else 0:.1f} | {int(ev.max()) if len(ev) else 0} '
              f'| {ev.sum() / n:.0f} | {(ev >= 10).sum() / n:.1f} |')
