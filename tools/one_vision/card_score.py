"""How many movers the second look at the card finds, against the present engine.

    python tools/one_vision/card_score.py run --pictures held.txt --first 9400 --count 12 --out rows/
    python tools/one_vision/card_score.py told --out rows/

Ways, all on the same made-up movers (``feeds.py``):
    live      the engine on the live stream, 1080p at 5.5 Mbit/s
    shrunk    the engine on the card's file as it is played today: at most 1920 wide
    past      the card at full size, only what came before each picture
    both      the card at full size, what came before and what comes after
What the net said is kept, so that any bar can be tried afterwards; two ways are
compared at the same number of false tracks.
"""
import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import feeds as F                                               # noqa: E402
import one_vision_card                                          # noqa: E402
import one_vision_coreml as coreml                              # noqa: E402
from clear_air_ops import best_ops                              # noqa: E402
from one_vision_card import Follower, List, Look, SecondLook    # noqa: E402
from one_vision_engine import OneVision                         # noqa: E402
from one_vision_ops import best                                 # noqa: E402
from one_vision_run import Net                                  # noqa: E402
from one_vision_tracks import Tracker                           # noqa: E402

START = 24                      # pictures before anything counts: the live engine has to have a past


def short(cues):
    """Only cells that could ever count, to keep the files small.  Rows are small as they are."""
    if cues is None or cues.ndim == 2:
        return cues
    keep = cv2.dilate((cues[0] > 0.03).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    at = np.flatnonzero(keep)
    return cues.shape, at.astype(np.int32), cues.reshape(6, -1)[:, at].astype(np.float32)


def long(packed):
    if not isinstance(packed, tuple):
        return packed
    shape, at, values = packed
    out = np.zeros(shape, np.float32)
    out.reshape(6, -1)[:, at] = values
    return out


def engine_says(engine, frames):
    """What reaches the tracker of the present engine, its finer look at two parts included."""
    rows, inner = [], engine.tracker.update

    def listen(cues, motion, stamp, shape, parts=()):
        rows.append((short(cues), motion, stamp, shape, parts))
        return inner(cues, motion, stamp, shape, parts)
    engine.reset()
    with mock.patch.object(engine.tracker, 'update', listen):
        for i, f in enumerate(frames):
            engine.process(f, i / 30.0)
    return rows


def card_says(parts, frames, every, ahead):
    second = SecondLook(*parts, every=every, ahead=ahead)
    looks = [k for i, f in enumerate(frames) for k in second.add(f, i / 30.0)] + second.end()
    return [(short(k.cues), k.motion, k.stamp, k.shape, k.large) for k in looks]


def judge(rows, scale, truth, movers, bar, show=None, kind=Follower):
    """Movers followed at least half of the time they were in sight, found at all
    (marked 0.2 s), and tracks that belong to none.  ``scale``: 4K pixels per pixel."""
    follower = kind()
    follower.USUAL = bar
    if show is not None:
        follower.SHOW = show
    every = List(follower)
    seen, hit, ids = np.zeros(len(movers), int), np.zeros(len(movers), int), {}
    for packed, motion, stamp, shape, more in rows:
        if kind is Tracker:         # the live engine's rows, and where its finer look was
            shown = follower.update(packed, motion, stamp, shape, more)
        else:
            shown = every.add(Look(stamp, long(packed), motion, shape, (1, 1), more))
        i = int(round(stamp * 30))
        if i < START:
            continue
        at = [(t.id, (t.x + .5) * scale - .5, (t.y + .5) * scale - .5) for t in shown if not t.coasting]
        on = [False] * len(at)
        for j, m in enumerate(movers):
            x, y = truth[i, j]
            far = [math.hypot(a - x, b - y) for _, a, b in at]
            on = [o or d < m['size'] + 40 for o, d in zip(on, far)]
            if 24 < x < F.WIDE - 24 and 24 < y < F.HIGH - 24:
                seen[j] += 1
                hit[j] += any(d < .6 * m['size'] + 24 for d in far)
        for o, (number, _, _) in zip(on, at):
            ids.setdefault(number, [0, 0])[o] += 1
    step = 30.0 * (rows[-1][2] - rows[0][2]) / max(len(rows) - 1, 1)
    count = seen >= 12 / step
    return dict(followed=(hit >= .5 * seen)[count].tolist(), found=(hit * step >= 6)[count].tolist(), size=[m['size'] for m, c in zip(movers, count) if c],
                share=[int(hit[count].sum()), int(seen[count].sum())], false=sum(a > b for a, b in ids.values()), looks=int(sum(r[2] * 30 >= START - .1 for r in rows)))


def run(a):
    out, files, begun = Path(a.out), Path(a.pictures).read_text().split(), time.process_time()
    out.mkdir(parents=True, exist_ok=True)
    with mock.patch.object(coreml, 'FRAME', (64, 96)), mock.patch.object(coreml, 'WINDOW', 32):        # nothing here is timed
        engine = OneVision('cpu', look='natural')
        engine.parts = 2
        parts = Net('watch', 'cpu', try_coreml=False), best_ops(torch.device('cpu'))[0].split, best(torch.device('cpu'))[0]
    for seed in range(a.first, a.first + a.count):
        path = out / f'{seed}.pkl'
        rows = pickle.loads(path.read_bytes()) if path.exists() else None
        todo = [w for w in a.ways.split(',') if rows is None or w not in rows['ways']]
        if not todo:
            continue
        frames, _, truth, movers = F.scene(seed, files, things=a.things, stir=a.stir)
        rows = rows or dict(seed=seed, truth=truth, movers=[{k: v for k, v in m.items() if k != 'sprite'} for m in movers], ways={}, cpu={})
        card = F.feed(frames, 'card 4K 100', seed)[0] if any(w != 'live' for w in todo) else None
        live = F.feed(frames, 'live 1080p 5.5', seed)[0] if 'live' in todo else None
        del frames
        for w in todo:
            t = time.process_time()
            if w == 'live':
                said, scale = engine_says(engine, live), 2.0
            elif w == 'shrunk':
                said, scale = engine_says(engine, [cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for f in card]), 2.0
            else:                                   # ``tile``: as ``past``, but the net sees quarters of this piece
                with mock.patch.object(one_vision_card, 'TILE', (304, 400) if w.startswith('tile') else one_vision_card.TILE):
                    said, scale = card_says(parts, card, int(w[4:] or 2), w.startswith('both')), 1.0
            rows['ways'][w], rows['cpu'][w] = (said, scale), time.process_time() - t
            path.write_bytes(pickle.dumps(rows))
        print(seed, {k: round(v, 1) for k, v in rows['cpu'].items()}, 'processor seconds so far %.0f' % (time.process_time() - begun), flush=True)
        if time.process_time() - begun > a.most:
            print('stopped: time')
            break
    engine.close()


BARS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)


def told(a):
    scenes = [pickle.loads(p.read_bytes()) for p in sorted(Path(a.out).glob('*.pkl'))]
    ways = [w for w in a.ways.split(',') if all(w in s['ways'] for s in scenes)]
    table = {}
    for w in ways:
        for bar in BARS:
            table[w, bar] = [judge(*s['ways'][w], s['truth'], s['movers'], bar, kind=Tracker if w in ('live', 'shrunk') else Follower) for s in scenes]
    total = lambda rows, k: sum(sum(r[k]) for r in rows)
    print(len(scenes), 'scenes,', sum(len(r['found']) for r in table[ways[0], BARS[0]]), 'movers')
    print('%-8s' % 'bar', *('%-24s' % w for w in ways))
    for bar in BARS:
        print('%-8.2f' % bar, *('%3d %3d %4.0f%% false %-5d ' % (total(table[w, bar], 'followed'), total(table[w, bar], 'found'), 100 * sum(r['share'][0] for r in table[w, bar]) / max(sum(r['share'][1] for r in table[w, bar]), 1),
                                                              sum(r['false'] for r in table[w, bar])) for w in ways))
    print('(followed half of the time, found at all, share of mover-looks, false tracks)')
    if a.json:
        Path(a.json).write_text(json.dumps([dict(way=w, bar=b, seeds=[s['seed'] for s in scenes], rows=r) for (w, b), r in table.items()], default=float))
    return table


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('do', choices=('run', 'told'))
    p.add_argument('--pictures')
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--out', required=True)
    p.add_argument('--ways', default='live,shrunk,past,both')
    p.add_argument('--most', type=float, default=200.0, help='processor seconds')
    p.add_argument('--json')
    p.add_argument('--things', type=int, default=10, help='movers in a scene; 0 to count false tracks')
    p.add_argument('--stir', type=float, default=1.0, help='how much more than usual water, leaves and parallax move')
    a = p.parse_args()
    run(a) if a.do == 'run' else told(a)
