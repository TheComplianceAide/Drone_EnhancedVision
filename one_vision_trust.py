"""Which marks to believe.

The movement net finds nearly everything that moves, and waves, leaves and grain besides.
What a cut-out looks like settles it for large marks.  Of something ten pixels long the
naming net recognises little: a person that small it takes for nothing nearly every time,
and so its "no" must not count much there.  How it moves says more: how far it really got,
how straight, how steadily it was seen, and how many others flicker up around it.

A tiny net weighs all of that for every mark: the mean of five that were taught apart, 6,175
numbers each.  It learned from marks on real flights where nothing moved, on real birds, and
on things laid into other flights; and that a quiet picture with one small thing in it is the
usual case, which those crowded clips did not show.
It judges marks only: it sees no picture and changes none.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

FILE = 'one_vision_trust.npz'
STANDS = 3.0        # what it costs to be explained by standing still.  Of such marks 1 in 75 moved; the net has seen too few to know it everywhere
VEHICLES, ANIMALS = ('Car', 'Pickup', 'Truck', 'Van', 'Machine', 'Boat'), ('Deer', 'Dog', 'Cow', 'Horse', 'Bear', 'Animal', 'Coyote')
KNOWN = ('size', 'speed', 'sure', 'age', 'stands', 'crowd', 'straight', 'went', 'hits', 'real0', 'real1', 'n', 'belief', 'many', 'coast')


def features(x, names):
    """``x``: one row a mark, with the columns ``names``; what the net gets of it."""
    of = lambda k: x[:, names.index(k)]
    log = lambda v, e: np.log(np.maximum(v, 0) + e)
    odds = lambda p: np.log(np.clip(p, .02, .98) / (1 - np.clip(p, .02, .98)))
    r0, r1 = of('real0'), of('real1')
    no0, no1 = r0 < -8, r1 < -8
    best = np.where(no0 & no1, -1.5, np.maximum(np.where(no0, -9, r0), np.where(no1, -9, r1)))
    size = log(of('size'), 1)
    return np.stack([size, log(of('speed'), 3), log(of('speed') / np.maximum(of('size'), 4), .3), of('sure') / 7, log(of('age'), .2), of('stands'),
                     log(of('crowd'), .5), np.clip(of('straight'), 0, 1.3), log(of('went'), 3), log(of('went') / np.maximum(of('size'), 4), .3), np.clip(of('hits'), 0, 1.1),
                     best / 2, np.where(no0, 0, r0) / 2, np.where(no1, 0, r1) / 2, no1 * 1.0, log(of('n'), 1), odds(of('belief')) / 2, log(of('many'), 2), of('coast'),
                     best / 2 * (size - 2.5), log(of('-water'), .02), log(of('-built'), .02), log(of('-ground'), .02), log(of('-nothing'), .02), log(of('Bird'), .02),
                     log(of('Person'), .02), log(sum(of(k) for k in VEHICLES), .02), log(sum(of(k) for k in ANIMALS), .02), log(of('Drone') + of('Aircraft'), .02)], 1).astype(np.float32)


def way(trail):
    """How straight a trail is, and how far it got."""
    if len(trail) < 2:
        return 0.0, 0.0
    w = np.asarray(trail, float)
    step = float(np.hypot(*np.diff(w[::3], axis=0).T).sum()) if len(w) > 3 else 0.0
    went = float(np.hypot(*(w[-1] - w[0])))
    return went / step if step > 1e-6 else 0.0, went


class Trust:
    def __init__(self, folder):
        d = np.load(Path(folder) / FILE)
        self.net = {k: d[k].astype(np.float32) for k in d.files}

    def odds(self, x, names):
        n = self.net
        f = (features(x, names) - n['mean']) / n['spread']
        h = np.tanh(np.tanh(f @ n['a.weight'].T + n['a.bias']) @ n['b.weight'].T + n['b.bias'])
        return (h @ n['c.weight'].T + n['c.bias'] + f @ n['l.weight'].T + n['l.bias'])[:, 0]

    def __call__(self, marks, told, names, width, many=None):
        """The odds of every mark, natural log.  ``told``: what the naming net said of each; ``width`` of the picture;
        ``many``: how many marks there are in it, those nobody looked at yet among them."""
        if not marks:
            return np.zeros(0, np.float32)
        k, many, rows = width / 1920, len(marks) if many is None else many, []
        for s, t in zip(marks, told):
            straight, went = way(s.trail)
            r = [-9.0 if o is None else o for o in t.odds]
            rows.append([s.size / k, math.hypot(s.vx, s.vy) / k, s.sure, s.age, s.stands, s.crowd, straight, went / k, s.steady, *r, t.n, t.belief, many, s.coasting, *t.p])
        return self.odds(np.array(rows, np.float32), [*KNOWN, *names]) - STANDS * np.array([s.stands for s in marks], np.float32)


def ready(folder):
    """``None`` without the file; then the naming net alone decides."""
    try:
        return Trust(folder)
    except Exception:                                   # no file, or a damaged one
        return None
