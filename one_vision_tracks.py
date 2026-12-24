"""From the cues of single frames to things that are followed.

The net says for every cell how sure it is that something moves over the
ground there, how fast and how big.  One frame is never enough to report it.
Each track adds up the evidence for and against it (a log likelihood ratio);
it is shown once that sum is high, it has been seen several times, and it has
really travelled over the ground the way its cues said it would.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

CELL = 4
FRAME = 1.0 / 30.0


@dataclass(frozen=True)
class Seen:
    """A confirmed track as shown for one frame, in pixels of that frame."""
    id: int
    x: float
    y: float
    size: float
    vx: float                   # over the ground, pixels per second
    vy: float
    sure: float                 # evidence, natural log units
    coasting: bool
    age: float                  # seconds
    trail: tuple = ()


@dataclass
class Track:
    x: float
    y: float
    vx: float                   # over the ground, pixels per 1/30 s
    vy: float
    size: float
    sure: float
    born: float
    seen: float
    at: float
    hits: int = 1
    number: int = 0
    var: float = 4.0            # of the position, pixels squared
    var_v: float = 0.6
    walked: np.ndarray = field(default_factory=lambda: np.zeros(2))     # over the ground since birth
    told: np.ndarray = field(default_factory=lambda: np.zeros(2))       # and as the cues' speeds add up to
    trail: deque = field(default_factory=lambda: deque(maxlen=60))


def peaks(cues, bar, most=80):
    """``cues``: 6 x h x w (sure 0..1, offset in the cell, step, log size).
    Returns rows x, y, vx, vy, size, sure."""
    p = cues[0]
    h, w = p.shape
    pad = np.pad(p, 2, constant_values=-1.0)
    best = np.full_like(p, -1.0)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            np.maximum(best, pad[2 + dy:2 + dy + h, 2 + dx:2 + dx + w], out=best)
    y, x = np.nonzero((p >= best) & (p > bar))
    if len(y) == 0:
        return np.zeros((0, 6))
    order = np.argsort(-p[y, x])[:most]
    y, x = y[order], x[order]
    ox, oy, vx, vy, s = (cues[k][y, x].astype(np.float64) for k in range(1, 6))
    out = np.stack([(x + np.clip(ox, -1, 1) + 0.5) * CELL - 0.5, (y + np.clip(oy, -1, 1) + 0.5) * CELL - 0.5, vx, vy,
                    8.0 * np.exp(np.clip(s, -2, 3)), p[y, x].astype(np.float64)], 1)
    keep = []                   # one thing, one cue: the surest within its own size
    for i in range(len(out)):
        if all(math.hypot(*(out[i, :2] - out[j, :2])) > max(5.0, 0.45 * max(out[j, 4], out[i, 4])) for j in keep):
            keep.append(i)
    return out[keep]


class Tracker:
    LOW, USUAL = 0.10, 0.35         # least certainty of a cue; at which it counts neither way
    SHOW, DROP, MOST = 6.0, -1.5, 14.0

    def __init__(self):
        self.tracks, self.next = [], 1
        self.at = None

    def reset(self):
        self.tracks, self.at = [], None

    def update(self, cues, motion, stamp, shape):
        """``cues`` of this frame; ``motion`` maps the last frame's pixels to
        this one, ``None`` if unknown.  Returns the confirmed tracks."""
        h, w = shape
        step = 1.0 if self.at is None else float(np.clip((stamp - self.at) / FRAME, 0.1, 30.0))
        self.at = stamp
        if motion is None:
            self.tracks = []
        for t in self.tracks:
            x, y, z = motion @ np.array([t.x, t.y, 1.0])
            J = motion[:2, :2] / z
            t.x, t.y = x / z + t.vx * step, y / z + t.vy * step
            t.vx, t.vy = J @ np.array([t.vx, t.vy])
            t.walked, t.told = J @ t.walked + np.array([t.vx, t.vy]) * step, J @ t.told
            t.var += (t.var_v + 0.05) * step ** 2
            t.var_v += 0.02 * step
            t.trail = deque([(a / c, b / c) for a, b, c in (motion @ np.array([p[0], p[1], 1.0]) for p in t.trail)], maxlen=60)
        found = peaks(cues, self.LOW)
        pairs = []
        for i, t in enumerate(self.tracks):
            for j, c in enumerate(found):
                d2 = (c[0] - t.x) ** 2 + (c[1] - t.y) ** 2
                slack = t.var + 1.5 + (0.12 * max(t.size, c[4])) ** 2
                dv2 = (c[2] - t.vx) ** 2 + (c[3] - t.vy) ** 2
                q = d2 / slack + dv2 / (t.var_v + 0.4 + 0.05 * (t.vx ** 2 + t.vy ** 2))
                if d2 / slack < 12.0 and q < 20.0:
                    pairs.append((q, i, j))
        pairs.sort()
        taken_t, taken_c = set(), set()
        for q, i, j in pairs:
            if i in taken_t or j in taken_c:
                continue
            taken_t.add(i)
            taken_c.add(j)
            t, c = self.tracks[i], found[j]
            r = 0.8 + (0.06 * c[4]) ** 2 + 1.5 * (1.0 - c[5])
            k = t.var / (t.var + r)
            move = np.array([c[0] - t.x, c[1] - t.y]) * k
            t.x, t.y = t.x + move[0], t.y + move[1]
            t.walked = t.walked + move
            t.told = t.told + c[2:4] * step
            t.var *= 1.0 - k
            kv = t.var_v / (t.var_v + 0.25)
            pull = 0.25 * k / step
            t.vx += kv * (c[2] - t.vx) + pull * move[0]
            t.vy += kv * (c[3] - t.vy) + pull * move[1]
            t.var_v *= 1.0 - 0.8 * kv
            t.size += 0.2 * (c[4] - t.size)
            sure = math.log(c[5] / (1 - c[5] + 1e-4)) - math.log(self.USUAL / (1 - self.USUAL))
            t.sure = min(self.MOST, t.sure + min(sure, 3.0) * min(step, 2.0) - 0.05 * q)
            t.hits += 1
            t.seen = stamp
        for i, t in enumerate(self.tracks):
            inside = 4 <= t.x < w - 4 and 4 <= t.y < h - 4
            if i not in taken_t:
                t.sure -= (0.7 if inside else 3.0) * step
            t.trail.append((t.x, t.y))
        # Two tracks on one thing: the surer one stays.
        self.tracks.sort(key=lambda t: (-(t.number > 0), -t.sure))
        kept = []
        for t in self.tracks:
            if t.sure < self.DROP or stamp - t.seen > 0.9:
                continue
            if any(math.hypot(t.x - o.x, t.y - o.y) < max(4.0, 0.4 * o.size) for o in kept):
                continue
            kept.append(t)
        self.tracks = kept
        for j, c in enumerate(found):
            if j not in taken_c and c[5] > 0.2 and not any(math.hypot(c[0] - t.x, c[1] - t.y) < max(4.0, 0.4 * t.size) for t in kept):
                sure = math.log(c[5] / (1 - c[5] + 1e-4)) - math.log(self.USUAL / (1 - self.USUAL))
                self.tracks.append(Track(c[0], c[1], c[2], c[3], c[4], min(sure, 3.0), stamp, stamp, stamp))
        out = []
        for t in self.tracks:
            if not t.number and self._proven(t, stamp):
                t.number, self.next = self.next, self.next + 1
            if t.number:
                out.append(Seen(t.number, t.x, t.y, t.size, t.vx / FRAME, t.vy / FRAME, t.sure, stamp - t.seen > 1e-6,
                                stamp - t.born, tuple(t.trail)))
        return out

    def _proven(self, t, stamp):
        if t.hits < 4 or t.sure < self.SHOW:
            return False
        way, told = float(np.hypot(*t.walked)), float(np.hypot(*t.told))
        # It got somewhere, and about where its own speed says it should be.
        return way > max(1.2, 0.08 * t.size) and told > 0.0 and float(t.walked @ t.told) > 0.6 * way * told and \
            0.4 < way / told < 2.5
