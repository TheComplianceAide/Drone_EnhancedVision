"""From the cues of single frames to things that are followed.

The net says for every cell how sure it is that something moves over the
ground there, how fast and how big.  One frame is never enough to report it.
Each track adds up the evidence for and against it (a log likelihood ratio);
it is shown once that sum is high, it has been seen several times, and a line
through its places over the ground goes somewhere, by much more than the places
scatter, and the way its cues said it would.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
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
    unseen: float = 0.0         # seconds since its last cue, if it was looked for since and not seen


class Marks:
    """Which tracks get a mark.

    One that is not seen now goes on by itself and keeps its number, but where
    it goes is a guess: of real players such leftovers were nearly half of all
    marks, and most of those on nothing.

    Head, shirt and shoe of one runner go different ways, so the net sees three
    things.  Of marks that stand one above the other, as the parts of a person
    do, one stays: the largest.  Who led goes on leading, and who was hidden
    comes out only when it is clearly apart, so that marks do not blink.

    What is followed always stays: whoever follows it is told that it is not seen."""
    KEEP = 0.21                 # seconds a mark stays without a cue
    ASIDE, ABOVE = 0.5, 1.2     # so near, in sizes of the larger one, two marks are on one body
    HOLD, LEAD = 1.5, 1.3       # by how much the one hidden must be farther off; how much larger the leading one counts
    LEAST = 12.0                # pixels; nothing is told of the parts of smaller things

    def __init__(self):
        self.under, self.shown = {}, set()

    def reset(self):
        self.under, self.shown = {}, set()

    def __call__(self, tracks, followed=None):
        worth = lambda t: math.inf if t.id == followed else t.size * (self.LEAD if t.id in self.shown else 1.0)
        out, under = [], {}
        for t in sorted((t for t in tracks if t.unseen <= self.KEEP or t.id == followed), key=worth, reverse=True):
            for o in out:
                size = max(t.size, o.size)
                near = size * (self.HOLD if self.under.get(t.id) == o.id else 1.0)
                if size >= self.LEAST and abs(t.x - o.x) < self.ASIDE * near and abs(t.y - o.y) < self.ABOVE * near:
                    under[t.id] = o.id
                    break
            else:
                out.append(t)
        self.under, self.shown = under, {t.id for t in out}
        return [t for t in tracks if t.id in self.shown]


def apart(places, sure=0):
    """Which of x, y, size stay when each one gives way to an earlier one that stays and is on the
    same spot.  The first ``sure`` stay in any case."""
    if not places:
        return []
    x, y, size = np.array(places, float).T
    on = np.hypot(x[:, None] - x, y[:, None] - y) < np.maximum(4.0, 0.4 * size)       # row: gives way to column
    on &= np.tri(len(x), k=-1, dtype=bool)
    on[:sure] = False
    stays = np.ones(len(x), bool)
    for i in np.flatnonzero(on.any(1)):
        stays[i] = not (on[i] & stays).any()
    return np.flatnonzero(stays).tolist()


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
    told: np.ndarray = field(default_factory=lambda: np.zeros(2))       # the cues' speeds, added up
    places: list = field(default_factory=list)      # x, y and time of its last cues, until it is shown
    trail: deque = field(default_factory=lambda: deque(maxlen=60))
    fine: bool = False          # only the finer look sees it
    missed: bool = False        # it was looked for last time and not seen


def peaks(cues, bar, most=80):
    """``cues``: 6 x h x w (sure 0..1, offset in the cell, step, log size).
    Returns rows x, y, vx, vy, size, sure."""
    p = cues[0]
    h, w = p.shape
    best = cv2.dilate(p, np.ones((5, 5), np.uint8))
    y, x = np.nonzero((p >= best) & (p > bar))
    if len(y) == 0:
        return np.zeros((0, 6))
    order = np.argsort(-p[y, x])[:most]
    y, x = y[order], x[order]
    ox, oy, vx, vy, s = (cues[k][y, x].astype(np.float64) for k in range(1, 6))
    out = np.stack([(x + np.clip(ox, -1, 1) + 0.5) * CELL - 0.5, (y + np.clip(oy, -1, 1) + 0.5) * CELL - 0.5, vx, vy,
                    8.0 * np.exp(np.clip(s, -2, 3)), p[y, x].astype(np.float64)], 1)
    # One thing, one cue: the surest within its own size.
    apart = np.hypot(out[:, None, 0] - out[:, 0], out[:, None, 1] - out[:, 1])
    same = apart <= np.maximum(5.0, 0.45 * np.maximum(out[:, None, 4], out[:, 4]))
    keep = np.zeros(len(out), bool)
    for i in range(len(out)):
        keep[i] = not same[i, keep].any()
    return out[keep]


class Tracker:
    LOW, USUAL = 0.10, 0.35         # least certainty of a cue; at which it counts neither way
    CUES = 80                       # most cues taken from one picture
    SHOW, DROP, MOST = 3.0, -1.5, 14.0
    PROOF = 5.0                     # how many times its scatter a thing must have moved
    LOST, REST = 0.9, 2.0           # seconds without a cue until it is given up; while nobody looked for it
    BLIND = 0.4                     # so long a tiny thing is still marked after it was looked for and not seen

    def __init__(self):
        self.tracks, self.gone, self.next = [], [], 1
        self.at, self.clock = None, deque(maxlen=60)    # the times the trails' places belong to
        self.looked = None              # when there were cues last
        self.spared = set()             # tiny things that nobody looked for in the last picture

    def reset(self):
        self.tracks, self.gone, self.at, self.looked, self.spared = [], [], None, None, set()

    def update(self, cues, motion, stamp, shape, parts=()):
        """``cues`` of this frame, the net's map or rows of ``peaks``; ``motion`` maps the last frame's pixels to
        this one, ``None`` if unknown.  Returns the confirmed tracks.  Without
        cues (``None``: the net sat this picture out) everything only moves on.

        ``parts``: where the finer look was this time; its cues have a 1 in the
        seventh column.  A thing only it sees gets no cue while it looks
        elsewhere.  That is no evidence against the thing."""
        h, w = shape
        step = 1.0 if self.at is None else float(np.clip((stamp - self.at) / FRAME, 0.1, 30.0))
        self.at = stamp
        self.clock.append(stamp)
        if motion is None:
            self.tracks, self.gone = [], []
        self.gone = [t for t in self.gone if stamp - t.seen < 3.0 and 0 <= t.x < w and 0 <= t.y < h]
        every = self.tracks + self.gone
        if every:                                       # all places of all tracks at once
            ways = [p for t in every for p in t.trail] + [p[:2] for t in every for p in t.places]
            if ways:
                way = np.array(ways) @ motion[:, :2].T + motion[:, 2]
                ways = (way[:, :2] / way[:, 2:]).tolist()
            i, j = 0, sum(len(t.trail) for t in every)
            now = np.array([(t.x, t.y, t.vx, t.vy, *t.told) for t in every])
            to = now[:, :2] @ motion[:, :2].T + motion[:, 2]
            z, J = to[:, 2:], motion[:2, :2].T
            now = np.hstack([to[:, :2] / z + now[:, 2:4] * step, now[:, 2:4] @ J / z, now[:, 4:] @ J / z])
        for t, (x, y, vx, vy, *told) in zip(every, now.tolist() if every else ()):
            t.x, t.y, t.vx, t.vy, t.told = x, y, vx, vy, np.array(told)
            if t.places:
                t.places = [[*q, p[2]] for q, p in zip(ways[j:j + len(t.places)], t.places)]
                j += len(t.places)
            t.var += (t.var_v + 0.05) * step ** 2
            t.var_v += 0.02 * step
            if t.trail:
                n = len(t.trail)
                t.trail = deque(map(tuple, ways[i:i + n]), maxlen=60)
                i += n
        if cues is None:
            for t in self.tracks:
                t.trail.append((t.x, t.y))
            return self._shown(stamp)
        # From here on a step is the time since the last cues.
        before, self.looked = self.looked, stamp
        step = 1.0 if before is None else float(np.clip((stamp - before) / FRAME, 0.1, 30.0))
        # The rows and columns added to fill up the size are not the picture.
        found = cues if cues.ndim == 2 else peaks(cues[:, :(h + CELL - 1) // CELL, :(w + CELL - 1) // CELL], self.LOW, self.CUES)
        found = found[(found[:, 0] < w) & (found[:, 1] < h)]
        fine = found[:, 6] > 0 if found.shape[1] > 6 else np.zeros(len(found), bool)
        inside = lambda t: 4 <= t.x < w - 4 and 4 <= t.y < h - 4
        spared = self.spared = {id(t) for t in self.tracks if parts and t.fine and inside(t) and not any(p.holds(t.x, t.y, 3.0) for p in parts)}
        pairs = []
        if self.tracks and len(found):
            x, y, vx, vy, size, var, var_v = np.array([(t.x, t.y, t.vx, t.vy, t.size, t.var, t.var_v) for t in self.tracks]).T[..., None]
            far = ((found[:, 0] - x) ** 2 + (found[:, 1] - y) ** 2) / (var + 1.5 + (0.12 * np.maximum(size, found[:, 4])) ** 2)
            q = far + ((found[:, 2] - vx) ** 2 + (found[:, 3] - vy) ** 2) / (var_v + 0.4 + 0.05 * (vx ** 2 + vy ** 2))
            i, j = np.nonzero((far < 12.0) & (q < 20.0))
            pairs = sorted(zip(q[i, j].tolist(), i.tolist(), j.tolist()))
        taken_t, taken_c, rows = set(), set(), found.tolist()
        for q, i, j in pairs:
            if i in taken_t or j in taken_c:
                continue
            taken_t.add(i)
            taken_c.add(j)
            t, c = self.tracks[i], rows[j]
            r = 0.8 + (0.06 * c[4]) ** 2 + 1.5 * (1.0 - c[5])
            k = t.var / (t.var + r)
            move = (c[0] - t.x) * k, (c[1] - t.y) * k
            t.x, t.y = t.x + move[0], t.y + move[1]
            t.told = t.told + np.array(c[2:4]) * step
            t.var *= 1.0 - k
            kv = t.var_v / (t.var_v + 0.25)
            pull = 0.25 * k / step
            t.vx += kv * (c[2] - t.vx) + pull * move[0]
            t.vy += kv * (c[3] - t.vy) + pull * move[1]
            t.var_v *= 1.0 - 0.8 * kv
            t.size += 0.2 * (c[4] - t.size)
            sure = math.log(c[5] / (1 - c[5] + 1e-4)) - math.log(self.USUAL / (1 - self.USUAL))
            more = min(sure, 3.0) * min(step, 2.0) - 0.05 * q
            t.sure = min(self.MOST, t.sure + (max(more, 0.0) if id(t) in spared else more))     # the usual look cannot say it is not there
            t.fine, t.missed = bool(fine[j] or (t.fine and c[5] < self.USUAL)), False
            t.hits += 1
            t.seen = stamp
            t.places = [] if t.number else t.places[-29:] + [[c[0], c[1], stamp / FRAME]]
        for i, t in enumerate(self.tracks):
            if i not in taken_t:
                if id(t) not in spared:
                    t.sure, t.missed = t.sure - (0.7 if inside(t) else 3.0) * step, True
                if t.seen == before and len(t.trail) >= 8:      # just lost: on along the line of its last places
                    way = np.array(t.trail)[-16:]
                    k = np.array(self.clock)[-1 - len(way):-1] / FRAME
                    k -= k.mean()
                    t.vx, t.vy = (k @ way / (k @ k)).tolist()
            t.trail.append((t.x, t.y))
        # Two tracks on one thing: the surer one stays.
        self.tracks.sort(key=lambda t: (-(t.number > 0), -t.sure))
        stay = []
        for t in self.tracks:
            if t.sure < self.DROP or stamp - t.seen > (self.REST if id(t) in spared else self.LOST):
                if t.number:
                    self.gone.append(t)     # its number is kept for it for three seconds
            else:
                stay.append(t)
        self.tracks = kept = [stay[i] for i in apart([(t.x, t.y, t.size) for t in stay])]
        new = [c for j, c in enumerate(found) if j not in taken_c and c[5] > 0.2]
        for i in apart([(t.x, t.y, t.size) for t in kept] + [(c[0], c[1], c[4]) for c in new], len(kept)):
            if i >= len(kept):
                c = new[i - len(kept)]
                sure = math.log(c[5] / (1 - c[5] + 1e-4)) - math.log(self.USUAL / (1 - self.USUAL))
                self.tracks = self.tracks + [Track(c[0], c[1], c[2], c[3], c[4], min(sure, 3.0), stamp, stamp, stamp, fine=bool(c[6] > 0) if len(c) > 6 else False)]
        for t in list(self.tracks):
            if not t.number and self._proven(t):
                old = self._known(t, stamp)
                if old is None:
                    t.number, self.next = self.next, self.next + 1
                else:
                    t.number, t.born = old.number, old.born
                    self.tracks, self.gone = ([q for q in x if q is not old] for x in (self.tracks, self.gone))
        return self._shown(stamp)

    def _shown(self, stamp):
        """The confirmed tracks; without a cue the last time they were looked for, they coast.
        A tiny one is off its mark soon then, and nobody would see that it is."""
        return [Seen(t.number, t.x, t.y, t.size, t.vx / FRAME, t.vy / FRAME, t.sure, t.missed,
                     stamp - t.born, tuple(t.trail), stamp - t.seen if t.missed else 0.0) for t in self.tracks if t.number and not (t.fine and t.missed and stamp - t.seen > self.BLIND)]

    def _known(self, t, stamp):
        """The thing lost lately that ``t`` most likely is, or ``None``."""
        best, least = None, 1.0
        for q in self.gone + [q for q in self.tracks if q.number and stamp - q.seen > 0.1]:
            reach = max(8.0, 0.6 * q.size) + (stamp - q.seen) / FRAME
            off = math.hypot(q.x - t.x, q.y - t.y) / reach
            if off < least and 0.4 < t.size / q.size < 2.5 and \
                    math.hypot(q.vx - t.vx, q.vy - t.vy) < 1.0 + 0.5 * math.hypot(q.vx, q.vy):
                best, least = q, off
        return best

    def _proven(self, t):
        if len(t.places) < 4 or t.sure < self.SHOW:
            return False
        # A line through its places.  What trembles on the spot gets somewhere
        # too, now and then, but never by much more than it scatters.  How fast
        # the cues say it goes is not asked: while the past is short, and for a
        # faint thing, that is far too little.
        way = np.array(t.places)
        when, way = way[:, 2] - way[:, 2].mean(), way[:, :2] - way[:, :2].mean(0)
        step = when @ way / (when @ when)
        rest = way - when[:, None] * step
        scatter = math.sqrt((rest ** 2).sum() / (2 * len(when) - 4) + 0.3 ** 2)
        fast, told = float(np.hypot(*step)), float(np.hypot(*t.told))
        return fast * math.sqrt(when @ when) > self.PROOF * scatter and fast * (when[-1] - when[0]) > max(1.2, 0.08 * t.size) \
            and told > 0.0 and float(step @ t.told) > 0.6 * fast * told
