"""What is that?  A picture model judges every mark by what it looks like.

SigLIP 2 (base, patch 16, 224; Google, Apache 2.0) was trained on pictures and their
captions.  Its picture half runs on the Neural Engine and turns a cut-out into 768
numbers; beside them lie those of a few dozen words, made beforehand.  The nearest word
is the name.  Some words are things a pilot looks for (a deer, a person, a car, a bird),
the others are what else moves in a picture or seems to (waves, leaves, masts).

A mark is looked at several times, a few marks in every picture, in a thread of its own.
On real flights the app's marks on seven far birds, 12 to 40 pixels long, were taken for
real in 9 of 10 looks or more, and its marks on waves in 1 of 10.  Shrunk to 7 to 10
pixels most deer, vehicles and birds are still told from false marks, a person seldom.

It decides what is believed and what it is called.  It paints nothing.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from one_vision_doubt import Marked
from one_vision_run import Quick, absent, agrees, trial
from one_vision_things import Whole, moved

SIDE = 224
PACKAGE, WORDS = 'one_vision_names.mlpackage', 'one_vision_names.npz'
SMALL = 12.0                    # pixels; below, a mark is looked at in two widths in turn, and doubted when both speak against it


KINDS = {'Vehicle': ('Car', 'Van', 'Truck', 'Pickup', 'Machine'), 'Animal': ('Animal', 'Bear', 'Cow', 'Coyote', 'Deer', 'Dog', 'Horse'),
         'Person': ('Person',), 'Boat': ('Boat',)}
STANDS = {n for names in KINDS.values() for n in names}      # what is looked for when it stands still
ALIVE = {'Bird', *KINDS['Animal']}                           # a goose from above is a bear or a dog to it now and then


class Look:
    """The net and its words."""

    def __init__(self, folder):
        folder = Path(folder)
        self.net = Quick(folder / PACKAGE, 'CPU_AND_NE', {'picture': (1, 3, SIDE, SIDE)}, {'look': (1, 768)})
        v = self.net(trial(SIDE))[0][0]
        self.off = agrees(folder, 'names', v / np.linalg.norm(v), 0.04)
        d = np.load(folder / WORDS)
        self.words, self.scale = d['text'].astype(np.float32), float(d['scale'])
        names = d['names'].tolist()
        self.names = sorted(set(names), key=names.index)
        self.of = np.array([self.names.index(n) for n in names])
        self.real = np.array([not n.startswith('-') for n in self.names])
        self.bias = float(d['bias']) * self.real[self.of]       # so that a half is where 1 in 20 of the false marks pass

    def __call__(self, cut):
        x = cv2.cvtColor(cut, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float16) / np.float16(255)
        v = self.net(x)[0][0]
        v = v / np.linalg.norm(v)
        p = self.scale * (self.words @ v) + self.bias
        p = np.exp(p - p.max())
        return np.bincount(self.of, p / p.sum(), len(self.names)), v


def cut_out(frame, x, y, size, wide=1.8, least=14.0):
    r = max(size * wide / 2, least)                     # of the picture's own pixels: a larger picture is seen closer
    m = np.array([[2 * r / SIDE, 0, x - r], [0, 2 * r / SIDE, y - r]])
    how = cv2.INTER_AREA if r > SIDE else cv2.INTER_CUBIC
    if r > SIDE:                                        # large: shrink without losing lines
        a, b = max(int(y - r), 0), max(int(x - r), 0)
        part = frame[a:int(y + r) + 1, b:int(x + r) + 1]
        return cv2.resize(part, (SIDE, SIDE), interpolation=how)
    return cv2.warpAffine(frame, m, (SIDE, SIDE), flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


class Scout:
    """Looks for things that stand, all over the picture, with the looks nobody else needs.  A cut-out where the
    judge sees something is moved and resized until it sees it best; that place is then proposed."""
    SIDE, STEP = 150.0, 80.0    # of a cut-out and between two, in pixels of a picture 1920 wide
    HIT, KEEP = 0.5, 0.65       # worth a closer look; worth proposing

    def __init__(self):
        self.k, self.best, self.more, self.found, self.rounds, self.known = 0, None, [], [], 0, ()

    def next(self, w, h):
        """The next place: x, y, side."""
        if self.more:
            return self.more.pop()
        u = w / 1920
        across, down = max(int((w / u - 60) // self.STEP) + 1, 1), max(int((h / u - 60) // self.STEP) + 1, 1)
        n = across * down
        # Not row by row: every part of the picture gets its first look early.
        jump = next(j for j in range(int(0.38 * n) | 1, 2 * n + 3) if math.gcd(j, n) == 1)
        at = self.k * jump % n
        self.k += 1
        if self.k >= n:
            self.k, self.rounds = 0, self.rounds + 1
        return (60 + self.STEP * (at % across)) * u, (60 + self.STEP * (at // across)) * u, self.SIDE * u

    def carry(self, motion, w, h):
        """The camera moved on: the places stay where they are on the ground."""
        if motion is None:
            self.best, self.more, self.found = None, [], []
            return
        self.more = [(*moved(motion, x, y), side) for x, y, side in self.more]
        self.found = [(*moved(motion, x, y), side) for x, y, side in self.found]
        if self.best is not None:
            real, x, y, side = self.best
            x, y = moved(motion, x, y)
            self.best = (real, x, y, side) if 0 <= x < w and 0 <= y < h else None
            if self.best is None:
                self.more = []

    def told(self, x, y, side, real):
        if self.best is None:
            if real > self.HIT and not any(abs(x - a) < 0.5 * (side + s) and abs(y - b) < 0.5 * (side + s) for a, b, s in self.known):
                self.best, d = (real, x, y, side), side / 4
                self.more = [(x + a, y + b, side * c) for a, b, c in ((d, 0, 1), (-d, 0, 1), (0, d, 1), (0, -d, 1), (0, 0, 0.7), (0, 0, 1.4))]
                self.left, self.again = len(self.more), True
            return
        self.left -= 1
        if real > self.best[0]:
            self.best = real, x, y, side
        if self.left > 0:
            return
        real, x, y, side = self.best
        if self.again:                                  # once more around the best, closer
            d, self.again = side / 6, False
            self.more = [(x + a, y + b, side * c) for a, b, c in ((d, d, 1), (-d, d, 1), (d, -d, 1), (-d, -d, 1), (0, 0, 0.8), (0, 0, 1.2))]
            self.left = len(self.more)
            return
        if real > self.KEEP:
            self.found.append((x, y, 0.6 * side))
        self.best = None


class Told:
    __slots__ = ('p', 'n', 'at', 'real', 'seen', 'odds', 'name', 'look', 'belief', 'sought', 'weight', 'bird', 'trust', 'sure', 'long', 'shaken', 'shakes', 'shook')

    def __init__(self, size):
        self.p, self.n, self.at, self.real, self.seen = np.zeros(size), 0, -1.0, 0.0, 0.0
        self.odds, self.name = [None, None], ''         # by the tight cut-out and by the wide one
        self.look = None                                # what it looks like, by the tight ones
        self.sought = False                             # stands, and the finder is not sure: both cut-outs must agree
        self.bird = 0.0                                 # how sure the finder is that it is a bird that sits: the question is only whether it lives
        self.weight = 0.0                               # of the looks so far, for the name of something that stands
        self.belief = 0.0                               # ``real``, and for one of a group what the others say too
        self.long = 0.0                                 # its length in a picture 1920 wide
        self.shakes, self.shook = 0, -1.0
        self.shaken = []                                # how much it still looked like its kind in cut-outs taken beside it, tighter and wider
        self.trust, self.sure = None, False             # the odds that it is something real, by its looks and its way; and whether it was shown for sure


class Judge:
    REAL = 0.60                 # on average over its looks: believed whatever else is said
    NOT = 0.60                  # and below this doubted
    NEVER = 0.35                # and below this not even shown as unsure
    BAR, LOW, PLAIN = 1.5, -1.5, 0.7    # the odds from which on a mark is sure, and below which it is not even shown as unsure (one_vision_trust.py)
    NEVER_LARGE = 0.50          # the same from ``SMALL`` on, where it sees well; a small person it seldom recognises, so those stay
    NOT_SMALL = 0.55            # the same for marks below ``SMALL``
    NAMED = 0.60                # so much of what it may be must be one name
    MOST = 4                    # marks looked at beside one picture
    AGAIN = 0.35                # seconds between two looks at the same mark

    FLOCK, SHARE = 16.0, 0.6    # pixels; and how much the others beside it count, when there are two or more
    ALIVE = 0.88                # the same for an animal or a person that stands
    SITS = 0.65, 0.50           # how alive what the finder calls a bird must look, where it is half sure and where it is surer;
                                # real ones 0.46 to 0.98, wave crests up to 0.22 and up to 0.14
    LARGE = 40.0, 0.85, 0.75    # what stands and is longer than this is seen well: so much must it look like something, and to stay marked
    SHAKEN = (0, 0, 1.25), (0, 0, 2.6), (0.25, 0, 1.5), (-0.25, 0, 1.5), (0, 0.25, 1.5), (0, -0.25, 1.5)     # beside it, in its lengths, and how wide
    STEADY = 0.80, 0.70, 0.90         # a parked truck stays a truck in those (0.83 to 1.00 on average), the tip of a gravel bank is no bear any more (0.1 to 0.75); the last is for animals and people, which cliffs and brush look like most
    STANDING, FEW = 0.72, 2     # how real something that stands must look; and how many such are looked at beside one picture
    SPARE = 2                   # looks a picture that go into the search when nothing else needs them
    LESS = 0.7                  # so much speaks against a mark for the hidden thing that it looks less real than that did
    FAINT = 0.12                # what the tracker is given as its ``USUAL``: with a judge it may bring fainter things

    def __init__(self, look, beside=True):
        self.broken = None                              # the error that stopped the net; the engine then goes on without it
        self.net, self.trust = look, None               # ``one_vision_trust``: which marks to believe; without it their looks alone decide
        self.sought = np.array([n in STANDS for n in look.names])
        self.alive = np.array([n in ALIVE for n in look.names])
        self.helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix='one-vision-names') if beside else None
        self.reset()

    def reset(self):
        self.told, self.asked, self.ms, self.rest, self.scout = {}, None, [], [], Scout()

    def close(self):
        if self.helper is not None:
            self.helper.shutdown(wait=True)

    def _look(self, jobs):
        t, out = time.perf_counter(), []
        for number, cut in jobs:
            out.append((number, self.net(cut)))
        self.ms = (self.ms + [1000 * (time.perf_counter() - t) / max(len(jobs), 1)])[-50:]
        return out

    def _take(self, stamp):
        (rows, on), self.asked = self.asked, None
        try:
            rows = rows if self.helper is None else rows.result()
        except Exception as exc:
            self.broken = exc
            return
        for (number, way), (p, v) in rows:
            if way is None:                             # the search: number is a place, where it was when it was asked for
                if on is not None:
                    self.scout.told(*moved(on, *number[:2]), number[2], float(p[self.sought].sum()))
                continue
            t = self.told.setdefault(number, Told(len(p)))
            if way >= 2:                                # moved or resized on purpose
                t.shaken = t.shaken[-5:] + [float(sum(p[self.net.names.index(n)] for n in KINDS[self._most(t)] if n in self.net.names))]
                continue
            a = max(1.0 / (t.n + 1), 0.2)
            q = min(max(float(p[self.alive if t.bird else self.net.real].sum()), 0.02), 0.98)
            if t.sought:                                # the cut-out that shows it better has more to say about its name
                t.weight = min(t.weight, 8.0 * q / (1 - q)) + q / (1 - q)
                t.p += q / (1 - q) / t.weight * (p - t.p)
            else:
                t.p += a * (p - t.p)
            if way == 0:
                t.look = v if t.look is None else t.look + max(a, 0.25) * (v - t.look)
            q = math.log(q / (1 - q))
            t.odds[way] = q if t.odds[way] is None else t.odds[way] + max(a, 0.3 if t.n > 3 else 0.5) * (q - t.odds[way])
            t.real, t.n = 1.0 / (1.0 + math.exp(-(min if t.sought else max)(o for o in t.odds if o is not None))), t.n + 1

    def update(self, frame, stamp, tracks, followed=None, full=None, motion=np.eye(3)):
        """The same tracks, believed or doubted by their looks too, and with names.
        ``full``: the picture as it came, if it is larger than the one the tracks are on.
        ``motion``: from the picture before to this one, ``None`` where nobody knows."""
        self.scout.carry(motion, frame.shape[1], frame.shape[0])
        if self.asked is not None:
            self.asked[1] = None if motion is None or self.asked[1] is None else motion @ self.asked[1]
        if self.asked is not None and (self.helper is None or self.asked[0].done()):
            self._take(stamp)
            if self.broken is not None:
                return [s for s in tracks if s.id > 0 and not getattr(s, 'trial', False)]
        for s in tracks:
            if s.id in self.told:
                self.told[s.id].seen = stamp
        self.told = {k: t for k, t in self.told.items() if stamp - t.seen < 4.0 or t.n == 0}
        if self.asked is None:
            h, w = frame.shape[:2]
            def due(s):
                t = self.told.get(s.id)
                if s.id < 0:                            # only when there is time
                    if t is None or t.n == 0:           # of the new ones first what the finder is surer of
                        return stamp + 0.5 - 0.3 * s.sure
                    return stamp + (-0.1 if self._doubtful(t) else 0.0 if t.real > self.NOT else 1.0)      # but what looks like something is finished first
                return (-1.0 if t is None or t.n == 0 else t.at) - (0.3 if s.id == followed else 0.0) - (2.0 if isinstance(s, Whole) and (t is None or t.n < 2) else 0.0)
            wait = [s for s in tracks if not s.coasting and -4 < s.x < w + 4 and -4 < s.y < h + 4
                    and (s.id not in self.told or stamp - self.told[s.id].at > (0.0 if self.told[s.id].n < 2 or self._doubtful(self.told[s.id]) else self.AGAIN if self.told[s.id].n < 6 else 3 * self.AGAIN))]
            jobs, big = [], frame if full is None else full
            k = big.shape[1] / w
            wait = sorted(wait, key=due)[:self.MOST]
            faint = [s for s in wait if s.id < 0][self.FEW:]
            for s in wait:
                if s in faint:
                    continue
                t = self.told.setdefault(s.id, Told(len(self.net.names)))
                t.at, t.seen = stamp, stamp
                box = max(s.box) if getattr(s, 'box', ()) else 0.0
                t.long = (box or s.size) * 1920 / w
                t.sought, t.bird = getattr(s, 'sought', False), s.sure if getattr(s, 'bird', False) else 0.0
                way = int((s.size < SMALL and not box or t.sought) and t.n % 2 == 1)
                if self._doubtful(t) or len(t.shaken) == 6 and t.n % 3 == 2 and stamp - t.shook > 1.0:
                    u, v, wide = self.SHAKEN[t.shakes % 6]
                    t.shakes, t.shook = t.shakes + 1, stamp
                    jobs.append(((s.id, 2), cut_out(big, (s.x + u * (box or s.size) + 0.5) * k - 0.5, (s.y + v * (box or s.size) + 0.5) * k - 0.5, (box or s.size) * k, wide, 24.0)))
                    continue
                jobs.append(((s.id, way), cut_out(big, (s.x + 0.5) * k - 0.5, (s.y + 0.5) * k - 0.5, (box or s.size) * k, *((3.5 if way else 2.5, 24.0) if t.bird else (3.0 if way else 1.5, 24.0) if t.sought else (4.0, 24.0) if way else (1.2 if box else 1.8, 9.0 if s.size < SMALL else 14.0)))))
            for _ in range(self.SPARE - len(jobs)):
                x, y, side = self.scout.next(w, h)
                jobs.append((((x, y, side), None), cut_out(big, (x + 0.5) * k - 0.5, (y + 0.5) * k - 0.5, side * k, 1.0)))
            if jobs:
                self.asked = [self._look(jobs) if self.helper is None else self.helper.submit(self._look, jobs), np.eye(3)]
        self._together(tracks, w=frame.shape[1])
        self._weigh(tracks, frame.shape[1])
        shown = [self._judged(s, followed) for s in tracks if s.id == followed and not getattr(s, 'trial', False) or not self._no_thing(s)]
        there = {s.id for s in shown}
        self.rest = [s for s in tracks if s.id not in there and s.id > 0]       # not shown, but a click still finds them
        return shown

    def _together(self, tracks, w):
        """Small things that go the same way side by side are judged together: a flock is seven looks at a
        bird, and a field of whitecaps as many at a wave."""
        for t in self.told.values():
            t.belief = t.real
        few = [(s, self.told[s.id]) for s in tracks if s.size < self.FLOCK and not isinstance(s, Whole) and s.id in self.told and self.told[s.id].n > 0]
        if len(few) < 3 or self.SHARE <= 0:
            return
        x, y, vx, vy, q = np.array([(s.x, s.y, s.vx, s.vy, min(max(t.real, 0.03), 0.97)) for s, t in few]).T
        odds, fast = np.log(q / (1 - q)), np.hypot(vx, vy)
        on = (np.hypot(x[:, None] - x, y[:, None] - y) < 0.2 * w) & (np.hypot(vx[:, None] - vx, vy[:, None] - vy) < 4.0 + 0.3 * np.maximum(fast[:, None], fast))
        n = on.sum(1)
        both = np.where(n >= 3, (1 - self.SHARE) * odds + self.SHARE * (on @ odds) / n, odds)
        for (s, t), v in zip(few, both):
            t.belief = 1.0 / (1.0 + math.exp(-v))

    def _sits(self, t):
        return float(np.interp(t.bird, (0.50, 0.55), self.SITS))

    def _weigh(self, tracks, width):
        if self.trust is None:
            return
        marks = [(s, self.told[s.id]) for s in tracks if not isinstance(s, Whole) and s.id in self.told and self.told[s.id].n > 0]
        for (s, t), odds in zip(marks, self.trust([s for s, _ in marks], [t for _, t in marks], self.net.names, width, len(tracks))):
            t.trust = float(odds) if t.trust is None else t.trust + 0.25 * (float(odds) - t.trust)
            plain = t.belief > self.PLAIN and t.n >= 4 and not getattr(s, 'unsure', False)     # what plainly looks like something needs no more
            t.sure = plain or t.trust > self.BAR - (0.7 if t.sure else 0.0)

    def finds(self, number):
        """Something that stands is worth a mark: at two widths, twice each, it looks like one of ``STANDS``."""
        t = self.told.get(number)
        if t is None or t.n < 4 or t.real < (self._sits(t) if t.bird else self.LARGE[1] if t.long > self.LARGE[0] else self.STANDING):
            return False
        if self._large(t) and (len(t.shaken) < 6 or np.mean(t.shaken) < self.STEADY[2 if self._most(t) in ('Animal', 'Person') else 0]):
            return False
        return bool(self._kind(t))

    def _large(self, t):
        return t.sought and not t.bird and t.long > self.LARGE[0]

    def _doubtful(self, t):
        """Looks like something so far, and has not been looked at in all the moved cut-outs."""
        return self._large(t) and t.n >= 4 and len(t.shaken) < 6 and t.real >= self.LARGE[2]

    def _most(self, t):
        shares = dict(zip(self.net.names, t.p))
        return max(KINDS, key=lambda k: sum(shares.get(n, 0.0) for n in KINDS[k]))

    def _kind(self, t):
        """The name of something that stands, or none.  From above a pickup is part car, part truck: the names of one
        kind count together, and where none of them leads clearly the kind itself is the name."""
        if t.bird:
            return 'Bird' if t.real >= self._sits(t) else ''
        shares = dict(zip(self.net.names, np.where(self.net.real, t.p, 0.0)))
        kind = max(KINDS, key=lambda k: sum(shares.get(n, 0.0) for n in KINDS[k]))
        within = {n: float(shares.get(n, 0.0)) for n in KINDS[kind]}
        if sum(within.values()) <= 0.5 * float(sum(shares.values())):
            return ''
        best = max(within, key=within.get)
        # Bushes and stumps look like animals more often than like cars: those need one clear name and more certainty.
        if kind in ('Animal', 'Person'):
            return best if best != 'Animal' and within[best] > 0.6 * sum(within.values()) and t.real >= self.ALIVE else ''
        return best if within[best] > 0.6 * sum(within.values()) else kind

    def refuses(self, number):
        """Looked at in both widths, and it is nothing."""
        t = self.told.get(number)
        return t is not None and t.n >= (4 if t.bird else 2) and t.real < (0.6 * self._sits(t) if t.bird else self.NEVER)

    def rename(self, old, new):
        self.told[new] = self.told.pop(old)

    def believes(self, number):
        t = self.told.get(number)
        if t is not None and self._large(t) and len(t.shaken) == 6 and np.mean(t.shaken) < self.STEADY[1]:
            return False
        return t is not None and t.n >= 2 and t.real >= (self._sits(t) if t.bird else self.LARGE[2] if t.sought and t.long > self.LARGE[0] else self.NOT)

    def name_of(self, number):
        t = self.told.get(number)
        return '' if t is None else t.name

    def look_of(self, number):
        t = self.told.get(number)
        return None if t is None else t.look

    @staticmethod
    def alike(one, other):
        """Log ratio: two looks at one thing some seconds apart, against looks at two things.  From
        384 and 1,440 such pairs from six real flights: 0.96 and 0.90 alike in the middle."""
        if one is None or other is None:
            return 0.0
        c = float(one @ other / (np.linalg.norm(one) * np.linalg.norm(other)))
        return float(np.interp(c, (0.83, 0.87, 0.91, 0.93, 0.95, 0.97, 0.985), (-2.9, -1.2, -0.9, -0.3, 0.6, 1.1, 1.8)))

    def like(self, look, real, number):
        """Log ratio: mark ``number`` is the thing with this look, which was ``real`` to this degree, against any other."""
        t = self.told.get(number)
        if t is None or t.n == 0:
            return 0.0
        odds = lambda q: math.log(min(max(q, 0.03), 0.97) / (1 - min(max(q, 0.03), 0.97)))
        return self.alike(look, t.look) + self.LESS * min(odds(t.real) - odds(real), 0.0)

    def _no_thing(self, s):
        """Not shown even as unsure: a mark nobody looked at yet, for a tenth of a second, and one its looks speak against."""
        t = self.told.get(s.id)
        if s.id < 0 or getattr(s, 'trial', False):      # stands, and is not worth a mark so far
            return True
        if getattr(s, 'known', False):
            return False
        if isinstance(s, Whole) and max(s.box) >= SMALL:
            return not self.believes(s.id)              # a tower that the finder took for a vehicle
        if t is not None and t.n and t.trust is not None and not isinstance(s, Whole):
            return not t.sure and t.trust < self.LOW
        return t is None or t.n == 0 or t.belief < (self.NEVER_LARGE if s.size >= SMALL and t.n > 1 else self.NEVER)

    def _judged(self, s, followed):
        t = self.told.get(s.id)
        whole = isinstance(s, Whole)
        if whole and s.known:
            return s
        if t is None or t.n == 0:                       # not yet looked at: not yet believed
            return replace(s, name='') if whole else replace(s, unsure=True)
        q = np.where(self.net.real, t.p, 0.0)
        best = int(q.argmax())
        all_real = max(float(q.sum()), 1e-6)
        if whole and s.sought:                          # it stands: only what is looked for, and only by its name
            t.name = self._kind(t) or t.name
            return replace(s, name=t.name, unsure=not t.name)
        if t.n >= (2 if s.size >= SMALL else 6) and q[best] > self.NAMED * all_real and t.belief > (0.6 if s.size >= SMALL else 0.7):
            t.name = self.net.names[best]
        elif t.belief < min(self.NOT, 0.5):
            t.name = ''
        name = t.name                                   # a name stays until its looks speak against it
        doubt = s.unsure
        if not whole and t.trust is not None:
            doubt = not t.sure
        elif not whole:
            if s.size >= SMALL and t.belief < self.NOT:
                doubt = True
            elif s.size < SMALL and (t.belief < self.NOT_SMALL or t.n < 4 and t.belief < 0.9):      # a glint on water looks like a far bird, for a moment
                doubt = True
            elif s.size >= SMALL and t.belief < self.REAL and t.n < 2:
                doubt = True
            elif t.belief > self.REAL and not getattr(s, 'stands', False):
                doubt = False
        if not whole:
            if doubt or not name:
                return replace(s, unsure=doubt)
            return Whole(**{k: getattr(s, k) for k in Marked.__dataclass_fields__ if k != 'unsure'}, unsure=False, name=name, box=(s.size, s.size))
        if t.n >= 2 and t.belief < self.NOT and max(s.box) >= SMALL:      # looks like no thing at all
            return replace(s, unsure=True, name='')
        return replace(s, name=name)                    # the finder's own names are guesses; it calls a deer a bird


def ready(folder, beside=True):
    try:
        return Judge(Look(folder), beside)
    except Exception as exc:                            # no Core ML, no package: the older rules decide alone
        absent('the naming net', exc)
        return None
