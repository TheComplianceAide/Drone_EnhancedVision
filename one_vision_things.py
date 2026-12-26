"""Whole things: an animal, a person, a vehicle is one mark with a name, not ten.

The movement net marks small spots that move.  A deer that fills a third of the
picture is many such spots: a leg, an ear, the leaves beside it.  A second net
(D-FINE small, trained on Objects365, Apache 2.0) looks at a still picture some times
a second, in a thread of its own, and says what is where.  What it says is kept on
its place by the points inside it, in every picture; marks inside it belong to it.

It decides what is counted and followed.  It paints nothing.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from one_vision_doubt import Marked
from one_vision_run import Quick, absent, agrees, trial

SIDE = 640                      # what the net is given
PACKAGE = 'one_vision_things.mlpackage'
GROUPS = {
    'Person': {1}, 'Bird': {57, 137, 165, 242, 263, 320, 222}, 'Boat': {22, 73, 212}, 'Aircraft': {115, 264},
    'Vehicle': {6, 35, 50, 56, 66, 88, 127, 189, 200, 249}, 'Bike': {47, 59, 130}, 'Animal': {79, 93, 97, 100, 145, 179, 181, 241, 296, 301, 308, 319, 324, 345}}
NAMES = {79: 'Horse', 93: 'Dog', 97: 'Cow', 100: 'Sheep', 241: 'Deer', 296: 'Bear', 56: 'Bus', 66: 'Truck', 88: 'Pickup', 200: 'Truck', 6: 'Car', 35: 'Car', 50: 'Van', 127: 'Car'}
OF = np.array([next((i for i, s in enumerate(GROUPS.values()) if k in s), -1) for k in range(366)])
GROUP = list(GROUPS)


@dataclass(frozen=True)
class Whole(Marked):
    """A whole thing among the tracks: ``size`` is its longer side."""
    name: str = ''
    box: tuple = ()             # width, height
    holds: tuple = ()           # numbers of the marks that belong to it
    still: bool = False         # it does not move now
    sought: bool = False        # only faintly like a thing to the finder: the judge has to agree, several times
    bird: bool = False          # and that thing is a bird: it need not be one of what stands
    known: bool = False         # recognised while it moved; ``one_vision_rest`` follows it and says when it is over
    trial: bool = False         # and this spot is only a guess so far


@dataclass
class Thing:
    group: int
    x: float
    y: float
    w: float
    h: float
    born: float
    seen: float
    looks: int = 1
    sure: float = 0.0
    names: dict = field(default_factory=dict)
    trail: list = field(default_factory=list)           # stamp, x, y on the present picture, still ground held still
    number: int = 0
    key: int = 0                # below zero: what the judge knows it by before it is worth a number
    sought: bool = False
    no: float = -1e9            # when the judge last said that it is nothing
    last: float = 0.0           # when it last moved over the ground
    vx: float = 0.0
    vy: float = 0.0

    def name(self):
        return max(self.names, key=self.names.get) if self.names else GROUP[self.group]


def overlaps(a, b):
    """Of every box in ``a`` with every one in ``b`` (rows x, y, w, h): the shared area over the smaller one's, and over the area of both."""
    a, b = np.reshape(a, (-1, 1, 4)).astype(np.float64), np.reshape(b, (1, -1, 4)).astype(np.float64)
    side = np.minimum(a[..., :2] + a[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2) - np.maximum(a[..., :2] - a[..., 2:] / 2, b[..., :2] - b[..., 2:] / 2)
    both, one, two = np.maximum(side, 0).prod(-1), a[..., 2] * a[..., 3], b[..., 2] * b[..., 3]
    return both / np.maximum(np.minimum(one, two), 1e-6), both / np.maximum(one + two - both, 1e-6)


def boxes(things):
    return np.array([(t.x, t.y, t.w, t.h) for t in things], np.float64).reshape(-1, 4)


def moved(H, x, y):
    q = H @ np.array([x, y, 1.0])
    return q[0] / q[2], q[1] / q[2]


class Eyes:
    """The net.  ``look(picture, corner, scale)`` -> rows x, y, w, h, sure, group, kind in pixels of the whole picture."""

    def __init__(self, folder):
        self.model = Quick(Path(folder) / PACKAGE, 'CPU_AND_GPU', {'picture': (1, 3, SIDE, SIDE)}, {'sure': (1, 300, 366), 'boxes': (1, 300, 4)})
        self.off = agrees(folder, 'things', self.model(trial(SIDE))[0][0].max(0), 0.05)      # of each kind the surest

    def look(self, picture, corner=(0.0, 0.0), scale=(1.0, 1.0)):
        x = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float16) / np.float16(255)
        sure, box = (v[0] for v in self.model(x))
        out = []
        for g in range(len(GROUP)):                     # kinds of one group speak for each other
            of = np.flatnonzero(OF == g)
            p = 1.0 - np.prod(1.0 - np.sort(np.clip(sure[:, of], 0, 0.999), 1)[:, -3:], 1)
            for k in np.flatnonzero(p > 0.25):
                x, y, w, h = box[k] * SIDE
                out.append((corner[0] + x * scale[0], corner[1] + y * scale[1], w * scale[0], h * scale[1], float(p[k]), g, int(of[sure[k, of].argmax()])))
        out.sort(key=lambda r: -r[4])
        same, kept = overlaps([r[:4] for r in out], [r[:4] for r in out])[1] >= 0.55, []
        for i in range(len(out)):
            if not same[i, kept].any():
                kept.append(i)
        return [out[i] for i in kept]


class Things:
    SHOWN = 0.50                # to take in marks that are sure by themselves, and seen twice
    LIVES = 0.66                # a person or an animal is worth a mark when it stands still too, after four looks
    ALONE = 0.72                # to be marked for its own way over the ground
    WAY = 0.25                  # of its size, in 1.2 s: what stands up high slides less
    FLIES = 2.5                 # of its sizes a second: a whitecap looks like a bird and does not go like one
    KEPT = 1.6                  # seconds it is kept without being seen again
    EVERY = 0.12                # seconds between two looks
    STAYS = 5.0                 # seconds a faint one is kept: all pieces of the picture take two seconds to look at
    LEAST = 18.0                # pixels; what stands and is smaller is not looked for
    BIRD = 0.38, 6, 26.0        # how sure the finder must be of a bird that sits or swims, after how many looks, and from what length on
    LEFT = 0.8                  # seconds after which such a bird is no longer shown where the finder saw it last
    REST = 8.0                  # seconds a place is left alone after the judge saw nothing there

    def __init__(self, eyes, beside=True):
        self.eyes, self.broken = eyes, None             # ``broken``: the error that stopped the net; the engine then goes on without it
        self.helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix='one-vision-things') if beside else None
        self.reset()

    def reset(self):
        self.things, self.asked, self.at, self.turn, self.gray, self.ms, self.keys = [], None, -1.0, 0, None, [], 0

    def close(self):
        if self.helper is not None:
            self.helper.shutdown(wait=True)

    def _part(self, frame, about):
        """Whole pictures and pieces of them in turn; the piece around what is followed most often."""
        h, w = frame.shape[:2]
        self.turn += 1
        if self.turn % 2 or w <= SIDE:
            return cv2.resize(frame, (SIDE, SIDE), interpolation=cv2.INTER_AREA), (0.0, 0.0), (w / SIDE, h / SIDE)
        side = min(SIDE, h)
        if about is not None and self.turn % 4 == 0:
            x, y = about[0] - side / 2, about[1] - side / 2
        else:
            across, down = math.ceil(w / side), math.ceil(h / side)
            k = (self.turn // 2) % (across * down)
            x, y = (k % across) * (w - side) / max(across - 1, 1), (k // across) * (h - side) / max(down - 1, 1)
        x, y = int(np.clip(x, 0, w - side)), int(np.clip(y, 0, h - side))
        part = frame[y:y + side, x:x + side]
        return (part if side == SIDE else cv2.resize(part, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)), (x, y), (side / SIDE, side / SIDE)

    def _look(self, *job):
        t = time.perf_counter()
        r = self.eyes.look(*job)
        self.ms = (self.ms + [1000 * (time.perf_counter() - t)])[-50:]
        return r

    def update(self, frame, motion, stamp, tracks, give, about=None, followed=None):
        """The tracks with whole things among them.  ``give`` hands out numbers; ``about``: place of what is followed."""
        self.follow(frame, motion, stamp, about)
        return self._among(tracks, stamp, give, followed)

    def follow(self, frame, motion, stamp, about=None):
        """All that needs no marks; so it can run while the movement net does.  Leaves the small grey picture in ``gray``."""
        k = min(1.0, 960 / frame.shape[1])
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame, cv2.COLOR_BGR2GRAY)
        if motion is None:
            self.things, self.asked = [], None
        else:
            if self.asked is not None:
                self.asked[1] = motion @ self.asked[1]
            old = [(t, p) for t in self.things for p in t.trail]
            if old:
                now = np.array([(p[1], p[2], 1.0) for _, p in old]) @ motion.T
                now = (now[:, :2] / now[:, 2:]).tolist()
                for t in self.things:
                    t.trail = []
                for (t, p), q in zip(old, now):
                    t.trail.append((p[0], *q))
            self._carry(gray, motion, k)
        self.gray = gray
        if self.asked is not None and (self.helper is None or self.asked[0].done()):
            job, self.asked = self.asked, None
            try:
                rows = job[0] if self.helper is None else job[0].result()
            except Exception as exc:
                self.broken, self.things = exc, []
                return
            self._told(rows, job[1], job[2], frame.shape)
        if self.asked is None and stamp - self.at >= self.EVERY:
            job = self._part(frame, about)
            h, w = frame.shape[:2]
            whole = job[2][0] * SIDE >= w - 1
            area = None if whole else (job[1][0], job[1][1], job[1][0] + job[2][0] * SIDE, job[1][1] + job[2][1] * SIDE)
            self.asked, self.at = [self._look(*job) if self.helper is None else self.helper.submit(self._look, *job), np.eye(3), (stamp, area)], stamp
        self.things = [t for t in self.things if stamp - t.seen < (2.5 if t.sought and GROUP[t.group] == 'Bird' else self.STAYS if t.sought or not t.number else self.KEPT if t.looks > 2 else 0.8) and -0.4 * t.w < t.x < frame.shape[1] + 0.4 * t.w
                       and -0.4 * t.h < t.y < frame.shape[0] + 0.4 * t.h]

    def _carry(self, gray, motion, k):
        """Every thing goes where the points inside it went."""
        points, owner = [], []
        for i, t in enumerate(self.things):
            if not t.number and t.sure < self.SHOWN:    # faint, and never seen to move: it goes with the ground
                continue
            n = 6
            u, v = np.meshgrid(np.linspace(-0.3, 0.3, n), np.linspace(-0.3, 0.3, n))
            points.append(np.column_stack([(t.x + u.ravel() * t.w), (t.y + v.ravel() * t.h)]))
            owner += [i] * (n * n)
        if not points or self.gray is None or self.gray.shape != gray.shape:
            for t in self.things:
                t.x, t.y = moved(motion, t.x, t.y)
            return
        p, owner = np.concatenate(points).astype(np.float32), np.array(owner)
        on = cv2.perspectiveTransform(p[:, None], motion)[:, 0]
        a = (p * k)[:, None].astype(np.float32)
        flow = dict(winSize=(15, 15), maxLevel=2)
        b, good, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, a, (on * k)[:, None].astype(np.float32).copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **flow)
        back, fine, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, b, a.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **flow)
        ok = (good[:, 0] > 0) & (fine[:, 0] > 0) & (np.abs(back - a).max((1, 2)) < 0.8)
        own = b[:, 0] / k - on                          # over the ground
        for i, t in enumerate(self.things):
            x, y = moved(motion, t.x, t.y)
            q = own[(owner == i) & ok]
            d = np.zeros(2)
            if len(q) >= 6:
                far = np.hypot(*q.T)
                # Leaves around it are still.  When a fair share goes one way, that is the thing.
                go = q[far > max(0.25, 0.5 * np.quantile(far, 0.8))]
                if len(go) > 0.3 * len(q):
                    d = np.median(go, 0)
            t.x, t.y = float(x + d[0]), float(y + d[1])

    def _told(self, rows, carried, about, shape):
        stamp, area = about
        rows = [(*moved(carried, *r[:2]), *r[:2], *r[2:]) for r in rows]
        there, used = boxes(self.things), set()
        new = np.array([(r[0], r[1], r[4], r[5]) for r in rows], np.float64).reshape(-1, 4)
        shared = overlaps(new, there)
        size = np.maximum(np.maximum(there[None, :, 2], there[None, :, 3]), np.maximum(new[:, None, 2], new[:, None, 3]))
        like = np.sqrt(there[None, :, 2] * there[None, :, 3] / (new[:, None, 2] * new[:, None, 3]))
        close = (np.hypot(there[None, :, 0] - new[:, None, 0], there[None, :, 1] - new[:, None, 1]) < 0.6 * np.maximum(size, 12.0)) & (0.5 < like) & (like < 2.0)
        for k, (to_x, to_y, x, y, w, h, sure, group, kind) in enumerate(rows):
            if w > 0.8 * shape[1] or h > 0.95 * shape[0] or max(w, h) < 9:
                continue
            if area is not None and ((x - w / 2 < area[0] + 4 and area[0] > 0) or (y - h / 2 < area[1] + 4 and area[1] > 0)
                                     or (x + w / 2 > area[2] - 4 and area[2] < shape[1] - 1) or (y + h / 2 > area[3] - 4 and area[3] < shape[0] - 1)):
                continue                                # cut off by the edge of the piece
            if GROUP[group] == 'Bird' and max(w, h) > 0.1 * shape[1]:
                group, kind = GROUP.index('Animal'), -1     # it knows few animals from above; a bird is never this large
            x, y = to_x, to_y
            best = None
            for i in np.flatnonzero((shared[1][k] > 0.3) | close[k]):
                inside, both = shared[0][k, i], shared[1][k, i]
                if i not in used and (self.things[i].group == group or inside > 0.6) and (best is None or both > best[0]):
                    best = both, i
            if best is None:
                new = Thing(group, x, y, w, h, stamp, stamp)
                new.sure, new.names = sure, {NAMES.get(kind, GROUP[group]): sure}
                self.things.append(new)
                used.add(len(self.things) - 1)
                continue
            t = self.things[best[1]]
            used.add(best[1])
            a = 0.5 if t.looks < 4 else 0.35
            t.x, t.y, t.w, t.h = t.x + a * (x - t.x), t.y + a * (y - t.y), t.w + a * (w - t.w), t.h + a * (h - t.h)
            t.sure += max(0.25, 1.0 / (t.looks + 1)) * (sure - t.sure)
            t.looks, t.seen = t.looks + 1, stamp
            name = NAMES.get(kind, GROUP[group])
            t.names[name] = t.names.get(name, 0.0) + sure
            t.group = group if t.names.get(name) == max(t.names.values()) else t.group
        # One thing, two boxes: the one seen more often stays.
        self.things.sort(key=lambda t: (-bool(t.number), -t.looks * t.sure))
        inside, both = overlaps(boxes(self.things), boxes(self.things))
        group = np.array([t.group for t in self.things])
        same, kept = (both >= 0.5) | (inside > 0.8) & (group[:, None] == group[None]), []
        for i in range(len(self.things)):
            if not same[i, kept].any():
                kept.append(i)
        self.things = [self.things[i] for i in kept]

    def _among(self, tracks, stamp, give, followed, judge=None):
        """``judge`` says of a number whether it looks like a real thing, and its name.  The finder takes a
        tower for a vehicle now and then; until the judge agrees, a whole thing takes in no marks."""
        out, gone = [], set()
        for t in self.things:
            if t.sure < self.SHOWN and not t.number:    # goes with the ground: nothing to learn from its way
                t.trail = [(stamp, t.x, t.y)]
            else:
                t.trail = [p for p in t.trail if stamp - p[0] <= 1.2] + [(stamp, t.x, t.y)]
            inside = [s for s in tracks if abs(s.x - t.x) < 0.6 * t.w + 4 and abs(s.y - t.y) < 0.6 * t.h + 4]
            first = t.trail[0]
            gap = stamp - first[0]
            if gap > 0.3:
                t.vx, t.vy = (t.x - first[1]) / gap, (t.y - first[2]) / gap
                if gap > 0.8 and math.hypot(t.x - first[1], t.y - first[2]) > max(self.WAY * max(t.w, t.h), 3.0):
                    t.last = stamp
            real = [s for s in inside if not getattr(s, 'unsure', False)]
            mine = followed is not None and (t.number == followed or any(s.id == followed for s in inside))
            if t.looks < 2:
                continue
            if t.sure < self.SHOWN:
                self._seek(t, inside, stamp, give, judge, out, gone)
                continue
            long = max(t.w, t.h)
            near = [s for s in real if s.size > 0.4 * long]
            if t.number and t.sought and self._bird(t):    # found sitting: it keeps that number when it goes on
                self._seek(t, inside, stamp, give, judge, out, gone)
                continue
            if GROUP[t.group] == 'Bird' and not near and self._bird(t):
                self._seek(t, inside, stamp, give, judge, out, gone)
                continue
            if GROUP[t.group] == 'Bird' or len(inside) == 1 and near and not (t.number and t.number == followed):
                # Small: the mark is as good, and gets the name.
                for s in near[:1]:
                    if s.id not in gone and (GROUP[t.group] != 'Bird' or math.hypot(s.vx, s.vy) > self.FLIES * max(s.size, 6.0)):
                        gone.add(s.id)
                        out.append(Whole(**{k: getattr(s, k) for k in Marked.__dataclass_fields__}, name=t.name(), box=(t.w, t.h)))
                continue
            goes = bool(real) or t.last > 0 and stamp - t.last < 2.0
            lives = GROUP[t.group] in ('Person', 'Animal') and t.sure > self.LIVES and t.looks > 3 and long > 24
            if not (real or mine or lives or goes and t.sure > self.ALONE):
                self._seek(t, inside, stamp, give, judge, out, gone)
                continue
            t.number = t.number or give()
            held = ()
            if judge is None or judge.believes(t.number):
                own = '' if judge is None or followed is None or followed == t.number else judge.name_of(followed)     # a person followed in a boat stays the person
                held = tuple(s.id for s in inside if s.size < 0.9 * max(t.w, t.h) and s.id not in gone and not (own and s.id == followed and own != judge.name_of(t.number)))
            gone.update(held)
            out.append(Whole(id=t.number, x=t.x, y=t.y, vx=t.vx, vy=t.vy, size=max(t.w, t.h), sure=t.sure, age=stamp - t.born, coasting=stamp - t.seen > 1.0,
                             trail=tuple((x, y) for _, x, y in t.trail), name=t.name(), box=(t.w, t.h), holds=held, still=not goes))
        return [s for s in tracks if s.id not in gone] + out

    def propose(self, places, stamp):
        """Where the judge itself found something that stands: x, y, size."""
        for x, y, size in places:
            if all(abs(t.x - x) > 0.5 * (size + t.w) * 0.8 or abs(t.y - y) > 0.5 * (size + t.h) * 0.8 for t in self.things):
                self.things.append(Thing(GROUP.index('Vehicle'), x, y, size, size, stamp, stamp, looks=2, sure=0.3))

    @staticmethod
    def _on(t, o, long, bird):
        """Is something else marked there?  Two birds may swim side by side; one frame around both is the finder's mistake."""
        if bird and getattr(o, 'box', ()):
            return abs(t.x - o.x) < 0.35 * max(o.box[0], 12.0) and abs(t.y - o.y) < 0.35 * max(o.box[1], 12.0)
        return abs(t.x - o.x) < 0.5 * (o.size + 0.3 * long) and abs(t.y - o.y) < 0.5 * (o.size + 0.3 * long)

    def _bird(self, t):
        return GROUP[t.group] == 'Bird' and t.sure >= self.BIRD[0] and t.looks >= self.BIRD[1] and max(t.w, t.h) >= self.BIRD[2]

    def _seek(self, t, inside, stamp, give, judge, out, gone):
        """Something that stands: a parked truck, a boat, a person who waits, a bird on the water.  The finder points at
        many things that are none, so the judge has to agree; until it does, only the judge gets to see it."""
        long, bird = max(t.w, t.h), self._bird(t)
        if judge is None or long < self.LEAST or not (bird and t.number) and any(not getattr(s, 'unsure', False) and s.size > 0.3 * long for s in inside) or any(self._on(t, o, long, bird) for o in out if o.id > 0):
            return
        if stamp - t.no < (0.35 if bird else 1.0) * self.REST:
            t.seen = stamp
            return
        if not t.number:
            if t.key and judge.refuses(t.key):
                t.no, t.key = stamp, 0
                return
            if not t.key:
                self.keys -= 1
                t.key = self.keys
            if judge.finds(t.key):
                t.number, t.sought = give(), True
                judge.rename(t.key, t.number)
        if bird and stamp - t.seen > self.LEFT:         # it swam on, and the place is empty
            return
        held, looks = (), judge.told.get(t.number or t.key)
        if bird:                                        # it swims on: only the finder says that it is still there
            pass
        elif looks is None or looks.n < 8 or looks.real >= judge.NOT:     # kept while it is judged, and as long as it looks like something
            t.seen = stamp
        if t.number and judge.believes(t.number):
            held = tuple(s.id for s in inside if (bird or s.size < 0.9 * long) and s.id not in gone)
            gone.update(held)
        out.append(Whole(id=t.number or t.key, x=t.x, y=t.y, vx=0.0, vy=0.0, size=long, sure=t.sure, age=stamp - t.born, coasting=False,
                         trail=(), name='', box=(t.w, t.h), holds=held, still=True, sought=True, bird=bird))


def ready(folder, beside=True):
    """The whole-thing finder, or None where the net cannot run; then small marks are all there is."""
    try:
        return Things(Eyes(folder), beside)
    except Exception as exc:                            # no Core ML, no package, or one this Mac cannot load
        absent('the finder of whole things', exc)
        return None
