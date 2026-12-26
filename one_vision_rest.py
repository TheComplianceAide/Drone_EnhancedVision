"""What was recognised while it moved stays marked when it stops.

A bird that lands is still a bird, but nothing moves any more and the movement net
is silent.  Here its small picture is kept, and looked for around the place where it
must be in every new frame.  No net, and nothing is guessed: it is shown only where
its own picture is found again, and only as long as the judge, who keeps looking at
it, agrees.  Whatever never went anywhere is not taken in: a leaf, a glint on a wave.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from one_vision_things import Whole, moved


@dataclass
class Kept:
    number: int
    x: float
    y: float
    size: float
    name: str
    born: float
    seen: float                 # by the movement net
    found: float                # its own picture
    picture: np.ndarray | None = None
    vx: float = 0.0             # over the ground, pixels a second
    vy: float = 0.0
    shown: float = 0.0          # seconds it was marked for sure
    went: bool = False
    like: float = 0.0
    tried: bool = False         # whether another spot was ever put to the judge
    told: object = None         # what the judge had seen of it before that
    trial: float = 0.0          # since when it is only a guess that this spot is it; not shown until the judge agrees


class Resting:
    LARGEST = 40.0              # pixels; what is larger the finder of whole things sees
    SHOWN = 0.4                 # seconds it must have been marked for sure
    WENT = 2.0                  # own lengths it must have gone
    REAL = 0.70                 # and the judge's belief in it by then
    LIKE, LOST = 0.60, 0.5      # how alike its picture must be, and after how many seconds without it is given up
    LEARN = 0.12                # how fast its picture follows its looks
    STILL = 0.45                # the judge's belief may sink this low: sitting it looks less like a bird than flying
    TRIAL = 1.5                 # seconds the judge has for a spot that may be it

    def __init__(self):
        self.reset()

    def reset(self):
        self.kept, self.at = {}, None

    @staticmethod
    def _half(size):
        return int(np.clip(round(0.8 * size), 5, 22))

    @staticmethod
    def _grey(frame, x, y, half):
        """The piece around a place, to a fraction of a pixel; ``None`` at the edge."""
        h, w = frame.shape[:2]
        if not (half + 2 <= x < w - half - 3 and half + 2 <= y < h - half - 3):
            return None
        return cv2.cvtColor(cv2.getRectSubPix(frame, (2 * half + 1, 2 * half + 1), (float(x), float(y))), cv2.COLOR_BGR2GRAY).astype(np.float32)

    def _search(self, frame, t, x, y, reach):
        """Where around x, y its picture is most alike, and how much."""
        half = t.picture.shape[0] // 2
        h, w = frame.shape[:2]
        cx, cy, r = int(round(x)), int(round(y)), half + reach
        if not (r <= cx < w - r and r <= cy < h - r):
            return None
        part = cv2.cvtColor(frame[cy - r:cy + r + 1, cx - r:cx + r + 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        like = cv2.matchTemplate(part, t.picture, cv2.TM_CCOEFF_NORMED)
        u = np.arange(-reach, reach + 1)
        near = like - 0.15 * ((u[None] + cx - x) ** 2 + (u[:, None] + cy - y) ** 2) / max(reach, 1) ** 2      # of two equal ones the nearer
        j, i = np.unravel_index(int(near.argmax()), near.shape)
        dx = dy = 0.0
        if 0 < i < 2 * reach and 0 < j < 2 * reach:
            for axis, (a, b, c) in enumerate(((like[j, i - 1], like[j, i], like[j, i + 1]), (like[j - 1, i], like[j, i], like[j + 1, i]))):
                bend = a - 2 * b + c
                d = float(np.clip(0.5 * (a - c) / bend, -0.5, 0.5)) if bend < -1e-6 else 0.0
                dx, dy = (d, dy) if axis == 0 else (dx, d)
        return cx + i - reach + dx, cy + j - reach + dy, float(like[j, i])

    def _spot(self, frame, t, taken=()):
        """The spot near its last place that stands out most: the bird, once the splash of its landing is gone.
        ``taken``: x, y, size of what is marked already."""
        r = int(np.clip(round(2.2 * t.size), 14, 40))
        h, w = frame.shape[:2]
        cx, cy = int(round(t.x)), int(round(t.y))
        if not (r <= cx < w - r and r <= cy < h - r):
            return None
        part = cv2.cvtColor(frame[cy - r:cy + r + 1, cx - r:cx + r + 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        out = np.abs(cv2.GaussianBlur(part, (0, 0), 1.6) - cv2.medianBlur(part.astype(np.uint8), 2 * min(r // 2, 12) + 1).astype(np.float32))
        usual = float(np.median(out))
        u = np.arange(-r, r + 1)
        near = out * np.exp(-0.5 * (u[None] ** 2 + u[:, None] ** 2) / (1.2 * r) ** 2)
        for x, y, size in taken:
            near[np.hypot(u[None] + cx - x, u[:, None] + cy - y) < max(5.0, 0.9 * size)] = 0.0
        j, i = np.unravel_index(int(near.argmax()), near.shape)
        return (cx + i - r, cy + j - r) if out[j, i] > max(6.0, 4.0 * usual) else None

    def _again(self, frame, t, stamp, judge, taken):
        """Its picture is gone.  Once, what stands out most there is put to the judge afresh."""
        at = None if t.tried or judge is None else self._spot(frame, t, taken)
        t.tried = True
        if at is not None and stamp == t.found and math.hypot(at[0] - t.x, at[1] - t.y) < max(3.0, 0.5 * t.size):
            return False                                # it is there already
        size = min(t.size, 9.0)
        piece = None if at is None else self._grey(frame, *at, self._half(size))
        if piece is None:
            return False
        t.x, t.y, t.vx, t.vy, t.size, t.picture, t.trial, t.found = *map(float, at), 0.0, 0.0, size, piece, stamp, stamp
        t.told = judge.told.pop(t.number, None)
        return True

    def add(self, frame, motion, stamp, tracks, judge):
        """The marks and, among them, what rests.  Before the judge looks."""
        step = 0.0 if self.at is None else min(stamp - self.at, 0.5)
        self.at = stamp
        if motion is None:
            self.kept = {}
            return tracks
        live = {s.id: s for s in tracks}
        out, instead = [], {}
        for t in list(self.kept.values()):
            t.x, t.y = moved(motion, t.x, t.y)
            s = live.get(t.number)
            if s is not None and not s.coasting and not getattr(s, 'unsure', False):
                if t.trial and t.told is not None:
                    judge.told[t.number] = t.told
                t.trial, t.told = 0.0, None
                continue                                # it moves; ``learn`` takes in its picture
            taken = [(o.x, o.y, o.size) for o in [*tracks, *self.kept.values()] if getattr(o, 'id', getattr(o, 'number', None)) != t.number and getattr(o, 'id', 1) > 0]
            told = judge.told.get(t.number) if judge is not None else None
            if t.trial and told is not None and told.n >= 3 and told.belief >= judge.NOT:
                t.trial = 0.0                           # it is
            if t.picture is None or told is not None and told.n > (2 if t.trial else 0) and told.belief < (judge.NOT if t.trial else self.STILL) \
                    or t.trial and stamp - t.trial > self.TRIAL or stamp - t.seen > 0.5 and not (t.went and t.shown >= self.SHOWN):
                self.kept.pop(t.number)
                continue
            if any(s.id > 0 and s.id != t.number and not getattr(s, 'unsure', False) and not s.coasting and math.hypot(s.x - t.x, s.y - t.y) < 0.5 * max(s.size, t.size) for s in tracks):
                self.kept.pop(t.number)                 # another mark is on it
                continue
            x, y = t.x + t.vx * step, t.y + t.vy * step
            found = self._search(frame, t, x, y, int(np.clip(round(3 + 0.25 * t.size + 0.5 * math.hypot(t.vx, t.vy) * step), 3, 14)))
            if found is None:
                self.kept.pop(t.number)
                continue
            t.like = found[2]
            if t.like >= self.LIKE:
                if step > 0:
                    t.vx, t.vy = (v + 0.2 * (np.clip((q - p) / step, -300, 300) - v) for v, q, p in ((t.vx, found[0], t.x), (t.vy, found[1], t.y)))
                t.x, t.y, t.found = found[0], found[1], stamp
                piece = self._grey(frame, t.x, t.y, t.picture.shape[0] // 2)
                if piece is not None:
                    t.picture += self.LEARN * (piece - t.picture)
            else:
                t.x, t.y, t.vx, t.vy = x, y, 0.8 * t.vx, 0.8 * t.vy
                if stamp - t.found > self.LOST and not (t.went and t.shown >= self.SHOWN and self._again(frame, t, stamp, judge, taken)):
                    self.kept.pop(t.number)
                    continue
            if not (t.went and t.shown >= self.SHOWN):
                continue
            if not t.tried and told is not None and told.n and told.belief < judge.NOT:
                self._again(frame, t, stamp, judge, taken)     # its mark may have gone along with the splash or the wake
            instead[t.number] = Whole(id=t.number, x=t.x, y=t.y, vx=t.vx, vy=t.vy, size=t.size, sure=t.like, age=stamp - t.born, coasting=False,
                                      trail=(), name=t.name, box=(t.size, t.size), still=True, known=True, trial=t.trial > 0)
        for s in tracks:
            out.append(instead.pop(s.id, s))
        return out + list(instead.values())

    def learn(self, frame, stamp, shown, judge, tracker=None):
        """After the judge: remember what is marked for sure, by name and by its looks."""
        for s in shown:
            if s.id <= 0 or getattr(s, 'unsure', False) or getattr(s, 'still', False) or s.coasting or not getattr(s, 'name', '') or s.size > self.LARGEST or getattr(s, 'holds', ()):
                continue
            t = self.kept.get(s.id)
            if t is None:
                t = self.kept[s.id] = Kept(s.id, s.x, s.y, s.size, s.name, stamp - s.age, stamp, stamp)
            else:
                t.shown += min(stamp - t.seen, 0.2)
            told = judge.told.get(s.id) if judge is not None else None
            t.trial, t.tried = 0.0, False
            t.x, t.y, t.size, t.name, t.vx, t.vy, t.seen, t.found = s.x, s.y, s.size, s.name, s.vx, s.vy, stamp, stamp
            if s.trail and told is not None and told.belief >= self.REAL:
                t.went = t.went or math.hypot(s.x - s.trail[0][0], s.y - s.trail[0][1]) > self.WENT * s.size
            t.picture = self._grey(frame, s.x, s.y, self._half(s.size))
        if tracker is not None and self.kept:           # when it goes on, it gets its number back
            for g in tracker.gone:
                t = self.kept.get(g.number)
                if t is not None:
                    g.x, g.y, g.vx, g.vy, g.seen = t.x, t.y, t.vx / 30.0, t.vy / 30.0, stamp
