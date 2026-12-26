"""Which marks deserve belief: today's tracker, and two reasons to doubt it.

still    From many corners of two frames half a second apart follows how the
         camera moved, and with it a line on which each still thing must have
         ended up, however high it stands.  A thing that keeps to its line, and
         shifted no further than still things do, is explained by standing still:
         lamp posts, masts, treetops.
crowd    Where many short-lived things came and went lately, going the same way
         as this one, this one is probably another of them: whitecaps, leaves.
         Things that last do not count, so a flock stays a flock.

Nothing is thrown away.  A doubted track keeps its number and its place, can
be followed, and is shown as unsure (``Seen.unsure``).

The first setting of ``crowd`` doubted seven real birds over a river three times
out of four.  Since then only what went nowhere counts as clutter, what came back
under a new number does not, and the bar is higher: 95 % of their marks are sure,
and more waves are marked than with the first setting.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from one_vision_tracks import Seen, Tracker

BACK = 16               # frames between the two that are compared
EVERY = 3               # frames between two comparisons
WORK = 960              # width of the picture they are made on


@dataclass(frozen=True)
class Marked(Seen):
    unsure: bool = False
    stands: bool = False        # explained by standing still while the camera moved
    crowd: float = 0.0          # how much like it flickered up and went out around it lately
    steady: float = 1.0         # the share of pictures in which the movement net saw it


class Doubter(Tracker):
    BAR, REACH, NEAR = 5.0, 120.0, 1.5
    WENT = 2.0          # own lengths: what went further before it was lost was no wave and no leaf

    def __init__(self, still=True, crowd=True, beside=False):
        super().__init__()
        self.use_still, self.use_crowd = still, crowd
        self.helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix='one-vision-doubt') if beside else None
        self._clear()

    def _clear(self):
        self.dead, self.path, self.past, self.k, self.asked = [], [], [], 0, None

    def reset(self):
        super().reset()
        self._clear()

    def close(self):
        if self.helper is not None:
            self.helper.shutdown(wait=True)

    def look(self, frame, small=None):
        """The decoded frame, before ``update`` of the same frame.  ``small``: it in grey, ``WORK`` wide, if somebody has it."""
        if small is not None and small.shape[1] == WORK:
            self.now = small if self.use_still else None
            return
        self.now = cv2.cvtColor(cv2.resize(frame, (WORK, max(1, round(frame.shape[0] * WORK / frame.shape[1]))), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY) if self.use_still else None

    def update(self, cues, motion, stamp, shape, parts=()):
        self.k += 1
        if motion is None:
            self.dead, self.path, self.past = [], [], []
        else:
            self.path = (self.path + [motion])[-BACK:]
            if self.dead:
                q = np.array([[d[0], d[1], 1.0] for d in self.dead]) @ motion.T
                self.dead = [(x / z, y / z, *d[2:]) for (x, y, z), d in zip(q.tolist(), self.dead)]
        before = list(self.tracks)
        out = super().update(cues, motion, stamp, shape, parts)
        if cues is not None:
            for t in before:
                if id(t) not in self.spared:            # nobody looked for a tiny thing where the closer look was not
                    t.asked = t.__dict__.get('asked', 0) + 1
        alive = {id(t) for t in self.tracks}
        for t in before:
            went = math.dist(t.trail[0], t.trail[-1]) if t.trail else 0.0
            if id(t) not in alive and t.hits >= 3 and went <= self.WENT * max(t.size, 6.0) and 20 < t.x < shape[1] - 20 and 20 < t.y < shape[0] - 20:
                self.dead.append((t.x, t.y, t.vx, t.vy, t.seen - t.born, stamp))
        self.dead = [d for d in self.dead if stamp - d[5] < 6.0][-600:]
        self._returned(stamp)
        now = getattr(self, 'now', None)
        if now is not None:
            self.past = (self.past + [now])[-BACK - 1:]
            self.now = None
            if self.k % EVERY == 0 and len(self.past) > BACK and len(self.path) == BACK and any(len(t.trail) > BACK for t in self.tracks):
                self._take()                            # the one before, should it still run
                pairs = [(t, t.trail[-1], t.trail[-1 - BACK]) for t in self.tracks if len(t.trail) > BACK]
                job = self.past[0], self.past[-1], list(self.path), shape, pairs
                self.asked = self.helper.submit(self._compare, *job) if self.helper is not None else self._compare(*job)
        if self.asked is not None and (self.helper is None or self.asked.done()):
            self._take()
        gone = np.array(self.dead).T if self.dead else None
        known = {t.number: t for t in self.tracks if t.number}
        made = []
        for s in out:
            t = known[s.id]
            crowd = self._crowd(t, stamp, gone)
            stands = self._stands(t)
            made.append(Marked(**{k: getattr(s, k) for k in Seen.__dataclass_fields__}, unsure=stands or self._doubted(t, stamp, crowd), stands=stands, crowd=crowd,
                               steady=t.hits / (t.__dict__.get('asked', 0) + 1)))
        return made

    def _returned(self, stamp):
        """A track that began where a lost one should be by then is that one again, and no second thing that vanished."""
        for t in self.tracks:
            if t.hits != 3 or t.__dict__.get('looked') or stamp - t.born > 1.0:
                continue
            t.looked, best = True, None
            for i, (x, y, vx, vy, _, at) in enumerate(self.dead):
                fast = math.hypot(vx, vy)
                if -0.35 < t.born - at < 0.8 and math.hypot(t.vx - vx, t.vy - vy) < 10 + 0.35 * fast:
                    off = math.hypot(t.x - x - 0.5 * (vx + t.vx) * (stamp - at), t.y - y - 0.5 * (vy + t.vy) * (stamp - at))
                    if off < 12 + 0.3 * fast and (best is None or off < best[0]):
                        best = off, i
            if best is not None:
                self.dead.pop(best[1])

    def _take(self):
        got, self.asked = self.asked, None
        try:
            told = (got.result() if self.helper is not None and got is not None else got) or ()
        except Exception:                               # one look less at who stands
            told = ()
        for t, stands in told:
            t.__dict__.setdefault('still', []).append(stands)

    def _compare(self, old, now, path, shape, pairs):
        """Which of the tracks stand: a track, its place now and its place ``BACK`` frames ago, both on the present picture."""
        H = np.eye(3)
        for m in path:
            H = m @ H
        k = old.shape[1] / shape[1]
        S = np.diag([k, k, 1.0])
        p = cv2.goodFeaturesToTrack(old, 500, 0.005, 14, blockSize=5)
        if p is None or len(p) < 60:
            return
        on = cv2.perspectiveTransform(p, S @ H @ np.linalg.inv(S))
        flow = dict(winSize=(19, 19), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        q, good, _ = cv2.calcOpticalFlowPyrLK(old, now, p, on.copy(), **flow)
        r, back, _ = cv2.calcOpticalFlowPyrLK(now, old, q, p.copy(), **flow)
        fine = (good[:, 0] > 0) & (back[:, 0] > 0) & (np.abs(r - p).max((1, 2)) < 0.4)
        p, q, on = p[fine, 0] / k, q[fine, 0] / k, on[fine, 0] / k
        far = np.hypot(*(q - on).T)
        if len(q) < 60 or (far > 2.0).mean() < 0.08:        # nothing to tell heights by
            return
        try:
            F, fits = cv2.findFundamentalMat(p, q, cv2.USAC_MAGSAC, 1.0, 0.999, 1500)
        except cv2.error:                               # OpenCV fails instead of saying that nothing fits; seen in the dark
            return
        if F is None or F.shape != (3, 3) or fits.mean() < 0.6:
            return
        most, back, out = 1.3 * float(np.percentile(far, 97)) + 1.0, np.linalg.inv(H), []
        for t, here, carried in pairs:
            here, carried = np.array([*here, 1.0]), np.array([*carried, 1.0])
            then = back @ carried
            line = F @ (then / then[2])
            off = abs(line @ here) / (math.hypot(line[0], line[1]) + 1e-12)
            out.append((t, off < self.NEAR and math.hypot(*(here - carried)[:2]) < most))
        return out

    def _stands(self, t):
        told = t.__dict__.get('still', [])[-10:]
        return self.use_still and len(told) >= 2 and sum(told) > 0.6 * len(told)

    def _crowd(self, t, stamp, gone):
        """How much went out around it that was like it."""
        if gone is None:
            return 0.0
        x, y, vx, vy, age, at = gone
        near = ((x - t.x) ** 2 + (y - t.y) ** 2) / self.REACH ** 2
        same = ((vx - t.vx) ** 2 + (vy - t.vy) ** 2) / (0.5 + 0.35 * math.hypot(t.vx, t.vy)) ** 2
        like = (age < 2.5) & (near < 4) & (same < 6)
        return float((np.exp(-0.5 * (near + same)) * (1.0 - (stamp - at) / 6.0))[like].sum())

    def _doubted(self, t, stamp, crowd):
        return self.use_crowd and crowd > self.BAR * (1.0 + max(0.0, stamp - t.born - 2.5))
