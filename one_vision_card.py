"""The second look: the recording on the aircraft's own card, after landing.

The live picture is a small, squeezed copy of what the camera saw.  The card has
four times the pixels, and nobody waits for the answer.  So the same movement
net sees the recording at its full size, in tiles, and it sees every chosen
picture twice: with the half second before it and with the half second after it.
A thing that has just come into view has no past yet, but it has a future.

One camera motion, one tracker and one list for the whole picture; only the net
is run in tiles.  Large things, which the net does not know at this size, are
looked for in the whole picture made smaller.  Nothing here is live, and nothing
here makes a picture: it says when and where something moved.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

import one_vision_looks as wide
import one_vision_watch as watch
from one_vision_align import FIRST, SMALL, Camera, Fitter, scaled
from one_vision_engine import VIDEO
from one_vision_ops import coarse
from one_vision_tracks import CELL, Marks, Tracker, peaks

TILE = (1088, 1920)             # what the Core ML model of the movement net was made for
SEAM = 16                       # pixels two tiles share at least: rows and columns next to a border are asked of the other one
REACH = max(watch.LAGS) * FIRST
GAP = 1.0                       # seconds without a picture after which the past is of no use, as in the engine
LARGE = (4, 40.0), (16, 160.0)  # so many times smaller the picture is asked for things from so many pixels on


@dataclass
class Kept:
    """One decoded picture, as long as somebody may still ask for it."""
    stamp: float
    y: torch.Tensor             # half precision: a 4K picture takes 25 MB, and there are 33 of them
    c: torch.Tensor
    small: torch.Tensor
    step: np.ndarray            # from the picture before to this one
    asked: bool


@dataclass
class Look:
    stamp: float
    cues: np.ndarray            # 6 x h x w, as the net's
    motion: np.ndarray | None   # from the last look to this one; None: nothing before counts any more
    shape: tuple                # rows, columns of the picture
    sides: tuple                # share of the past and of the coming pictures that could be laid
    large: np.ndarray | None = None     # rows of the large things


def tiles(length, size, seam=SEAM):
    """Where tiles of ``size`` begin so that they cover ``length``."""
    if length <= size:
        return [0]
    n = math.ceil((length - seam) / (size - seam))
    return [int(round(v / CELL)) * CELL for v in np.linspace(0, length - size, n)]


def owners(length, size, starts):
    """For every cell the tile whose border is farthest away."""
    at = (np.arange(length // CELL) + 0.5) * CELL
    depth = [np.minimum(np.where(a == 0, np.inf, at - a), np.where(a + size >= length, np.inf, a + size - at)) for a in starts]
    return np.argmax(np.stack(depth), 0)


def both_ways(past, coming, before, after):
    """One answer out of two for the same picture.  ``past`` and ``coming`` are
    cues (6 x h x w), ``before`` and ``after`` how much of the past and of the
    coming pictures each cell could be compared with, 0..1.  Seen backwards a
    thing goes the other way, so those steps are turned round."""
    weight = np.stack([before, after]).astype(np.float32) + 1e-6
    p = np.clip(np.stack([past[0], coming[0]]), 1e-6, 1 - 1e-6)
    sure = (weight * np.log(p / (1 - p))).sum(0) / weight.sum(0)
    share = weight * p
    share /= share.sum(0)
    turned = coming[1:].copy()
    turned[2:4] *= -1.0
    return np.concatenate([(1.0 / (1.0 + np.exp(-sure)))[None], share[0] * past[1:] + share[1] * turned]).astype(np.float32)


class SecondLook:
    """``add`` every decoded picture in order; what was looked at comes back
    half a second later.  ``end`` gives the rest."""

    def __init__(self, net, split, fast, every=2, ahead=True):
        self.net, self.split, self.fast = net, split, fast          # the net, picture -> brightness and colour, the frame kernels
        self.every, self.ahead = int(every), bool(ahead)
        if not 1 <= self.every <= 8:
            raise ValueError('every: at least each eighth picture has to be looked at')
        self.camera, self.fitter = Camera(), Fitter(fast)
        self.kept, self.count, self.shape, self.last = deque(), 0, None, None
        self.looks, self.tiles_run, self.unfollowed = 0, 0, 0

    def add(self, frame, stamp):
        h, w = frame.shape[:2]
        found = self.camera.update(frame)
        new = self.shape != (h, w) or not self.kept or not 0.0 < stamp - self.kept[-1].stamp <= GAP or not found.ok
        out = []
        if new:
            self.unfollowed += bool(self.kept)
            out = self.end()
        self.shape = h, w
        H, W = (h + 15) // 16 * 16, (w + 15) // 16 * 16
        H, W = (H if H > TILE[0] else (h + 31) // 32 * 32), (W if W > TILE[1] else (w + 31) // 32 * 32)
        if (H, W) != (h, w):
            frame = np.pad(frame, ((0, H - h), (0, W - w), (0, 0)), mode='edge')
        with torch.inference_mode():
            y, c = self.split(np.ascontiguousarray(frame))
            self.kept.append(Kept(float(stamp), y.half(), c.half(), coarse(y), None if new else found.H, self.count % self.every == 0))
        self.count += 1
        return out + self._due(stamp - REACH if self.ahead else stamp)

    def end(self):
        """No more pictures belong to these: looks at the rest with what there is."""
        out = self._due(math.inf)
        self.kept.clear()
        self.last = None
        return out

    def _due(self, until):
        out = []
        for i, k in enumerate(self.kept):
            if k.asked and k.stamp <= until + 1e-6:
                out.append(self._look(i))
                k.asked = False
        while len(self.kept) > 1 and not self.kept[0].asked and self._next() - self.kept[1].stamp > REACH + 0.5 * FIRST:
            self.kept.popleft()
        return out

    def _next(self):
        """When the next look is, or could be."""
        return next((k.stamp for k in self.kept if k.asked), self.kept[-1].stamp)

    # -- one look ----------------------------------------------------------------
    def _look(self, i):
        now = self.kept[i]
        way, back = np.eye(3), {i: np.eye(3)}           # present pixel -> pixel of each kept picture
        for j in range(i - 1, -1, -1):
            way = np.linalg.inv(self.kept[j + 1].step) @ way
            back[j] = way / way[2, 2]
        way = np.eye(3)
        for j in range(i + 1, len(self.kept)):
            way = self.kept[j].step @ way
            back[j] = way / way[2, 2]
        sides = [self._pick(i, range(0, i + 1), back)]
        if self.ahead:
            sides.append(self._pick(i, range(i, len(self.kept)), back))
        others = sorted({j for s in sides for j in s if j != i})
        light = {}
        if others:
            fits, lights = self.fitter.fit(now.small, [self.kept[j].small for j in others], [scaled(back[j], SMALL) for j in others])
            for j, m, l in zip(others, fits, lights):
                back[j], light[j] = scaled(m, 1.0 / SMALL), l
        h, w = self.shape
        cells = (h + CELL - 1) // CELL, (w + CELL - 1) // CELL
        told, seen, large = [], [], np.zeros((0, 6))
        for side in sides:
            if all(j == i for j in side):
                continue
            seen.append(np.mean([self._shown(back[j], cells) if j != i else np.zeros(cells, np.float32) for j in side[2:]], 0))
            cue, few = self._ask(now, [None if j == i else (self.kept[j], back[j], light[j]) for j in side])
            turned = side[-1] > i
            told.append((cue[:, :cells[0], :cells[1]], turned))
            if len(told) == 1:                          # by what came before, if there is any
                large = few
                large[:, 2:4] *= -1.0 if turned else 1.0
        if not told:
            cues = np.zeros((6, *cells), np.float32)
        elif len(told) == 1:
            cues, turned = told[0]
            if turned:                                  # nothing before it: only what comes
                cues = cues.copy()
                cues[3:5] *= -1.0
        else:
            cues = both_ways(told[0][0], told[1][0], *seen)
        motion, self.last = None if self.last is None else np.linalg.inv(self._since(i)), now.stamp
        self.looks += 1
        shares = [0.0, 0.0]
        for (_, turned), s in zip(told, seen):
            shares[int(turned)] = float(s.mean())
        return Look(now.stamp, cues, motion, (h, w), tuple(shares), large)

    def _since(self, i):
        """Present pixel -> pixel of the last picture that was looked at."""
        way = np.eye(3)
        for j in range(i, 0, -1):
            if self.kept[j].stamp <= self.last:
                break
            way = np.linalg.inv(self.kept[j].step) @ way
        return way / way[2, 2]

    def _pick(self, i, among, back):
        """The kept picture nearest to each lag, on one side of picture ``i``.
        The picture itself only when there is no other."""
        now, among = self.kept[i].stamp, list(among)
        rest = [j for j in among if j != i] or [i]
        return [i if g == 0 else min(rest, key=lambda j: abs(abs(now - self.kept[j].stamp) - g * FIRST)) for g in watch.LAGS]

    def _shown(self, back, cells):
        """1 for every cell that the other picture shows too."""
        h, w = self.shape
        x, y = np.meshgrid((np.arange(cells[1]) + 0.5) * CELL - 0.5, (np.arange(cells[0]) + 0.5) * CELL - 0.5)
        z = back[2, 0] * x + back[2, 1] * y + back[2, 2]
        u, v = (back[0, 0] * x + back[0, 1] * y + back[0, 2]) / z, (back[1, 0] * x + back[1, 1] * y + back[1, 2]) / z
        return ((u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1) & (z > 0)).astype(np.float32)

    @torch.inference_mode()
    def _ask(self, now, others):
        """What the net says of this picture and the four others, which are
        laid on it first: its map, and rows of the large things.  The same input
        as in the engine."""
        ys, cs = self.fast.lay(now.y.float(), now.c.float(),
                               [None if o is None else (o[0].y.float(), o[0].c.float(), o[1], o[2]) for o in others], self.shape)
        n, (H, W) = len(watch.LAGS), ys.shape[-2:]
        luma = (ys.view(1, n, H, W) * VIDEO + 16.0) / 255.0
        colour = cs * (224.0 / 255.0 / 255.0)
        early, late = watch.LAGS.index(3), watch.LAGS.index(16)
        chroma = torch.cat([colour[:1], colour[early:early + 1] - colour[:1], colour[late:late + 1] - colour[:1]], 1)
        few = np.zeros((0, 6))
        for k, least in LARGE:
            if min(H, W) >= 32 * k:                     # smaller there would be nothing around it
                part = self.net.beside(*wide.small(luma, chroma, k))[0][0].float().cpu().numpy()
                few = wide.one_each(few, wide.grown(peaks(part, Tracker.LOW), self.shape, k, least))
        size = min(H, TILE[0]), min(W, TILE[1])
        rows, columns = tiles(H, size[0]), tiles(W, size[1])
        of_row, of_column = owners(H, size[0], rows), owners(W, size[1], columns)
        out = np.zeros((6, H // CELL, W // CELL), np.float32)
        for r, y in enumerate(rows):
            for q, x in enumerate(columns):
                cue, _ = self.net(luma[..., y:y + size[0], x:x + size[1]].contiguous(),
                                  chroma[..., y // 2:(y + size[0]) // 2, x // 2:(x + size[1]) // 2].contiguous())
                cue = cue[0].float().cpu().numpy()
                if not np.isfinite(cue.sum()):
                    raise RuntimeError('the movement net gave invalid numbers on the %s' % self.net.used)
                mine_y, mine_x = np.flatnonzero(of_row == r), np.flatnonzero(of_column == q)
                a, b, c, d = mine_y[0], mine_y[-1] + 1, mine_x[0], mine_x[-1] + 1
                out[:, a:b, c:d] = cue[:, a - y // CELL:b - y // CELL, c - x // CELL:d - x // CELL]
                self.tiles_run += 1
        return out, few


class Follower(Tracker):
    """The usual tracker, with room for four times the picture.  A stricter bar
    of 0.55 lost nothing on made-up scenes, but of a real 4K recording of a
    football match the review showed 40 of 100 running players, with the usual one 63."""
    CUES = 320                  # four times the cues it may take from one


@dataclass
class Found:
    """One thing that moved, over all the time it was marked."""
    number: int
    began: float                # when its first cue was
    ended: float = 0.0
    firm: float = 0.0           # seconds it was marked, each counted by how sure the tracker was
    places: list = field(default_factory=list)      # time, x, y, size, speed over the ground in pixels a second

    def at(self, stamp):
        """Its middle and size at a time, between the looks."""
        t = np.array([p[0] for p in self.places])
        return tuple(float(np.interp(stamp, t, [p[k] for p in self.places])) for k in (1, 2, 3))


class List:
    """What moved in the recording, the surest first."""

    def __init__(self, tracker=None):
        self.tracker, self.marks, self.found, self.before = tracker or Follower(), Marks(), {}, None

    def add(self, look):
        """The marks of this look: what is seen in it, one for each body."""
        cues, large = look.cues, look.large
        if large is not None and len(large):
            cues = peaks(cues, self.tracker.LOW, self.tracker.CUES)
            cues = wide.one_each(cues, large)
        shown = self.marks([t for t in self.tracker.update(cues, look.motion, look.stamp, look.shape) if not t.coasting])
        step = 0.0 if self.before is None or look.motion is None else look.stamp - self.before
        self.before = look.stamp
        for t in shown:
            f = self.found.setdefault(t.id, Found(t.id, look.stamp - t.age))
            f.ended = look.stamp
            f.firm += step * max(t.sure, 0.0) / Tracker.MOST
            f.places.append((look.stamp, t.x, t.y, t.size, math.hypot(t.vx, t.vy)))
        return shown

    def surest(self):
        return sorted(self.found.values(), key=lambda f: -f.firm)
