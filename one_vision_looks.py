"""More than one look at a picture with the same movement net.

The net was trained on things of 2 to 38 pixels.  What is larger fills more
than it can see at once: it marks an edge here and a wheel there, or nothing.
A quarter of the size, a thing of 40 to 160 pixels is one of 10 to 40, which
is what the net knows best.  So the past that was laid on the present anyway is
made four times smaller and the same net is asked again.  That costs a
sixteenth of the usual look.  Only places come back, never pixels, and only
those of large things: small ones stay with the usual look.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

SHRINK = 4
LARGE = 40.0                    # from this size on, in pixels, the small picture is asked
PAD = 32                        # the net halves its cells of four up to three times


SURE = 0.35                     # certainty from which a large cue stands for the parts seen in it


def small(luma, chroma, k=SHRINK):
    """What the net is given, ``k`` times smaller, filled up at the right and below."""
    def filled(least):
        h, w = luma.shape[-2:]
        down, right = -h % least, -w % least
        if not (down or right):
            return luma, chroma
        return F.pad(luma, (0, right, 0, down), mode='replicate'), F.pad(chroma, (0, right // 2, 0, down // 2), mode='replicate')
    luma, chroma = filled(2 * k)
    luma, chroma = F.avg_pool2d(luma, k), F.avg_pool2d(chroma, k)
    return filled(PAD)


def grown(rows, shape, k=SHRINK, least=LARGE):
    """Rows of ``peaks`` on the small picture as rows in the picture: place, step, size, certainty."""
    rows = np.array(rows, dtype=np.float64).reshape(-1, 6)
    rows[:, :2] = (rows[:, :2] + 0.5) * k - 0.5
    rows[:, 2:5] *= k
    h, w = shape
    return rows[(rows[:, 4] >= least) & (rows[:, 0] < w) & (rows[:, 1] < h)]


def one_each(usual, large):
    """The cues of both looks, the surest first.  Of a large thing one cue is
    left: what the usual look saw of it, parts that go the same way inside its
    body, are the same thing.  What goes another way there is its own.  A large
    cue that is not ``SURE`` gives way to a surer one inside it: on a real pitch
    such guesses wiped out the marks of every fourth player."""
    usual = np.asarray(usual, dtype=np.float64).reshape(-1, 6)
    if not len(large):
        return usual
    keep = np.ones(len(usual), bool)
    stay = []
    along = lambda a, b: np.hypot(a[..., 2] - b[2], a[..., 3] - b[3]) < 1.0 + 0.4 * np.hypot(b[2], b[3])
    for c in large[np.argsort(-large[:, 5], kind='stable')]:
        if any(np.hypot(c[0] - o[0], c[1] - o[1]) < 0.5 * max(c[4], o[4]) and along(c, o) for o in stay):
            continue
        inside = (np.hypot(usual[:, 0] - c[0], usual[:, 1] - c[1]) < 0.6 * c[4]) & along(usual, c) if len(usual) else keep
        if c[5] < SURE and (usual[inside & keep, 5] > c[5]).any():
            continue            # a guess at a large thing may not wipe out what the usual look sees
        stay.append(c)
        keep &= ~inside
    r = np.concatenate([usual[keep], np.array(stay).reshape(-1, 6)])
    return r[np.argsort(-r[:, 5], kind='stable')]


# -- the finer look -----------------------------------------------------------------
#
# A thing of two to six pixels that creeps by a fifth of a pixel in a picture is
# smaller and slower than what the net knows best.  Laid twice as large it is not.
# So parts of the picture are asked again at twice their size.  The net's input
# stays as large as it was, so the same Core ML model does it, and one part costs
# as much as the usual look.  Nothing is added to the picture: what comes back are
# places, and only those of things below ten pixels.
#
# What stands up slides against the ground when the camera travels, and that is all
# a tiny cue is.  So the finer look rests while the camera travels, and what the
# usual look is sure of is never replaced.

UP = 2                          # how much larger a part is laid
TINY = 10.0                     # only things below this size, in pixels, are taken from it
SHIFT = 16                      # every second time the parts lie this much further in: no seam stays where it was
RIM = 3.0                       # a cue this near a cut through the picture is of a thing cut in two
SLOW = 1.6                      # pixels in a thirtieth of a second the camera may travel
OVER = 0.5                      # seconds over which that is measured: a shake that comes back is no travel
DWELL = 4                       # looks a part stays where it is: a track needs four places before it is shown
FEW = 40                        # most cues taken from one part
TRAVELS, NO_TIME = 'the camera travels', 'no time'


@dataclass(frozen=True)
class Part:
    """A part of the picture that is asked at ``UP`` times its size, in pixels."""
    x: int
    y: int
    w: int
    h: int

    def holds(self, x, y, rim=0.0):
        return self.x + rim <= x < self.x + self.w - rim and self.y + rim <= y < self.y + self.h - rim


def _cubic(t, a=-0.75):
    """The weights of the four pixels around a place, as in ``grid_sample``."""
    near = lambda d: ((a + 2) * d - (a + 3)) * d * d + 1
    far = lambda d: ((a * d - 5 * a) * d + 8 * a) * d - 4 * a
    return [far(1 + t), near(t), near(1 - t), far(2 - t)]


def doubled(x):
    """Every plane at twice its size; the new pixels lie a quarter of an old one
    beside its middle, so four fixed filters do it."""
    lines = np.zeros((2, 5), np.float32)
    lines[0, :4], lines[1, 1:] = _cubic(0.75), _cubic(0.25)
    k = torch.from_numpy(np.einsum('ai,bj->abij', lines, lines).reshape(4, 1, 5, 5)).to(x.device, x.dtype)
    n, c, h, w = x.shape
    wide = F.pad(x, (2, 2, 2, 2), mode='replicate').reshape(n * c, 1, h + 4, w + 4)
    return F.pixel_shuffle(F.conv2d(wide, k), 2).reshape(n, c, 2 * h, 2 * w)


def cut(luma, chroma, part):
    """One part of every frame, before anything is worked out for the rest of the picture."""
    x, y, w, h = part.x, part.y, part.w, part.h
    return luma[..., y:y + h, x:x + w], chroma[..., y // 2:(y + h) // 2, x // 2:(x + w) // 2]


def larger(luma, chroma, part):
    """What the net is given for one part: the same frames, laid on the present one already."""
    return tuple(doubled(v) for v in cut(luma, chroma, part))


def back(rows, part, shape):
    """Rows of ``peaks`` on a part's answer as rows in the picture.  Kept is what is
    small and not cut in two by the part's rim; the picture's own rim cuts nothing
    that another look has whole."""
    rows = np.array(rows, dtype=np.float64).reshape(-1, 6)
    rows[:, 0] = part.x + (rows[:, 0] + 0.5) / UP - 0.5
    rows[:, 1] = part.y + (rows[:, 1] + 0.5) / UP - 0.5
    rows[:, 2:5] /= UP
    h, w = shape
    x, y = rows[:, 0], rows[:, 1]
    whole = ((x >= part.x + RIM) | (part.x <= 0)) & ((x < part.x + part.w - RIM) | (part.x + part.w >= w)) & \
            ((y >= part.y + RIM) | (part.y <= 0)) & ((y < part.y + part.h - RIM) | (part.y + part.h >= h))
    return rows[whole & (x < w) & (y < h) & (rows[:, 4] < TINY)][:FEW]


def beside(usual, fine, sure):
    """The usual cues and those of the finer look, which get a 1 in a seventh
    column.  Where both saw a thing the surer cue stays, but one the usual look is
    ``sure`` of always does."""
    usual = np.column_stack([usual, np.zeros(len(usual))]) if len(usual) else np.zeros((0, 7))
    fine = [np.column_stack([f, np.ones(len(f))]) for f in fine if len(f)]
    if not fine:
        return usual
    rows = np.concatenate([usual] + fine)
    rows = rows[np.lexsort((-rows[:, 5], ~((rows[:, 6] == 0) & (rows[:, 5] >= sure))))]
    apart = np.hypot(rows[:, None, 0] - rows[:, 0], rows[:, None, 1] - rows[:, 1])
    same = apart <= np.maximum(5.0, 0.45 * np.maximum(rows[:, None, 4], rows[:, 4]))
    keep = np.zeros(len(rows), bool)
    for i in range(len(rows)):
        keep[i] = not same[i, keep].any()
    rows = rows[keep]
    return rows[np.argsort(-rows[:, 5], kind='stable')]


class Finer:
    """Which parts are asked now, and why none if there are none."""

    def __init__(self):
        self.look = self.asked = 0
        self.reset()

    def reset(self):
        self.past, self.why, self.speed = deque(), 'starting', math.inf

    def travel(self, motion, stamp, shape):
        """For every picture.  How far the camera carries it in a thirtieth of a second."""
        if motion is None:
            self.past.clear()
        self.past.append((stamp, motion))
        while len(self.past) > 2 and stamp - self.past[1][0] >= OVER:
            self.past.popleft()
        took = 30.0 * (stamp - self.past[0][0])
        if took < 1.5:                                  # one picture alone tells too little
            self.speed = math.inf
            return self.speed
        way = np.eye(3)
        for _, m in list(self.past)[1:]:
            way = m @ way
        h, w = shape
        q = np.array([[0, w - 1, 0, w - 1, (w - 1) / 2], [0, 0, h - 1, h - 1, (h - 1) / 2], [1, 1, 1, 1, 1.0]])
        p = way @ q
        self.speed = float(np.median(np.hypot(*(p[:2] / p[2] - q[:2]))) / took)
        return self.speed

    def grid(self, shape, second):
        """The picture cut into ``UP`` x ``UP`` parts; ``second``: a little further in."""
        h, w = shape
        ph, pw, off = h // UP, w // UP, SHIFT * bool(second)
        return [Part(x, y, pw, ph) for y in (off, h - ph - off) for x in (off, w - pw - off)]

    def plan(self, shape, count, focus=None):
        """``count`` parts for this look, 0 to 4, in turns.  ``focus``: a place that is
        followed or looked at; it gets every second look, or one of the parts."""
        self.why = NO_TIME if count <= 0 else TRAVELS if self.speed >= SLOW else ''
        if self.why:
            return []
        self.look += 1
        parts = self.grid(shape, self.asked % 2)
        if count >= len(parts):
            self.asked += 1
            return parts
        out = []
        if focus is not None and (count > 1 or self.look % 2):
            pw, ph = parts[0].w, parts[0].h
            out.append(Part(*(int(np.clip(v - n / 2, 0, whole - n)) // 4 * 4 for v, n, whole in ((focus[0], pw, shape[1]), (focus[1], ph, shape[0]))), pw, ph))
        left = count - len(out)
        if left:
            first = self.asked // DWELL * left
            out += [parts[(first + k) % len(parts)] for k in range(left)]
            self.asked += 1
        return out
