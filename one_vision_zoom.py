"""The super zoom of One Vision: twice the resolution from eight frames.  Its
successor, ``Zoom2Net``, is further down; this one stays as what is used without it.

Hand and wind move the camera by fractions of a pixel, so every frame samples
the ground at slightly different places.  The net is shown the window from
eight frames laid on one grid of double density.  For every pixel of that grid
it answers how much of each frame to take, and a 5 x 5 filter whose weights
add up to one.  The picture is then made from the decoded pixels with those
weights.  The net never outputs a brightness, so what no frame shows cannot
appear.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from one_vision_air import Block, conv, twice

LAGS = (0, 1, 2, 4, 6, 9, 12, 16)   # frames back
REACH = 2                           # the filter covers this far on every side, on the double grid
TAPS = (2 * REACH + 1) ** 2
ROOM = 0.35                         # how far beyond its neighbours a pixel may go, share of their range


def pack(stack, phase):
    """What the net is given.  ``stack``: B x 8 x 2H x 2W, brightness 0..1 of
    each frame on the double grid, now first.  ``phase``: B x 32 x H x W, where
    each frame's own pixels lie against that grid: sine per axis, then cosine
    per axis.  The sine alone is the same for a pixel right here and one half a
    pixel off."""
    now = stack[:, :1]
    x = torch.cat([now * 2 - 1, 8 * (stack[:, 1:] - now)], 1).clamp(-4, 4)
    return torch.cat([F.pixel_unshuffle(x, 2), phase], 1)


class ZoomNet(nn.Module):
    pack = staticmethod(pack)

    def __init__(self, width=48, blocks=5):
        super().__init__()
        n = len(LAGS)
        self.stem = conv(4 * n + 4 * n, width)
        self.body = nn.Sequential(*[Block(width) for _ in range(blocks)])
        # A wider view at half size: which structure runs through here.
        self.down = nn.Sequential(conv(width, 2 * width, 2), Block(2 * width), Block(2 * width))
        self.up = conv(3 * width, width)
        self.tail = Block(width)
        self.share = nn.Conv2d(width, 4 * n, 1)
        self.taps = nn.Conv2d(width, 8 * TAPS, 1)        # of the mean, and of the present frame
        nn.init.zeros_(self.taps.weight)
        nn.init.zeros_(self.taps.bias)
        self.register_buffer('still', torch.eye(TAPS)[TAPS // 2].view(1, TAPS, 1, 1))

    def forward(self, stack, phase):
        return self.decide(pack(stack, phase))

    def decide(self, x):
        """Shares and filters for what ``pack`` returns."""
        x = self.body(self.stem(x))
        x = self.tail(self.up(torch.cat([x, twice(self.down(x))], 1)))
        return self.share(x), self.taps(x)


def agree(stack, share):
    """``share`` without the past frames that show something else than the present
    one here: a mover that has gone on, or the ground behind a followed one.  Off
    by more than 8 codes and half the range of the present pixels around it, a
    frame loses its say."""
    small = F.avg_pool2d(F.pad(stack, (1,) * 4, mode='replicate'), 4, 2)
    now = small[:, :1]
    rough = F.max_pool2d(now, 3, 1, 1) + F.max_pool2d(-now, 3, 1, 1)
    odd = F.max_pool2d(((small - now).abs() - 0.03 - 0.5 * rough).clamp_min(0.0), 3, 1, 1)
    return share - 200.0 * odd.repeat_interleave(4, 1)


def merge(stack, share):
    b, n, h, w = stack.shape
    s = torch.softmax(share.view(b, n, 4, h // 2, w // 2), 1).reshape(b * n, 4, h // 2, w // 2)
    return (stack * F.pixel_shuffle(s, 2).view(b, n, h, w)).sum(1, keepdim=True)


def filtered(flat, taps, now):
    """5 x 5 filters, two per pixel, all weights together brought to a sum of
    one: over the mean ``flat``, and over the present frame ``now``."""
    b, _, h, w = flat.shape
    k, other = F.pixel_shuffle(taps, 2).split(TAPS, 1)
    see = lambda x: F.unfold(F.pad(x, (REACH,) * 4, mode='replicate'), 2 * REACH + 1).view(b, TAPS, h, w)
    around = see(flat)
    # Weight one on the pixel itself plus weights that add up to nothing.
    out = flat + (around * (k - k.mean(1, keepdim=True))).sum(1, keepdim=True)
    out = out + (see(now) * (other - other.mean(1, keepdim=True))).sum(1, keepdim=True)
    low, high = around.amin(1, keepdim=True), around.amax(1, keepdim=True)
    room = ROOM * (high - low)
    return torch.minimum(torch.maximum(out, low - room), high + room)


def make(stack, share, taps):
    return filtered(merge(stack, share), taps, stack[:, :1])


# -- the second net: a second and a half of film, and all its answers so far -------
#
# The camera wanders over the same ground.  Every answer is laid, once, on a sheet
# that is fixed to the ground, and the net is shown that sheet as a tenth picture.
# So the sheet is a mean over many answers, all of them made of decoded pixels, and
# a few seconds of film stand behind what is shown.

LAGS2 = (0, 1, 3, 7, 12, 18, 26, 35, 45)
CELL = 4                                    # where the frames' pixels lie is told once for so many live pixels
KINDS, SIZE = (16, 6, 6), 9                 # filters over the mean, the present frame, the sheet; how wide they are
BACK = 8                                    # frames of film that make one full answer; one made sooner counts less
MOST = 24.0                                 # full answers the sheet remembers; older ones fade
OLDEST = 10.0                               # so many are told to the net
HOW, UP_TO = 1.3, 0.7                       # how much the sheet counts in what is shown, by its share in the answer; never more
FINE, GAIN, FROM, STRONGEST = 1.5, 2.0, 0.6, 0.7        # how fine contrast is brought back, see ``crisp``


def plain(a, b, k=3, stride=1):
    c = nn.Conv2d(a, b, k, stride, k // 2)
    nn.init.kaiming_normal_(c.weight, nonlinearity='relu')
    nn.init.zeros_(c.bias)
    return c


class Step(nn.Module):
    """Two convolutions added to what goes in; no norms."""

    def __init__(self, c):
        super().__init__()
        self.a, self.b = plain(c, c), plain(c, c)

    def forward(self, x):
        return F.relu(x + self.b(F.relu(self.a(x))))


def larger(x, k):
    return F.interpolate(x, scale_factor=k, mode='bilinear', align_corners=False)


def pack2(stack, many, phase):
    """What the second net is given.  ``stack``: B x 10 x 2H x 2W, brightness 0..1 on the double grid, the
    present frame first, the sheet last.  ``many``: B x 1 x 2H x 2W, answers in the sheet, 0..OLDEST; where
    there are none the sheet shows the present frame.  ``phase``: B x 36 x H/4 x W/4, from ``where``."""
    now = stack[:, :1]
    x = torch.cat([now * 2 - 1, 8 * (stack[:, 1:] - now)], 1).clamp(-4, 4)
    return torch.cat([F.pixel_unshuffle(x, 2), F.avg_pool2d(many, 2) / OLDEST], 1), phase


class Zoom2Net(nn.Module):
    pack = staticmethod(pack2)

    def __init__(self, width=(48, 96, 256)):
        super().__init__()
        n, (a, b, c), many = len(LAGS2), width, lambda w, k: nn.Sequential(*[Step(w) for _ in range(k)])
        self.stem = plain(4 * (n + 1) + 1 + 4 * n, a)
        self.body = many(a, 5)
        self.down, self.mid = plain(a, b, 3, 2), many(b, 2)
        self.deep, self.quarter, self.rise = plain(b, c, 3, 2), many(c, 3), plain(c, b, 1)      # the widest view
        self.mid2 = many(b, 1)
        self.up = plain(a + b, a)
        self.tail = many(a, 1)
        self.share = nn.Conv2d(a, 4 * (n + 1), 1)
        self.taps = nn.Conv2d(a, 4 * sum(KINDS), 1)
        self.filters = nn.Parameter(0.02 * torch.randn(sum(KINDS), 1, SIZE, SIZE))

    def forward(self, stack, many, phase):
        return self.decide(*pack2(stack, many, phase))

    def decide(self, x, phase):
        x = self.body(F.relu(self.stem(torch.cat([x, larger(phase, CELL)], 1))))
        y = self.mid(F.relu(self.down(x)))
        y = self.mid2(F.relu(y + larger(self.rise(self.quarter(F.relu(self.deep(y)))), 2)))
        x = self.tail(F.relu(self.up(torch.cat([x, larger(y, 2)], 1))))
        return self.share(x), self.taps(x)


def where(maps, side):
    """Where the pixels of every frame lie against the double grid, told in the middle of every cell: 1 x 4n x
    side/4 x side/4, sine per axis, then cosine per axis.  ``maps``: pixel of the double grid -> pixel of the frame."""
    ax = 2.0 * CELL * np.arange(side // CELL) + CELL - 1.0
    x, y = np.meshgrid(ax, ax)
    at = np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    p = np.stack(maps) @ at                                                         # n x 3 x cells
    p = p[:, :2] / p[:, 2:] - 0.5 * at[:2]
    turns = (2.0 * np.pi * (p - np.rint(p))).astype(np.float32)
    return torch.from_numpy(np.concatenate([np.sin(turns), np.cos(turns)], 1).reshape(1, 4 * len(maps), len(ax), len(ax)))


def denied(stack):
    """How far every picture shows something else than the first one here, beyond what ``agree`` lets pass."""
    small = F.avg_pool2d(F.pad(stack, (1,) * 4, mode='replicate'), 4, 2)
    now = small[:, :1]
    rough = F.max_pool2d(now, 3, 1, 1) + F.max_pool2d(-now, 3, 1, 1)
    return F.max_pool2d(((small - now).abs() - 0.03 - 0.5 * rough).clamp_min(0.0), 3, 1, 1)


def around(x):
    """Lowest and highest value of 5 x 5 pixels, over all pictures of ``x``."""
    p = F.pad(x, (2,) * 4, mode='replicate')
    return -F.max_pool2d(-p, 5, 1).amax(1, keepdim=True), F.max_pool2d(p, 5, 1).amax(1, keepdim=True)


def held(v, low, high):
    room = ROOM * (high - low)
    return torch.minimum(torch.maximum(v, low - room), high + room)


def decoded(stack, odd):
    """Lowest and highest brightness the decoded frames show around every pixel.  A frame that shows something
    else here than the present one has no say.  The sheet has none either: what is on it was held to these
    limits when it was made, and may not widen them."""
    frames, now = stack[:, :len(LAGS2)], stack[:, :1]
    there = F.interpolate((odd[:, :len(LAGS2)] < 0.01).float(), scale_factor=2)
    return around(frames * there + now * (1.0 - there))


def bell(sigma, device):
    r = int(3 * sigma + 0.5)
    g = torch.exp(-torch.arange(-r, r + 1, device=device, dtype=torch.float32) ** 2 / (2 * sigma * sigma))
    return g / g.sum()


def smooth(x, sigma):
    g = bell(sigma, x.device)
    r = len(g) // 2
    return F.conv2d(F.conv2d(F.pad(x, (r,) * 4, mode='replicate'), g.view(1, 1, 1, -1)), g.view(1, 1, -1, 1))


def crisp(v, now):
    """Fine contrast brought back.  A mean over many answers is a little soft, more so where the ground is
    not quite where it was thought to be.  How strong the fine structure should be is read from the present
    frame, over about 20 pixels: where it has clearly more of it, what the picture has is made stronger."""
    fine, want = v - smooth(v, FINE), now - smooth(now, FINE)
    much = lambda x: F.avg_pool2d(F.pad(F.avg_pool2d(x * x, 4), (2,) * 4, mode='replicate'), 5, 1) + 1e-6
    gain = (GAIN * (torch.sqrt(much(want) / much(fine)) - FROM)).clamp(0.0, STRONGEST)
    return v + larger(gain, 4) * fine


def make2(stack, share, taps, filters, many):
    """The answer (it goes on the sheet), what is shown, and the share of every picture.  All weights of a pixel
    add up to one: the shares by the softmax, and every filter adds up to nothing."""
    b, n, h, w = stack.shape
    odd = denied(stack)
    share = (share - 200.0 * odd.repeat_interleave(4, 1)).view(b, n, 4, h // 2, w // 2)
    s = F.pixel_shuffle(torch.softmax(share, 1).reshape(b * n, 4, h // 2, w // 2), 2).view(b, n, h, w)
    flat, now, sheet = (stack * s).sum(1, keepdim=True), stack[:, :1], stack[:, -1:]
    f, mix, out, at = filters - filters.mean((2, 3), keepdim=True), F.pixel_shuffle(taps, 2), flat, 0
    for picture, k in zip((flat, now, sheet), KINDS):
        out = out + (F.conv2d(F.pad(picture, (SIZE // 2,) * 4, mode='replicate'), f[at:at + k]) * mix[:, at:at + k]).sum(1, keepdim=True)
        at += k
    limits = decoded(stack, odd)
    out = held(held(out, *around(flat)), *limits)               # beyond the mean's neighbours, and what was decoded there, by no more than ROOM
    return out, held(crisp(mixed(out, sheet, many, s[:, -1:]), now), *limits), s


def mixed(out, sheet, many, share):
    """One answer flickers and has the grain of its few frames; the sheet is calmer.  The more the net itself
    took from the sheet, the more of it is shown; where the two contradict each other, the answer alone."""
    n = larger(F.avg_pool2d(many, 2) * torch.exp(-200.0 * denied(torch.cat([out, sheet], 1))[:, 1:]).clamp_min(1e-13), 2)
    trust = larger(F.avg_pool2d(F.pad(F.avg_pool2d(share, 2), (2,) * 4, mode='replicate'), 5, 1), 2)
    return out + (HOW * trust).clamp(max=UP_TO) * n / (n + 1.0) * (sheet - out)


def brighter(now, old, many):
    """How much brighter the present frame is than what the sheet shows, as a factor.  Measured on the picture
    itself: passed on from fit to fit, small errors would add up.  What changed for another reason does not count."""
    same = ((many > 0) & ((now - old).abs() < 0.08)).float()
    return ((now * same).sum() + 1e-3) / ((old * same).sum() + 1e-3)


def kept(sheet, gain, new, there, weight):
    """The sheet with one more answer, in the exposure of that answer.  ``sheet``: 1 x 4 x T x T, brightness, colour
    and how many answers; it is ``gain`` times as bright by now.  ``new``: 1 x 3 x T x T, the answer laid on it,
    where ``there`` is one.  What the answer contradicts is forgotten."""
    sheet = torch.cat([(sheet[:, :1] * gain).clamp(0.0, 1.0), sheet[:, 1:3] * gain, sheet[:, 3:]], 1)
    known = sheet[:, 3:] > 0.05
    odd = denied(torch.cat([torch.where(there > 0.5, new[:, :1], sheet[:, :1]), torch.where(known, sheet[:, :1], new[:, :1])], 1))[:, 1:]
    many = sheet[:, 3:] * (1.0 - there + there * F.interpolate(torch.exp(-200.0 * odd), scale_factor=2))
    q = there * weight
    return torch.cat([(sheet[:, :3] * many + new * q) / (many + q).clamp_min(1e-3), (many + q).clamp(max=MOST)], 1)


class Sheet:
    """All answers of the close view so far, fixed to the ground: brightness, colour and how many are in every
    pixel, on a grid as dense as the window's and one and a half times as wide.

    Where the window lies on it is known from every earlier picture that is still there: each was fitted to
    the present one, and each remembers its own place on the sheet.  The middle of what they say wanders far
    less than a chain from picture to picture would.  The sheet itself is resampled only when the camera has
    come nearer or gone away; a window that leaves it moves it by whole pixels, which changes nothing."""
    WIDE, FAR = 1.5, 1.25

    def __init__(self, ops, side):
        self.ops, self.S = ops, 2 * side
        self.T = int(self.WIDE * self.S) // 32 * 32
        self.data = torch.zeros(1, 4, self.T, self.T, device=ops.device)
        self.corner = np.full(2, -(self.T - self.S) // 2, np.float64)       # its first pixel, on the ground it is fixed to
        self.stamp, self.m, self.gain = None, None, None
        self.spot = None                                                    # the watched place on it, if that is a place and no thing
        ends = np.array([0.0, self.S - 1.0])
        self.ends = np.stack([np.tile(ends, 2), np.repeat(ends, 2), np.ones(4)])

    def _corners(self, m):
        p = m @ self.ends
        return (p[:2] / p[2]).T

    def lie(self, chosen, maps, past):
        """Find where the window lies.  ``maps``: pixel of the window's double grid -> pixel of each chosen picture, the
        present one first, ``None`` where one does not show the place.  Returns False if nothing is known of it."""
        at = []
        for p, m in zip(chosen[1:], maps[1:]):
            if m is not None and p.ground is not None and p.ground[0] is self:
                at.append(self._corners(p.ground[1] @ m))
        if not at:
            return self.stamp is None
        at = np.array(at)
        far = np.abs(at - np.median(at, 0)).max((1, 2))
        good = far <= max(1.0, float(np.median(far)))
        m = cv2.getPerspectiveTransform(self.ends[:2].T.astype(np.float32), at[good].mean(0).astype(np.float32))
        c = (self.S - 1) / 2
        x, y, z = m @ (c, c, 1.0)
        J = np.array([[m[0, 0] * z - x * m[2, 0], m[0, 1] * z - x * m[2, 1]], [m[1, 0] * z - y * m[2, 0], m[1, 1] * z - y * m[2, 1]]]) / z ** 2
        large, small = np.linalg.svd(J, compute_uv=False)
        if not (np.isfinite(at).all() and small > 0.2 and large < 5.0):
            return False
        if large > self.FAR or small < 1.0 / self.FAR:          # it shows the ground too coarse or too fine by now
            new = np.full(2, -(self.T - self.S) // 2, np.float64)
            self.data = self.ops.turned(self.data, self._moved(-self.corner) @ m @ self._moved(new))
            self.corner, turn = new, np.linalg.inv(m)
            for p in past:
                if p.ground is not None and p.ground[0] is self:
                    p.ground = self, turn @ p.ground[1]
            self.spot = None if self.spot is None else turn @ self.spot
            m = np.eye(3)
        self.m = m
        p = self._corners(m) - self.corner
        if p.min() < 2.0 or p.max() > self.T - 3.0:
            step = np.round((p.min(0) + p.max(0)) / 2 - (self.T - 1) / 2).astype(int)
            self.data = shifted(self.data, *step)
            self.corner = self.corner + step
        return True

    @staticmethod
    def _moved(d):
        return np.array([[1.0, 0, d[0]], [0, 1.0, d[1]], [0, 0, 1.0]])

    def recall(self, now, colour):
        """What it shows in the window, and how many answers are in it."""
        if self.stamp is None:                                  # nothing was laid on it yet
            self.gain = torch.ones(1, device=now.device)
            return torch.cat([now, colour], 1), torch.zeros_like(now)
        old, many, self.gain = self.ops.recall(self.data, self._moved(-self.corner) @ self.m, now, colour)
        return old, many

    def add(self, chosen, maps, made, colour):
        """One more answer; and the place of every picture on it, for the next time."""
        now, m = chosen[0].stamp, np.eye(3) if self.stamp is None else self.m
        weight = 1.0 if self.stamp is None else float(np.clip(30.0 * (now - self.stamp), 0.5, BACK))
        self.data = self.ops.lay_down(self.data, self._moved(-self.corner) @ m, self.gain, made, colour, weight / BACK)
        self.m, self.stamp = m, now
        for p, q in zip(chosen, maps):
            if q is not None and (p is chosen[0] or p.ground is None or p.ground[0] is not self):
                p.ground = self, m @ np.linalg.inv(q)


def shifted(sheet, x, y):
    """Moved by whole pixels: nothing is resampled.  What comes in is empty."""
    out, T = torch.zeros_like(sheet), sheet.shape[-1]
    x, y = int(x), int(y)
    if abs(x) < T and abs(y) < T:
        out[..., max(0, -y):T - max(0, y), max(0, -x):T - max(0, x)] = sheet[..., max(0, y):T - max(0, -y), max(0, x):T - max(0, -x)]
    return out
