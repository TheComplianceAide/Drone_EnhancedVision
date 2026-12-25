"""The super zoom of One Vision: twice the resolution from eight frames.

Hand and wind move the camera by fractions of a pixel, so every frame samples
the ground at slightly different places.  The net is shown the window from
eight frames laid on one grid of double density.  For every pixel of that grid
it answers how much of each frame to take, and a 5 x 5 filter whose weights
add up to one.  The picture is then made from the decoded pixels with those
weights.  The net never outputs a brightness, so what no frame shows cannot
appear.
"""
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
