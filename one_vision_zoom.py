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


class ZoomNet(nn.Module):
    def __init__(self, width=48, blocks=5):
        super().__init__()
        n = len(LAGS)
        self.stem = conv(4 * n + 2 * n, width)
        self.body = nn.Sequential(*[Block(width) for _ in range(blocks)])
        # A wider view at half size: which structure runs through here.
        self.down = nn.Sequential(conv(width, 2 * width, 2), Block(2 * width), Block(2 * width))
        self.up = conv(3 * width, width)
        self.tail = Block(width)
        self.share = nn.Conv2d(width, 4 * n, 1)
        self.taps = nn.Conv2d(width, 4 * TAPS, 1)
        nn.init.zeros_(self.taps.weight)
        nn.init.zeros_(self.taps.bias)
        self.register_buffer('still', torch.eye(TAPS)[TAPS // 2].view(1, TAPS, 1, 1))

    def forward(self, stack, phase):
        """``stack``: B x 8 x 2H x 2W, brightness 0..1 of each frame on the double
        grid, now first.  ``phase``: B x 16 x H x W, where each frame's own pixels
        lie against that grid, sine per axis.  Returns shares and filters."""
        now = stack[:, :1]
        x = torch.cat([now * 2 - 1, 8 * (stack[:, 1:] - now)], 1).clamp(-4, 4)
        x = self.stem(torch.cat([F.pixel_unshuffle(x, 2), phase], 1))
        x = self.body(x)
        x = self.tail(self.up(torch.cat([x, twice(self.down(x))], 1)))
        return self.share(x), self.taps(x)


def merge(stack, share):
    b, n, h, w = stack.shape
    s = torch.softmax(share.view(b, n, 4, h // 2, w // 2), 1).reshape(b * n, 4, h // 2, w // 2)
    return (stack * F.pixel_shuffle(s, 2).view(b, n, h, w)).sum(1, keepdim=True)


def filtered(flat, taps):
    """5 x 5 filters, one per pixel, their weights brought to a sum of one."""
    b, _, h, w = flat.shape
    k = F.pixel_shuffle(taps, 2)
    k = k - k.mean(1, keepdim=True)
    around = F.unfold(F.pad(flat, (REACH,) * 4, mode='replicate'), 2 * REACH + 1).view(b, TAPS, h, w)
    # Weight one on the pixel itself plus weights that add up to nothing.
    out = flat + (around * k).sum(1, keepdim=True)
    low, high = around.amin(1, keepdim=True), around.amax(1, keepdim=True)
    room = ROOM * (high - low)
    return torch.minimum(torch.maximum(out, low - room), high + room)


def make(stack, share, taps):
    return filtered(merge(stack, share), taps)
