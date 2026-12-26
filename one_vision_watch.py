"""The part of One Vision that watches: from the picture now and four earlier
ones laid on top of it, what is moving over the ground, how fast, and which of
the five pictures may be averaged at every pixel to take the noise out.

It returns positions and shares, never pixels.  All operations run on the
Apple Neural Engine at a fixed size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from one_vision_air import Block, conv, twice

LAGS = (0, 1, 3, 8, 16)         # frames back
DARK = (0, 2, 4, 8, 15)         # the same in the dark, where one picture says little: each but the first is averaged with its
                                # two neighbours (``History.three``), so the net sees 13 pictures
CELL = 4                        # picture pixels per cell of the answer
INPUTS = 16 * len(LAGS) + 4 * 6


def pack(luma, chroma):
    """What the net is given.  ``luma``: B x 5 x H x W, 0..1, now first;
    ``chroma``: B x 6 x H/2 x W/2, blue and red difference now, and what they
    changed since three and sixteen frames ago."""
    now = luma[:, :1]
    y = torch.cat([now * 2.0 - 1.0, 8.0 * (luma[:, 1:] - now)], 1)
    c = torch.cat([chroma[:, :2] * 4.0, 16.0 * chroma[:, 2:]], 1)
    return torch.cat([F.pixel_unshuffle(y, 4), F.pixel_unshuffle(c, 2)], 1).clamp(-4.0, 4.0)


class WatchNet(nn.Module):
    def __init__(self, width=(32, 64, 96)):
        super().__init__()
        a, b, c = width
        self.stem = nn.Sequential(conv(INPUTS, a), Block(a), Block(a))
        self.down1 = nn.Sequential(conv(a, b, 2), Block(b), Block(b))
        self.down2 = nn.Sequential(conv(b, c, 2), Block(c), Block(c))
        self.up1 = nn.Sequential(conv(c + b, b), Block(b))
        self.up0 = nn.Sequential(conv(b + a, a), Block(a))
        self.cue = nn.Conv2d(a, 6, 1)           # is there one; where in the cell; its step per frame; its size
        self.share = nn.Conv2d(a, 4 * len(LAGS), 1)     # per 2 x 2 pixels, how much of each picture
        nn.init.constant_(self.cue.bias[:1], -5.0)

    def forward(self, x):
        y = self.seen(x)
        return self.cue(y), self.share(y)

    def seen(self, x):
        e0 = self.stem(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        y = self.up1(torch.cat([twice(e2), e1], 1))
        return self.up0(torch.cat([twice(y), e0], 1))


class Pair(nn.Module):
    """Two movement nets that learned from different pictures, asked together: what one takes for a mover, the
    other often knows to be a wave.  The first also says how to lay the pictures together."""
    SCALE, SHIFT = 1.1, 0.95        # brings the certainty of the mean to that of the first net at as many false answers

    def __init__(self, second=(48, 96, 192)):
        super().__init__()
        self.one, self.two = WatchNet(), WatchNet(second)
        del self.two.share

    def forward(self, x):
        y = self.one.seen(x)
        cue = 0.5 * (self.one.cue(y) + self.two.cue(self.two.seen(x)))
        return torch.cat([self.SCALE * cue[:, :1] + self.SHIFT, cue[:, 1:]], 1), self.one.share(y)


def of(numbers):
    """The net, one or a pair, that these trained numbers belong to."""
    def width(part=''):
        first = lambda name: next(len(v) for k, v in numbers.items() if k.startswith(part + name) and v.dim() == 4)
        return first('stem.'), first('down1.'), first('down2.')
    net = Pair(width('two.')) if any(k.startswith('two.') for k in numbers) else WatchNet(width())
    net.load_state_dict(numbers)
    return net.eval()


def blend(luma, share):
    """The five pictures averaged by their shares, which add up to one."""
    b, _, h, w = share.shape
    s = torch.softmax(share.view(b, len(LAGS), 4, h, w), 1)
    s = F.pixel_shuffle(s.reshape(b * len(LAGS), 4, h, w), 2)
    s = F.interpolate(s, scale_factor=2, mode='bilinear', align_corners=False).view(b, len(LAGS), 4 * h, 4 * w)
    return (luma * s).sum(1, keepdim=True)
