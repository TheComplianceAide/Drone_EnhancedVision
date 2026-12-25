"""The part of One Vision that judges the air: a small net that says, for one
picture, how much haze lies where, what colour it has, and how much light the
camera held back because of it.

It does not start from nothing.  Clear Air's measurement of the same picture is
handed to it, together with the picture that measurement leads to, and the net
says what is wrong with it.  An untrained net therefore *is* Clear Air.

It only measures.  The picture itself is still made from the decoded pixels by
the haze law in ``clear_air_engine``; the net cannot paint anything.

All operations are ones the Apple Neural Engine runs: convolutions, pooling,
bilinear enlargement, at a fixed input size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = (270, 480)               # rows, columns of the picture the net looks at
INPUT = (272, 480)              # the same with its first and last row doubled
GRID = (68, 120)                # rows, columns of the maps it returns: veil and sky
GLOBALS = 5                     # log airlight green, blue/green, red/green, exponent, held-back light in stops
CENTRE = (-0.6, 0.0, 0.0, 1.0, 0.5)
SPREAD = (0.6, 0.25, 0.25, 0.5, 0.6)
GUESS = (3 + 2 + GLOBALS, INPUT[0] // 2, INPUT[1] // 2)      # Clear Air's measurement, as ``guess`` lays it out
WAVE = torch.tensor([465.0, 540.0, 610.0])


def decode(x):
    """Code value 0..1 to linear light, the video curve (BT.709) of Clear Air."""
    return torch.where(x < 0.081, x / 4.5, ((x.clamp_min(0.081) + 0.099) / 1.099) ** (1.0 / 0.45))


def encode(x):
    """The way back, continued as a straight line below black so that a
    picture that came out too dark still tells the net which way to go."""
    return torch.where(x < 0.018, 4.5 * x, 1.099 * x.clamp_min(0.018) ** 0.45 - 0.099)


def cells(x):
    return F.avg_pool2d(F.pad(x, (0, 0, 1, 1), mode='replicate'), 2)


def cleared(seen, veil, value, gain=True, mean=None, part=slice(None)):
    """The haze law on an answer: linear light per 2 x 2 pixels of ``seen``.
    ``mean`` is that light when it is known already; ``part`` takes some rows
    and columns only."""
    mean = cells(decode(seen)) if mean is None else mean
    veil = F.interpolate(veil, mean.shape[-2:], mode='bilinear', align_corners=False).clamp(0.0, 0.97)[:, :, part, part]
    mean = mean[:, :, part, part]
    A = torch.exp(value[:, 0:1]) * torch.exp(torch.cat([value[:, 1:2], torch.zeros_like(value[:, :1]), value[:, 2:3]], 1))
    gamma = (WAVE[1] / WAVE.to(mean.device).view(1, 3, 1, 1)) ** value[:, 3:4]
    t = (1 - veil) ** gamma
    out = (mean - A * (1 - t)) / t
    return out * 2.0 ** value[:, 4:5] if gain else out


def held_back(seen, maps, value, mean=None):
    """The light the camera held back, in stops, from the haze itself: an
    automatic exposure keeps the picture's mean, so it is the mean before over
    the mean after.  Where much sky is in view its own veil is a guess, and the
    net's number counts for more."""
    mean = cells(decode(seen)) if mean is None else mean
    after = cleared(None, maps[:, :1], value, gain=False, mean=mean)[:, 1:2].clamp_min(0.0)
    own = torch.log2(mean[:, 1:2].mean((2, 3), keepdim=True) / after.mean((2, 3), keepdim=True).clamp_min(1e-3))
    share = 0.8 * (1.0 - 2.5 * maps[:, 1:].mean((2, 3), keepdim=True)).clamp(0.0, 1.0)
    return torch.cat([value[:, :4], value[:, 4:] + share * (own - value[:, 4:])], 1)


def guess(seen, maps, value, mean=None):
    """Clear Air's answer as the net is told it: the picture it leads to, its
    two maps and its five numbers.  ``seen``: B x 3 x 270 x 480."""
    picture = encode(cleared(seen, maps[:, :1], value, mean=mean)).clamp(0.0, 1.0)
    size = picture.shape[-2:]
    centre, spread = (torch.tensor(v, device=picture.device).view(1, -1, 1, 1) for v in (CENTRE, SPREAD))
    return torch.cat([picture * 2 - 1, F.interpolate(maps, size, mode='bilinear', align_corners=False) * 2 - 1,
                      ((value - centre) / spread).clamp(-4.0, 4.0).expand(-1, -1, *size)], 1)


def corrected(answer, maps, value):
    """Clear Air's measurement with the net's corrections."""
    more, change = answer
    return torch.sigmoid(torch.logit(maps.clamp(0.01, 0.98)) + more), value + change


def twice(x):
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = conv(c, c), nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class AirNet(nn.Module):
    def __init__(self, width=(32, 48, 80, 128)):
        super().__init__()
        a, b, c, d = width
        self.stem = nn.Sequential(conv(9 + GUESS[0], a, 2), Block(a))
        self.down1 = nn.Sequential(conv(a, b, 2), Block(b))
        self.down2 = nn.Sequential(conv(b, c, 2), Block(c), Block(c))
        self.down3 = nn.Sequential(conv(c, d, 2), Block(d), Block(d))
        self.whole = nn.Sequential(nn.Conv2d(d, 2 * d, 1), nn.ReLU(inplace=True))
        self.back = nn.Conv2d(2 * d, d, 1)
        self.globals = nn.Conv2d(2 * d, GLOBALS, 1)
        self.up2 = conv(d + c, c)
        self.up1 = conv(c + b, b)
        self.up0 = nn.Sequential(conv(b + a, a), Block(a))
        self.maps = nn.Conv2d(a, 2, 3, 1, 1)
        nn.init.zeros_(self.maps.weight)
        nn.init.zeros_(self.maps.bias)
        nn.init.zeros_(self.globals.weight)
        nn.init.zeros_(self.globals.bias)
        self.register_buffer('spread', torch.tensor(SPREAD).view(1, -1, 1, 1))

    def forward(self, x, told):
        """``x``: B x 3 x 272 x 480, blue green red, 0..1 as decoded; ``told``
        from ``guess``.  Returns what to add to the maps, before their curve,
        and to the numbers."""
        # The darkest, the usual and the brightest of every 2 x 2: haze shows
        # in the darkest.
        x = torch.cat([F.avg_pool2d(x, 2), -F.max_pool2d(-x, 2), F.max_pool2d(x, 2)], 1) * 2.0 - 1.0
        x = torch.cat([x, told], 1)
        e0 = self.stem(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        whole = self.whole(e3).mean((2, 3), keepdim=True)
        up = lambda v, like: twice(v)[:, :, :like.shape[-2], :like.shape[-1]]
        y = F.relu(e3 + self.back(whole))
        y = self.up2(torch.cat([up(y, e2), e2], 1))
        y = self.up1(torch.cat([up(y, e1), e1], 1))
        y = self.up0(torch.cat([up(y, e0), e0], 1))
        return self.maps(y), self.globals(whole) * self.spread
