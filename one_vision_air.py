"""The part of One Vision that judges the air: a small net that says, for one
picture, how much haze lies where, what colour it has, and how much light the
camera held back because of it.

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
        self.stem = nn.Sequential(conv(9, a, 2), Block(a))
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
        nn.init.constant_(self.maps.bias, -1.0)
        nn.init.zeros_(self.globals.weight)
        nn.init.zeros_(self.globals.bias)
        self.register_buffer('centre', torch.tensor(CENTRE).view(1, -1, 1, 1))
        self.register_buffer('spread', torch.tensor(SPREAD).view(1, -1, 1, 1))

    def forward(self, x):
        """``x``: B x 3 x 272 x 480, blue green red, 0..1 as decoded."""
        # The darkest, the usual and the brightest of every 2 x 2: haze shows
        # in the darkest.
        x = torch.cat([F.avg_pool2d(x, 2), -F.max_pool2d(-x, 2), F.max_pool2d(x, 2)], 1) * 2.0 - 1.0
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
        return torch.sigmoid(self.maps(y)), self.globals(whole) * self.spread + self.centre
