"""Earlier frames laid exactly onto the present one.

``fable_view_registration`` measures the camera's motion from one frame to the
next.  Sixteen such steps in a row add up to more error than an average or a
motion test can bear, so every earlier frame that is used is fitted once more,
directly against the present frame, with all pixels of a quarter-size picture:
Gauss-Newton on the eight numbers of a homography and two of exposure, pixels
that disagree counting less.  What is found is kept, so it does not have to be
found again.

Matrices map pixels of the present frame to pixels of the earlier one, centres
on integers.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

import fable_view_gpu as G
from fable_view_registration import corner_shift

SMALL = 4                       # the fit is made at a quarter of the size
MOST = 4.0                      # pixels a fit may move a corner; more is no small error
FIRST = 1.0 / 30.0              # the time step the nets were trained with


@dataclass
class Past:
    stamp: float
    y: torch.Tensor             # 1 x 1 x H x W, code units
    c: torch.Tensor             # 1 x 2 x H/2 x W/2
    small: torch.Tensor         # y at a quarter of the size
    frame: np.ndarray           # as decoded, for the zoom
    back: np.ndarray = field(default_factory=lambda: np.eye(3))     # present pixel -> pixel of this frame
    light: tuple = (1.0, 0.0)   # this frame = light[0] * present + light[1]


def scaled(m, k):
    """The same map between pictures ``k`` times smaller."""
    s = np.array([[k, 0, 0.5 * k - 0.5], [0, k, 0.5 * k - 0.5], [0, 0, 1.0]])
    m = np.linalg.inv(s) @ m @ s
    return m / m[2, 2]


class Fitter:
    """Fits several earlier pictures to one at once."""

    def __init__(self, device):
        self.device, self.grids, self.basis = device, G.GridCache(device), {}

    def _basis(self, now):
        h, w = now.shape[-2:]
        if (h, w) not in self.basis:
            y = (torch.arange(h, device=self.device, dtype=torch.float32) - (h - 1) / 2) * (2.0 / w)
            x = (torch.arange(w, device=self.device, dtype=torch.float32) - (w - 1) / 2) * (2.0 / w)
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            self.basis[h, w] = xx, yy
        return self.basis[h, w]

    @torch.no_grad()
    def fit(self, now, others, backs, rounds=2):
        """``now`` and ``others`` are 1 x 1 x h x w; returns better ``backs``
        and the exposure of each."""
        h, w = now.shape[-2:]
        xx, yy = self._basis(now)
        calm = F.avg_pool2d(F.pad(now, (1, 1, 1, 1), mode='replicate'), 3, 1)
        around = F.pad(calm, (1, 1, 1, 1), mode='replicate')[0, 0]
        gx = 0.5 * (around[1:-1, 2:] - around[1:-1, :-2])
        gy = 0.5 * (around[2:, 1:-1] - around[:-2, 1:-1])
        edge = torch.zeros_like(gx)
        edge[3:-3, 3:-3] = 1.0
        radial = gx * xx + gy * yy
        level = (calm[0, 0] - 128.0) / 128.0
        J = torch.stack([gx * xx, gx * yy, gx, gy * xx, gy * yy, gy, radial * xx, radial * yy, level * 32.0, torch.full_like(gx, 32.0)])
        J = J.view(10, -1)
        backs, lights = [np.array(b, np.float64) for b in backs], [(1.0, 0.0)] * len(backs)
        cost = [None] * len(backs)
        for turn in range(rounds + 1):
            systems = []
            for other, back, (a, b) in zip(others, backs, lights):
                grid, valid = self.grids.grid(back, (h, w), (h, w))
                moved = G.sample(other, grid, 'bilinear')
                r = ((F.avg_pool2d(F.pad(moved, (1, 1, 1, 1), mode='replicate'), 3, 1) - b) / a - calm)[0, 0]
                use = valid[0, 0] * edge
                mean = (r * use).sum() / use.sum().clamp_min(1.0)
                r = r - mean
                spread = 1.5 + 2.0 * (r.abs() * use).sum() / use.sum().clamp_min(1.0)
                q = (use / (1.0 + (r / spread) ** 2) ** 2).view(1, -1)
                last = (torch.log1p((r / 4.0) ** 2) * use).sum() / use.sum().clamp_min(1.0)
                systems.append(torch.cat([(J * q) @ J.T, ((J * q) @ r.view(-1, 1)), last.expand(10, 1), mean.expand(10, 1)], 1))
            systems = torch.stack(systems).cpu().numpy().astype(np.float64)
            for k, s in enumerate(systems):
                if cost[k] is not None and not s[0, 11] < cost[k][0]:
                    backs[k], lights[k] = cost[k][1], cost[k][2]        # no better: back to where it was
                    continue
                cost[k] = s[0, 11], backs[k], lights[k]
                if turn == rounds:
                    continue
                A, b = s[:, :10], s[:, 10]
                # ``r`` is the moved picture minus the present one, a small
                # move ``p`` of the present picture explains ``-J p`` of it.
                ridge = np.diag(np.diag(A) * 1e-4 + np.array([2, 2, .2, 2, 2, .2, 20, 20, 50, 1.0]))
                try:
                    p = np.linalg.solve(A + ridge, b)
                except np.linalg.LinAlgError:
                    continue
                half = w / 2.0
                P = np.array([[1 + p[0] / half, p[1] / half, p[2]], [p[3] / half, 1 + p[4] / half, p[5]],
                              [-p[6] / half ** 2, -p[7] / half ** 2, 1.0]])
                centre = np.array([[1, 0, (w - 1) / 2], [0, 1, (h - 1) / 2], [0, 0, 1.0]])
                # The picture ``moved`` shows at x what the present one shows at
                # x + d(x); so the earlier pixel for x is back(x - d(x)).
                D = centre @ np.linalg.inv(P) @ np.linalg.inv(centre)
                if not np.isfinite(D).all() or corner_shift(D / D[2, 2], w, h) * SMALL > MOST:
                    continue
                better = backs[k] @ D
                backs[k] = better / better[2, 2]
                a, b = lights[k]                # on top of what was known
                lights[k] = a * (1.0 + p[8] * 32.0 / 128.0), b + a * (32.0 * p[9] - p[8] * 32.0 + s[0, 12])
        return backs, lights


class History:
    """The last frames and where the present one lies in each of them."""

    def __init__(self, device, reach=16):
        self.device, self.reach = device, int(reach)
        self.fitter, self.grids = Fitter(device), G.GridCache(device)
        self.past = deque()

    def reset(self):
        self.past.clear()

    def add(self, frame, y, c, stamp, motion):
        """``motion`` maps pixels of the last frame to the present one, or is
        ``None`` when it could not be measured: then the past is of no use."""
        if motion is None or (self.past and self.past[0].y.shape != y.shape):
            self.past.clear()
        else:
            inverse = np.linalg.inv(motion)
            for p in self.past:
                m = p.back @ inverse
                p.back = m / m[2, 2]
        self.past.appendleft(Past(stamp, y, c, F.avg_pool2d(y, SMALL), frame))
        while len(self.past) > 2 and stamp - self.past[-2].stamp > (self.reach + 0.5) * FIRST:
            self.past.pop()

    def pick(self, lags):
        """The frame nearest to each lag, counted in thirtieths of a second."""
        now = self.past[0].stamp
        out = []
        for g in lags:
            best = min(range(len(self.past)), key=lambda i: abs(now - self.past[i].stamp - g * FIRST))
            out.append(self.past[max(best, min(1, len(self.past) - 1)) if g else 0])
        return out

    def settle(self, chosen):
        """Fit the chosen frames to the present one, once each."""
        now = self.past[0]
        todo = []
        for p in chosen:
            if p is not now and all(p is not q for q in todo):
                todo.append(p)
        if not todo:
            return
        backs, lights = self.fitter.fit(now.small, [p.small for p in todo], [scaled(p.back, SMALL) for p in todo])
        for p, b, light in zip(todo, backs, lights):
            p.back, p.light = scaled(b, 1.0 / SMALL), light

    @torch.no_grad()
    def lay(self, chosen):
        """Brightness and colour of the chosen frames as the present camera
        would have seen them: K x 1 x H x W and K x 2 x H/2 x W/2."""
        now = self.past[0]
        h, w = now.y.shape[-2:]
        ys, cs = [], []
        for p in chosen:
            if p is now:
                ys.append(now.y)
                cs.append(now.c)
                continue
            grid, valid = self.grids.grid(p.back, (h, w), (h, w))
            a, b = p.light
            y = (G.sample(p.y, grid, 'bicubic') - b) / a
            ys.append(torch.where(valid > 0.5, y, now.y))
            half, near = self.grids.grid(scaled(p.back, 2), (h // 2, w // 2), (h // 2, w // 2))
            cs.append(torch.where(near > 0.5, G.sample(p.c, half, 'bilinear') / a, now.c))
        return torch.cat(ys), torch.cat(cs)
