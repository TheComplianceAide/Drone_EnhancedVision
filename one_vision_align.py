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

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from fable_view_registration import EgoMotion, corner_shift
from one_vision_ops import coarse

SMALL = 4                       # the fit is made at a quarter of the size
MOST = 4.0                      # pixels a fit may move a corner; more is no small error
ENOUGH = 0.12                   # pixels; a step this small is not looked at again
FIRST = 1.0 / 30.0              # the time step the nets were trained with


@dataclass
class Past:
    stamp: float
    y: torch.Tensor             # 1 x 1 x H x W, code units
    c: torch.Tensor             # 1 x 2 x H/2 x W/2
    small: torch.Tensor         # y at a quarter of the size, for the fit
    frame: np.ndarray           # as decoded, for the zoom
    back: np.ndarray = field(default_factory=lambda: np.eye(3))     # present pixel -> pixel of this frame
    light: tuple = (1.0, 0.0)   # this frame = light[0] * present + light[1]
    fitted: float = None        # stamp of the present frame it was last fitted to


def scaled(m, k):
    """The same map between pictures ``k`` times smaller."""
    s = np.array([[k, 0, 0.5 * k - 0.5], [0, k, 0.5 * k - 0.5], [0, 0, 1.0]])
    m = np.linalg.inv(s) @ m @ s
    return m / m[2, 2]


def nearby(laid, margin, ages, thing=None, rounds=4):
    """Where each earlier picture really shows what the middle of ``laid`` shows
    now.  The camera's motion holds for the ground as a whole; a roof or a
    followed thing has moved against it.  ``laid``: n x S x S in live pixels, now
    first, with ``margin`` pixels around the part that counts; ``ages`` in
    thirtieths of a second.  ``thing``: size of what is followed.  The ground
    around it must not decide, so its middle counts most, and the answer stays
    near the speed that is known.  Returns n x 2 shifts in live pixels."""
    n, S = len(laid), laid.shape[1]
    half = S // 2 - margin
    every = max(1, half // 32)
    soft = [cv2.GaussianBlur(v, (0, 0), 1.0) for v in laid]
    at = np.s_[margin:S - margin:every, margin:S - margin:every]
    want = soft[0][at].ravel()
    ax = np.arange(margin, S - margin, every) - (S - 1) / 2
    w = np.ones((len(ax), len(ax))) if thing is None else np.exp(-(ax[None] ** 2 + ax[:, None] ** 2) / (2 * (0.25 * max(thing, 8.0)) ** 2))
    w = w.ravel() / w.sum()
    J = np.stack([np.gradient(soft[0], axis=1)[at].ravel(), np.gradient(soft[0], axis=0)[at].ravel(), np.ones(want.size)])
    out, pace, last = np.zeros((n, 2)), np.zeros(2), 0.0
    if np.linalg.eigvalsh((J[:2] * w) @ J[:2].T)[0] < 0.05:
        return out                              # nothing to hold on to

    def rest(k, d):
        M = np.array([[float(every), 0, margin + d[0]], [0, float(every), margin + d[1]]])
        r = cv2.warpAffine(soft[k], M, (len(ax),) * 2, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).ravel() - want
        order = np.argsort(r)
        r = r - r[order[np.searchsorted(np.cumsum(w[order]), 0.5)]]
        return r, float((np.log1p((r / 4.0) ** 2) * w).sum())
    for k in range(1, n):
        if ages[k] <= last:                     # the same frame once more
            out[k] = out[k - 1]
            continue
        room = min(margin - 2.0, 1.0 + (1.5 if thing is None else 0.6) * ages[k])
        d, best = pace * ages[k], None          # it goes on as it went between the frames before
        for _ in range(rounds + 1):
            r, cost = rest(k, d)
            if best is not None and cost >= best[0]:
                break
            best = cost, d.copy()
            q = w / (1.0 + (r / (1.5 + 2.0 * (np.abs(r) * w).sum())) ** 2) ** 2
            step = np.linalg.solve((J * q) @ J.T + 1e-3 * q.sum() * np.eye(3), (J * q) @ r)
            d = d - np.clip(step[:2], -1.5, 1.5)
            if np.hypot(*d) > room:
                break
        if best[0] < 0.97 * rest(k, np.zeros(2))[1]:
            out[k] = best[1]
        pace, last = out[k] / ages[k], ages[k]
    return out


class Camera(EgoMotion):
    """The camera's motion.  Even pure noise has a highest peak in a phase
    correlation, anywhere in the picture; a weak long shift counts only when
    the frame before said the same."""

    def reset(self):
        super().reset()
        self._told = np.zeros(2)

    def _phase_shift(self, prev, cur):
        shift, response = super()._phase_shift(prev, cur)
        new = np.array(shift)
        near = min(np.hypot(*new), np.hypot(*(new - self._told)))
        self._told = new
        return shift, response if near <= 6.0 or response >= 0.5 else 0.0

    def update(self, current, *more, **options):
        r = super().update(current, *more, **options)
        if r.ok and r.model != 'translation':
            h, w = current.shape[:2]
            x, y, z = r.H @ np.array([w / 2, h / 2, 1.0])
            self._told = np.array([x / z - w / 2, y / z - h / 2]) * min(1.0, self.work_width / w)
        return r


class Fitter:
    """Fits several earlier pictures to one at once."""

    def __init__(self, ops):
        self.ops = ops

    @torch.no_grad()
    def fit(self, now, others, backs, rounds=2):
        """``now`` and ``others`` are 1 x 1 x h x w from ``coarse``; returns better ``backs``
        and the exposure of each."""
        h, w = now.shape[-2:]
        start, others = self.ops.fit_start(now), torch.cat(others)
        backs, lights = [np.array(b, np.float64) for b in backs], [(1.0, 0.0)] * len(backs)
        cost, rough = [None] * len(backs), None
        for turn in range(rounds + 1):
            # After the first round the exposure is taken care of.
            systems = self.ops.fit_round(start, others, backs, lights, rough)
            rough, far = ([0.0] * len(backs), systems[:, 0, 13].tolist()), 0.0
            for k, s in enumerate(systems):
                if cost[k] is not None and not s[0, 11] < cost[k][0]:
                    backs[k], lights[k] = cost[k][1], cost[k][2]        # no better: back to where it was
                    continue
                # The first cost is taken with the mean difference removed, so that belongs to what is kept.
                cost[k] = s[0, 11], backs[k], (lights[k][0], lights[k][1] + lights[k][0] * s[0, 12])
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
                step = corner_shift(D / D[2, 2], w, h) * SMALL if np.isfinite(D).all() else math.inf
                if step > MOST:
                    far = math.inf
                    continue
                far = max(far, step, abs(p[8]))         # and at most 3 % of exposure
                better = backs[k] @ D
                backs[k] = better / better[2, 2]
                a, b = lights[k]                # on top of what was known
                lights[k] = a * (1.0 + p[8] * 32.0 / 128.0), b + a * (32.0 * p[9] - p[8] * 32.0 + s[0, 12])
            if far < ENOUGH:                    # the GPU is not asked again for less than anyone could see
                break
        return backs, lights


class History:
    """The last frames and where the present one lies in each of them."""

    def __init__(self, ops, reach=16):
        self.ops, self.reach = ops, int(reach)
        self.fitter = Fitter(ops)
        self.past, self.real = deque(), None        # ``real``: decoded rows and columns
        self.lit = None                             # the frame whose exposure all light is counted from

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
        self.past.appendleft(Past(stamp, y, c, coarse(y), frame))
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
            p.back, p.light, p.fitted = scaled(b, 1.0 / SMALL), light, now.stamp
        last = self.past[1]
        if self.lit != now.stamp and any(p is last for p in todo):
            # The others were fitted to an earlier present frame; what the
            # exposure did since then is known from the last one.  Doing the
            # same with their places makes these worse.
            self.lit, (a, b) = now.stamp, last.light
            for p in self.past:
                if p is not now and all(p is not q for q in todo):
                    p.light = p.light[0] * a, p.light[0] * b + p.light[1]

    @torch.no_grad()
    def lay(self, chosen):
        """Brightness and colour of the chosen frames as the present camera
        would have seen them: K x 1 x H x W and K x 2 x H/2 x W/2."""
        now = self.past[0]
        return self.ops.lay(now.y, now.c, [None if p is now else (p.y, p.c, p.back, p.light) for p in chosen], self.real)
