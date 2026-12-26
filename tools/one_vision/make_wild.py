"""Harder clips for the part of One Vision that watches for movement.

The clips of ``make_clips.py`` hold things that slide along in a straight line.
These hold what a pilot looks for and the net knows worst: animals that bend,
hop, stop and start, things of two to six pixels that creep, and things that
hardly differ from the ground.  Around them is what gets marked by mistake:
grass and branches that the wind pushes, holds and lets go, water that runs,
crowns that hide what goes under them, and things that stand up and slide when
the camera travels.  Everything is drawn over photographs, so the truth is
known.  The arrays are those of ``make_clips.py`` and are used beside them.
"""
import argparse
import math
import multiprocessing as mp
import subprocess
from pathlib import Path

import cv2
import numpy as np

import make_clips as M
from make_clips import KEEP, LUT, MOMENTS, MOST, H, T, W, camera, encode, running, smooth, sprite

S = 3                                   # animals are drawn this much finer
KINDS = ('deer', 'dog', 'game', 'bird', 'duck')


def draw_animal(kind, L, heading, phase, bend, moving, graze):
    """Alpha (0..1) and shade (0.7..1.15) of one animal, on a canvas of side 2r+1, at the picture's scale."""
    r = int(math.ceil(L * 0.95)) + 3
    n = (2 * r + 1) * S
    a = np.zeros((n, n), np.uint8)
    shade = np.full((n, n), 255, np.uint8)
    c, s = math.cos(heading), math.sin(heading)
    P = lambda u, v: (int(round(((r + 0.5) + u * c - v * s) * S)), int(round(((r + 0.5) + u * s + v * c) * S)))   # along, across
    th = lambda t: max(1, int(round(t * S)))
    go = 1.0 if moving else 0.0
    if kind in ('deer', 'dog'):
        und = 0.06 * L * go
        spine = []
        for q in np.linspace(-0.5, 0.3, 7):
            spine.append((q * L, bend * L * (q + 0.5) ** 2 + und * math.sin(phase + 5.0 * q)))
        for (u0, v0), (u1, v1) in zip(spine[:-1], spine[1:]):
            cv2.line(a, P(u0, v0), P(u1, v1), 255, th(0.30 * L), cv2.LINE_AA)
        # legs, seen at a slant: they stick out to one side and swing along the body
        for k, q in enumerate((-0.42, -0.34, 0.16, 0.24)):
            sw = 0.16 * L * go * math.sin(phase + math.pi * (k % 2) + (math.pi / 2) * (k // 2))
            u, v = q * L, bend * L * (q + 0.5) ** 2
            cv2.line(a, P(u, v), P(u + sw, v + 0.30 * L), 255, th(0.075 * L), cv2.LINE_AA)
            cv2.line(shade, P(u, v + 0.1 * L), P(u + sw, v + 0.30 * L), 190, th(0.075 * L), cv2.LINE_AA)
        # neck and head: bobs when walking, goes down and swings slowly when grazing
        u, v = spine[-1]
        swing = 0.25 * math.sin(phase) * go + (0.7 * math.sin(graze) if not moving else 0.0)
        reach = (0.30 if moving else 0.22 + 0.06 * math.sin(2.3 * graze)) * L
        hu, hv = u + reach * math.cos(2 * bend + swing), v + reach * math.sin(2 * bend + swing)
        cv2.line(a, P(u, v), P(hu, hv), 255, th(0.13 * L), cv2.LINE_AA)
        cv2.circle(a, P(hu, hv), th(0.10 * L), 255, -1, cv2.LINE_AA)
        cv2.circle(shade, P(hu, hv), th(0.10 * L), 215, -1, cv2.LINE_AA)
    elif kind == 'bird':
        cv2.ellipse(a, P(0, 0), (th(0.30 * L), th(0.10 * L)), math.degrees(heading), 0, 360, 255, -1, cv2.LINE_AA)
        span = L * (0.12 + 0.38 * abs(math.cos(phase)))
        for side in (-1, 1):
            pts = np.array([P(0.12 * L, 0), P(-0.10 * L, 0), P(-0.02 * L, side * span)], np.int32)
            cv2.fillConvexPoly(a, pts, 255, cv2.LINE_AA)
            cv2.fillConvexPoly(shade, pts, 225, cv2.LINE_AA)
    elif kind == 'duck':
        cv2.ellipse(a, P(0, 0), (th(0.5 * L), th(0.28 * L)), math.degrees(heading), 0, 360, 255, -1, cv2.LINE_AA)
        cv2.circle(a, P(0.5 * L, 0.08 * L * math.sin(phase)), th(0.16 * L), 255, -1, cv2.LINE_AA)
    else:                               # small game: stretches when it hops
        k = 1.0 + 0.3 * go * math.sin(phase)
        cv2.ellipse(a, P(0, 0), (th(0.5 * L * k), th(0.27 * L / k)), math.degrees(heading), 0, 360, 255, -1, cv2.LINE_AA)
        cv2.circle(a, P(0.5 * L * k, 0), th(0.14 * L), 255, -1, cv2.LINE_AA)
    a = cv2.resize(a, (2 * r + 1, 2 * r + 1), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    shade = cv2.resize(shade, (2 * r + 1, 2 * r + 1), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return a, shade, r


def shifted(img, fx, fy):
    M = np.array([[1, 0, fx], [0, 1, fy]], np.float32)
    return cv2.warpAffine(img, M, img.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def paste(image, alpha, colour, x, y, cover=None):
    """Lays colour over the picture by alpha at x, y (sub-pixel).  Returns how much of it shows."""
    r = alpha.shape[0] // 2
    ix, iy = int(math.floor(x)), int(math.floor(y))
    alpha = shifted(alpha, x - ix, y - iy)
    x0, y0, x1, y1 = ix - r, iy - r, ix + r + 1, iy + r + 1
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if cx0 >= cx1 or cy0 >= cy1:
        return 0.0
    a = alpha[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    total = float(alpha.sum()) + 1e-6
    if cover is not None:
        a = a * (1.0 - cover[cy0:cy1, cx0:cx1])
    col = colour if colour.ndim == 1 else colour[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    image[cy0:cy1, cx0:cx1] = image[cy0:cy1, cx0:cx1] * (1 - a[..., None]) + col * a[..., None]
    return float(a.sum()) / total


def blown(rng, om, n=300):
    """Wind load on a springy thing: a steady push that comes and goes over seconds, plus a damped swing at its own rate.  Same r.m.s. as a sine."""
    a = math.exp(-1 / (30 * rng.uniform(0.5, 2.0)))
    u, x = np.zeros(n), np.zeros(n)
    e = rng.normal(0, 1, (2, n))
    z, d = rng.uniform(0.08, 0.3), om
    q = math.exp(-z * d)
    for i in range(2, n):
        u[i] = a * u[i - 1] + math.sqrt(1 - a * a) * e[0, i]
        x[i] = 2 * q * math.cos(d * math.sqrt(1 - z * z)) * x[i - 1] - q * q * x[i - 2] + e[1, i]
    push = (1.0 + 0.6 * u) ** 2
    y = 0.75 * (push - push.mean()) / push.std() + 0.66 * x / x.std()
    return (0.707 * y / y.std()).astype(np.float32)


class Animal:
    def __init__(self, rng, kind, water):
        self.kind, self.rng = kind, rng
        lo, hi = dict(deer=(12, 30), dog=(8, 18), game=(4, 9), bird=(6, 14), duck=(5, 10))[kind]
        self.L = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        lo, hi = dict(deer=(0.3, 2.2), dog=(0.8, 4.5), game=(1.5, 5.0), bird=(2.0, 6.0), duck=(0.15, 0.6))[kind]
        self.v = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        self.go = dict(deer=(30, 90), dog=(40, 120), game=(6, 18), bird=(10 ** 6, 10 ** 6 + 1), duck=(60, 150))[kind]
        self.stop = dict(deer=(20, 70), dog=(5, 30), game=(20, 70), bird=(1, 2), duck=(10, 40))[kind]
        self.turn = dict(deer=0.02, dog=0.04, game=0.03, bird=0.012, duck=0.015)[kind]
        self.at = np.array([rng.uniform(0.12, 0.88) * W, rng.uniform(0.12, 0.88) * H])
        if kind == 'duck' and water is not None:
            for _ in range(40):
                if water[int(self.at[1]), int(self.at[0])] > 0.6:
                    break
                self.at = np.array([rng.uniform(0.12, 0.88) * W, rng.uniform(0.12, 0.88) * H])
        self.heading = rng.uniform(0, 2 * math.pi)
        self.phase, self.graze, self.bend = rng.uniform(0, 6.3), rng.uniform(0, 6.3), 0.0
        self.moving = rng.random() < 0.6 or kind == 'bird'
        self.left = int(rng.integers(*(self.go if self.moving else self.stop)))
        self.contrast = rng.choice([-1, 1]) * rng.uniform(12, 45)
        self.tint = rng.normal(0, 6, 3)
        self.flap = 2 * math.pi * rng.uniform(3.5, 7.0) / 30
        self.pace = self.v if self.moving else 0.0
        self.ramp = 2.0 if kind == 'game' else float(rng.uniform(6, 20))
        self.coat = rng.normal(0, 1, (9, 9)).astype(np.float32) * rng.uniform(4, 14)

    def step(self):
        rng = self.rng
        self.left -= 1
        if self.left <= 0:
            self.moving = not self.moving if self.kind != 'bird' else True
            self.left = int(rng.integers(*(self.go if self.moving else self.stop)))
            if self.moving:
                self.heading += rng.normal(0, 0.7)
        want = 0.0
        self.pace += float(np.clip((self.v if self.moving else 0.0) - self.pace, -self.v / self.ramp, self.v / self.ramp))
        if self.pace > 0.02 * self.v:
            d = rng.normal(0, self.turn)
            # turn back before the edge
            to = np.array([W / 2, H / 2]) - self.at
            if abs(to[0]) > 0.42 * W or abs(to[1]) > 0.42 * H:
                aim = math.atan2(to[1], to[0])
                d += 0.06 * math.sin(aim - self.heading)
            self.heading += d
            want = float(np.clip(d * 12, -0.35, 0.35))
            self.at = self.at + self.pace * np.array([math.cos(self.heading), math.sin(self.heading)])
            self.phase += self.flap if self.kind == 'bird' else 2 * math.pi * self.pace / (1.2 * self.L)
        else:
            self.graze += 2 * math.pi * 0.35 / 30
        self.bend += 0.2 * (want - self.bend)


def one(job):
    """``job``: seed, picture files, whether it is night."""
    seed, files, night = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    pick = lambda: cv2.imread(files[int(rng.integers(len(files)))])
    ground, other = pick(), pick()
    scale = max((W + 80) / ground.shape[1], (H + 80) / ground.shape[0], rng.uniform(0.5, 1.1))
    ground = cv2.resize(ground, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if rng.random() < 0.5:
        ground = ground[:, ::-1].copy()
    gh, gw = ground.shape[:2]
    home = np.array([(gw - W) * rng.random(), (gh - H) * rng.random()])
    mats, path, speed = camera(rng)
    if rng.random() < 0.4:              # a hover: where a pilot looks for small and slow things
        mats, path, speed = camera(Still(rng))
    # What sways: grass and leaves; the wind pushes, holds and lets go.
    blow = math.exp(rng.uniform(math.log(0.1), math.log(3.5))) if rng.random() < 0.75 else 0.0
    veg = np.clip(smooth(rng, H, W, (2, 4, 6)) * 1.5 + rng.uniform(-0.3, 1.0), 0, 1) * blow
    wind = rng.uniform(0, 6.3)
    gusts = [(2 * math.pi / (30 * rng.uniform(0.6, 2.5)), 2 * math.pi / rng.uniform(100, 400), wind + rng.normal(0, 0.4), k) for k in (1.0, 0.4)]
    load = [blown(rng, g[0]) for g in gusts]
    ticks = np.arange(300, dtype=np.float32) - 150
    leaves = [smooth(rng, H, W, (20, 40, 70)) * 0.2 for _ in range(4)]
    flutter = 2 * math.pi * rng.uniform(3, 7) / 30
    water = None                        # that runs
    if rng.random() < 0.35:
        water = np.clip(smooth(rng, H, W, (1, 2, 3)) * 2.0 + rng.uniform(-1, 0.5), 0, 1)
        veg = veg * (1 - water)
    ripple = [(rng.uniform(0.05, 0.6) * np.array([math.cos(q), math.sin(q)]), rng.uniform(0.05, 0.9), rng.uniform(0, 6.3),
               rng.uniform(-1, 1, 2)) for q in rng.normal(rng.uniform(0, 6.3), 0.5, 5)]
    high = rng.uniform(0.5, 2.5)
    glint = rng.uniform(0, 14) if rng.random() < 0.5 else 0.0
    raised = np.zeros((H, W), np.float32)
    if speed > 0.5 and rng.random() < 0.8:
        raised = 0.5 * smooth(rng, H, W, (2, 4, 7))
        if rng.random() < 0.6:
            raised = raised + 0.8 * (smooth(rng, H, W, (4, 9, 15)) > 0.8)
        raised = raised * rng.uniform(0.02, 0.22)
    cover = np.zeros((H, W), np.float32)    # crowns and bushes that hide
    if rng.random() < 0.4:
        cover = cv2.GaussianBlur(np.clip((smooth(rng, H, W, (3, 6, 10)) - rng.uniform(0.9, 1.5)) * 4, 0, 1).astype(np.float32), (0, 0), 1.5)
        cover = cover * (1 - water) if water is not None else cover
    twigs = []                          # lone branches: compact things that swing on the spot
    for _ in range(int(rng.integers(0, 14)) if blow else 0):
        size = math.exp(rng.uniform(math.log(3), math.log(24)))
        r = int(size) + 2
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        ang, asp = rng.uniform(0, 3.14), rng.uniform(0.25, 1.0)
        u, v = xx * math.cos(ang) + yy * math.sin(ang), -xx * math.sin(ang) + yy * math.cos(ang)
        alpha = np.clip((1 - np.sqrt((u / (size / 2)) ** 2 + (v / (asp * size / 2)) ** 2)) * size / 3, 0, 1).astype(np.float32)
        oy, ox = (int(rng.integers(0, max(1, k - 2 * r - 1))) for k in other.shape[:2])
        look = cv2.resize(other[oy:oy + 2 * r + 1, ox:ox + 2 * r + 1], (2 * r + 1, 2 * r + 1)).astype(np.float32)
        om = 2 * math.pi / (30 * rng.uniform(0.5, 2.0))
        twigs.append(dict(alpha=alpha, look=look, at=np.array([rng.uniform(-40, W + 40), rng.uniform(-40, H + 40)]), amp=blow * rng.uniform(0.5, 1.5),
                          way=wind + rng.normal(0, 0.5), load=blown(rng, om), high=rng.uniform(0, 0.15)))
    # What moves.  Every one is a thing of its own with its own dice, so what one does changes nothing for the others.
    things = []
    for _ in range(int(rng.integers(1, MOST + 1)) if rng.random() < 0.85 else 0):
        own = np.random.default_rng(rng.integers(2 ** 62))
        at = np.array([own.uniform(-0.05, 1.05) * W, own.uniform(-0.05, 1.05) * H])
        x, y = int(np.clip(at[0] + home[0], 20, gw - 21)), int(np.clip(at[1] + home[1], 20, gh - 21))
        base = ground[y - 15:y + 16, x - 15:x + 16].reshape(-1, 3).mean(0)
        if own.random() < 0.5:
            a = Animal(own, KINDS[int(own.integers(len(KINDS)))], water)
            if a.kind != 'duck' or water is None:
                a.at = at
            else:
                base = ground[int(np.clip(a.at[1] + home[1], 0, gh - 1)), int(np.clip(a.at[0] + home[0], 0, gw - 1))].astype(np.float64)
            a.contrast = own.choice([-1, 1]) * own.uniform(8, 45)
            if not 15 < base.mean() + a.contrast < 240:
                a.contrast = -a.contrast
            a.colour = np.clip(base + a.contrast + a.tint, 5, 250).astype(np.float32)
            for _ in range(int(own.integers(0, 60))):       # met in the middle of what it does
                a.step()
            a.at = at if a.kind != 'duck' or water is None else a.at
            things.append(a)
        else:
            tiny = own.random() < 0.65
            size = math.exp(own.uniform(math.log(2.0), math.log(6.5 if tiny else 60)))
            pace = math.exp(own.uniform(math.log(0.18), math.log(1.5 if tiny else 7.0)))
            look, alpha, r = sprite(own, size, other)
            if own.random() < 0.7:      # of the ground's own colour, a little off
                off = own.choice([-1, 1]) * own.uniform(8, 45)
                off = -off if not 15 < base.mean() + off < 240 else off
                look = np.clip(look - look.mean((0, 1)) + base + off + own.normal(0, 6, 3), 0, 255).astype(np.float32)
            way = own.uniform(0, 6.3)
            things.append(dict(thing=(look, alpha, r), size=size, v=pace * np.array([math.cos(way), math.sin(way)]), bend=own.normal(0, 0.012), at=at,
                               when=int(own.integers(T))))
    still = [(sprite(rng, math.exp(rng.uniform(math.log(2.0), math.log(38))), other), np.array([rng.uniform(-60, W + 60), rng.uniform(-60, H + 60)]))
             for _ in range(int(rng.integers(0, 5)))]
    # Air, light and the sensor.
    A = np.exp(rng.uniform(math.log(0.3), 0)) * np.exp(rng.normal(0, 0.08, 3))
    tau = np.zeros((H, W, 1), np.float32)
    if rng.random() < 0.25:
        top = math.exp(rng.uniform(math.log(0.2), math.log(1.6)))
        low = top * rng.uniform(0.15, 1.0)
        tau = (1 / (1 / top + (1 / low - 1 / top) * np.arange(H, dtype=np.float32)[:, None, None] / H)) * np.ones((1, W, 1), np.float32)
    t = np.exp(-tau)
    light, gain, noise = 1.0, 1.0, rng.uniform(0.2, 2.0)
    if night:
        light = math.exp(rng.uniform(math.log(0.015), math.log(0.2)))
        gain = math.exp(rng.uniform(0.0, math.log(3.0)))
        photons, read = math.exp(rng.uniform(math.log(80), math.log(1500))), math.exp(rng.uniform(math.log(0.001), math.log(0.008)))
    show = lambda image: encode(np.minimum((LUT[np.clip(image, 0, 255).astype(np.uint8)] * t + A.astype(np.float32) * (1 - t)) * (light * gain), 1.0)) * 255
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    maps = np.dstack([veg, cover, raised] + leaves + ([water] if water is not None else [])).astype(np.float32)
    seen, clean, truth = [], [], np.full((T, MOST, 5), np.nan, np.float32)
    strength = np.zeros((len(MOMENTS), MOST), np.float32)
    for i, Q in enumerate(mats):
        den = Q[2, 0] * X + Q[2, 1] * Y + Q[2, 2]
        sx = ((Q[0, 0] * X + Q[0, 1] * Y + Q[0, 2]) / den).astype(np.float32)
        sy = ((Q[1, 0] * X + Q[1, 1] * Y + Q[1, 2]) / den).astype(np.float32)
        lift = cv2.merge([cv2.remap(maps[..., k:k + 4], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in range(0, maps.shape[2], 4)])
        sway, hides = lift[..., 0], lift[..., 1]
        dx, dy = lift[..., 2] * path[i, 0], lift[..., 2] * path[i, 1]
        if blow:
            for (om, k, way, amp), g in zip(gusts, load):
                q = amp * sway * np.interp(i - (k / om) * (sx * math.cos(wind) + sy * math.sin(wind)), ticks, g).astype(np.float32)
                dx, dy = dx + q * math.cos(way), dy + q * math.sin(way)
            c, s = math.cos(flutter * i), math.sin(flutter * i)
            dx, dy = dx + sway * (lift[..., 3] * c + lift[..., 4] * s), dy + sway * (lift[..., 5] * c + lift[..., 6] * s)
        if water is not None:
            for k, om, ph, d in ripple:
                q = np.sin(k[0] * sx + k[1] * sy - om * i + ph) * lift[..., 7] * high / 2.2
                dx, dy = dx + d[0] * q, dy + d[1] * q
        image = cv2.remap(ground, (sx + dx + home[0]).astype(np.float32), (sy + dy + home[1]).astype(np.float32), cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        if glint and water is not None:
            k, om, ph, _ = ripple[0]
            image += (glint * np.maximum(np.sin(2.3 * (k[0] * sx + k[1] * sy) - 1.7 * om * i + ph), 0) ** 4 * lift[..., 7])[..., None]
        back = np.linalg.inv(Q)
        see = lambda q: (lambda v: v[:2] / v[2])(back @ np.array([q[0], q[1], 1.0]))
        for thing, at in still:
            M.paste(image, thing, *see(at))
        for w in twigs:
            o = w['amp'] * float(w['load'][i + 100])
            paste(image, w['alpha'], w['look'], *see(w['at'] - w['high'] * path[i] + o * np.array([math.cos(w['way']), math.sin(w['way'])])))
        moment = MOMENTS.index(i) if i in MOMENTS else None
        for j, a in enumerate(things):
            before = image.copy() if moment is not None else None
            if isinstance(a, Animal):
                was = a.at
                x, y = see(a.at)
                heading = a.heading + math.atan2(back[1, 0], back[0, 0])
                alpha, shade, _ = draw_animal(a.kind, a.L, heading, a.phase, a.bend, a.pace > 0.2 * a.v, a.graze)
                colour = np.clip(a.colour[None, None] * shade[..., None] + cv2.resize(a.coat, shade.shape[1::-1])[..., None], 0, 255)
                part = paste(image, alpha, colour, x, y, None if a.kind == 'bird' else hides)
                a.step()
                nx, ny = see(a.at)
                size = a.L
            else:
                k = i - a['when']
                c, s = math.cos(a['bend'] * k), math.sin(a['bend'] * k)
                turn = np.array([[c, -s], [s, c]])
                at = a['at'] + k * turn @ a['v']
                x, y = see(at)
                under = image.copy() if hides.any() else None
                M.paste(image, a['thing'], x, y)
                if under is not None:
                    image += hides[..., None] * (under - image)
                nx, ny = see(at + turn @ a['v'])
                size = a['size']
            truth[i, j] = x, y, nx - x, ny - y, size
            if moment is not None:
                r = int(size) + 6
                cut = slice(max(0, int(y) - r), max(0, int(y) + r + 1)), slice(max(0, int(x) - r), max(0, int(x) + r + 1))
                if image[cut].size:
                    was, now = before, image
                    piece = [encode(np.minimum((LUT[np.clip(v[cut], 0, 255).astype(np.uint8)] * t[cut] + A.astype(np.float32) * (1 - t[cut])) * (light * gain), 1.0)) * 255
                             for v in (was, now)]
                    strength[moment, j] = math.sqrt(float((((piece[1] - piece[0]) @ np.array([0.098, 0.504, 0.257], np.float32)) ** 2).sum()))
        shown = show(image)
        clean.append(shown)
        if night:
            few = (LUT[np.clip(image, 0, 255).astype(np.uint8)] * t + A.astype(np.float32) * (1 - t)) * (light * photons)
            caught = (few + np.sqrt(few) * rng.normal(0, 1, few.shape) if few.min() > 25 else rng.poisson(few)) / photons
            shot = encode(np.clip((caught + rng.normal(0, read, few.shape)) * gain, 0.0, 1.0)) * 255
        else:
            shot = shown + rng.normal(0, noise, shown.shape).astype(np.float32)
        seen.append(np.clip(shot + 0.5, 0, 255).astype(np.uint8))
    # The live link: 3 to 9 Mbit/s for a picture of 1920 x 1080.
    rate = math.exp(rng.uniform(math.log(3.0), math.log(9.0))) * 1000 * W * H / (1920 * 1080)
    order, size = running(rng, T), ['-f', 'rawvideo', '-s', f'{W}x{H}']
    out = subprocess.run(['ffmpeg', '-v', 'error', *size, '-pix_fmt', 'bgr24', '-r', '30', '-i', '-', '-c:v', 'libx264',
                          '-threads', '1', '-preset', 'veryfast', '-tune', 'zerolatency', '-profile:v', 'main', '-g', str(int(rng.choice([30, 60]))),
                          '-b:v', f'{rate:.0f}k', '-maxrate', f'{1.2 * rate:.0f}k', '-bufsize', f'{rate:.0f}k', '-pix_fmt', 'yuv420p', '-f', 'h264', '-'],
                         input=b''.join(seen[k].tobytes() for k in order), capture_output=True, check=True).stdout
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'h264', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                         input=out, capture_output=True, check=True).stdout
    yuv = np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)[-T:]
    true = np.stack([cv2.cvtColor(np.clip(clean[m] + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YUV_I420) for m in MOMENTS])
    return yuv[KEEP], true, truth[KEEP], np.stack([mats[k] for k in KEEP]).astype(np.float64), speed, strength


class Still:
    """The dice of ``rng``, but the first throw always says: a hover."""

    def __init__(self, rng):
        self.rng, self.first = rng, True

    def random(self):
        v = self.rng.random()
        v, self.first = (0.4 * v if self.first else v), False
        return v

    def __getattr__(self, name):
        return getattr(self.rng, name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pictures', required=True, help='text file, one picture per line')
    p.add_argument('--out', required=True)
    p.add_argument('--count', type=int, default=2400)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--dark', type=float, default=0.25, help='share of clips taken at night')
    a = p.parse_args()
    files, out, n = Path(a.pictures).read_text().split(), Path(a.out), len(KEEP)
    out.mkdir(parents=True, exist_ok=False)
    make = lambda name, shape, kind: np.lib.format.open_memmap(out / f'{name}.npy', 'w+', kind, (a.count, *shape))
    seen, true = make('seen', (n, H * 3 // 2, W), np.uint8), make('true', (len(MOMENTS), H * 3 // 2, W), np.uint8)
    truth, mats = make('movers', (n, MOST, 5), np.float32), make('mats', (n, 3, 3), np.float64)
    speed, strength = make('speed', (), np.float32), make('strength', (len(MOMENTS), MOST), np.float32)
    every = round(1 / a.dark) if a.dark else 0
    jobs = ((a.first + k, files, bool(every) and k % every == 0) for k in range(a.count))
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap(one, jobs, 4)):
            seen[i], true[i], truth[i], mats[i], speed[i], strength[i] = r
            if i % 200 == 0:
                print(i, flush=True)
    print('done', a.count, flush=True)


if __name__ == '__main__':
    main()
