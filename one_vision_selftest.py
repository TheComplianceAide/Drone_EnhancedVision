"""Built-in checks of One Vision: the arithmetic, the nets, and what they do on
scenes whose truth is known.

Every scene is generated.  A pass says that this machine computes what was
measured during development, and that the nets are the trained ones.  It says
nothing about a flight.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import one_vision_watch as watch
import one_vision_zoom as zoom
from clear_air_selftest import behind_air, depth, encode, ground
from fable_view_gpu import BackendError, select_device
from one_vision_align import Fitter, scaled
from one_vision_engine import OneVision
from one_vision_ops import coarse
from one_vision_run import WEIGHTS
import fable_view_gpu as G


def world(h, w, seed=3):
    J = encode(ground(h, w, seed=seed, margin=0)) * 255.0
    return J.astype(np.float32)


def view(scene, x, y, h, w):
    """The scene seen from a camera whose corner is at ``x``, ``y``."""
    M = np.array([[1, 0, x], [0, 1, y]], np.float32)
    return cv2.warpAffine(scene, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)


def spot(image, x, y, size, colour):
    h, w = image.shape[:2]
    r = int(size) + 3
    xa, xb, ya, yb = max(0, int(x) - r), min(w, int(x) + r + 1), max(0, int(y) - r), min(h, int(y) + r + 1)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    a = np.clip(size / 2 - np.hypot(xx - x, yy - y) + 0.5, 0, 1)[..., None]
    image[ya:yb, xa:xb] += a * (np.array(colour, np.float32) - image[ya:yb, xa:xb])


def psnr(a, b):
    return float(-10 * np.log10(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2) / 255.0 ** 2 + 1e-12))


def run_selftest(device='auto', require_mps=False, weights=None, quiet=False):
    try:
        dev = select_device(device, require_mps)
    except BackendError as exc:
        print('FAIL  backend: %s' % exc)
        return False
    failures = []

    def check(name, value, low=None, high=None, unit=''):
        ok = np.isfinite(value) and (low is None or value >= low) and (high is None or value <= high)
        if not ok:
            failures.append(name)
        if not quiet or not ok:
            limit = ' '.join(filter(None, ['' if low is None else '>= %g' % low, '' if high is None else '<= %g' % high]))
            print('%s  %-58s %9.4g%s  (%s)' % ('ok  ' if ok else 'FAIL', name, value, unit, limit), flush=True)

    print('One Vision self-test on %s, torch %s, OpenCV %s' % (dev, torch.__version__, cv2.__version__))
    engine = OneVision(dev, require_mps, **({} if weights is None else {'folder': weights}))
    for name, net in engine.nets.items():
        print('net   %-6s runs on the %s;  %s' % (name, net.kind, '; '.join(
            '%s %s' % (k, ', '.join('%s %s' % q for q in v.items())) for k, v in net.report.items())))
    if engine.warning:
        print('note  %s' % engine.warning)
    folder = Path(WEIGHTS if weights is None else weights)
    packed = json.loads((folder / 'made.json').read_text()) if (folder / 'made.json').exists() else {}
    for name in ('air', 'watch', 'zoom', *['zoom2'] * engine.sheets, *['dark'] * engine.owl) if packed or weights is None or folder.resolve() == WEIGHTS else ():      # nets in training are not packed
        same = packed.get(name + '.pt', {}).get('sha256') == hashlib.sha256((folder / (name + '.pt')).read_bytes()).hexdigest()
        check('%s net is the one that was packed, 1 for yes' % name, float(same), low=1)
    rng = np.random.default_rng(5)
    h, w = 544, 960
    scene = world(h + 240, w + 320)
    see = lambda x, y: view(scene, x, y, h, w)

    # The arithmetic around the nets.
    torch.manual_seed(1)
    luma, share = torch.rand(1, 5, 64, 96, device=dev), 6 * torch.randn(1, 20, 16, 24, device=dev)
    out = watch.blend(luma, share)
    check('average leaves the range of its frames', float(torch.maximum(out - luma.amax(1, keepdim=True), luma.amin(1, keepdim=True) - out).max()), high=1e-4)
    even = zoom.make(torch.full((1, 8, 64, 64), 0.6, device=dev), 5 * torch.randn(1, 32, 32, 32, device=dev),
                     3 * torch.randn(1, 200, 32, 32, device=dev))
    check('zoom adds something to even ground', float((even - 0.6).abs().max()), high=1e-4)
    n, k = len(zoom.LAGS2) + 1, sum(zoom.KINDS)
    even = zoom.make2(torch.full((1, n, 64, 64), 0.6, device=dev), 5 * torch.randn(1, 4 * n, 32, 32, device=dev), 3 * torch.randn(1, 4 * k, 32, 32, device=dev),
                      0.1 * torch.randn(k, 1, zoom.SIZE, zoom.SIZE, device=dev), torch.full((1, 1, 64, 64), 5.0, device=dev))
    check('second zoom adds something to even ground', float(torch.maximum((even[0] - 0.6).abs(), (even[1] - 0.6).abs()).max()), high=1e-4)
    E = np.array([[1.001, .0006, .9], [-.0006, .999, -.6], [0, 0, 1]])
    now = torch.from_numpy(see(100, 80)[..., 1].copy()).to(dev)[None, None]
    old = G.sample(now, G.GridCache(dev).grid(np.linalg.inv(E), (h, w), (h, w))[0], 'bicubic')
    pool = lambda v, _: coarse(v)
    (back,), _ = Fitter(engine.fast).fit(pool(now, 4), [pool(old, 4)], [np.eye(3)])
    p = np.array([[40, 40, 1], [w - 40, 40, 1], [40, h - 40, 1], [w - 40, h - 40, 1.0]]).T
    a, b = scaled(back, 0.25) @ p, E @ p
    check('alignment error of a known move', float(np.hypot(*(a[:2] / a[2] - b[:2] / b[2])).max()), high=0.2, unit=' px')

    # Movement: a drifting camera, three movers and four things that stand still.
    engine.look = 'natural'
    movers = [(300.0, 200.0, 2.0, 0.6, 9, (40, 40, 200)), (640.0, 330.0, -1.1, 0.4, 14, (220, 215, 210)), (480.0, 420.0, 0.7, -0.9, 7, (30, 35, 40))]
    still = [(260.0, 390.0, 12, (230, 225, 220)), (560.0, 170.0, 9, (30, 30, 170)), (800.0, 260.0, 15, (35, 40, 45)), (420.0, 300.0, 8, (225, 225, 60))]
    hits, wrong, asked, shown = [0] * 3, set(), 0, []
    for i in range(60):
        cx, cy = 100 + 1.1 * i + rng.normal(0, .2), 80 + 0.5 * i + rng.normal(0, .2)
        f = see(cx, cy)
        for x, y, s, c in still:
            spot(f, x - cx + 100, y - cy + 80, s, c)
        places = []
        for x, y, vx, vy, s, c in movers:
            places.append((x + vx * i - cx + 100, y + vy * i - cy + 80))
            spot(f, *places[-1], s, c)
        f = np.clip(f + rng.normal(0, 1.5, f.shape), 0, 255).astype(np.uint8)
        given = f.copy()
        r = engine.process(f, i / 30.0)
        if i < 25:
            continue
        asked += 1
        for t in r.tracks:
            d = [math.hypot(t.x - x, t.y - y) for x, y in places]
            if min(d) < 12:
                hits[int(np.argmin(d))] += 1
            else:
                wrong.add(t.id)
    check('natural look is the decoded picture', float(np.abs(r.image.astype(int) - given).max()), high=0)
    check('movers followed, least share of the frames', min(hits) / asked, low=0.8)
    check('tracks on things that do not move', len(wrong), high=1)

    # Darkness: the average against a noise-free picture.
    engine.reset()
    engine.look = 'night'
    for i in range(24):
        clean = see(120 + 0.4 * i, 90 + 0.2 * i) * 0.12
        f = np.clip(clean + rng.normal(0, 5.0, clean.shape) + 0.5, 0, 255).astype(np.uint8)
        r = engine.process(f, i / 30.0)
    y, c = engine.calmed
    kr = np.array([0.0722, 0.7152, 0.2126], np.float32)
    calm = y[0, 0, :h, :w].float().cpu().numpy()
    check('darkness: noise taken out', psnr(calm, clean @ kr) - psnr(f.astype(np.float32) @ kr, clean @ kr), low=4.5, unit=' dB')
    check('darkness: how much brighter the picture is', r.image.mean() / max(f.mean(), 1), low=1.8)

    # Haze that was put there.
    engine.reset()
    engine.look = 'clear'
    M = 40
    J = ground(432, 768, margin=M)
    still_scene = J[M:M + 432, M:M + 768]
    tau = depth(432, 768, 0.35, 1.9)
    hazy, t = behind_air(still_scene, tau)
    for i in range(3):
        r = engine.process(hazy, i / 30.0)
    veil = cv2.resize(1.0 - t[..., 1], r.air.veil.shape[::-1], interpolation=cv2.INTER_AREA)
    check('haze: error of the light it added, rms', float(np.sqrt(np.mean((r.air.veil - veil) ** 2))), high=0.04)
    far = tau > 1.1
    check('haze: contrast given back far away, times decoded', r.image[far].std() / hazy[far].std(), low=1.6)

    # Zoom: a camera of half the resolution, drifting by fractions of a pixel.
    engine.reset()
    engine.look = 'natural'
    fine = world(2 * 400 + 120, 2 * 480 + 160, seed=8)
    for i in range(20):
        x, y = 40 + 0.62 * i + rng.normal(0, .3), 30 + 0.38 * i + rng.normal(0, .3)
        sharp = view(fine, x, y, 800, 960)
        f = cv2.resize(cv2.GaussianBlur(sharp, (0, 0), 0.8), (480, 400), interpolation=cv2.INTER_AREA)
        f = np.clip(f + rng.normal(0, 3.0, f.shape) + 0.5, 0, 255).astype(np.uint8)
        if i == 2:
            engine.look_at(240, 200)
        r = engine.process(f, i / 30.0)
    x0, y0 = round(2 * (r.zoom.x + 0.5) - 320), round(2 * (r.zoom.y + 0.5) - 320)
    want = sharp[y0:y0 + 640, x0:x0 + 640][30:-30, 30:-30]
    cut = lambda v: v[30:-30, 30:-30]
    check('zoom: closer to the sharp picture than one frame', psnr(cut(r.zoom.image), want) - psnr(cut(r.zoom.raw), want), low=1.0, unit=' dB')

    # Time, at full size.
    engine.reset()
    engine.look = 'clear'
    big = np.clip(world(1080 + 40, 1920 + 80, seed=4), 0, 255).astype(np.uint8)
    rows = []
    for i in range(14 if dev.type == 'mps' else 4):
        if i == 2:
            engine.look_at(960, 540)
        rows.append(engine.process(big[20:1100, 20 + 2 * i:1940 + 2 * i].copy(), i / 30.0).ms)
    rows = rows[-8:] if dev.type == 'mps' else rows[-1:]
    print('time  1920x1080 with zoom on %s: %s (reported, not judged)' % (dev, ', '.join(
        '%s %.0f ms' % (k, np.median([q[k] for q in rows])) for k in rows[0])))
    engine.close()
    print(('FAIL: ' + '; '.join(failures)) if failures else 'PASS: all checks inside their limits')
    return not failures
