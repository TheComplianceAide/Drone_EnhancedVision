"""Built-in numerical checks for Clear Air, on a generated scene with known air.

Every check compares against a number that is known because the scene was made
here.  A pass is controlled evidence about the arithmetic; it says nothing
about a flight.  ``run_selftest`` prints each measured value beside its limit
and returns ``False`` if any check fails.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch

from clear_air_atmosphere import WAVELENGTH_BGR, axes, decode_transfer, envelope, solve
from clear_air_engine import ClearAir
from clear_air_memory import SceneMemory, sharp_sample
from fable_view_gpu import BackendError, select_device

AIR = np.array([0.72, 0.68, 0.64], np.float32)
ALPHA = 1.2


def encode(x):
    x = np.clip(x, 0.0, None)
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.maximum(x, 1e-6) ** 0.45 - 0.099)


def ground(h=432, w=768, seed=3, margin=40):
    """Aerial-like ground in linear light: equal contrast at every size, deep
    shadows, three surface colours."""
    rng = np.random.default_rng(seed)
    H, W = h + 2 * margin, w + 2 * margin
    log = np.zeros((H, W), np.float32)
    for size in (2, 4, 8, 16, 32, 64):
        n = rng.normal(0, 1, (H // size + 3, W // size + 3)).astype(np.float32)
        log += 0.42 * cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
    kind = cv2.resize(rng.normal(0, 1, (9, 13)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    colour = np.where((kind > 0.5)[..., None], [0.10, 0.13, 0.16],
                      np.where((kind < -0.7)[..., None], [0.05, 0.12, 0.10], [0.03, 0.09, 0.05]))
    J = (colour * np.exp(log - 0.4)[..., None]).astype(np.float32)
    J[(cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.0) > 0.22)] *= 0.04
    return np.minimum(J, 0.95)


def depth(h, w, near, far):
    _, Y = axes(h, w)
    s = Y / ((h - 1) / w) + 0.5
    return (1.0 / (1.0 / far + (1.0 / near - 1.0 / far) * s)).astype(np.float32)


def behind_air(J, tau, noise=0.5, seed=1):
    t = np.exp(-tau[..., None] * (WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** ALPHA).astype(np.float32)
    code = encode(J * t + AIR * (1.0 - t)) * 255.0
    code = code + np.random.default_rng(seed).normal(0, noise, code.shape)
    return np.clip(code + 0.5, 0, 255).astype(np.uint8), t


def spread(image, mask=None):
    """Contrast of detail: rms of the luma after removing its local mean."""
    y = image.astype(np.float32) @ np.array([0.0722, 0.7152, 0.2126], np.float32)
    d = y - cv2.GaussianBlur(y, (0, 0), 6)
    return float(np.sqrt(np.mean((d if mask is None else d[mask]) ** 2)))


def correlation(a, b, mask):
    w = np.array([0.0722, 0.7152, 0.2126], np.float32)
    f = lambda v: (lambda y: y - cv2.GaussianBlur(y, (0, 0), 6))(v.astype(np.float32) @ w)[mask]
    a, b = f(a), f(b)
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))


def run_selftest(device='auto', require_mps=False, quiet=False):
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

    print('Clear Air self-test on %s, torch %s, OpenCV %s' % (dev, torch.__version__, cv2.__version__))
    M = 40
    J = ground(margin=M)
    h, w = J.shape[0] - 2 * M, J.shape[1] - 2 * M
    tau = depth(h, w, 0.35, 1.9)
    still = J[M:M + h, M:M + w]
    hazy, t = behind_air(still, tau)
    truth = (encode(still) * 255).astype(np.uint8)
    far = tau > 1.1

    # The solver against the air that was put in.
    air = solve(hazy)
    veil = cv2.resize(1.0 - t[..., 1], air.veil.shape[::-1], interpolation=cv2.INTER_AREA)
    check('veil error, rms', float(np.sqrt(np.mean((air.veil - veil) ** 2))), high=0.09)
    check('airlight error, worst channel', float(np.max(np.abs(air.airlight / AIR - 1))), high=0.12)
    check('colour exponent error', abs(air.alpha - ALPHA), high=0.6)
    level = np.random.default_rng(0).random((40, 60)).astype(np.float32)
    v = envelope(level, np.zeros_like(level), 0.02, 0.02, 0.0)
    check('veil never above what the picture allows', float((v - level).max()), high=1e-6)
    check('veil slope bound', float(np.abs(np.diff(v, axis=1)).max()), high=0.0201)

    # The picture.
    engine = ClearAir(dev, require_mps, steady=False)
    clear = engine.process(hazy, 0.0)
    check('same size and type out', float(clear.image.shape == hazy.shape and clear.image.dtype == np.uint8), low=1)
    check('far contrast given back, times decoded', spread(clear.image, far) / spread(hazy, far), low=2.0)
    check('far detail follows the truth, correlation', correlation(clear.image, truth, far), low=0.80)
    check('and is not worse than the decoded picture', correlation(clear.image, truth, far) -
          correlation(hazy, truth, far), low=-0.05)
    engine.strength = 0.0
    check('strength 0 returns the decoded picture, max change',
          float(np.abs(engine.process(hazy, 0.03).image.astype(int) - hazy).max()), high=0)

    # A picture with no air in it is left close to alone.
    plain = ClearAir(dev, require_mps, steady=False, brighten=0.0, crisp=0.0).process(truth, 0.0)
    check('clear picture: contrast change', spread(plain.image) / spread(truth), low=0.85, high=1.35)

    # Nothing is made out of nothing: flat grey with sensor noise only.
    flat = np.clip(np.random.default_rng(5).normal(128, 0.6, (h, w, 3)) + 0.5, 0, 255).astype(np.uint8)
    out = ClearAir(dev, require_mps, steady=False).process(flat, 0.0)
    check('featureless frame stays featureless, detail rms', spread(out.image), high=2.0, unit=' codes')

    # Memory: a hover with drift.  Shimmer falls, detail stays, movers are not smeared.
    def shot(i, mover=True):
        dx, dy = 3.0 * np.sin(i / 7.0), 1.5 * np.cos(i / 9.0) - 1.5
        view = cv2.warpAffine(J, np.float32([[1, 0, M + dx], [0, 1, M + dy]]), (w, h),
                              flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).clip(0)
        x = 120 + 4 * i
        if mover:
            view[180:186, x:x + 10] = 0.7
        frame, _ = behind_air(view, tau, noise=1.2, seed=100 + i)
        return frame, x
    single, steady = ClearAir(dev, require_mps, steady=False), ClearAir(dev, require_mps)
    a = b = None
    for i in range(20):
        frame, x = shot(i)
        a, b = single.process(frame, i / 30.0), steady.process(frame, i / 30.0)
    clean, _ = behind_air(cv2.warpAffine(J, np.float32([[1, 0, M + 3.0 * np.sin(19 / 7.0)],
                                                        [0, 1, M + 1.5 * np.cos(19 / 9.0) - 1.5]]), (w, h),
                                         flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).clip(0), tau, noise=0.0)
    reference = ClearAir(dev, require_mps, steady=False).process(clean, 0.0).image
    quiet_zone = far.copy()
    quiet_zone[170:200] = False
    fine = lambda v: v.astype(np.float32) - cv2.GaussianBlur(v.astype(np.float32), (0, 0), 6)   # detail, not exposure
    gap = lambda r: float(np.sqrt(np.mean((fine(r) - fine(reference))[quiet_zone] ** 2)))
    check('hover: frames that agree', b.stacked, low=8)
    check('hover: error against a noise-free frame, steady / single', gap(b.image) / gap(a.image), high=0.95)
    path = (slice(181, 185), slice(130, x - 12))
    wake = float(np.abs(b.image[path].astype(int) - a.image[path]).mean())
    here = (slice(181, 185), slice(x + 2, x + 8))
    around = (slice(181, 185), slice(x + 16, x + 40))
    check('moving object stays at full strength, steady / single',
          float((b.image[here].mean() - b.image[around].mean()) / (a.image[here].mean() - a.image[around].mean())),
          low=0.9, high=1.1)
    check('no trail behind the moving object', wake, high=9.0, unit=' codes')
    after = steady.process(cv2.flip(255 - frame, 1), 21 / 30.0)
    check('scene cut: nothing carried over, looks', after.stacked, high=1.01)

    # Resampling identity.
    img = torch.from_numpy(cv2.GaussianBlur(np.random.default_rng(2).random((40, 60)).astype(np.float32), (0, 0), 1.0)
                           )[None, None].to(dev)
    gy, gx = torch.meshgrid((torch.arange(40.0) * 2 + 1) / 40 - 1, (torch.arange(60.0) * 2 + 1) / 60 - 1, indexing='ij')
    same = sharp_sample(img, torch.stack([gx, gy], -1)[None].to(dev))
    check('resampling with no motion changes nothing', float((same - img).abs().max()), high=2e-4)
    check('a fresh memory shows the decoded frame', float((SceneMemory(dev).update(img.repeat(1, 3, 1, 1), None)[0]
                                                           - img).abs().max()), high=0.0)

    if dev.type != 'cpu':
        cpu = ClearAir('cpu', steady=False).process(hazy, 0.0).image.astype(int)
        gpu = ClearAir(dev, require_mps, steady=False).process(hazy, 0.0).image.astype(int)
        check('GPU and CPU pictures agree, mean difference', float(np.abs(cpu - gpu).mean()), high=0.6, unit=' codes')

    # Honest speed at the size of the feed.
    big = cv2.resize(hazy, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    timer, times = ClearAir(dev, require_mps), []
    for i in range(12 if dev.type != 'cpu' else 4):
        t0 = time.perf_counter()
        timer.process(np.roll(big, i, 1), i / 30.0)
        times.append(1000 * (time.perf_counter() - t0))
    times = times[2:]
    print('time  1920x1080 on %s: median %.0f ms, slowest %.0f ms (reported, not judged)' % (dev, np.median(times), max(times)))
    print('%s: %s' % ('PASS' if not failures else 'FAIL', 'all checks inside their limits' if not failures else
                      '%d outside: %s' % (len(failures), '; '.join(failures))))
    for e in (engine, single, steady, timer):
        e.close()
    return not failures
