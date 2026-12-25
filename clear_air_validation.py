"""Score Clear Air against known truth and against the alternatives.

Clear drone footage is put behind a computed atmosphere (Koschmieder's law in
linear light, with sensor noise), sent through H.264 at the rate of the
aircraft link, decoded with OpenCV like the live feed, and handed to every
method.  The clear original is the answer sheet; no method sees it.

    .venv/bin/python clear_air_validation.py --clear flight.mp4@6.5 \
        --output-dir analysis/clear_air_<date>_<hash>/truth

Methods: the decoded picture, CLAHE, the dark channel prior (He, Sun, Tang
2009), the ImageScout haze profile, the Astra Landscape look, Clear Air, and an
*oracle* that is given the true airlight and the true air at every pixel.

Every score first allows each method the best global tone curve per channel, so
a method is never punished or rewarded for exposure.  Zones are by the share of
scene light that reached the camera (``t``).  A clear clip that you supply is a
real scene behind a simulated atmosphere; it is not a flight in real haze.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from clear_air_atmosphere import WAVELENGTH_BGR, axes, decode_transfer, find_sky, outline

ROOT = Path(__file__).resolve().parent
LINK = ['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-profile:v', 'main', '-bf', '0',
        '-g', '60', '-b:v', '5500k', '-maxrate', '6500k', '-bufsize', '5500k', '-pix_fmt', 'yuv420p']
ZONES = (('near', 0.60, 1.01), ('middle', 0.30, 0.60), ('far', 0.12, 0.30), ('edge', 0.04, 0.12))
LUMA = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)

# name: airlight BGR, exponent, optical depth at the bottom and top of the
# ground, patchiness, sensor noise, shape of the ground.  The first three match
# what the solver expects (flat ground); the others are there because they do
# not: hills that hide one another, air much darker than daylight haze, and
# brown smoke.
ATMOSPHERES = {
    'light': ((0.70, 0.66, 0.62), 1.1, 0.12, 1.1, 0.0, 0.6, 'flat'),
    'heavy': ((0.62, 0.60, 0.57), 0.9, 0.45, 2.4, 0.0, 0.6, 'flat'),
    'patchy': ((0.80, 0.72, 0.66), 1.4, 0.35, 1.7, 0.35, 0.6, 'flat'),
    'hills': ((0.70, 0.66, 0.62), 1.1, 0.25, 2.0, 0.0, 0.6, 'hills'),
    'dim': ((0.31, 0.30, 0.29), 1.1, 0.35, 1.9, 0.0, 0.6, 'flat'),
    'smoke': ((0.35, 0.45, 0.55), 0.5, 0.35, 1.7, 0.25, 0.6, 'hills'),
}


def encode_transfer(x):
    x = np.clip(x, 0.0, None)
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.maximum(x, 1e-6) ** 0.45 - 0.099).astype(np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


class Clip(list):
    """Decoded frames with ``times``, the source's own time of each in seconds
    from the first; ``rate``, frames a second; ``mended``, how many times had
    to be made up because the source's did not go forward."""

    def __init__(self, frames, stamps):
        super().__init__(frames)
        steps = [b - a for a, b in zip(stamps, stamps[1:]) if b > a]
        step = float(np.median(steps)) if steps else 1.0 / 30.0
        # A container rounds every time to a millisecond; the mean does not mind.
        even = [d for d in steps if d < 2.0 * step] or [step]
        self.rate, self.times, self.mended = round(len(even) / sum(even), 1), [0.0], 0
        for a, b in zip(stamps, stamps[1:]):
            self.times.append(self.times[-1] + (b - a if b > a else step))
            self.mended += b <= a


def read_clip(path, start, count):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'cannot open {path}')
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000.0 * start)
    frames, stamps = [], []
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] > 1920:
            frame = cv2.resize(frame, (1920, round(frame.shape[0] * 1920 / frame.shape[1] / 2) * 2),
                               interpolation=cv2.INTER_AREA)
        frames.append(frame)
        stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    if len(frames) < 24:
        raise RuntimeError(f'{path}: only {len(frames)} frames could be read, 24 are needed')
    return Clip(frames, stamps)


def depth_map(h, w, bottom, top, patch, seed, shape='flat'):
    """Optical depth of the ground: a tilted plane or hills, optionally with
    drifting banks of haze that neither explains."""
    if shape == 'hills':
        r = hill_range(h, w, seed)
        lo, hi = np.quantile(r[-h // 8:], 0.5), np.quantile(r[:h // 8], 0.5)
        tau = np.clip(bottom + (top - bottom) * (r - lo) / (hi - lo), 0.5 * bottom, 1.3 * top)
    else:
        _, Y = axes(h, w)
        span = (h - 1) / w
        a, b = 1.0 / top, 1.0 / bottom
        tau = 1.0 / (a + (b - a) * (Y / span + 0.5))
    if patch:
        rng = np.random.default_rng(seed)
        field = np.zeros((h, w), np.float32)
        for cells, weight in ((3, 1.0), (6, 0.6), (12, 0.3)):
            grid = rng.normal(0, 1, (cells, round(cells * w / h) + 1)).astype(np.float32)
            field += weight * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        tau = tau * np.exp(patch * field / field.std())
    return tau.astype(np.float32)


def hill_range(h, w, seed):
    """Distance to hilly ground seen from a drone, by marching rays outwards
    column by column: near hills hide what is behind them, so the distance
    jumps at every ridge."""
    rng = np.random.default_rng(seed)
    n, far = 700, 60.0
    d = np.geomspace(1.0, far, n).astype(np.float32)            # distances, in flying heights
    side = (np.arange(w, dtype=np.float32) - w / 2) / w * 1.2   # tangent of the bearing
    ground = np.zeros((n, w), np.float32)
    for wave, height in ((14.0, 1.1), (5.0, 0.35), (1.7, 0.06)):
        for _ in range(5):
            turn, phase = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
            k = 2 * np.pi / wave * rng.uniform(0.7, 1.4)
            ground += height / 2.2 * np.sin(k * (d[:, None] * np.cos(turn) + d[:, None] * side * np.sin(turn)) + phase)
    slope = (ground - 1.0) / d[:, None]                          # tangent of the elevation
    seen = np.maximum.accumulate(slope, axis=0)
    low, high = np.quantile(seen[0], 0.5), float(np.median(seen[-1]))
    rows = np.linspace(high, low, h, dtype=np.float32)          # top of the picture first
    out = np.empty((h, w), np.float32)
    for x in range(w):
        out[:, x] = d[np.minimum(np.searchsorted(seen[:, x], rows), n - 1)]
    return out


def sky_of(frame):
    """Sky of a clear frame, full size, 0..1.

    The app's own skyline is only the first guess.  The clear picture shows the
    sky much better than any hazy one, so its colours decide the outline (graph
    cut), and the app is not scored against its own idea of the sky.
    """
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (480, round(480 * h / w)), interpolation=cv2.INTER_AREA)
    guess, trust = find_sky(small, 0.5)
    if trust < 0.35:
        return np.zeros((h, w), np.float32)
    guess = outline(small, guess, 0.5) > 0.5
    lowest = np.nonzero(guess.any(1))[0].max()
    mask = np.where(guess, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[cv2.erode(guess.astype(np.uint8), np.ones((21, 21), np.uint8), borderValue=1) > 0] = cv2.GC_FGD
    mask[min(lowest + len(small) // 5, len(small) - 1):] = cv2.GC_BGD
    cv2.setRNGSeed(1)
    cv2.grabCut(small, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    sky = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    count, label = cv2.connectedComponents(sky)             # sky reaches the top of the picture
    sky = np.isin(label, np.setdiff1d(np.unique(label[0]), 0)).astype(np.float32)
    return np.clip(cv2.resize(sky, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)


SKY_DEPTH = 2.2         # the sky sits behind all of the air


def put_behind_air(frames, name, seed, meter=None):
    """Haze of kind ``name`` over clear frames.

    ``meter`` is the part of the frame, if any, that an automatic exposure
    holds at the brightness the clear scene has there.  Without it haze only
    ever makes the picture brighter, which no camera in the air would allow.
    """
    A, alpha, bottom, top, patch, noise, shape = ATMOSPHERES[name]
    h, w = frames[0].shape[:2]
    # The ground reaches from the skyline to the bottom of the picture.
    first = sky_of(frames[0])
    line = int(np.median(np.where(first.max(0) > 0.5, h - np.argmax(first[::-1] > 0.5, axis=0), 0))) if first.any() else 0
    line = min(line, h // 2)
    tau = depth_map(h - line, w, bottom, top, patch, seed, shape)
    tau = np.concatenate([np.repeat(tau[:1], line, axis=0), tau]) if line else tau
    gamma = ((WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** alpha).astype(np.float32)
    A = np.array(A, np.float32)
    lut = decode_transfer(np.arange(256) / 255.0)
    rng = np.random.default_rng(seed + 1)
    hazy, light, skies = [], [], []
    exposure = None if meter is not None else 1.0
    for f in frames:
        sky = sky_of(f)
        t = np.exp(-(tau * (1 - sky) + max(SKY_DEPTH, top) * sky)[..., None] * gamma)
        seen = lut[f] * t + A * (1.0 - t)
        if exposure is None:
            exposure = float(lut[f][meter][..., 1].mean() / seen[meter][..., 1].mean())
        s = encode_transfer(seen * exposure) * 255.0 + rng.normal(0, noise, f.shape).astype(np.float32)
        hazy.append(np.clip(s + 0.5, 0, 255).astype(np.uint8))
        light.append(t.astype(np.float16))
        skies.append(sky > 0.01)
    return hazy, light, skies, A * exposure, alpha


def through_link(frames, path, fps=30):
    h, w = frames[0].shape[:2]
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps),
           '-i', '-', *LINK, str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError('ffmpeg could not encode the test clip')
    return read_clip(path, 0, len(frames)), ' '.join(cmd)


# -- the alternatives ------------------------------------------------------
def dark_channel_prior(frame, radius=7, omega=0.95, floor=0.1):
    """He, Sun and Tang (2009) with the guided filter of He et al. (2010)."""
    x = frame.astype(np.float32) / 255.0
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
    dark = cv2.erode(x.min(2), kernel)
    order = np.argsort(dark.ravel())[-max(1, dark.size // 1000):]
    A = x.reshape(-1, 3)[order][np.argmax(x.reshape(-1, 3)[order].sum(1))]
    t = 1.0 - omega * cv2.erode((x / A).min(2), kernel)
    guide, r, eps = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), 60, 1e-3
    box = lambda a: cv2.blur(a, (2 * r + 1, 2 * r + 1))
    mg, mt = box(guide), box(t)
    a = (box(guide * t) - mg * mt) / (box(guide * guide) - mg * mg + eps)
    t = np.maximum(box(a) * guide + box(mt - a * mg), floor)[..., None]
    return np.clip(((x - A) / t + A) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def clahe(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.5, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def oracle(frame, t, A):
    J = (decode_transfer(np.arange(256) / 255.0)[frame] - A * (1.0 - t)) / np.maximum(t, 0.04)
    return np.clip(encode_transfer(J) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def make_methods(device, require_mps, names, weights=None):
    out = {}
    if 'decoded' in names:
        out['decoded'] = lambda f, s: f
    if 'clahe' in names:
        out['clahe'] = lambda f, s: clahe(f)
    if 'dark_channel' in names:
        out['dark_channel'] = lambda f, s: dark_channel_prior(f)
    if 'imagescout' in names:
        from m5_v3_imaging import HonestAdaptiveImager, ImagingConfig
        scout = HonestAdaptiveImager(ImagingConfig(profile='haze', dehaze_width=320))

        def run_scout(f, s):
            r = scout.process(f)
            return getattr(r, 'image', r[0] if isinstance(r, tuple) else r)
        out['imagescout'] = run_scout
    if 'landscape' in names:
        from motion_sketch_landscape import LandscapeGrade
        grade = LandscapeGrade(device)
        out['landscape'] = lambda f, s: grade.apply(f, s)
    if 'clear_air' in names:
        from clear_air_engine import ClearAir
        engine = ClearAir(device, require_mps)
        out['clear_air'] = lambda f, s: engine.process(f, s).image
        out['_engine'] = engine
    for name, air in (('one_vision', None), ('one_vision_net', 'net'), ('one_vision_measured', 'measured')):
        if name in names:
            # The app itself: its own averaging of frames, and every frame of the stream.
            from one_vision_engine import WEIGHTS, OneVision
            whole = OneVision(device, require_mps, folder=weights or WEIGHTS, look='clear', detect=False, air=air)
            out[name] = lambda f, s, e=whole: e.process(f, s).image
    return out


# -- scores ----------------------------------------------------------------
def tone_match(out, truth, mask):
    """Best cubic tone curve per channel from ``out`` to ``truth``."""
    matched = np.empty(out.shape, np.float32)
    for c in range(3):
        x = out[..., c].astype(np.float32) / 255.0
        s = x[mask][::7]
        M = np.stack([np.ones_like(s), s, s * s, s ** 3], 1).astype(np.float64)
        ridge = 1e-4 * s.size * np.diag([0.0, 0.0, 1.0, 1.0])
        k = np.linalg.solve(M.T @ M + ridge, M.T @ (truth[..., c][mask][::7].astype(np.float64)))
        matched[..., c] = k[0] + x * (k[1] + x * (k[2] + x * k[3]))
    return np.clip(matched, 0, 255)


def bands_of(luma, count=4):
    out, x = [], luma
    for _ in range(count):
        low = cv2.pyrDown(x)
        out.append(x - cv2.pyrUp(low, dstsize=(x.shape[1], x.shape[0])))
        x = low
    return out


def ssim_map(a, b):
    blur = lambda v: cv2.GaussianBlur(v, (0, 0), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cab = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    return (2 * ma * mb + 6.5025) * (2 * cab + 58.5225) / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225))


def score(out, truth, t, ground):
    """Per zone: PSNR and SSIM after tone match, colour error, and for detail
    the contrast given back (1 = all of it) and its correlation with truth.

    The tone match gives every method the best curve per channel, found with
    the truth in hand.  Where the haze is even, that curve alone takes it out
    of the untouched picture, which nobody in the field can do.  The values
    ``as_shown`` are those of the picture as the operator sees it."""
    matched = tone_match(out, truth, ground)
    y_m, y_t = matched @ LUMA, truth.astype(np.float32) @ LUMA
    s = ssim_map(y_m, y_t)
    bo, bt = bands_of(y_m), bands_of(y_t)
    lab = lambda v: cv2.cvtColor((np.clip(v, 0, 255) / 255.0).astype(np.float32), cv2.COLOR_BGR2LAB)[..., 1:]
    colour = np.linalg.norm(lab(cv2.GaussianBlur(matched, (0, 0), 2.0)) -
                            lab(cv2.GaussianBlur(truth.astype(np.float32), (0, 0), 2.0)), axis=2)
    shown = out.astype(np.float32) - truth.astype(np.float32)
    colour_shown = np.linalg.norm(lab(cv2.GaussianBlur(out.astype(np.float32), (0, 0), 2.0)) -
                                  lab(cv2.GaussianBlur(truth.astype(np.float32), (0, 0), 2.0)), axis=2)
    result = {}
    for name, lo, hi in ZONES:
        m = ground & (t[..., 1] >= lo) & (t[..., 1] < hi)
        if m.mean() < 0.01:
            continue
        err = (matched - truth.astype(np.float32))[m]
        row = {'share': round(float(m.mean()), 3),
               'psnr': round(10 * math.log10(255 ** 2 / float(np.mean(err * err))), 2),
               'ssim': round(float(s[m].mean()), 4), 'colour_error': round(float(colour[m].mean()), 2),
               'psnr_as_shown': round(10 * math.log10(255 ** 2 / float(np.mean(shown[m] ** 2))), 2),
               'colour_error_as_shown': round(float(colour_shown[m].mean()), 2)}
        contrast, corr = [], []
        for k, (a, b) in enumerate(zip(bo, bt)):
            mk = m[(1 << k) // 2::1 << k, (1 << k) // 2::1 << k][:a.shape[0], :a.shape[1]]
            a, b = a[:mk.shape[0], :mk.shape[1]][mk], b[:mk.shape[0], :mk.shape[1]][mk]
            ab, aa, bb = float((a * b).sum()), float((a * a).sum()) + 1e-9, float((b * b).sum()) + 1e-9
            contrast.append(ab / bb)
            corr.append(ab / math.sqrt(aa * bb))
        row['contrast'] = [round(v, 3) for v in contrast]
        row['correlation'] = [round(v, 3) for v in corr]
        result[name] = row
    return result


def flicker(before, now, truth_before, truth_now, t, ground):
    """Change from one frame to the next that did not happen in the scene, rms
    per zone, on tone-matched pictures."""
    a, b = tone_match(before, truth_before, ground) @ LUMA, tone_match(now, truth_now, ground) @ LUMA
    wrong = (b - a) - (truth_now.astype(np.float32) - truth_before.astype(np.float32)) @ LUMA
    out = {}
    for name, lo, hi in ZONES:
        m = ground & (t[..., 1] >= lo) & (t[..., 1] < hi)
        if m.mean() >= 0.01:
            out[name] = round(float(np.sqrt(np.mean(wrong[m] ** 2))), 3)
    return out


def mean_rows(rows):
    out = {}
    for zone in {z for r in rows for z in r}:
        items = [r[zone] for r in rows if zone in r]
        out[zone] = {k: np.round(np.mean([i[k] for i in items], axis=0), 4).tolist() for k in items[0]}
    return {z[0]: out[z[0]] for z in ZONES if z[0] in out}


def label(image, text):
    """Caption strip above the picture; the picture itself is not drawn on."""
    strip = np.full((34, image.shape[1], 3), 24, np.uint8)
    cv2.putText(strip, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([strip, image])


def run_case(job):
    clip, start, air, view, args, work, names, tag = job
    count = args.frames
    if args.jobs > 1:
        import torch
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
    truth = read_clip(clip, start, count)
    times, rate, mended = truth.times, truth.rate, truth.mended
    seed = 7 + sum(map(ord, air))
    hh, ww = truth[0].shape[:2]
    part = (slice(None), slice(None))
    if view == 'zoom':
        # The middle of the frame below its centre line: no sky, little depth.
        part = (slice(int(hh * 0.45) // 2 * 2, int(hh * 0.45) // 2 * 2 + hh // 2), slice(ww // 4, ww // 4 + ww // 2))
    hazy, light, skies, A, alpha = put_behind_air(truth, air, seed, part if args.metered else None)
    case = f'{tag}_{air}' + ('' if view == 'wide' else '_' + view)
    decoded, command = through_link(hazy, work / f'{case}.mp4', rate)
    n = min(len(decoded), len(truth))
    if view == 'zoom':
        truth, decoded, light, skies = ([np.ascontiguousarray(f[part]) for f in v] for v in (truth, decoded, light, skies))
    h, w = truth[0].shape[:2]
    methods = make_methods(args.device, args.require_mps, names, args.weights)
    engine = methods.pop('_engine', None)
    picks = set(np.linspace(min(20, n - 4), n - 1, args.samples).astype(int).tolist())
    rows, timing, air_error, sheet = {m: [] for m in methods}, {m: [] for m in methods}, [], None
    rows['oracle'], last = [], {}
    for i in range(n):
        shots = {}
        for name, call in methods.items():
            stateful = name in ('clear_air', 'landscape', 'imagescout') or name.startswith('one_vision')
            if not stateful and i not in picks and i + 1 not in picks:
                continue
            t0 = time.perf_counter()
            shots[name] = call(decoded[i], times[i])
            timing[name].append(1000 * (time.perf_counter() - t0))
        previous, last = last, shots
        if i not in picks:
            continue
        shots = dict(shots)
        t = light[i].astype(np.float32)
        ground = cv2.erode((~skies[i]).astype(np.uint8), np.ones((9, 9), np.uint8), borderType=cv2.BORDER_REPLICATE) > 0
        ground[:8] = ground[-8:] = False
        ground[:, :8] = ground[:, -8:] = False
        shots['oracle'] = oracle(decoded[i], t, A)
        for name, image in shots.items():
            rows[name].append(score(image, truth[i], t, ground))
            if name in previous:
                for zone, v in flicker(previous[name], image, truth[i - 1], truth[i], t, ground).items():
                    if zone in rows[name][-1]:
                        rows[name][-1][zone]['flicker'] = v
        if engine is not None:
            est = engine.atmosphere.last
            true_veil = cv2.resize(1.0 - t[..., 1], est.veil.shape[::-1], interpolation=cv2.INTER_AREA)
            g = cv2.resize(ground.astype(np.uint8), est.veil.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            air_error.append([float(np.sqrt(np.mean((est.veil - true_veil)[g] ** 2))),
                              float(np.max(np.abs(est.airlight / A - 1.0))), est.alpha - alpha])
        if sheet is None or i == max(picks):
            order = ['decoded', 'clahe', 'dark_channel', 'imagescout', 'landscape', 'clear_air', 'one_vision', 'one_vision_net', 'one_vision_measured', 'oracle']
            cells = [label(cv2.resize(shots[k], (960, round(960 * h / w)), interpolation=cv2.INTER_AREA), k)
                     for k in order if k in shots]
            cells.append(label(cv2.resize(truth[i], (960, round(960 * h / w)), interpolation=cv2.INTER_AREA), 'truth'))
            while len(cells) % 2:
                cells.append(np.zeros_like(cells[0]))
            sheet = np.vstack([np.hstack(cells[j:j + 2]) for j in range(0, len(cells), 2)])
    cv2.imwrite(str(work / f'{case}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    spread = lambda v: {'median': round(float(np.median(v)), 1), 'p90': round(float(np.percentile(v, 90)), 1),
                        'max': round(float(np.max(v)), 1)} if v else None
    return {'clip': Path(clip).name, 'clip_sha256': sha256(clip), 'start_seconds': start, 'frames': n,
            'frames_a_second': rate, 'times_mended': mended, 'air': air, 'view': view,
            'sky_share': round(float(np.mean([k.mean() for k in skies])), 3), 'encode': command, 'scores': {m: mean_rows(r) for m, r in rows.items()},
            'milliseconds': {m: spread(v) for m, v in timing.items()},
            'veil_rms': None if not air_error else round(float(np.mean([e[0] for e in air_error])), 4),
            'airlight_error': None if not air_error else round(float(np.mean([e[1] for e in air_error])), 4),
            'exponent_error': None if not air_error else round(float(np.mean([e[2] for e in air_error])), 3)}


# Small things that move over the ground: height, width, pixels a frame, colour
# added (B, G, R), place as a share of the picture.
MOVERS = ((3, 3, 2.0, (5, 5, 5), 0.52, 0.25), (3, 4, 2.0, (-6, -6, -6), 0.58, 0.40), (4, 4, 1.5, (4, 4, 4), 0.55, 0.55),
          (6, 6, 1.0, (3, 3, 3), 0.70, 0.40), (6, 6, 1.5, (5, 5, 5), 0.36, 0.20), (8, 8, 0.5, (5, 5, 5), 0.88, 0.60),
          (10, 8, 1.0, (2, 2, 2), 0.80, 0.30), (8, 5, 1.5, (0, -9, 30), 0.40, 0.70), (6, 6, 2.0, (0, -7, 25), 0.30, 0.45))


def hover_case(spec, args, work, tag):
    """A real hover, twice through the link: as recorded, and with small moving
    objects added.  How much of each object is left in the picture, and how
    much the still ground shimmers, with and without the hover memory."""
    path, _, start = spec.partition('@')
    clean = read_clip(path, float(start or 0), 60)
    first, H, W = 24, *clean[0].shape[:2]
    place = lambda m, i: (int(m[4] * H), int(round(m[5] * W + m[2] * (i - first))))
    marked = []
    for i, frame in enumerate(clean):
        f = frame.astype(np.float32)
        for m in MOVERS if i >= first - 12 else ():
            y, x = place(m, i)
            f[y:y + m[0], x:x + m[1]] += np.array(m[3], np.float32)
        marked.append(np.clip(f + 0.5, 0, 255).astype(np.uint8))
    link = [through_link(v, work / f'hover_{tag}_{k}.mp4', clean.rate)[0] for k, v in (('plain', clean), ('marked', marked))]
    from clear_air_engine import ClearAir
    engines = {k: [ClearAir(args.device, args.require_mps) for _ in link] for k in ('steady', 'single')}
    for e in engines['single']:
        e.set_steady(False)
    left = {k: np.zeros(len(MOVERS)) for k in engines}
    shimmer, looks, last = {k: [] for k in ('decoded', *engines)}, [], {}
    for i in range(len(clean)):
        got = {k: [e.process(v[i], clean.times[i]) for e, v in zip(pair, link)] for k, pair in engines.items()}
        if i < first + 6:
            continue
        looks.append(got['steady'][0].stacked)
        for k, picture in (('decoded', link[0][i]), *((k, v[0].image) for k, v in got.items())):
            y = picture.astype(np.float32) @ LUMA
            fine = y - cv2.GaussianBlur(y, (0, 0), 4.0)
            if k in last:
                shimmer[k].append(float(np.abs(fine - last[k]).mean()))
            last[k] = fine
        for n, m in enumerate(MOVERS):
            y, x = place(m, i)
            z = (slice(y, y + m[0]), slice(x, x + m[1]))
            for k, (plain, with_it) in got.items():
                left[k][n] += ((with_it.image[z].astype(np.float32) - plain.image[z]) @ np.array(m[3], np.float32)).mean()
    share = left['steady'] / left['single']
    names = [f'{m[0]}x{m[1]} px, {m[3]} codes, {m[2]} px a frame' for m in MOVERS]
    return {'clip': Path(path).name, 'clip_sha256': sha256(path), 'start_seconds': float(start or 0), 'frames': len(clean),
            'looks': round(float(np.mean(looks)), 1), 'shimmer': {k: round(float(np.mean(v)), 3) for k, v in shimmer.items()},
            'mover_kept': dict(zip(names, np.round(share, 2).tolist()))}


def against(cases, method, other, key='psnr_as_shown', tries=10000):
    """Paired difference over all zones but the edge, with its 95 % interval
    over places: the cases of one place are not independent of each other."""
    d = {}
    for c in cases:
        a, b = c['scores'].get(method, {}), c['scores'].get(other, {})
        d.setdefault(c['clip'], []).extend(a[z][key] - b[z][key] for z in a if z in b and z != 'edge')
    total = np.array([[sum(v), len(v)] for v in d.values() if v])
    drawn = total[np.random.default_rng(0).integers(0, len(total), (tries, len(total)))].sum(1)
    low, high = np.percentile(drawn[:, 0] / drawn[:, 1], (2.5, 97.5))
    return {'mean': round(float(total[:, 0].sum() / total[:, 1].sum()), 2), 'median': round(float(np.median(sum(d.values(), []))), 2), 'low': round(float(low), 2), 'high': round(float(high), 2),
            'places': len(total), 'places_behind': int((total[:, 0] < 0).sum())}


def told(cases):
    """Prints every case, the means, and each method against the untouched picture and Clear Air."""
    for case in cases:
        print(f"\n{case['clip']} / {case['air']} / {case['view']}: veil error {case['veil_rms']}, airlight error "
              f"{case['airlight_error']}, exponent error {case['exponent_error']}")
        for m, zones in case['scores'].items():
            print(f'  {m:13s}' + '  '.join(
                f"{z}: {r['psnr_as_shown']:5.2f} dB as shown {r['psnr']:5.2f} dB {r['ssim']:.3f} dE {r['colour_error']:4.1f} "
                f"c {np.mean(r['contrast']):.2f} r {np.mean(r['correlation']):.2f}" for z, r in zones.items()))
    means = {}
    for view in list(dict.fromkeys(c['view'] for c in cases)):
        print(f'\nmean over the {view} cases')
        means[view] = {}
        for m in cases[0]['scores']:
            mean = means[view][m] = mean_rows([c['scores'][m] for c in cases if c['view'] == view])
            print(f'  {m:13s}' + '  '.join(
                f"{z}: {r['psnr_as_shown']:5.2f} dB as shown {r['psnr']:5.2f} dB {r['ssim']:.3f} dE {r['colour_error']:4.1f} "
                f"c {np.mean(r['contrast']):.2f} r {np.mean(r['correlation']):.2f}" for z, r in mean.items()))
    pairs = {}
    for m in cases[0]['scores']:
        for other in ('decoded', 'clear_air'):
            if m not in (other, 'oracle') and other in cases[0]['scores']:
                q = pairs[f'{m} minus {other}'] = against(cases, m, other)
                print(f"{m} minus {other}: {q['mean']:+.2f} dB as shown (median {q['median']:+.2f}), 95 % interval {q['low']:+.2f} to {q['high']:+.2f} "
                      f"over {q['places']} places, behind in {q['places_behind']}")
                q['colour'] = against(cases, m, other, 'colour_error_as_shown')
                both = [(c['scores'][m][z]['psnr_as_shown'], c['scores'][other][z]['psnr_as_shown'])
                        for c in cases for z in c['scores'][m] if z != 'edge' and z in c['scores'][other]]
                q['better_in'] = round(float(np.mean([x > y for x, y in both])), 3)
                print(f"    colour error {q['colour']['mean']:+.2f} (less is better), closer to the truth in {q['better_in']:.1%} of {len(both)} comparisons")
    return means, pairs


def tags(specs):
    """A file name for every FILE[@SECONDS]: the same recording from another
    second, or another file of the same name, must not overwrite the first."""
    out = {}
    for spec in specs:
        path, _, start = spec.partition('@')
        tag = Path(path).stem + (f'_{float(start):g}s' if float(start or 0) else '')
        if tag in out.values():
            tag += '_' + hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:8]
        if spec in out or tag in out.values():
            raise SystemExit(f'{spec} is asked for twice')
        out[spec] = tag
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--clear', action='append', default=[], metavar='FILE[@SECONDS]',
                   help='clear drone footage')
    p.add_argument('--hover', action='append', default=[], metavar='FILE[@SECONDS]',
                   help='real hover footage for the shimmer and small-mover check')
    p.add_argument('--air', default=','.join(ATMOSPHERES))
    p.add_argument('--view', default='wide,zoom', help='wide: whole frame; zoom: its lower middle, without sky')
    p.add_argument('--frames', type=int, default=90)
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--metered', action='store_true', help='let an automatic exposure answer the added haze')
    p.add_argument('--methods', default='decoded,clahe,dark_channel,imagescout,landscape,clear_air')
    p.add_argument('--jobs', type=int, default=1, help='cases run side by side (CPU only)')
    p.add_argument('--device', default='auto')
    p.add_argument('--require-mps', action='store_true')
    p.add_argument('--weights', help='folder with the nets of One Vision')
    p.add_argument('--output-dir')
    p.add_argument('--read', nargs='*', help='only put the scores.json of several runs together')
    args = p.parse_args(argv)
    if args.read:
        told([c for f in args.read for c in json.loads(Path(f).read_text())['cases']])
        return 0
    if not (args.clear and args.output_dir):
        p.error('--clear and --output-dir are needed')
    called, hovering = tags(args.clear), tags(args.hover)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    names = args.methods.split(',')
    jobs = []
    for spec in args.clear:
        parts = spec.split('@')
        for air in args.air.split(','):
            for view in args.view.split(','):
                jobs.append((parts[0], float(parts[1]) if len(parts) > 1 else 0.0, air, view, args, out, names, called[spec]))
    if args.jobs > 1:
        with multiprocessing.get_context('spawn').Pool(args.jobs) as pool:
            cases = pool.map(run_case, jobs, chunksize=1)
    else:
        cases = [run_case(j) for j in jobs]
    means, pairs = told(cases)
    hovers = [hover_case(v, args, out, hovering[v]) for v in args.hover]
    for r in hovers:
        print(f"\nhover {r['clip']}@{r['start_seconds']:.0f}: {r['looks']} frames agree, shimmer " +
              ', '.join(f'{k} {v}' for k, v in r['shimmer'].items()))
        for name, v in r['mover_kept'].items():
            print(f'  kept {v:5.2f}  {name}')
    code = ['clear_air_atmosphere.py', 'clear_air_engine.py', 'clear_air_memory.py', 'clear_air_ops.py', 'clear_air_validation.py']
    if any(n.startswith('one_vision') for n in names):
        from one_vision_engine import WEIGHTS
        code += [f'one_vision_{k}.py' for k in ('air', 'align', 'engine', 'ops', 'run', 'watch')]
        nets = {q.name: sha256(q) for q in sorted(Path(args.weights or WEIGHTS).glob('*.pt'))}
    else:
        nets = {}
    report = {'command': ' '.join([Path(sys.argv[0]).name, *(argv or sys.argv[1:])]), 'machine': platform.platform(),
              'python': platform.python_version(), 'paired': pairs, 'opencv': cv2.__version__, 'device': args.device,
              'atmospheres': {k: ATMOSPHERES[k] for k in args.air.split(',')},
              'code_sha256': {c: sha256(ROOT / c) for c in code}, 'weights_sha256': nets, 'means': means, 'cases': cases, 'hovers': hovers}
    (out / 'scores.json').write_text(json.dumps(report, indent=1))
    print('\nwrote', out / 'scores.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
