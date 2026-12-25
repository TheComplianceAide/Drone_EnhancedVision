"""How well the haze part does while the camera moves, on pictures held back
from the training.  For choosing settings; the clips of the final score are not
touched.

A held-back photo is the land.  Haze lies over it by the same law as in
``clear_air_validation.py`` and stays where it is, while the camera turns up
into the thick of it, sideways or in, with an automatic exposure that follows a
little late, through the video link.  ``--variants`` names settings to compare
on the same decoded frames: ``now;quick:settle=0.35;more:deeper=1.2``.
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import clear_air_validation as V        # noqa: E402

H, W, FRAMES = 540, 960, 72
LOOK = (2, 8, 16, 24, 32, 40, 48, 56, 64, 71)     # frames that are scored
WAYS = ('tilt', 'pan', 'in', 'still')


def place(way, s, h, w):
    """The part of the land in the picture after the share ``s`` of the way: x, y, scale."""
    s = 0.5 - 0.5 * math.cos(math.pi * s)
    x, y = (w - W) / 2, h - H
    if way == 'tilt':
        y *= 1.0 - s
    elif way == 'pan':
        x, y = 2 * x * s, y * 0.5
    elif way == 'in':
        k = 1.0 - 0.45 * s
        return (w - W * k) / 2, (h - H * k) / 2, k
    else:
        x, y = x + 6 * s, y * 0.5 + 3 * s
    return x, y, 1.0


def scene(photo, air, way, seed):
    """Hazy and clear frames, light let through and ground, all in the camera's view."""
    x = cv2.imread(photo)
    k = max(1500 / x.shape[1], 900 / x.shape[0])
    land = cv2.resize(x, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)[:1200, :1800]
    A, alpha, bottom, top, patch, noise, shape = V.ATMOSPHERES[air]
    h, w = land.shape[:2]
    sky = V.sky_of(land)
    line = min(int(np.median(np.where(sky.max(0) > 0.5, h - np.argmax(sky[::-1] > 0.5, axis=0), 0))) if sky.any() else 0, h // 2)
    tau = V.depth_map(h - line, w, bottom, top, patch, seed, shape)
    tau = np.concatenate([np.repeat(tau[:1], line, axis=0), tau]) if line else tau
    tau = tau * (1 - sky) + max(V.SKY_DEPTH, top) * sky
    gamma = ((V.WAVELENGTH_BGR[1] / V.WAVELENGTH_BGR) ** alpha).astype(np.float32)
    light = V.decode_transfer(np.arange(256) / 255.0)[land].astype(np.float32)
    rng, A = np.random.default_rng(seed + 1), np.array(A, np.float32)
    hazy, clear, through, ground, meter = [], [], [], [], None
    for i in range(FRAMES):
        x0, y0, z = place(way, min(max(i - 4, 0) / (FRAMES - 12), 1.0), h, w)
        M = np.array([[z, 0, x0 + 0.5 * z - 0.5], [0, z, y0 + 0.5 * z - 0.5]])
        see = lambda p: cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        J, t, s = see(light), np.exp(-see(tau)[..., None] * gamma), see(sky)
        seen = J * t + A * (1 - t)
        want = math.log(float(J[..., 1].mean()) / float(seen[..., 1].mean()))
        meter = want if meter is None else meter + 0.15 * (want - meter)      # a fifth of a second late
        f = V.encode_transfer(seen * math.exp(meter)) * 255.0 + rng.normal(0, noise, seen.shape).astype(np.float32)
        hazy.append(np.clip(f + 0.5, 0, 255).astype(np.uint8))
        clear.append(np.clip(V.encode_transfer(J) * 255.0 + 0.5, 0, 255).astype(np.uint8))
        through.append(t.astype(np.float32))
        ground.append(s < 0.01)
    return hazy, clear, through, ground


def settings(text):
    """``name:key=value,...;name;...`` -> {name: {key: value}}"""
    out = {}
    for part in text.split(';'):
        name, _, rest = part.partition(':')
        out[name] = {k: float(v) for k, v in (q.split('=') for q in rest.split(',') if q)}
    return out


def engine(kind, weights):
    import one_vision_engine as E
    if kind.get('clear_air'):
        from clear_air_engine import ClearAir
        return ClearAir('cpu')
    e = E.OneVision('cpu', folder=weights, look='clear', detect=False)
    a = e.clear.atmosphere
    a.settle = a.pace = kind.get('settle', a.settle)
    a.veil_settle = kind.get('veil_settle', a.veil_settle)
    a.cap = bool(kind.get('cap', a.cap))
    e.deeper = kind.get('deeper', E.DEEPER)
    return e


def case(job):
    photo, air, way, seed, variants, weights = job
    import torch
    import one_vision_engine as E
    import one_vision_run as R
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    R.Net._time = lambda self, run, example: (0.0, [])       # no choice of processor here
    hazy, clear, through, ground = scene(photo, air, way, seed)
    with tempfile.TemporaryDirectory() as d:
        seen, _ = V.through_link(hazy, Path(d) / 'link.mp4')
    del hazy
    out = {}
    for name, kind in [('untouched', None), *variants.items()]:
        e = None if kind is None else engine(kind, weights)
        rows, bright, last = [], [], None
        for i, f in enumerate(seen):
            if e is not None:
                E.DEEPER = getattr(e, 'deeper', E.DEEPER)
            got = f if e is None else e.process(f, i / 30.0).image
            # The step of the whole picture's brightness that the clear scene does not make.
            level = float(got[..., 1].mean()) - float(clear[i][..., 1].mean())
            if last is not None and i > 4:
                bright.append(abs(level - last))
            last = level
            if i in LOOK:
                g = cv2.erode(ground[i].astype(np.uint8), np.ones((9, 9), np.uint8), borderType=cv2.BORDER_REPLICATE) > 0
                g[:8] = g[-8:] = False
                g[:, :8] = g[:, -8:] = False
                s = {z: r for z, r in V.score(got, clear[i], through[i], g).items() if z != 'edge'}
                rows.append(None if not s else [round(float(np.mean([r[k] for r in s.values()])), 3)
                                                for k in ('psnr_as_shown', 'colour_error_as_shown', 'psnr')])
        if e is not None:
            e.close()
        out[name] = {'at': rows, 'step': [round(float(np.median(bright)), 3), round(float(np.max(bright)), 3)]}
    return f'{Path(photo).stem}/{air}/{way}', out


def table(rows, names=None):
    """Prints the means; ``rows``: case -> variant -> what ``case`` returns."""
    names = names or list(next(iter(rows.values())))
    first = [n for n in names if n != 'untouched'][0]
    good = lambda r: np.array([q for q in r['at'] if q is not None], float).reshape(-1, 3)
    groups = {'all': rows} | {k: {c: r for c, r in rows.items() if k in c.split('/')} for k in (*V.ATMOSPHERES, *WAYS)}
    for g, some in groups.items():
        if not some:
            continue
        print(f'{g} ({len(some)} scenes)')
        for n in names:
            v = np.array([good(r[n]).mean(0) for r in some.values() if len(good(r[n]))])
            d = np.array([good(r[n])[:, 0].mean() - good(r[first])[:, 0].mean() for r in some.values() if len(good(r[n]))])
            e = 1.96 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
            step = np.array([r[n]['step'] for r in some.values()])
            print(f'  {n:14} {v[:, 0].mean():6.2f} dB as shown ({d.mean():+.2f} +- {e:.2f} against {first}, better in {(d > 0).mean():4.0%})  '
                  f'colour {v[:, 1].mean():5.2f}  best curve {v[:, 2].mean():6.2f} dB  step median {step[:, 0].mean():.2f} largest {step[:, 1].mean():.2f}')
    print('along the way, dB as shown at frames', *LOOK)
    for n in names:
        at = np.array([[np.nan if q is None else q[0] for q in r[n]['at']] for r in rows.values()], float)
        print(f'  {n:14}', *np.nanmean(at, 0).round(2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pictures', help='text file with pictures held back from the training')
    p.add_argument('--weights')
    p.add_argument('--variants', default='now')
    p.add_argument('--air', default='light,heavy,dim,smoke')
    p.add_argument('--ways', default=','.join(WAYS))
    p.add_argument('--count', type=int, default=24, help='photos')
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--part', default='0/1', help='k/n: every n-th scene, from the k-th')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--out', required=True)
    p.add_argument('--read', nargs='*', help='only print the table of these result files')
    a = p.parse_args()
    if a.read:
        rows = {}
        for f in a.read:
            rows |= json.loads(Path(f).read_text())
        table(rows)
        return
    names = Path(a.pictures).read_text().split()
    large = [f for f in names if '/photos/' in f and (lambda s: s[1] >= 1000 and s[0] >= 640)(cv2.imread(f).shape)]
    chosen = large[a.first::max(1, len(large) // a.count)][:a.count]
    k, n = map(int, a.part.split('/'))
    # Every photo in every kind of air, each time on another way.
    airs, ways = a.air.split(','), a.ways.split(',')
    jobs = [(f, air, ways[(i + j) % len(ways)], 1000 + 10 * i + j, settings(a.variants), a.weights) for i, f in enumerate(chosen) for j, air in enumerate(airs)][k::n]
    rows, out = {}, Path(a.out)
    with mp.get_context('spawn').Pool(a.jobs, maxtasksperchild=2) as pool:
        for name, row in pool.imap_unordered(case, jobs):
            rows[name] = row
            out.write_text(json.dumps(rows))
            print(len(rows), 'of', len(jobs), name, flush=True)
    table(rows)


if __name__ == '__main__':
    main()
