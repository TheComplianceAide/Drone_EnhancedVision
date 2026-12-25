"""Measure the evidence law that Clear Air's noise control rests on.

Clear drone footage, with and without a computed atmosphere, goes through
H.264 at the link rate.  For every size band the decoded detail is compared
with the detail that went in, sorted by its local energy ``E``.  The share of
the decoded detail that is real,

    w(E) = <true * decoded> / <decoded * decoded>,

follows ``E / (E + N)``.  This script fits ``N`` per band and clip, prints it
beside the floors the renderer uses, and reports how far the measured share
departs from the renderer's law.

    .venv/bin/python clear_air_evidence.py --clear flight.mp4 --output-dir <new directory>
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import clear_air_engine as E
from clear_air_ops import TorchOps, box, padded, up
from clear_air_validation import ROOT, put_behind_air, read_clip, sha256, tags, through_link

EDGES = np.geomspace(0.004, 1000.0, 45)
MIDDLE = np.sqrt(EDGES[1:] * EDGES[:-1])


OPS = TorchOps(torch.device('cpu'))
BANDS = 4


def split_bands(frame):
    """The renderer's own bands: brightness at four sizes, colour at three
    (the link sends colour at half size, so it has no finest band)."""
    h, w = frame.shape[:2]
    H, W = padded(h, w)
    y, c = OPS.split(cv2.copyMakeBorder(frame, 0, H - h, 0, W - w, cv2.BORDER_REPLICATE))
    half = OPS.down(y)
    z1 = torch.cat([half, c], 1)
    z2 = OPS.down(z1)
    z3 = OPS.down(z2)
    z4 = OPS.down(z3)
    return [y - up(half, y), z1 - up(z2, z1), z2 - up(z3, z2), z3 - up(z4, z3)]


def tally(truth, decoded):
    """Sums of true*decoded and decoded*decoded by local energy: [plane][band][bin]."""
    a, b = split_bands(truth), split_bands(decoded)
    out = np.zeros((2, BANDS, len(MIDDLE), 3))
    for k in range(BANDS):
        energy = box(F.avg_pool2d(b[k] * b[k], 2), 1).repeat_interleave(2, -1).repeat_interleave(2, -2)
        for plane, chans in enumerate(((0,), (1, 2)) if k else ((0,),)):
            e = energy[:, list(chans)].mean(1)[0].numpy()
            where = np.clip(np.digitize(e, EDGES) - 1, 0, len(MIDDLE) - 1).ravel()
            for c in chans:
                x, y = a[k][0, c].numpy().ravel(), b[k][0, c].numpy().ravel()
                for j, v in enumerate((x * y, y * y, np.ones_like(x))):
                    out[plane, k, :, j] += np.bincount(where, v, minlength=len(MIDDLE))
    return out


def fit_floor(cells):
    """Least-squares floor of ``E/(E+N)``, each energy bin weighted by the root of its count."""
    share, n = cells[:, 0] / np.maximum(cells[:, 1], 1e-9), cells[:, 2]
    use = n > 400
    if use.sum() < 4:
        return None, None
    grid = np.geomspace(1e-3, 60.0, 400)
    law = MIDDLE[use] / (MIDDLE[use] + grid[:, None])
    loss = (np.sqrt(n[use]) * (law - share[use]) ** 2).sum(1)
    best = float(grid[loss.argmin()])
    return best, float(np.sqrt(loss.min() / np.sqrt(n[use]).sum()))


def departure(cells, floor):
    share, n = cells[:, 0] / np.maximum(cells[:, 1], 1e-9), cells[:, 2]
    use = n > 400
    weight = np.sqrt(n[use])
    return float(np.sqrt((weight * (share[use] - MIDDLE[use] / (MIDDLE[use] + floor)) ** 2).sum() / weight.sum()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--clear', action='append', required=True, metavar='FILE[@SECONDS]')
    p.add_argument('--air', default='none,light,heavy')
    p.add_argument('--frames', type=int, default=96)
    p.add_argument('--every', type=int, default=9, help='score every Nth frame after the first second')
    p.add_argument('--output-dir', required=True)
    args = p.parse_args(argv)
    called = tags(args.clear)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    results, pooled, clips = {}, 0, []
    for spec in args.clear:
        name, _, start = spec.partition('@')
        clean = read_clip(name, float(start or 0), args.frames)
        clips.append({'clip': Path(name).name, 'sha256': sha256(name), 'start_seconds': float(start or 0)})
        for air in args.air.split(','):
            sent = clean if air == 'none' else put_behind_air(clean, air, 7 + sum(map(ord, air)))[0]
            got, _ = through_link(sent, out / f'{called[spec]}_{air}.mp4', clean.rate)
            total = 0
            for i in range(30, min(len(sent), len(got)), args.every):
                total = total + tally(sent[i], got[i])
            results[f'{called[spec]}_{air}'] = total
            pooled = pooled + total
    report = {'machine': platform.platform(), 'opencv': cv2.__version__, 'clips': clips, 'bands': {},
              'code_sha256': {f: sha256(ROOT / f) for f in ('clear_air_evidence.py', 'clear_air_engine.py', 'clear_air_ops.py')}}
    for plane, (label, used) in enumerate((('luma', E.FLOOR_LUMA), ('chroma', E.FLOOR_CHROMA))):
        for k in range(plane, BANDS):
            floor, _ = fit_floor(pooled[plane, k])
            each = {n: None if fit_floor(r[plane, k])[0] is None else round(fit_floor(r[plane, k])[0], 4)
                    for n, r in results.items()}
            row = {'fitted_floor': None if floor is None else round(floor, 4), 'floor_in_use': used[k],
                   'law_rms_error': round(departure(pooled[plane, k], used[k]), 4), 'per_clip': each}
            report['bands'][f'{label}_{k}'] = row
            print(f'{label} band {k}: in use {used[k]:.3f}, fitted {row["fitted_floor"]}, share error of the law '
                  f'{row["law_rms_error"]:.3f}, per clip ' + ' '.join(f'{v}' for v in each.values()), flush=True)
    (out / 'evidence.json').write_text(json.dumps(report, indent=1) + '\n')
    print('wrote', out / 'evidence.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
