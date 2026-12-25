"""Train the super zoom on the clips of ``make_zoom.py``."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from fit import fit, halves, moved, options         # noqa: E402
from make_zoom import H, LAGS, W                    # noqa: E402
from one_vision_zoom import ZoomNet, agree, make, merge     # noqa: E402

HALF = np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1]])      # pixel of the live picture -> of the sharp one


class Clips:
    def __init__(self, folder, seed):
        d = Path(folder)
        self.seen, self.true = (np.load(d / f'{n}.npy', mmap_mode='r') for n in ('seen', 'true'))
        self.mats, self.rng = np.load(d / 'mats.npy'), np.random.default_rng(seed)

    def batch(self, b, size):
        """Pieces of ``size`` pixels of the double grid."""
        r, n = self.rng, len(LAGS)
        stack, phase = torch.empty(b, n, size, size), torch.empty(b, 4 * n, size // 2, size // 2)
        truth = torch.empty(b, 1, size, size)
        for i, c in enumerate(np.sort(r.integers(0, len(self.seen), b))):
            m = int(r.integers(2))
            x, y = int(r.integers(0, (W - size) // 2 + 1)) * 2, int(r.integers(0, (H - size) // 2 + 1)) * 2
            Y = torch.from_numpy(self.seen[c, m * n:m * n + n].copy()).float()[:, None] / 255
            gy, gx = np.mgrid[y:y + size, x:x + size].astype(np.float64)
            slip = math.exp(r.uniform(math.log(0.01), math.log(0.2)))
            # What moves by itself is never laid exactly, and the worse the older the picture.
            drift = r.normal(0, 0.12, 2) if r.random() < 0.15 else np.zeros(2)
            grids = []
            for k in range(n):
                P = np.linalg.inv(HALF) @ np.linalg.inv(self.mats[c, m * n + k]) @ self.mats[c, m * n]
                z = P[2, 0] * gx + P[2, 1] * gy + P[2, 2]
                off = np.zeros(2) if k == 0 else r.normal(0, slip, 2) + drift * LAGS[k]
                sx = (P[0, 0] * gx + P[0, 1] * gy + P[0, 2]) / z + off[0]
                sy = (P[1, 0] * gx + P[1, 1] * gy + P[1, 2]) / z + off[1]
                grids.append(np.stack([(2 * sx + 1) / (W // 2) - 1, (2 * sy + 1) / (H // 2) - 1], -1))
                # Where the live picture's own pixels lie, seen from every second pixel of the grid.
                for j, (wave, at) in enumerate(((np.sin, sx), (np.sin, sy), (np.cos, sx), (np.cos, sy))):
                    phase[i, 4 * k + j] = torch.from_numpy(wave(2 * np.pi * at[::2, ::2])).float()
            g = torch.from_numpy(np.stack(grids)).float()
            ok = (g.abs().amax(-1) <= 1).float()
            v = F.grid_sample(Y, g, mode='bicubic', padding_mode='border', align_corners=False)[:, 0].clamp(0, 1)
            stack[i] = v * ok + v[:1] * (1 - ok)
            truth[i, 0] = torch.from_numpy(self.true[c, m, y:y + size, x:x + size].copy()).float() / 255
        return stack, phase, truth


def losses(net, data):
    stack, phase, truth = data
    with halves(stack.device.type):
        share, taps = net(stack.to(memory_format=torch.channels_last), phase.to(memory_format=torch.channels_last))
    share, taps = agree(stack, share.float()), taps.float()     # as in the app
    flat = merge(stack, share)
    out = make(stack, share, taps)
    e = lambda x: torch.sqrt((x - truth) ** 2 + 1e-6).mean()
    dx, dy = lambda v: v[..., 1:] - v[..., :-1], lambda v: v[..., 1:, :] - v[..., :-1, :]
    edge = (dx(out) - dx(truth)).abs().mean() + (dy(out) - dy(truth)).abs().mean()
    db = lambda x: (-10 * torch.log10((x.clamp(0, 1) - truth).square().mean((1, 2, 3)) + 1e-9)).mean().detach()
    return e(out) + 0.25 * e(flat) + 0.3 * edge, {'one frame': db(stack[:, :1]), 'plain mean': db(stack.mean(1, keepdim=True)),
                                                  'chosen mean': db(flat), 'zoom': db(out)}


def source(a, seed):
    return Clips(a.train, seed), a.batch, a.size


def main():
    p = options(1e-3, 12)
    p.add_argument('--size', type=int, default=160)
    a = p.parse_args()

    def score(net):
        held = Clips(a.held, 2)                             # the same pieces every time
        with torch.no_grad():
            rows = [losses(net, moved(held.batch(12, a.size), a.device)) for _ in range(24)]
        return float(np.mean([float(r[0]) for r in rows])), {n: round(float(np.mean([float(r[1][n]) for r in rows])), 3) for n in rows[0][1]}
    fit(ZoomNet(), source, lambda net, d, step: losses(net, d), score, a, 1e-5, 1.0)


if __name__ == '__main__':
    main()
