"""Train the super zoom on the clips of ``make_zoom.py``."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from make_zoom import H, LAGS, W                    # noqa: E402
from one_vision_zoom import ZoomNet, make, merge    # noqa: E402

HALF = np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1]])      # pixel of the live picture -> of the sharp one


class Clips:
    def __init__(self, folder, seed):
        d = Path(folder)
        self.seen, self.true = (np.load(d / f'{n}.npy', mmap_mode='r') for n in ('seen', 'true'))
        self.mats, self.rng = np.load(d / 'mats.npy'), np.random.default_rng(seed)

    def batch(self, b, size):
        """Pieces of ``size`` pixels of the double grid."""
        r, n = self.rng, len(LAGS)
        stack, phase = torch.empty(b, n, size, size), torch.empty(b, 2 * n, size // 2, size // 2)
        truth = torch.empty(b, 1, size, size)
        for i, c in enumerate(np.sort(r.integers(0, len(self.seen), b))):
            m = int(r.integers(2))
            x, y = int(r.integers(0, (W - size) // 2 + 1)) * 2, int(r.integers(0, (H - size) // 2 + 1)) * 2
            Y = torch.from_numpy(self.seen[c, m * n:m * n + n].copy()).float()[:, None] / 255
            gy, gx = np.mgrid[y:y + size, x:x + size].astype(np.float64)
            slip = math.exp(r.uniform(math.log(0.01), math.log(0.2)))
            grids = []
            for k in range(n):
                P = np.linalg.inv(HALF) @ np.linalg.inv(self.mats[c, m * n + k]) @ self.mats[c, m * n]
                z = P[2, 0] * gx + P[2, 1] * gy + P[2, 2]
                off = np.zeros(2) if k == 0 else r.normal(0, slip, 2)
                sx = (P[0, 0] * gx + P[0, 1] * gy + P[0, 2]) / z + off[0]
                sy = (P[1, 0] * gx + P[1, 1] * gy + P[1, 2]) / z + off[1]
                grids.append(np.stack([(2 * sx + 1) / (W // 2) - 1, (2 * sy + 1) / (H // 2) - 1], -1))
                # Where the live picture's own pixels lie, seen from every second pixel of the grid.
                phase[i, 2 * k] = torch.from_numpy(np.sin(2 * np.pi * sx[::2, ::2])).float()
                phase[i, 2 * k + 1] = torch.from_numpy(np.sin(2 * np.pi * sy[::2, ::2])).float()
            g = torch.from_numpy(np.stack(grids)).float()
            ok = (g.abs().amax(-1) <= 1).float()
            v = F.grid_sample(Y, g, mode='bicubic', padding_mode='border', align_corners=False)[:, 0].clamp(0, 1)
            stack[i] = v * ok + v[:1] * (1 - ok)
            truth[i, 0] = torch.from_numpy(self.true[c, m, y:y + size, x:x + size].copy()).float() / 255
        return stack, phase, truth


def losses(net, data):
    stack, phase, truth = data
    with torch.autocast('cpu', torch.bfloat16):
        share, taps = net(stack.to(memory_format=torch.channels_last), phase.to(memory_format=torch.channels_last))
    share, taps = share.float(), taps.float()
    flat = merge(stack, share)
    out = make(stack, share, taps)
    e = lambda x: torch.sqrt((x - truth) ** 2 + 1e-6).mean()
    dx, dy = lambda v: v[..., 1:] - v[..., :-1], lambda v: v[..., 1:, :] - v[..., :-1, :]
    edge = (dx(out) - dx(truth)).abs().mean() + (dy(out) - dy(truth)).abs().mean()
    db = lambda x: (-10 * torch.log10((x.clamp(0, 1) - truth).square().mean((1, 2, 3)) + 1e-9)).mean().item()
    return e(out) + 0.25 * e(flat) + 0.3 * edge, {'one frame': db(stack[:, :1]), 'plain mean': db(stack.mean(1, keepdim=True)),
                                                  'chosen mean': db(flat), 'zoom': db(out)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True)
    p.add_argument('--held', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--hours', type=float, default=1.0)
    p.add_argument('--batch', type=int, default=12)
    p.add_argument('--size', type=int, default=160)
    p.add_argument('--rate', type=float, default=1e-3)
    p.add_argument('--start')
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(3)
    train, held = Clips(a.train, 1), Clips(a.held, 2)
    fixed = [held.batch(12, a.size) for _ in range(16)]
    net = ZoomNet().to(memory_format=torch.channels_last)
    if a.start:
        net.load_state_dict(torch.load(a.start, weights_only=True)['net'])
    print('numbers in the net', sum(q.numel() for q in net.parameters()), 'clips', len(train.seen), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=1e-5)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    start, step, best, run = time.time(), 0, 1e9, {}
    while (share := (time.time() - start) / (3600 * a.hours)) < 1:
        for q in opt.param_groups:
            q['lr'] = a.rate * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * share)))
        net.train()
        loss, part = losses(net, train.batch(a.batch, a.size))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            k = min(0.998, (step + 1) / (step + 10))
            for n, v in net.state_dict().items():
                average[n] = average[n] * k + v * (1 - k) if v.is_floating_point() else v.clone()
        for n, v in part.items():
            run[n] = run.get(n, v) * 0.98 + 0.02 * v
        step += 1
        if step % 200 == 0:
            now = {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(average)
            net.eval()
            with torch.no_grad():
                rows = [losses(net, f) for f in fixed]
            total = float(np.mean([float(r[0]) for r in rows]))
            print(json.dumps({'step': step, 'minutes': round((time.time() - start) / 60, 1), 'train': {n: round(v, 2) for n, v in run.items()},
                              'held': {n: round(float(np.mean([r[1][n] for r in rows])), 2) for n in rows[0][1]}, 'loss': round(total, 5)}), flush=True)
            if total < best:
                best = total
                torch.save({'net': net.state_dict(), 'step': step}, a.out)
            net.load_state_dict(now)


if __name__ == '__main__':
    main()
