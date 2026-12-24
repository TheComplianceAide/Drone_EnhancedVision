"""Train the watch net on the clips of ``make_clips.py``."""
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
from make_clips import H, LAGS, W                   # noqa: E402
from one_vision_watch import CELL, WatchNet, blend, pack    # noqa: E402


class Clips:
    def __init__(self, folder, seed):
        d = Path(folder)
        self.seen, self.true = (np.load(d / f'{n}.npy', mmap_mode='r') for n in ('seen', 'true'))
        self.movers, self.mats = np.load(d / 'movers.npy'), np.load(d / 'mats.npy')
        self.rng = np.random.default_rng(seed)

    def batch(self, b, size):
        r, n = self.rng, len(LAGS)
        luma = torch.empty(b, n, size, size)
        colour = torch.empty(b, 6, size // 2, size // 2)
        clean = torch.empty(b, 1, size, size)
        inside = torch.empty(b, n, size, size)
        movers = np.full((b, self.movers.shape[2], 5), np.nan, np.float32)
        order = np.sort(r.integers(0, len(self.seen), b))
        for i, c in enumerate(order):
            m = int(r.integers(2))
            f = m * n
            q = self.movers[c, f]
            at = [k for k in range(len(q)) if np.isfinite(q[k, 0]) and 0 <= q[k, 0] < W and 0 <= q[k, 1] < H]
            if at and r.random() < 0.7:             # most pieces have something in them
                k = at[int(r.integers(len(at)))]
                x, y = q[k, 0] - r.uniform(16, size - 16), q[k, 1] - r.uniform(16, size - 16)
            else:
                x, y = r.uniform(0, W - size), r.uniform(0, H - size)
            x, y = int(np.clip(x, 0, W - size)) // 4 * 4, int(np.clip(y, 0, H - size)) // 4 * 4
            yuv = self.seen[c, f:f + n]
            Y, U, V = (yuv[:, :H].reshape(n, 1, H, W), yuv[:, H:H + H // 4].reshape(n, 1, H // 2, W // 2),
                       yuv[:, H + H // 4:].reshape(n, 1, H // 2, W // 2))
            Y, U, V = (torch.from_numpy(v.copy()).float() / 255.0 for v in (Y, U, V))
            # Where a pixel of the picture now lies in each earlier one; the
            # measured camera motion is never exact.
            grids, half = [], []
            gy, gx = np.mgrid[y:y + size, x:x + size].astype(np.float64)
            hy, hx = np.mgrid[y // 2:(y + size) // 2, x // 2:(x + size) // 2].astype(np.float64) * 2 + 0.5
            slip = math.exp(r.uniform(math.log(0.03), math.log(0.5)))
            for k in range(n):
                P = np.linalg.inv(self.mats[c, f + k]) @ self.mats[c, f]
                off = np.zeros(2) if k == 0 else r.normal(0, slip, 2)
                lean = np.zeros((2, 2)) if k == 0 else r.normal(0, 0.6 * slip / W, (2, 2))
                for px, py, out in ((gx, gy, grids), (hx, hy, half)):
                    z = P[2, 0] * px + P[2, 1] * py + P[2, 2]
                    sx = (P[0, 0] * px + P[0, 1] * py + P[0, 2]) / z + off[0] + lean[0, 0] * (px - W / 2) + lean[0, 1] * (py - H / 2)
                    sy = (P[1, 0] * px + P[1, 1] * py + P[1, 2]) / z + off[1] + lean[1, 0] * (px - W / 2) + lean[1, 1] * (py - H / 2)
                    out.append(np.stack([(2 * sx + 1) / W - 1, (2 * sy + 1) / H - 1], -1))
            g = torch.from_numpy(np.stack(grids)).float()
            o = torch.from_numpy(np.stack(half)).float()
            ok = (g.abs().amax(-1) <= 1).float()
            v = F.grid_sample(Y, g, mode='bicubic', padding_mode='border', align_corners=False)[:, 0].clamp(0, 1)
            luma[i] = v * ok + v[:1] * (1 - ok)
            inside[i] = ok
            near = (o.abs().amax(-1) <= 1).float()
            uv = [F.grid_sample(p, o, mode='bilinear', padding_mode='border', align_corners=False)[:, 0] - 0.5 for p in (U, V)]
            uv = [p * near + p[:1] * (1 - near) for p in uv]
            colour[i] = torch.stack([uv[0][0], uv[1][0], uv[0][2] - uv[0][0], uv[1][2] - uv[1][0], uv[0][4] - uv[0][0], uv[1][4] - uv[1][0]])
            clean[i, 0] = torch.from_numpy(self.true[c, m, y:y + size, x:x + size].copy()).float() / 255.0
            t = q.copy()
            t[:, 0] -= x
            t[:, 1] -= y
            if r.random() < 0.5:
                luma[i], colour[i], clean[i], inside[i] = (v.flip(-1) for v in (luma[i], colour[i], clean[i], inside[i]))
                t[:, 0], t[:, 2] = size - 1 - t[:, 0], -t[:, 2]
            if r.random() < 0.5:
                luma[i], colour[i], clean[i], inside[i] = (v.transpose(-1, -2).clone() for v in (luma[i], colour[i], clean[i], inside[i]))
                t = t[:, [1, 0, 3, 2, 4]]
            movers[i] = t
        return luma, colour, clean, inside, movers


def target(movers, luma, clean, size):
    """Per cell: a peak on every mover, where to be exact, and what to leave out."""
    b, n = len(movers), size // CELL
    heat = np.zeros((b, 1, n, n), np.float32)
    value, there = np.zeros((b, 5, n, n), np.float32), np.zeros((b, 1, n, n), np.float32)
    skip = np.zeros((b, 1, n, n), np.float32)
    cy, cx = np.mgrid[:n, :n]
    for i in range(b):
        for x, y, vx, vy, s in movers[i]:
            if not np.isfinite(x) or not (-8 < x < size + 8 and -8 < y < size + 8):
                continue
            px, py = (x + 0.5) / CELL - 0.5, (y + 0.5) / CELL - 0.5
            spread = max(0.8, 0.14 * s / CELL + 0.6)
            g = np.exp(-((cx - px) ** 2 + (cy - py) ** 2) / (2 * spread ** 2))
            ix, iy = int(round(px)), int(round(py))
            # Things that cannot be told from the ground, or that hardly
            # creep, are neither asked for nor held against the net.
            r = int(max(2, s / 2 + 1))
            xa, xb, ya, yb = max(0, int(x) - r), min(size, int(x) + r + 1), max(0, int(y) - r), min(size, int(y) + r + 1)
            faint = xb > xa and yb > ya and float(clean[i, 0, ya:yb, xa:xb].std()) < 0.8 / 255
            if faint or math.hypot(vx, vy) < 0.18 or not (0 <= ix < n and 0 <= iy < n):
                skip[i, 0] = np.maximum(skip[i, 0], (g > 0.02))
                continue
            g[iy, ix] = 1.0
            heat[i, 0] = np.maximum(heat[i, 0], g)
            for yy in range(max(0, iy - 1), min(n, iy + 2)):
                for xx in range(max(0, ix - 1), min(n, ix + 2)):
                    if there[i, 0, yy, xx] < g[yy, xx]:
                        value[i, :, yy, xx] = px - xx, py - yy, vx, vy, math.log(max(s, 2.0) / 8.0)
                        there[i, 0, yy, xx] = g[yy, xx]
            # A large thing's own body is no false cue.
            body = (np.hypot((cx - px), (cy - py)) * CELL < 0.6 * s + 3) & (g < 0.3)
            skip[i, 0] = np.maximum(skip[i, 0], body)
    return tuple(torch.from_numpy(v) for v in (heat, value, there, skip))


def losses(net, data, size):
    luma, colour, clean, inside, movers = data
    x = pack(luma, colour)
    with torch.autocast('cpu', torch.bfloat16):
        cue, share = net(x.to(memory_format=torch.channels_last))
    cue, share = cue.float(), share.float()
    heat, value, there, skip = target(movers, luma, clean, size)
    p = torch.sigmoid(cue[:, :1]).clamp(1e-5, 1 - 1e-5)
    peak = (heat > 0.999).float()
    plus = -((1 - p) ** 2 * torch.log(p) * peak)
    minus = -((1 - heat) ** 4 * p ** 2 * torch.log(1 - p) * (1 - peak) * (1 - skip))
    count = peak.sum().clamp_min(1.0)
    find = (plus.sum() + minus.sum()) / count
    on = (there > 0.3).float()
    e = F.smooth_l1_loss(cue[:, 1:] * torch.tensor([1, 1, 1, 1, 1.0]).view(1, 5, 1, 1), value, reduction='none', beta=0.2)
    where = (e[:, :2] * on).sum() / on.sum().clamp_min(1)
    step = (e[:, 2:4] * on).sum() / on.sum().clamp_min(1)
    big = (e[:, 4:] * on).sum() / on.sum().clamp_min(1)
    out = blend(luma, share)
    # Noise in the dark counts as much as noise in the light.
    weight = 1.0 / (clean.mean((2, 3), keepdim=True) + 0.08)
    calm = ((out - clean).abs() * weight).mean()
    now = ((luma[:, :1] - clean).abs() * weight).mean()
    total = find + 0.5 * where + 0.3 * step + 0.1 * big + 6.0 * calm
    return total, {'find': find.item(), 'where': where.item(), 'step': step.item(), 'calm': (calm / now).item()}, (p, heat, skip)


def curve(rows):
    """Share of movers found when one false cue per ten megapixels, and one per
    megapixel, are allowed."""
    hits, false, asked, pixels = [], [], 0, 0
    for p, heat, skip in rows:
        top = (p == F.max_pool2d(p, 5, 1, 2)) & (p > 0.02)
        close = F.max_pool2d((heat > 0.999).float(), 5, 1, 2) > 0
        asked += int((heat > 0.999).sum())
        hits += F.max_pool2d(p, 5, 1, 2)[heat > 0.999].tolist()
        false += p[top & ~close & (skip < 0.5) & (heat < 0.05)].tolist()
        pixels += p.numel() * CELL ** 2
    false = np.sort(false)[::-1]
    out = {}
    for name, per in (('at 0.1 per megapixel', 0.1), ('at 1 per megapixel', 1.0)):
        k = int(per * pixels / 1e6)
        bar = false[k] if k < len(false) else 0.02
        out[name] = round(float(np.mean(np.array(hits) > bar)), 3)
        out[name + ', bar'] = round(float(bar), 3)
    return out | {'asked': asked}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True)
    p.add_argument('--held', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--hours', type=float, default=1.0)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--size', type=int, default=192)
    p.add_argument('--rate', type=float, default=1.5e-3)
    p.add_argument('--start')
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2)
    train, held = Clips(a.train, 1), Clips(a.held, 2)
    fixed = [held.batch(16, a.size) for _ in range(20)]
    net = WatchNet().to(memory_format=torch.channels_last)
    if a.start:
        net.load_state_dict(torch.load(a.start, weights_only=True)['net'])
    print('numbers in the net', sum(q.numel() for q in net.parameters()), 'clips', len(train.seen), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=1e-4)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    start, step, best, run = time.time(), 0, 1e9, {}
    while (share := (time.time() - start) / (3600 * a.hours)) < 1:
        for q in opt.param_groups:
            q['lr'] = a.rate * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * share)))
        net.train()
        loss, part, _ = losses(net, train.batch(a.batch, a.size), a.size)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        with torch.no_grad():
            k = min(0.998, (step + 1) / (step + 10))
            for n, v in net.state_dict().items():
                average[n] = average[n] * k + v * (1 - k) if v.is_floating_point() else v.clone()
        for n, v in part.items():
            run[n] = run.get(n, v) * 0.98 + 0.02 * v
        step += 1
        if step % 300 == 0:
            now = {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(average)
            net.eval()
            with torch.no_grad():
                rows = [losses(net, f, a.size) for f in fixed]
            score = {n: round(float(np.mean([r[1][n] for r in rows])), 4) for n in rows[0][1]}
            total = float(np.mean([float(r[0]) for r in rows]))
            print(json.dumps({'step': step, 'minutes': round((time.time() - start) / 60, 1), 'train': {n: round(v, 4) for n, v in run.items()},
                              'held': score, 'loss': round(total, 4), 'found': curve([r[2] for r in rows])}), flush=True)
            if total < best:
                best = total
                torch.save({'net': net.state_dict(), 'step': step, 'held': score}, a.out)
            net.load_state_dict(now)


if __name__ == '__main__':
    main()
