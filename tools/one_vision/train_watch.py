"""Train the watch net on the clips of ``make_clips.py``, ``make_wild.py`` and ``make_true.py``."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from fit import Rows, fit, halves, moved, options         # noqa: E402
from make_clips import H, LAGS, W                   # noqa: E402
from one_vision_watch import CELL, WatchNet, blend, pack    # noqa: E402


FAINT = 8.0         # change of the picture by a mover, over the noise there: below it one in fifteen is found


class Clips:
    def __init__(self, folders, seed, gaps=0.1, often=0.0, faint=FAINT, real=None):
        self.faint = faint
        self.gaps = gaps            # share of pieces with a short or gappy past, as after a start
        self.seen, self.true = Rows(folders, 'seen'), Rows(folders, 'true')
        # ``strength``: how much each mover changes the picture, beside its place, step and size.
        self.movers, self.strength = (Rows(folders, n).all(room=2) for n in ('movers', 'strength'))     # made scenes hold 6 movers, real ones up to 40
        self.mats, speed = (Rows(folders, n).all() for n in ('mats', 'speed'))
        # ``often``: how much more often clips of fast flight are drawn.  It takes pieces away from hover and slow flight.
        often = 1.0 + often * (speed > 3.0)
        self.odds = often / often.sum()
        # ``real``: which share of the pieces comes from the sets of real recordings
        # (folders named true-*), however many scenes each kind has.
        if real is not None:
            of = np.repeat([Path(d).name.startswith('true') for d in folders.split(',')], [len(k) for k in self.seen.parts])
            if of.all() or not of.any():
                raise SystemExit(f'a share of real scenes was asked for, and all or none of the sets are real: {folders}')
            for kind, share in ((of, real), (~of, 1.0 - real)):
                self.odds[kind] *= share / self.odds[kind].sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, b, size):
        r, n = self.rng, len(LAGS)
        luma = torch.empty(b, n, size, size)
        colour = torch.empty(b, 6, size // 2, size // 2)
        clean = torch.empty(b, 1, size, size)
        movers = np.full((b, self.movers.shape[2], 6), np.nan, np.float32)
        order = np.sort(r.choice(len(self.seen), b, p=self.odds))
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
            gy, gx = np.mgrid[y:y + size, x:x + size].astype(np.float32)
            hy, hx = np.mgrid[y // 2:(y + size) // 2, x // 2:(x + size) // 2].astype(np.float32) * 2 + 0.5
            uv = []
            # The app's own error: median 0.07 pixel, 0.2 in the worst tenth; and now and then more.
            slip = math.exp(r.uniform(math.log(0.03), math.log(0.25 if r.random() < 0.75 else 0.5)))
            for k in range(n):
                # Where a pixel of the picture now lies in each earlier one; the
                # measured camera motion is never exact.
                P = np.linalg.inv(self.mats[c, f + k]) @ self.mats[c, f]
                off = np.zeros(2) if k == 0 else r.normal(0, slip, 2)
                lean = np.zeros((2, 2)) if k == 0 else r.normal(0, 0.6 * slip / W, (2, 2))
                P = P / P[2, 2]
                L = np.array([[lean[0, 0], lean[0, 1], off[0] - lean[0, 0] * W / 2 - lean[0, 1] * H / 2],
                              [lean[1, 0], lean[1, 1], off[1] - lean[1, 0] * W / 2 - lean[1, 1] * H / 2]])

                def laid(plane, px, py, scale, mode):
                    """The piece of ``plane`` under these places, and which of them it shows."""
                    z = np.float32(P[2, 0]) * px + np.float32(P[2, 1]) * py + 1.0
                    at = [(np.float32(P[q, 0]) * px + np.float32(P[q, 1]) * py + np.float32(P[q, 2])) / z +
                          np.float32(L[q, 0]) * px + np.float32(L[q, 1]) * py + np.float32(L[q, 2]) for q in (0, 1)]
                    h, w = plane.shape
                    at = [(v + 0.5) / scale - 0.5 for v in at]
                    ok = (at[0] >= -0.5) & (at[0] <= w - 0.5) & (at[1] >= -0.5) & (at[1] <= h - 0.5)
                    xa, ya = (int(np.clip(math.floor(v.min()) - 3, 0, m - 8)) for v, m in ((at[0], w), (at[1], h)))
                    xb, yb = (int(np.clip(math.ceil(v.max()) + 4, q + 8, m)) for v, m, q in ((at[0], w, xa), (at[1], h, ya)))
                    part = torch.from_numpy(plane[ya:yb, xa:xb].astype(np.float32))[None, None] / 255.0
                    g = np.stack([(2 * (at[0] - xa) + 1) / (xb - xa) - 1, (2 * (at[1] - ya) + 1) / (yb - ya) - 1], -1)
                    v = F.grid_sample(part, torch.from_numpy(g)[None], mode=mode, padding_mode='border', align_corners=False)
                    return v[0, 0], torch.from_numpy(ok)

                v, ok = laid(yuv[k, :H], gx, gy, 1, 'bicubic')
                luma[i, k] = v.clamp(0, 1) if k == 0 else torch.where(ok, v.clamp(0, 1), luma[i, 0])
                pair = [laid(yuv[k, at:at + H // 4].reshape(H // 2, W // 2), hx, hy, 2, 'bilinear') for at in (H, H + H // 4)]
                uv.append(torch.stack([v - 0.5 if k == 0 else torch.where(ok, v - 0.5, uv[0][q]) for q, (v, ok) in enumerate(pair)]))
            # After a start, or with pictures missed, the app gives a place the
            # nearest picture there is (``History.pick``).
            if self.gaps and r.random() < self.gaps:
                known = int(r.integers(1, n - 1))
                have = [min(k, known) for k in range(n)] if r.random() < 0.67 else [0, 2, 2, 3, 4]
                luma[i], uv = luma[i, have].clone(), [uv[k] for k in have]
            colour[i] = torch.cat([uv[0], uv[2] - uv[0], uv[4] - uv[0]])
            clean[i, 0] = torch.from_numpy(self.true[c, m, y:y + size, x:x + size].copy()).float() / 255.0
            t = np.concatenate([q, self.strength[c, m][:, None]], 1)
            t[:, 0] -= x
            t[:, 1] -= y
            if r.random() < 0.5:
                luma[i], colour[i], clean[i] = (v.flip(-1) for v in (luma[i], colour[i], clean[i]))
                t[:, 0], t[:, 2] = size - 1 - t[:, 0], -t[:, 2]
            if r.random() < 0.5:
                luma[i], colour[i], clean[i] = (v.transpose(-1, -2).clone() for v in (luma[i], colour[i], clean[i]))
                t = t[:, [1, 0, 3, 2, 4, 5]]
            movers[i] = t
        return (luma, colour, clean, *target(movers, luma, clean, size, self.faint))


def target(movers, luma, clean, size, least=FAINT):
    """Per cell: a peak on every mover, where to be exact, and what to leave out."""
    b, n = len(movers), size // CELL
    heat = np.zeros((b, 1, n, n), np.float32)
    value, there = np.zeros((b, 5, n, n), np.float32), np.zeros((b, 1, n, n), np.float32)
    skip = np.zeros((b, 1, n, n), np.float32)
    cy, cx = np.mgrid[:n, :n]
    for i in range(b):
        for x, y, vx, vy, s, much in movers[i]:
            if not np.isfinite(x) or not (-8 < x < size + 8 and -8 < y < size + 8):
                continue
            px, py = (x + 0.5) / CELL - 0.5, (y + 0.5) / CELL - 0.5
            spread = max(0.8, 0.14 * s / CELL + 0.6)
            g = np.exp(-((cx - px) ** 2 + (cy - py) ** 2) / (2 * spread ** 2))
            ix, iy = int(round(px)), int(round(py))
            # Things that cannot be told from the noise, or that hardly
            # creep, are neither asked for nor held against the net.
            r = int(max(2, s / 2 + 1))
            xa, xb, ya, yb = max(0, int(x) - r), min(size, int(x) + r + 1), max(0, int(y) - r), min(size, int(y) + r + 1)
            off = 255 * float((luma[i, 0, ya:yb, xa:xb] - clean[i, 0, ya:yb, xa:xb]).square().mean().sqrt()) if xb > xa and yb > ya else 1.0
            faint = much < least * max(off, 1.0)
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


def losses(net, data):
    luma, colour, clean, heat, value, there, skip = data
    x = pack(luma, colour)
    with halves(luma.device.type):
        cue, share = net(x.to(memory_format=torch.channels_last))
    cue, share = cue.float(), share.float()
    p = torch.sigmoid(cue[:, :1]).clamp(1e-5, 1 - 1e-5)
    peak = (heat > 0.999).float()
    plus = -((1 - p) ** 2 * torch.log(p) * peak)
    minus = -((1 - heat) ** 4 * p ** 2 * torch.log(1 - p) * (1 - peak) * (1 - skip))
    count = peak.sum().clamp_min(1.0)
    find = (plus.sum() + minus.sum()) / count
    on = (there > 0.3).float()
    e = F.smooth_l1_loss(cue[:, 1:], value, reduction='none', beta=0.2)
    where = (e[:, :2] * on).sum() / on.sum().clamp_min(1)
    step = (e[:, 2:4] * on).sum() / on.sum().clamp_min(1)
    big = (e[:, 4:] * on).sum() / on.sum().clamp_min(1)
    out = blend(luma, share)
    # Noise in the dark counts as much as noise in the light.
    weight = 1.0 / (clean.mean((2, 3), keepdim=True) + 0.08)
    calm = ((out - clean).abs() * weight).mean()
    now = ((luma[:, :1] - clean).abs() * weight).mean()
    total = find + 0.5 * where + 0.3 * step + 0.1 * big + 6.0 * calm
    return total, {'find': find.detach(), 'where': where.detach(), 'step': step.detach(), 'calm': (calm / now).detach()}, (p, heat, skip)


def curve(rows):
    """Share of movers found when one false cue per ten megapixels, and one per
    megapixel, are allowed."""
    hits, false, asked, pixels = [], [], 0, 0
    for p, heat, skip in ([v.cpu() for v in r] for r in rows):
        top = (p == F.max_pool2d(p, 5, 1, 2)) & (p > 0.02)
        close = F.max_pool2d((heat > 0.999).float(), 5, 1, 2) > 0
        asked += int((heat > 0.999).sum())
        hits += F.max_pool2d(p, 5, 1, 2)[heat > 0.999].tolist()
        false += p[top & ~close & (skip < 0.5) & (heat < 0.05)].tolist()
        pixels += p.numel() * CELL ** 2
    false = np.sort(false)[::-1]
    out = {}
    for name, per in (('at 0.1 per megapixel', 0.1), ('at 0.3 per megapixel', 0.3), ('at 1 per megapixel', 1.0)):
        k = int(per * pixels / 1e6)
        bar = false[k] if k < len(false) else 0.02
        out[name] = round(float(np.mean(np.array(hits) > bar)), 3)
        out[name + ', bar'] = round(float(bar), 3)
    return out | {'asked': asked}


def source(a, seed):
    return Clips(a.train, seed, faint=a.faint, real=a.real), a.batch, a.size


def main():
    p = options(1.5e-3, 16)
    p.add_argument('--size', type=int, default=192)
    p.add_argument('--rounds', type=int, default=60, help='scoring: eight pieces of 352 x 352 each')
    p.add_argument('--faint', type=float, default=FAINT, help='how much a mover must change the picture, over the noise there, to be asked for')
    p.add_argument('--faint-held', type=float, default=FAINT, help='the same for scoring: one figure for nets that are to be compared')
    p.add_argument('--real', type=float, help='share of the pieces taken from the sets named true-*; without it every scene counts the same')
    a = p.parse_args()

    def score(net):
        held = Clips(a.held, 2, gaps=0.0, faint=a.faint_held)        # with a full past, and the same pieces every time
        with torch.no_grad():
            rows = [losses(net, moved(held.batch(8, 352), a.device)) for _ in range(a.rounds)]
        got = {n: round(float(np.mean([float(r[1][n]) for r in rows])), 4) for n in rows[0][1]}
        return float(np.mean([float(r[0]) for r in rows])), got | {'found': curve([r[2] for r in rows])}
    fit(WatchNet(), source, lambda net, d, step: losses(net, d)[:2], score, a, 1e-4, 2.0)


if __name__ == '__main__':
    main()
