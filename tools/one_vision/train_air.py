"""Train the air net on single clear pictures with computed air in front.

The haze is drawn much wider than in ``clear_air_validation.py``: other depths,
colours, exposures and patches, and none at all.  Pictures of the test places
are not among them (see ``fetch_pictures.py``), nor are photos that are hazy
themselves (``hazy_pictures.txt``): a net that is told their haze is none
learns to leave real haze alone.  The net corrects Clear
Air's measurement of the same pictures, which ``make_air.py`` writes down."""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from fit import Rows, fit, halves, moved, options         # noqa: E402
from one_vision_air import (AirNet, GRID, SIZE, SPREAD, WAVE, cells, cleared, corrected, decode, encode,   # noqa: E402
                            guess, held_back)

LUMA = torch.tensor([0.0722, 0.7152, 0.2126]).view(1, 3, 1, 1)
LIGHT = decode(torch.arange(256) / 255.0).numpy()


def light(x):
    """Linear light of uint8 pictures, B x rows x columns x 3, by table."""
    b, h, w, c = x.shape
    return torch.from_numpy(cv2.LUT(x.numpy().reshape(b * h, w, c), LIGHT)).view(b, h, w, c).permute(0, 3, 1, 2)


def smooth(b, h, w, cells, rng):
    out = 0.0
    for c, k in zip(cells, (1.0, 0.6, 0.35)):
        out = out + k * F.interpolate(torch.randn(b, 1, c, round(c * w / h) + 1, generator=rng), (h, w), mode='bicubic',
                                      align_corners=True)
    return out / out.flatten(1).std(1).view(-1, 1, 1, 1).clamp_min(1e-3)


def pieces(x, seed):
    """The pieces a picture (3 x H x W) falls into by colour and place, H/2 x W/2."""
    rng = np.random.default_rng(seed)
    h, w = x.shape[1] // 2, x.shape[2] // 2
    s = cv2.GaussianBlur(cv2.resize(x.permute(1, 2, 0).numpy(), (w, h), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
    y, across = np.mgrid[:h, :w].astype(np.float32) / h
    f = np.dstack([s * 3.0, y * 0.8, across * 0.4]).reshape(-1, 5).astype(np.float32)
    cv2.setRNGSeed(int(rng.integers(1 << 30)))
    _, kind, _ = cv2.kmeans(f, int(rng.integers(5, 14)), None, (3, 10, 0.02), 1, cv2.KMEANS_PP_CENTERS)
    kind, out, n = kind.reshape(h, w), np.zeros((h, w), np.int32), 0
    for k in range(kind.max() + 1):
        count, parts = cv2.connectedComponents((kind == k).astype(np.uint8))
        out[parts > 0] = parts[parts > 0] + n
        n += count - 1
    return out


def drawn(size, rng):
    """What programs draw over a picture: lines, frames, letters, bars.  Colour 0..1 and how much it covers."""
    h, w = 2 * size[0], 2 * size[1]
    paint, cover = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
    pure = [(0, 255, 255), (0, 255, 0), (255, 255, 255), (0, 0, 255), (0, 0, 0), (255, 255, 0), (0, 128, 255), (255, 0, 255), (255, 0, 0), (30, 30, 30)]
    pick, flip = (lambda: pure[rng.choice(len(pure), p=(.18, .18, .2, .1, .1, .06, .06, .04, .04, .04))]), (lambda p: rng.random() < p)

    def both(draw, *where, thick):
        c = pick()
        draw(paint, *where, c, thick, cv2.LINE_AA)
        draw(cover, *where, 255, thick, cv2.LINE_AA)
    if flip(0.5):                                       # a grid, or thirds
        nx, ny, t = rng.integers(0, 5), rng.integers(0, 5), int(rng.integers(1, 4))
        c, at = pick(), rng.uniform(-0.02, 0.02, 2) * flip(0.5)
        for k in range(1, nx + 1):
            for img, v in ((paint, c), (cover, 255)):
                cv2.line(img, (int(w * (k / (nx + 1) + at[0])), 0), (int(w * (k / (nx + 1) + at[0])), h), v, t)
        for k in range(1, ny + 1):
            for img, v in ((paint, c), (cover, 255)):
                cv2.line(img, (0, int(h * (k / (ny + 1) + at[1]))), (w, int(h * (k / (ny + 1) + at[1]))), v, t)
    if flip(0.4):
        inset = int(rng.integers(0, 12))
        both(cv2.rectangle, (inset, inset), (w - 1 - inset, h - 1 - inset), thick=int(rng.integers(2, 9)))
    for _ in range(rng.integers(0, 4) * flip(0.5)):     # boxes around things
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        both(cv2.rectangle, (x, y), (x + int(rng.integers(12, 200)), y + int(rng.integers(12, 120))), thick=int(rng.integers(1, 4)))
    if flip(0.4):                                       # a cross
        x, y, a = int(rng.normal(w / 2, w / 10)), int(rng.normal(h / 2, h / 10)), int(rng.integers(8, 40))
        c, t = pick(), int(rng.integers(1, 4))
        for img, v in ((paint, c), (cover, 255)):
            cv2.line(img, (x - a, y), (x + a, y), v, t)
            cv2.line(img, (x, y - a), (x, y + a), v, t)
    for _ in range(rng.integers(1, 8) * flip(0.6)):
        text = ''.join(rng.choice(list('0123456789ABCDEFGHKMNRSTabcdeimnorstx.:%/- '), int(rng.integers(3, 22))))
        size_, t = float(rng.uniform(0.35, 1.3)), int(rng.integers(1, 3))
        x, y = int(rng.integers(0, w - 60)), int(rng.choice([rng.integers(16, 60), rng.integers(h - 50, h - 4), rng.integers(16, h)]))
        if flip(0.3):
            (a, b), _d = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size_, t)
            both(cv2.rectangle, (x - 4, y - b - 4), (x + a + 4, y + 6), thick=-1)
        c = pick()
        for img, v in ((paint, c), (cover, 255)):
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size_, v, t, cv2.LINE_AA)
    cover = cover.astype(np.float32) / 255.0 * float(rng.uniform(0.5, 1.0) if flip(0.4) else 1.0)
    if flip(0.12):                                      # black bars
        d = int(rng.integers(6, h // 9))
        part = (slice(None), [*range(d), *range(w - d, w)]) if flip(0.4) else ([*range(d), *range(h - d, h)], slice(None))
        paint[part], cover[part] = 0, 1.0
    fine = lambda x: cv2.resize(x, size[::-1], interpolation=cv2.INTER_AREA)
    much = fine(cover)
    colour = fine(paint.astype(np.float32) / 255.0 * cover[..., None]) / np.maximum(much, 1e-4)[..., None]
    return torch.from_numpy(colour).permute(2, 0, 1).clamp(0, 1), torch.from_numpy(much)[None]


class Maker:
    """Batches of (decoded picture, clear truth, veil, globals, ground)."""
    FOLLOWS, DRAWN = 0.5, 0.4       # how often the haze follows what stands there; how often something is drawn over it

    def __init__(self, pictures, skies, hills, use, seed=0):
        self.pictures, self.skies, self.hills, self.use = pictures, skies, hills, use
        self.rng = torch.Generator().manual_seed(seed)
        self.grain = torch.randn(4_000_003, generator=self.rng)

    def u(self, b, lo, hi):
        return lo + (hi - lo) * torch.rand(b, 1, 1, 1, generator=self.rng)

    def noise(self, shape):
        n = int(np.prod(shape))
        start = int(torch.randint(len(self.grain), (1,), generator=self.rng))
        return torch.roll(self.grain, start).repeat(n // len(self.grain) + 1)[:n].view(shape)

    def crop(self, stack, index, box):
        """Boxes (centre x, centre y, half size, flip) of the stack, resampled to SIZE."""
        theta = torch.zeros(len(index), 2, 3)
        theta[:, 0, 0], theta[:, 1, 1] = box[:, 2] * box[:, 3], box[:, 2]
        theta[:, 0, 2], theta[:, 1, 2] = box[:, 0], box[:, 1]
        fine = 2 if stack.shape[3] > 640 else 1             # large pictures: twice as fine and averaged, as a camera does
        grid = F.affine_grid(theta, (len(index), 1, fine * SIZE[0], fine * SIZE[1]), align_corners=False)
        out = F.grid_sample(stack[index].float() / 255.0, grid, mode='bicubic', padding_mode='reflection',
                            align_corners=False).clamp(0.0, 1.0)
        return F.avg_pool2d(out, fine) if fine > 1 else out

    def depth(self, b):
        h, w = SIZE
        g = self.rng
        bottom = torch.exp(self.u(b, math.log(0.04), math.log(0.9)))
        top = bottom * torch.exp(self.u(b, 0.0, math.log(12.0)))
        top = top.clamp_max(3.2)
        y = torch.linspace(0, 1, h).view(1, 1, h, 1)
        x = torch.linspace(-0.5, 0.5, w).view(1, 1, 1, w)
        s = (y + 0.35 * torch.randn(b, 1, 1, 1, generator=g) * x).clamp(0, 1.2)
        plane = 1.0 / (1.0 / top + (1.0 / bottom - 1.0 / top) * s).clamp_min(0.25)
        hill = self.hills[torch.randint(len(self.hills), (b,), generator=g)]
        # A window of the hills, or all of them.
        size = self.u(b, 0.45, 1.0)
        theta = torch.zeros(b, 2, 3)
        theta[:, 0, 0] = theta[:, 1, 1] = size[:, 0, 0, 0]
        theta[:, :, 2] = (1 - size[:, 0, 0]) * (2 * torch.rand(b, 2, generator=g) - 1)
        hill = F.grid_sample(hill, F.affine_grid(theta, (b, 1, h, w), align_corners=False), align_corners=False,
                             padding_mode='border')
        tau = torch.where(self.u(b, 0, 1) < 0.5, plane, bottom + (top - bottom) * hill)
        patch = self.u(b, 0, 1)
        patch = torch.where(patch < 0.45, torch.zeros_like(patch), (patch - 0.45) * 0.9)
        tau = tau * torch.exp(patch * smooth(b, h, w, (3, 6, 12), g))
        none = self.u(b, 0, 1)
        return torch.where(none < 0.07, tau * 0.03, tau), torch.maximum(top, self.u(b, 1.8, 3.5))

    def stand(self, tau, seen):
        """Outdoors a tree or a wall is as far away, all of it, as the ground it
        stands on: the haze has its outline.  Now and then a piece floats."""
        h, w = tau.shape[2:]
        n = len(seen)
        for i in range(n):
            if float(self.u(1, 0, 1)) >= self.FOLLOWS:
                continue
            label = pieces(seen[i], int(torch.randint(1 << 30, (1,), generator=self.rng)))
            foot = np.zeros(label.max() + 1, np.int64)
            np.maximum.at(foot, label.ravel(), np.repeat(np.arange(label.shape[0]), label.shape[1]))
            row, column = np.nonzero(np.arange(label.shape[0])[:, None] == foot[label])
            count = np.bincount(label[row, column], minlength=len(foot)).clip(1)
            jump = np.exp(0.15 * torch.randn(len(foot), generator=self.rng).numpy())
            for k in range(i, len(tau), n):             # the same ground behind the other air too
                t = cv2.resize(tau[k, 0].numpy(), label.shape[::-1], interpolation=cv2.INTER_AREA)
                level = np.bincount(label[row, column], t[row, column], minlength=len(foot)) / count * jump
                level[0] = t.mean()
                tau[k, 0] = torch.from_numpy(cv2.resize(level[label].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST))
        return tau

    def air(self, b):
        """Airlight as B x 3 (linear, blue green red) and exponent."""
        g, kind = self.rng, self.u(b, 0, 1)
        n = lambda s: s * torch.randn(b, 1, 1, 1, generator=g)
        # Along one line from blue to brown; hardly ever off it.
        turn = torch.where(kind < 0.5, 0.08 + n(0.05), torch.where(kind < 0.7, n(0.04), self.u(b, -0.45, 0.35)))
        green = n(0.03)
        level = torch.exp(self.u(b, math.log(0.25), math.log(1.0)))
        A = level * torch.exp(torch.cat([turn - green, torch.zeros_like(turn), -0.9 * turn - green], 1))
        return A, torch.where(kind < 0.7, 1.2 + n(0.35), self.u(b, 0.0, 1.6)).clamp(0.0, 2.0)

    @torch.no_grad()
    def batch(self, b):
        g = self.rng
        index = self.use[torch.randint(len(self.use), (b,), generator=g)]
        # Never enlarged by much: the app sees sharp pictures.
        half = torch.exp(self.u(b, math.log(max(0.5, 0.72 * 640 / self.pictures.shape[3])), 0.0))[:, 0, 0, 0]
        centre = (1 - half)[:, None] * (2 * torch.rand(b, 2, generator=g) - 1)
        flip = torch.where(torch.rand(b, generator=g) < 0.5, 1.0, -1.0)
        box = torch.stack([centre[:, 0], centre[:, 1], half, flip], 1)
        # Every piece of ground is seen behind two kinds of air.
        n = b // 2
        shown = self.crop(self.pictures, index[:n], box[:n])
        clear = decode(shown).repeat(2, 1, 1, 1)
        sky = self.crop(self.skies, index[:n], box[:n]).repeat(2, 1, 1, 1)
        # Other light, other colour of the ground.
        clear = clear * torch.exp(0.08 * torch.randn(b, 3, 1, 1, generator=g))
        grey = (clear * LUMA).sum(1, keepdim=True)
        clear = (grey + (clear - grey) * self.u(b, 0.6, 1.3)).clamp(0.0, 1.0)
        dark = self.u(b, 0, 1)
        clear = clear * torch.where(dark < 0.7, torch.ones_like(dark), torch.exp((0.7 - dark) * 6.0))
        tau, behind = self.depth(b)
        tau = self.stand(tau, shown)
        tau = tau * (1 - sky) + behind * sky
        A, alpha = self.air(b)
        mean = clear.mean((1, 2, 3), keepdim=True)
        # The air is lit by the same light as the ground.
        A = A * (mean / 0.2).clamp(0.05, 1.3) ** 0.8
        gamma = (WAVE[1] / WAVE.view(1, 3, 1, 1)) ** alpha
        t = torch.exp(-tau * gamma)
        hazy = clear * t + A * (1 - t)
        # The camera's exposure holds the brightness, more or less.
        meter = clear[:, 1:2].mean((2, 3), keepdim=True) / hazy[:, 1:2].mean((2, 3), keepdim=True)
        meter = meter * torch.exp(0.2 * torch.randn(b, 1, 1, 1, generator=g))
        seen = encode((hazy * meter).clamp(0, 1))
        over = []
        for i in range(b):
            if float(self.u(1, 0, 1)) < self.DRAWN:
                rng = np.random.default_rng(int(torch.randint(1 << 30, (1,), generator=g)))
                colour, much = drawn(SIZE, rng)
                seen[i] = seen[i] * (1 - much) + colour * much
                over.append((i, much > 0))
        # What the link does: faint fine detail goes, faint colour first.
        low = F.avg_pool2d(F.pad(seen, (2, 2, 2, 2), mode='replicate'), 5, 1)
        rest = seen - low
        power = F.avg_pool2d(F.pad((rest * rest).mean(1, keepdim=True), (2, 2, 2, 2), mode='replicate'), 5, 1)
        loss = (self.u(b, 0.0, 3.5) / 255.0) ** 2
        seen = low + rest * power / (power + loss)
        seen = ((seen + self.u(b, 0.0, 1.2) / 255.0 * self.noise(seen.shape)) * 255.0).round().clamp(0, 255) / 255.0
        for i, m in over:
            # What was drawn has no truth of its own: whatever the true air leaves of it.
            left = ((decode(seen[i:i + 1]) / meter[i:i + 1] - A[i:i + 1] * (1 - t[i:i + 1])) / t[i:i + 1].clamp_min(0.04)).clamp(0, 1)
            clear[i] = torch.where(m, left[0], clear[i])
        light = A * meter
        value = torch.cat([torch.log(light[:, 1:2]), torch.log(light[:, 0:1] / light[:, 1:2]),
                           torch.log(light[:, 2:3] / light[:, 1:2]), alpha, -torch.log2(meter)], 1)
        return seen, clear, 1 - t[:, 1:2], value, sky


class Measured:
    """What ``make_air.py`` wrote, in batches."""

    def __init__(self, folders, seed=0):
        self.data = {p.stem: Rows(folders, p.stem) for p in Path(folders.split(',')[0]).glob('*.npy')}
        self.rng, self.order, self.at = torch.Generator().manual_seed(seed if isinstance(seed, int) else 1000 * seed[0] + seed[1]), None, 0

    def __len__(self):
        return len(self.data['seen'])

    def get(self, index, flip=False):
        d = {k: torch.from_numpy(np.stack([v[int(i)] for i in index])) for k, v in self.data.items()}
        b = len(index)
        code = lambda x: x.float() / 255.0
        mean, clear = cells(light(d['seen'])), light(d['clear'])
        d = {'seen': code(d['seen'].permute(0, 3, 1, 2)), 'clear': code(d['clear'].permute(0, 3, 1, 2)), 'veil': code(d['veil'])[:, None],
             'sky': code(d['sky'])[:, None], 'value': d['value'].view(b, 5, 1, 1), 'maps': code(d['guess']), 'told': d['guessed'].view(b, 5, 1, 1)}
        d['mean'] = mean
        # The camera would have metered the clear scene the way it metered this one.
        more = torch.log2(mean[:, 1:2].mean((2, 3), keepdim=True) / clear[:, 1:2].mean((2, 3), keepdim=True).clamp_min(1e-3))
        d['clear'] = encode((clear * 2.0 ** more).clamp(0.0, 1.0))
        d['value'] = torch.cat([d['value'][:, :4], d['value'][:, 4:] + more], 1)
        return {k: v.flip(-1) if flip and v.shape[-1] > 1 else v for k, v in d.items()}

    def batch(self, b):
        if self.order is None or self.at + b > len(self):
            self.order, self.at = torch.randperm(len(self), generator=self.rng), 0
        index = self.order[self.at:self.at + b]
        self.at += b
        return self.get(index.sort()[0], bool(torch.rand(1, generator=self.rng) < 0.5))


def answer(net, d):
    """The corrected measurement: maps and numbers."""
    with torch.no_grad():
        told = guess(d['seen'], d['maps'], d['told'], d['mean'])
    with halves(d['seen'].device.type):
        more, change = net(F.pad(d['seen'], (0, 0, 1, 1), mode='replicate').to(memory_format=torch.channels_last),
                           told.to(memory_format=torch.channels_last))
    maps, value = corrected((more.float(), change.float()), d['maps'], d['told'])
    return maps, held_back(None, maps, value, d['mean'])


def losses(maps, g, d, part=slice(None)):
    v, above = maps[:, :1], maps[:, 1:]
    true_v = F.adaptive_avg_pool2d(d['veil'], GRID)
    whole = ((d['sky'] < 0.02) & (d['veil'] < 0.96)).float()
    w = whole[:, :, part, part]
    each = lambda x: (x * w).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp_min(1.0)
    total = w.sum().clamp_min(1.0)
    e = encode(cleared(None, v, g, mean=d['mean'], part=part)).clamp(-0.6, 1.4) - d['clear'][:, :, part, part]
    y = (e * LUMA.to(e.device)).sum(1, keepdim=True)
    shown = ((e.abs().mean(1, keepdim=True) + 0.5 * e.square().mean(1, keepdim=True).add(1e-6).sqrt()) * w).sum() / total
    colour = ((e - y).abs().mean(1, keepdim=True) * w).sum() / total
    wv = F.adaptive_avg_pool2d(whole, GRID)
    amount = ((v - true_v).abs() * wv).sum() / wv.sum().clamp_min(1.0)
    parts = (g - d['value']).abs() / torch.tensor(SPREAD, device=g.device).view(1, -1, 1, 1)
    thick = (true_v * wv).sum((2, 3), keepdim=True) / wv.sum((2, 3), keepdim=True).clamp_min(1.0)
    # Air that is hardly there has no colour to be learned.
    parts = (parts[:, :4] * (thick / 0.3).clamp(0, 1)).mean() * 0.8 + parts[:, 4:].mean() * 0.2
    skyline = F.binary_cross_entropy(above.clamp(1e-4, 1 - 1e-4), F.adaptive_avg_pool2d(d['sky'], GRID).clamp(0, 1))
    db = -10 * torch.log10(each(e.clamp(-1, 1).square().mean(1, keepdim=True)) + 1e-6)
    return shown + 1.5 * colour + 0.5 * amount + 0.05 * parts + 0.1 * skyline, {
        'shown': shown.detach(), 'colour': colour.detach(), 'amount': amount.detach(), 'parts': parts.detach(), 'sky': skyline.detach(),
        'db': db.mean().detach()}


def score(net, held, device):
    """The same figures on the held pictures; ``net`` None is Clear Air."""
    rows = []
    with torch.no_grad():
        for i in range(0, len(held), 32):
            d = moved(held.get(torch.arange(i, min(i + 32, len(held)))), device)
            rows.append(losses(*((d['maps'], d['told']) if net is None else answer(net, d)), d)[1])
    return {n: round(float(np.mean([float(r[n]) for r in rows])), 4) for n in rows[0]}


def source(a, seed):
    return Measured(a.train, seed), a.batch


def main():
    a = options(2e-3, 32).parse_args()
    held = Measured(a.held)
    print(json.dumps({'held': len(held), 'clear_air': score(None, held, 'cpu')}), flush=True)

    def worth(net):
        got = score(net, held, a.device)
        return got['shown'] + 1.5 * got['colour'], got
    # Every second row and column teaches as much, in a quarter of the time.
    fit(AirNet(), source, lambda net, d, step: losses(*answer(net, d), d, slice(step % 2, None, 2)),
        worth, a, 3e-3, 1.0)


if __name__ == '__main__':
    main()
