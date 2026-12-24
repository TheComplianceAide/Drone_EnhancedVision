"""Train the air net on single clear pictures with computed air in front.

The haze is drawn much wider than in ``clear_air_validation.py``: other depths,
colours, exposures and patches, and none at all.  Pictures of the test places
are not in the training folder (see ``stills.py``).  The net corrects Clear
Air's measurement of the same pictures, which ``make_air.py`` writes down."""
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
sys.path.insert(0, str(ROOT))
from one_vision_air import (AirNet, GRID, SIZE, SPREAD, WAVE, cells, cleared, corrected, decode, encode,   # noqa: E402
                            guess)

LUMA = torch.tensor([0.0722, 0.7152, 0.2126]).view(1, 3, 1, 1)


def smooth(b, h, w, cells, rng):
    out = 0.0
    for c, k in zip(cells, (1.0, 0.6, 0.35)):
        out = out + k * F.interpolate(torch.randn(b, 1, c, round(c * w / h) + 1, generator=rng), (h, w), mode='bicubic',
                                      align_corners=True)
    return out / out.flatten(1).std(1).view(-1, 1, 1, 1).clamp_min(1e-3)


class Maker:
    """Batches of (decoded picture, clear truth, veil, globals, ground)."""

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
        grid = F.affine_grid(theta, (len(index), 1, *SIZE), align_corners=False)
        return F.grid_sample(stack[index].float() / 255.0, grid, mode='bilinear', padding_mode='reflection',
                             align_corners=False)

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
        half = torch.exp(self.u(b, math.log(0.5), 0.0))[:, 0, 0, 0]
        centre = (1 - half)[:, None] * (2 * torch.rand(b, 2, generator=g) - 1)
        flip = torch.where(torch.rand(b, generator=g) < 0.5, 1.0, -1.0)
        box = torch.stack([centre[:, 0], centre[:, 1], half, flip], 1)
        # Every piece of ground is seen behind two kinds of air.
        n = b // 2
        clear = decode(self.crop(self.pictures, index[:n], box[:n])).repeat(2, 1, 1, 1)
        sky = self.crop(self.skies, index[:n], box[:n]).repeat(2, 1, 1, 1)
        # Other light, other colour of the ground.
        clear = clear * torch.exp(0.08 * torch.randn(b, 3, 1, 1, generator=g))
        grey = (clear * LUMA).sum(1, keepdim=True)
        clear = (grey + (clear - grey) * self.u(b, 0.6, 1.3)).clamp(0.0, 1.0)
        dark = self.u(b, 0, 1)
        clear = clear * torch.where(dark < 0.7, torch.ones_like(dark), torch.exp((0.7 - dark) * 6.0))
        tau, behind = self.depth(b)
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
        # What the link does: faint fine detail goes, faint colour first.
        low = F.avg_pool2d(F.pad(seen, (2, 2, 2, 2), mode='replicate'), 5, 1)
        rest = seen - low
        power = F.avg_pool2d(F.pad((rest * rest).mean(1, keepdim=True), (2, 2, 2, 2), mode='replicate'), 5, 1)
        loss = (self.u(b, 0.0, 3.5) / 255.0) ** 2
        seen = low + rest * power / (power + loss)
        seen = ((seen + self.u(b, 0.0, 1.2) / 255.0 * self.noise(seen.shape)) * 255.0).round().clamp(0, 255) / 255.0
        light = A * meter
        value = torch.cat([torch.log(light[:, 1:2]), torch.log(light[:, 0:1] / light[:, 1:2]),
                           torch.log(light[:, 2:3] / light[:, 1:2]), alpha, -torch.log2(meter)], 1)
        return seen, clear, 1 - t[:, 1:2], value, sky


class Measured:
    """What ``make_air.py`` wrote, in batches."""

    def __init__(self, folder, seed=0):
        self.data = {p.stem: torch.from_numpy(np.load(p, mmap_mode='c')) for p in Path(folder).glob('*.npy')}
        self.rng, self.order, self.at = torch.Generator().manual_seed(seed), None, 0

    def __len__(self):
        return len(self.data['seen'])

    def get(self, index, flip=False):
        d = {k: v[index] for k, v in self.data.items()}
        b = len(index)
        code = lambda x: x.float() / 255.0
        d = {'seen': code(d['seen'].permute(0, 3, 1, 2)), 'clear': code(d['clear'].permute(0, 3, 1, 2)), 'veil': code(d['veil'])[:, None],
             'sky': code(d['sky'])[:, None], 'value': d['value'].view(b, 5, 1, 1), 'maps': code(d['guess']), 'told': d['guessed'].view(b, 5, 1, 1)}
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
        told = guess(d['seen'], d['maps'], d['told'])
    with torch.autocast('cpu', torch.bfloat16):
        more, change = net(F.pad(d['seen'], (0, 0, 1, 1), mode='replicate').to(memory_format=torch.channels_last),
                           told.to(memory_format=torch.channels_last))
    return corrected((more.float(), change.float()), d['maps'], d['told'])


def losses(maps, g, d):
    v, above = maps[:, :1], maps[:, 1:]
    true_v = F.adaptive_avg_pool2d(d['veil'], GRID)
    w = ((d['sky'] < 0.02) & (d['veil'] < 0.96)).float()
    each = lambda x: (x * w).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp_min(1.0)
    total = w.sum().clamp_min(1.0)
    e = encode(cleared(d['seen'], v, g)).clamp(-0.6, 1.4) - d['clear']
    y = (e * LUMA).sum(1, keepdim=True)
    shown = ((e.abs().mean(1, keepdim=True) + 0.5 * e.square().mean(1, keepdim=True).add(1e-6).sqrt()) * w).sum() / total
    colour = ((e - y).abs().mean(1, keepdim=True) * w).sum() / total
    wv = F.adaptive_avg_pool2d(w, GRID)
    amount = ((v - true_v).abs() * wv).sum() / wv.sum().clamp_min(1.0)
    parts = (g - d['value']).abs() / torch.tensor(SPREAD).view(1, -1, 1, 1)
    thick = (true_v * wv).sum((2, 3), keepdim=True) / wv.sum((2, 3), keepdim=True).clamp_min(1.0)
    # Air that is hardly there has no colour to be learned.
    parts = (parts[:, :4] * (thick / 0.3).clamp(0, 1)).mean() * 0.8 + parts[:, 4:].mean() * 0.2
    skyline = F.binary_cross_entropy(above.clamp(1e-4, 1 - 1e-4), F.adaptive_avg_pool2d(d['sky'], GRID).clamp(0, 1))
    db = -10 * torch.log10(each(e.clamp(-1, 1).square().mean(1, keepdim=True)) + 1e-6)
    return shown + 1.5 * colour + 0.5 * amount + 0.05 * parts + 0.1 * skyline, {
        'shown': shown.item(), 'colour': colour.item(), 'amount': amount.item(), 'parts': parts.item(), 'sky': skyline.item(),
        'db': db.mean().item()}


def score(net, held):
    """The same figures on the held pictures; ``net`` None is Clear Air."""
    rows = []
    with torch.no_grad():
        for i in range(0, len(held), 32):
            d = held.get(torch.arange(i, min(i + 32, len(held))))
            rows.append(losses(*((d['maps'], d['told']) if net is None else answer(net, d)), d)[1])
    return {n: round(float(np.mean([r[n] for r in rows])), 4) for n in rows[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True)
    p.add_argument('--held', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--hours', type=float, default=1.0)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--rate', type=float, default=2e-3)
    p.add_argument('--start')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(1)
    train, held = Measured(a.train, 1), Measured(a.held)
    net = AirNet().to(memory_format=torch.channels_last)
    if a.start:
        net.load_state_dict(torch.load(a.start, weights_only=True)['net'])
    print(json.dumps({'numbers': sum(q.numel() for q in net.parameters()), 'train': len(train), 'held': len(held),
                      'clear_air': score(None, held)}), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=3e-3)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    start, step, best, run = time.time(), 0, 1e9, {}
    while True:
        share = (time.time() - start) / (3600 * a.hours)
        if share >= 1:
            break
        for q in opt.param_groups:
            q['lr'] = a.rate * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * share)))
        net.train()
        d = train.batch(a.batch)
        loss, part = losses(*answer(net, d), d)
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
        if step % 250 == 0:
            now = {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(average)
            net.eval()
            got = score(net, held)
            print(json.dumps({'step': step, 'minutes': round((time.time() - start) / 60, 1),
                              'train': {n: round(v, 4) for n, v in run.items()}, 'held': got}), flush=True)
            if got['shown'] + 1.5 * got['colour'] < best:
                best = got['shown'] + 1.5 * got['colour']
                torch.save({'net': net.state_dict(), 'step': step, 'held': got}, a.out)
            net.load_state_dict(now)


if __name__ == '__main__':
    main()
