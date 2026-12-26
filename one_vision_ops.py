"""The arithmetic around the nets of One Vision, written twice.

``Plain`` is the reference in PyTorch.  ``Fused`` does the same steps as single
Metal passes: fitting and resampling the past takes a few hundred small
operations in PyTorch, and on an Apple GPU starting each of them costs more than
its arithmetic.  ``verify`` compares the two at start-up and in the tests; change
both together.

Matrices map output pixels to source pixels, centres on integers.  Light is
``(a, b)``: the earlier picture shows ``a * present + b``.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

import fable_view_gpu as G
import one_vision_watch as watch
import one_vision_zoom as zoom

VIDEO = 219.0 / 255.0           # range of the link's brightness, of ours
TINT = 224.0 / 255.0 / 255.0    # the same for its colour, as a share
EARLY, LATE = watch.LAGS.index(3), watch.LAGS.index(16)      # whose colour the movement net compares with the present
COLOUR = np.array([[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1.0]])      # pixel -> pixel of the half-size colour


class Plain:
    name = 'torch'

    def __init__(self, device):
        self.device, self.grids, self.basis = torch.device(device), G.GridCache(torch.device(device)), {}

    # -- fitting -----------------------------------------------------------------
    def fit_start(self, now):
        """What of the present picture every round needs: 1 x 1 x h x w, as
        ``coarse`` makes it."""
        h, w = now.shape[-2:]
        if (h, w) not in self.basis:
            y = (torch.arange(h, device=self.device, dtype=torch.float32) - (h - 1) / 2) * (2.0 / w)
            x = (torch.arange(w, device=self.device, dtype=torch.float32) - (w - 1) / 2) * (2.0 / w)
            self.basis[h, w] = torch.meshgrid(y, x, indexing='ij')
        yy, xx = self.basis[h, w]
        around = F.pad(now, (1, 1, 1, 1), mode='replicate')[0, 0]
        gx = 0.5 * (around[1:-1, 2:] - around[1:-1, :-2])
        gy = 0.5 * (around[2:, 1:-1] - around[:-2, 1:-1])
        edge = torch.zeros_like(gx)
        edge[3:-3, 3:-3] = 1.0
        radial = gx * xx + gy * yy
        level = (now[0, 0] - 128.0) / 128.0
        J = torch.stack([gx * xx, gx * yy, gx, gy * xx, gy * yy, gy, radial * xx, radial * yy, level * 32.0, torch.full_like(gx, 32.0)])
        return now, edge, J.view(10, -1)

    def fit_round(self, start, others, backs, lights, rough=None):
        """Normal equations of one round, K x 10 x 14: matrix, right side,
        robust cost, mean difference, and how far the rest differs.
        ``others``: K x 1 x h x w.  ``rough`` is what is known of the last two
        from the round before; without it they are measured first."""
        calm, edge, J = start
        h, w = calm.shape[-2:]
        systems = []
        for k, (other, back, (a, b)) in enumerate(zip(others, backs, lights)):
            grid, valid = self.grids.grid(back, (h, w), (h, w))
            moved = G.sample(other[None], grid, 'bilinear')
            r = ((moved - b) / a - calm)[0, 0]
            use = valid[0, 0] * edge
            count = use.sum().clamp_min(1.0)
            mean = (r * use).sum() / count if rough is None else torch.tensor(rough[0][k], dtype=r.dtype, device=r.device)
            r = r - mean
            far = (r.abs() * use).sum() / count
            spread = 1.5 + 2.0 * (far if rough is None else rough[1][k])
            q = (use / (1.0 + (r / spread) ** 2) ** 2).view(1, -1)
            last = (torch.log1p((r / 4.0) ** 2) * use).sum() / count
            systems.append(torch.cat([(J * q) @ J.T, ((J * q) @ r.view(-1, 1)), last.expand(10, 1), mean.expand(10, 1), far.expand(10, 1)], 1))
        return torch.stack(systems).cpu().numpy().astype(np.float64)

    # -- the past on the present -----------------------------------------------
    def lay(self, y, c, past, real=None):
        """``past``: (y, c, back, light) per frame, ``None`` for the present
        one.  K x 1 x H x W and K x 2 x H/2 x W/2; what an earlier frame did
        not show is taken from the present one.  ``real``: rows and columns
        that were decoded; what was added behind them shows nothing."""
        h, w = y.shape[-2:]
        real = (h, w) if real is None else real
        part = tuple((v + 1) // 2 for v in real)
        ys, cs = [], []
        for p in past:
            if p is None:
                ys.append(y)
                cs.append(c)
                continue
            py, pc, back, (a, b) = p
            grid, _ = self.grids.grid(back, (h, w), (h, w))
            _, valid = self.grids.grid(back, (h, w), real)
            ys.append(torch.where(valid > 0.5, (G.sample(py, grid, 'bicubic') - b) / a, y))
            half, _ = self.grids.grid(COLOUR @ back @ np.linalg.inv(COLOUR), (h // 2, w // 2), (h // 2, w // 2))
            _, near = self.grids.grid(COLOUR @ back @ np.linalg.inv(COLOUR), (h // 2, w // 2), part)
            cs.append(torch.where(near > 0.5, G.sample(pc, half, 'bilinear') / a, c))
        return torch.cat(ys), torch.cat(cs)

    def asked(self, ys, cs):
        """What the movement net is asked about: brightness of the frames, colour now and its change."""
        luma = (ys.view(1, len(ys), *ys.shape[-2:]) * VIDEO + 16.0) / 255.0
        colour = cs * TINT
        return luma, torch.cat([colour[:1], colour[EARLY:EARLY + 1] - colour[:1], colour[LATE:LATE + 1] - colour[:1]], 1)

    def seen(self, ys, cs):
        """The same as the net takes it in: 1 x ``watch.INPUTS`` x H/4 x W/4."""
        return watch.pack(*self.asked(ys, cs))

    def blend(self, ys, cs, share):
        """The weighted mean the movement net asked for, and how many frames
        went into it.  ``share``: 1 x 4K x H/4 x W/4."""
        n = len(ys)
        s = F.pixel_shuffle(torch.softmax(share.view(n, 4, *share.shape[-2:]), 0), 2)
        full = F.interpolate(s, scale_factor=2, mode='bilinear', align_corners=False)
        return (ys * full).sum(0, keepdim=True), (cs * s).sum(0, keepdim=True), 1.0 / (s * s).sum(0, keepdim=True)

    # -- the zoom window -----------------------------------------------------------
    def window(self, past, side, real=None, colour=True):
        """Frames on the double grid, the present one first: (y, c, matrix,
        light) each.  n x 1 x S x S and n x 2 x S x S, S = 2 * side.  ``real``:
        as for ``lay``, or a list with one for every frame.  ``colour``: ``None`` instead without it."""
        S = 2 * side
        ys, cs = [], []
        for k, (y, c, m, (a, b)) in enumerate(past):
            grid, _ = self.grids.grid(m, (S, S), y.shape[-2:])
            _, valid = self.grids.grid(m, (S, S), (real[k] if isinstance(real, list) else real) or y.shape[-2:])
            v = (G.sample(y, grid, 'bicubic') - b) / a
            ys.append(v if k == 0 else torch.where(valid > 0.5, v, ys[0]))
            if colour:
                half, _ = self.grids.grid(COLOUR @ m, (S, S), c.shape[-2:])
                u = G.sample(c, half, 'bilinear') / a
                cs.append(u if k == 0 else torch.where(valid > 0.5, u, cs[0]))
        return torch.cat(ys), torch.cat(cs) if colour else None

    def phase(self, maps, side):
        """Where the pixels of every frame lie, seen from every second pixel
        of the double grid: 1 x 4n x side x side, sine and cosine."""
        ax = torch.arange(side, device=self.device, dtype=torch.float32) * 2.0
        yy, xx = torch.meshgrid(ax, ax, indexing='ij')
        out = []
        for m in map(whole_off, maps):
            z = m[2, 0] * xx + m[2, 1] * yy + m[2, 2]
            turns = [2 * math.pi * (m[k, 0] * xx + m[k, 1] * yy + m[k, 2]) / z for k in (0, 1)]
            out += [torch.sin(v) for v in turns] + [torch.cos(v) for v in turns]
        return torch.stack(out)[None]

    def zoomed(self, luma, cs, share, taps):
        """The picture the zoom net asked for: brightness 0..1, colour, and
        how many frames went into it on average.  ``luma``: 1 x n x S x S."""
        n, side = len(cs), share.shape[-1]
        made = zoom.make(luma, share, taps)
        s = F.pixel_shuffle(torch.softmax(share.view(1, n, 4, side, side), 1).view(-1, 4, side, side), 2)
        return made, (cs * s).sum(0, keepdim=True), (1.0 / (s * s).sum(0)).mean()

    # -- the sheet all answers are laid on, fixed to the ground ---------------------
    def recall(self, sheet, m, now, colour):
        """What the sheet, 1 x 4 x T x T, shows in the window: brightness and colour, 1 x 3 x S x S, how many
        answers are in it, and by what factor it was made brighter to match the present exposure.  Where it shows
        nothing: the present frame, and none.  ``m``: pixel of the window's double grid -> pixel of the sheet."""
        S, T = now.shape[-1], sheet.shape[-1]
        grid, valid = self.grids.grid(m, (S, S), (T, T))
        v = G.sample(sheet, grid, 'bicubic')
        many = v[:, 3:].clamp(0.0, zoom.OLDEST) * valid
        many = many * (many > 0.05)
        return self._matched(torch.where(many > 0, v[:, :3], torch.cat([now, colour], 1)), many, now)

    def _matched(self, old, many, now):
        gain = zoom.brighter(now, old[:, :1], many)
        old = torch.where(many > 0, old * gain, old)
        return torch.cat([old[:, :1].clamp(0.0, 1.0), old[:, 1:]], 1), many, gain

    def lay_down(self, sheet, m, gain, made, colour, weight):
        """The sheet with one more answer: ``made``, 1 x 1 x S x S, and its ``colour``.  ``gain`` from ``recall``."""
        S, T = made.shape[-1], sheet.shape[-1]
        grid, valid = self.grids.grid(np.linalg.inv(m), (T, T), (S, S))
        v = G.sample(torch.cat([made, colour], 1), grid, 'bicubic')
        return zoom.kept(sheet, gain, torch.cat([v[:, :1].clamp(0.0, 1.0), v[:, 1:]], 1), valid, weight)

    def turned(self, sheet, m):
        """The sheet on another grid.  ``m``: pixel of the new one -> pixel of this one."""
        T = sheet.shape[-1]
        grid, valid = self.grids.grid(m, (T, T), (T, T))
        v = G.sample(sheet, grid, 'bicubic')
        return torch.cat([v[:, :1].clamp(0.0, 1.0), v[:, 1:3], v[:, 3:].clamp(0.0, zoom.MOST) * valid], 1)

    def seen2(self, stack, many):
        """The pictures as the second zoom net takes them in."""
        return zoom.pack2(stack, many, None)[0]

    def zoomed2(self, stack, cs, share, taps, filters, many):
        """What the second zoom net asked for: the answer for the sheet, the picture to be shown, its colour, and how
        many pictures went into it on average.  ``stack``: 1 x n x S x S, the sheet last; ``cs``: n x 2 x S x S."""
        made, shown, s = zoom.make2(stack, share, taps.float(), filters, many)
        s = s.transpose(0, 1)
        return made, shown, (cs * s).sum(0, keepdim=True), (1.0 / (s * s).sum(0)).mean()


def coarse(y):
    """The picture the fit works on: a quarter of the size, a little blurred."""
    small = F.avg_pool2d(y, 4)
    return F.avg_pool2d(F.pad(small, (1, 1, 1, 1), mode='replicate'), 3, 1).contiguous()


def whole_off(m):
    """The matrix without whole pixels, which say nothing in a phase and would
    cost precision."""
    m = np.array(m, np.float64)
    m = m / m[2, 2]
    m[:2] -= np.floor(m[:2, 2:3]) * m[2:3]
    return m


METAL = """
#include <metal_stdlib>
using namespace metal;

constant float AWAY = 1.0e9f;

struct Tap { uint a, b, c, d; float fx, fy; };

// Where pixel (x, y) of a w x h picture falls on a half-size plane.
inline Tap halfway(uint x, uint y, uint hw, uint hh) {
    float u = clamp(0.5f * float(x) - 0.25f, 0.0f, float(hw - 1)), v = clamp(0.5f * float(y) - 0.25f, 0.0f, float(hh - 1));
    uint x0 = uint(u), y0 = uint(v), x1 = min(x0 + 1, hw - 1), y1 = min(y0 + 1, hh - 1);
    Tap t;
    t.a = y0 * hw + x0; t.b = y0 * hw + x1; t.c = y1 * hw + x0; t.d = y1 * hw + x1;
    t.fx = u - float(x0); t.fy = v - float(y0);
    return t;
}
inline float take(device const float *p, Tap t) {
    float top = p[t.a] + (p[t.b] - p[t.a]) * t.fx, low = p[t.c] + (p[t.d] - p[t.c]) * t.fx;
    return top + (low - top) * t.fy;
}
inline float2 through(constant float *m, float x, float y) {
    float d = 1.0f / (m[6] * x + m[7] * y + m[8]);
    return float2((m[0] * x + m[1] * y + m[2]) * d, (m[3] * x + m[4] * y + m[5]) * d);
}
inline bool within(float2 p, uint w, uint h) {
    return p.x >= -0.001f && p.x <= float(w - 1) + 0.001f && p.y >= -0.001f && p.y <= float(h - 1) + 0.001f;
}
inline float soft(device const float *p, float2 at, uint w, uint h) {
    float u = clamp(at.x, 0.0f, float(w - 1)), v = clamp(at.y, 0.0f, float(h - 1));
    uint x0 = uint(u), y0 = uint(v), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = u - float(x0), fy = v - float(y0);
    float top = p[y0 * w + x0] + (p[y0 * w + x1] - p[y0 * w + x0]) * fx;
    float low = p[y1 * w + x0] + (p[y1 * w + x1] - p[y1 * w + x0]) * fx;
    return top + (low - top) * fy;
}
// The cubic of PyTorch (-0.75), which the nets were trained on.
inline float bend(float d) {
    d = abs(d);
    if (d < 1.0f) return (1.25f * d - 2.25f) * d * d + 1.0f;
    if (d < 2.0f) return ((-0.75f * d + 3.75f) * d - 6.0f) * d + 3.0f;
    return 0.0f;
}
inline float sharp(device const float *p, float2 at, int w, int h) {
    float bx = floor(at.x), by = floor(at.y), fx = at.x - bx, fy = at.y - by, sum = 0.0f;
    int x0 = int(bx), y0 = int(by);
    float a = bend(fx + 1.0f), b = bend(fx), c = bend(1.0f - fx), d = bend(2.0f - fx);
    int xa = clamp(x0 - 1, 0, w - 1), xb = clamp(x0, 0, w - 1), xc = clamp(x0 + 1, 0, w - 1), xd = clamp(x0 + 2, 0, w - 1);
    for (int j = -1; j <= 2; ++j) {
        int row = clamp(y0 + j, 0, h - 1) * w;
        sum += (p[row + xa] * a + p[row + xb] * b + p[row + xc] * c + p[row + xd] * d) * bend(fy - float(j));
    }
    return sum;
}

// Difference between an earlier picture laid on the present one and that one.
kernel void fit_residual(device const float *others, device const float *calm, device float *out, constant float *K,
                         constant uint &w, constant uint &h, uint3 g [[thread_position_in_grid]]) {
    uint size = w * h, plane = g.z, x = g.x, y = g.y, k = y * w + x, i = plane * size + k;
    constant float *m = K + 11 * plane;
    device const float *from = others + plane * size;
    float2 p = through(m, float(x), float(y));
    if (x < 3 || y < 3 || x + 3 >= w || y + 3 >= h || !within(p, w, h)) out[i] = AWAY;
    else out[i] = (soft(from, p, w, h) - m[10]) * m[9] - calm[k];
}
// The rest goes over pieces of a row: long enough to add up, short enough to
// keep the whole GPU busy.
kernel void fit_level(device const float *r, device float *out, constant uint &w, uint i [[thread_position_in_grid]]) {
    uint pieces = (w + 31) / 32, row = i / pieces, x0 = (i %% pieces) * 32;
    float sum = 0.0f, count = 0.0f;
    for (uint x = x0; x < min(x0 + 32, w); ++x) {
        float v = r[row * w + x];
        if (v < AWAY) { sum += v; count += 1.0f; }
    }
    out[2 * i] = sum; out[2 * i + 1] = count;
}
kernel void fit_spread(device const float *r, constant float *mean, device float *out, constant uint &w, constant uint &h,
                       uint i [[thread_position_in_grid]]) {
    uint pieces = (w + 31) / 32, row = i / pieces, x0 = (i %% pieces) * 32;
    float sum = 0.0f, middle = mean[row / h];
    for (uint x = x0; x < min(x0 + 32, w); ++x) {
        float v = r[row * w + x];
        if (v < AWAY) sum += abs(v - middle);
    }
    out[i] = sum;
}
// One piece's part of the normal equations: 55 numbers of the matrix, 10 of
// the right side, the cost, the count, and how far the rest differs.
kernel void fit_sums(device const float *r, device const float *calm, constant float *mean, constant float *spread,
                     device float *out, constant uint &w, constant uint &h, uint i [[thread_position_in_grid]]) {
    uint pieces = (w + 31) / 32, row = i / pieces, x0 = (i %% pieces) * 32, plane = row / h, y = row %% h;
    float s[68], J[10];
    for (int k = 0; k < 68; ++k) s[k] = 0.0f;
    float middle = mean[plane], wide = spread[plane], yy = (float(y) - 0.5f * float(h - 1)) * 2.0f / float(w);
    for (uint x = x0; x < min(x0 + 32, w); ++x) {
        float v = r[row * w + x];
        if (!(v < AWAY)) continue;
        v -= middle;
        s[66] += 1.0f; s[67] += abs(v);
        uint at = y * w + x;
        float gx = 0.5f * (calm[at + 1] - calm[at - 1]), gy = 0.5f * (calm[at + w] - calm[at - w]);
        float xx = (float(x) - 0.5f * float(w - 1)) * 2.0f / float(w), radial = gx * xx + gy * yy;
        J[0] = gx * xx; J[1] = gx * yy; J[2] = gx; J[3] = gy * xx; J[4] = gy * yy; J[5] = gy;
        J[6] = radial * xx; J[7] = radial * yy; J[8] = (calm[at] - 128.0f) * 0.25f; J[9] = 32.0f;
        float q = v / wide;
        q = 1.0f + q * q;
        q = 1.0f / (q * q);
        int n = 0;
        for (int a = 0; a < 10; ++a) {
            float g = J[a] * q;
            for (int b = a; b < 10; ++b) s[n++] += g * J[b];
            s[55 + a] += g * v;
        }
        s[65] += log(1.0f + v * v / 16.0f);
    }
    for (int k = 0; k < 68; ++k) out[68 * i + uint(k)] = s[k];
}

// Brightness of an earlier frame where the present one (or the window) has its
// pixels.  ``open``: also beyond the border, with the border repeated.
kernel void lay_luma(device const float *from, device const float *base, device float *out, constant float *K,
                     constant uint &at, constant uint &open, constant uint &w, constant uint &h, constant uint &ow, constant uint &oh, constant uint &rw, constant uint &rh,
                     uint2 g [[thread_position_in_grid]]) {
    constant float *m = K + 11 * at;
    uint i = g.y * ow + g.x;
    float2 p = through(m, float(g.x), float(g.y));
    out[at * ow * oh + i] = (open != 0 || within(p, rw, rh)) ? (sharp(from, p, int(w), int(h)) - m[10]) * m[9] : base[i];
}
// Colour, from the half-size planes; ``K`` maps to their pixels.
kernel void lay_colour(device const float *from, device const float *base, device float *out, constant float *K,
                       constant float *whole, constant uint &at, constant uint &open, constant uint &w, constant uint &h,
                       constant uint &ow, constant uint &oh, constant uint &fw, constant uint &fh, uint3 g [[thread_position_in_grid]]) {
    uint size = ow * oh, plane = g.z, i = plane * size + g.y * ow + g.x;
    float x = float(g.x), y = float(g.y);
    constant float *m = K + 11 * at;
    bool there = open != 0 || within(through(whole + 11 * at, x, y), fw, fh);
    out[2 * at * size + i] = there ? soft(from + plane * w * h, through(m, x, y), w, h) * m[9] : base[i];
}

kernel void blend_colour(device const float *cs, device const float *share, device float *s, device float *c, device float *looks,
                         constant uint &n, constant uint &hw, constant uint &hh, uint2 g [[thread_position_in_grid]]) {
    uint x = g.x, y = g.y, i = y * hw + x, size = hw * hh, cells = size / 4, cell = (y / 2) * (hw / 2) + x / 2, sub = 2 * (y %% 2) + x %% 2;
    float top = -1.0e9f, sum = 0.0f, u = 0.0f, v = 0.0f, q = 0.0f, e[16];
    for (uint k = 0; k < n; ++k) { e[k] = share[(4 * k + sub) * cells + cell]; top = max(top, e[k]); }
    for (uint k = 0; k < n; ++k) { e[k] = exp(e[k] - top); sum += e[k]; }
    for (uint k = 0; k < n; ++k) {
        float part = e[k] / sum;
        s[k * size + i] = part;
        u += part * cs[2 * k * size + i];
        v += part * cs[(2 * k + 1) * size + i];
        q += part * part;
    }
    c[i] = u; c[size + i] = v; looks[i] = 1.0f / q;
}
kernel void blend_luma(device const float *ys, device const float *s, device float *y, constant uint &n, constant uint &w,
                       constant uint &h, uint2 g [[thread_position_in_grid]]) {
    uint i = g.y * w + g.x;
    Tap t = halfway(g.x, g.y, w / 2, h / 2);
    float sum = 0.0f;
    for (uint k = 0; k < n; ++k) sum += ys[k * w * h + i] * take(s + k * (w / 2) * (h / 2), t);
    y[i] = sum;
}

kernel void net_input(device const float *ys, device const float *cs, device float *out, constant uint &n, constant uint &w,
                      constant uint &h, constant uint &early, constant uint &late, uint3 g [[thread_position_in_grid]]) {
    uint cw = w / 4, ch = h / 4, frames = 16 * n;
    float v;
    if (g.z < frames) {
        uint k = g.z / 16, sub = g.z %% 16, i = (4 * g.y + sub / 4) * w + 4 * g.x + sub %% 4;
        v = k == 0 ? (ys[i] * %(video)sf + 16.0f) / 127.5f - 1.0f : (ys[k * w * h + i] - ys[i]) * %(video)sf * 8.0f / 255.0f;
    } else {
        uint q = g.z - frames, c = q / 4, sub = q %% 4, hw = w / 2, size = hw * (h / 2);
        uint i = (2 * g.y + sub / 2) * hw + 2 * g.x + sub %% 2, plane = c %% 2;
        float first = cs[plane * size + i] * %(tint)sf;
        v = c < 2 ? 4.0f * first : 16.0f * (cs[(2 * (c < 4 ? early : late) + plane) * size + i] * %(tint)sf - first);
    }
    out[(g.z * ch + g.y) * cw + g.x] = clamp(v, -4.0f, 4.0f);
}

kernel void window_phase(constant float *K, device float *out, constant uint &side, uint3 g [[thread_position_in_grid]]) {
    uint plane = g.z, i = (plane * side + g.y) * side + g.x;
    float2 p = through(K + 11 * (plane / 4), 2.0f * float(g.x), 2.0f * float(g.y));
    float v = plane %% 2 == 0 ? p.x : p.y;
    v = 6.283185307179586f * (v - floor(v));
    out[i] = plane %% 4 < 2 ? sin(v) : cos(v);
}
kernel void window_filter(device const float *flat, device const float *now, device const float *taps, device float *out, constant uint &wide,
                          uint2 g [[thread_position_in_grid]]) {
    int S = int(wide), x = int(g.x), y = int(g.y);
    uint i = g.y * wide + g.x;
    uint cells = wide * wide / 4, cell = uint(y / 2) * (wide / 2) + uint(x / 2), sub = 2 * uint(y %% 2) + uint(x %% 2);
    float mean = 0.0f, sum = 0.0f, low = 1.0e9f, high = -1.0e9f, all = 0.0f, mean2 = 0.0f, all2 = 0.0f;
    uint k = 0;
    for (int dy = -%(reach)d; dy <= %(reach)d; ++dy) {
        int row = clamp(y + dy, 0, S - 1) * S;
        for (int dx = -%(reach)d; dx <= %(reach)d; ++dx) {
            int at = row + clamp(x + dx, 0, S - 1);
            float v = flat[at], g = taps[(4 * k + sub) * cells + cell];
            float v2 = now[at], g2 = taps[(4 * (k + %(taps)d) + sub) * cells + cell];
            sum += v * g + v2 * g2; mean += g; all += v; mean2 += g2; all2 += v2;
            low = min(low, v); high = max(high, v);
            ++k;
        }
    }
    // The weights are brought to a sum of nothing, and the pixel itself added.
    float v = flat[i] + sum - (mean * all + mean2 * all2) / %(taps)d.0f, room = %(room)sf * (high - low);
    out[i] = clamp(v, low - room, high + room);
}

// -- the sheet all answers are laid on ------------------------------------------
kernel void sheet_read(device const float *sheet, device const float *now, device const float *colour, device float *old, device float *many,
                       constant float *K, constant uint &T, constant uint &S, uint2 g [[thread_position_in_grid]]) {
    float2 p = through(K, float(g.x), float(g.y));
    uint i = g.y * S + g.x, size = S * S, all = T * T;
    float n = within(p, T, T) ? clamp(sharp(sheet + 3 * all, p, int(T), int(T)), 0.0f, %(oldest)sf) : 0.0f;
    bool there = n > 0.05f;
    many[i] = there ? n : 0.0f;
    old[i] = there ? sharp(sheet, p, int(T), int(T)) : now[i];
    old[size + i] = there ? sharp(sheet + all, p, int(T), int(T)) : colour[i];
    old[2 * size + i] = there ? sharp(sheet + 2 * all, p, int(T), int(T)) : colour[size + i];
}
kernel void sheet_lay(device const float *made, device const float *colour, device float *fresh, device float *there, constant float *K,
                      constant uint &S, constant uint &T, uint2 g [[thread_position_in_grid]]) {
    float2 p = through(K, float(g.x), float(g.y));
    uint i = g.y * T + g.x, all = T * T;
    bool in = within(p, S, S);
    there[i] = in ? 1.0f : 0.0f;
    fresh[i] = in ? clamp(sharp(made, p, int(S), int(S)), 0.0f, 1.0f) : 0.0f;
    fresh[all + i] = in ? sharp(colour, p, int(S), int(S)) : 0.0f;
    fresh[2 * all + i] = in ? sharp(colour + S * S, p, int(S), int(S)) : 0.0f;
}
kernel void sheet_turn(device const float *sheet, device float *out, constant float *K, constant uint &T, uint2 g [[thread_position_in_grid]]) {
    float2 p = through(K, float(g.x), float(g.y));
    uint i = g.y * T + g.x, all = T * T;
    out[i] = clamp(sharp(sheet, p, int(T), int(T)), 0.0f, 1.0f);
    out[all + i] = sharp(sheet + all, p, int(T), int(T));
    out[2 * all + i] = sharp(sheet + 2 * all, p, int(T), int(T));
    out[3 * all + i] = within(p, T, T) ? clamp(sharp(sheet + 3 * all, p, int(T), int(T)), 0.0f, %(most)sf) : 0.0f;
}
kernel void sheet_input(device const float *stack, device const float *many, device float *out, constant uint &n, constant uint &side,
                        uint3 g [[thread_position_in_grid]]) {
    uint S = 2 * side, k = g.z / 4, sub = g.z %% 4, i = (2 * g.y + sub / 2) * S + 2 * g.x + sub %% 2;
    float v;
    if (k == n) {
        i = 2 * g.y * S + 2 * g.x;
        v = (many[i] + many[i + 1] + many[i + S] + many[i + S + 1]) * (0.25f / %(oldest)sf);
    } else {
        v = clamp(k == 0 ? stack[i] * 2.0f - 1.0f : 8.0f * (stack[k * S * S + i] - stack[i]), -4.0f, 4.0f);
    }
    out[(g.z * side + g.y) * side + g.x] = v;
}
// The mean of the pictures by their shares, and the lowest and highest a frame that agrees shows here.
kernel void sheet_mean(device const float *stack, device const float *s, device const float *odd, device float *flat, device float *low, device float *high,
                       constant uint &n, constant uint &frames, constant uint &S, uint2 g [[thread_position_in_grid]]) {
    uint i = g.y * S + g.x, size = S * S, cell = (g.y / 2) * (S / 2) + g.x / 2;
    float sum = 0.0f, a = stack[i], b = stack[i];
    for (uint k = 0; k < n; ++k) {
        float v = stack[k * size + i];
        sum += v * s[k * size + i];
        if (k < frames && odd[k * size / 4 + cell] < 0.01f) { a = min(a, v); b = max(b, v); }
    }
    flat[i] = sum; low[i] = a; high[i] = b;
}
// No further beyond what is around in ``low`` and ``high`` than the share of their range that is allowed.
inline float bound(float v, device const float *low, device const float *high, int x, int y, int S) {
    float a = 1.0e9f, b = -1.0e9f;
    for (int dy = -2; dy <= 2; ++dy) {
        int row = clamp(y + dy, 0, S - 1) * S;
        for (int dx = -2; dx <= 2; ++dx) { int at = row + clamp(x + dx, 0, S - 1); a = min(a, low[at]); b = max(b, high[at]); }
    }
    float room = %(room)sf * (b - a);
    return clamp(v, a - room, b + room);
}
kernel void sheet_mix(device const float *flat, device const float *now, device const float *old, device const half *f, device const half *taps,
                      device const float *low, device const float *high, device float *out, constant uint &wide, uint2 g [[thread_position_in_grid]]) {
    int S = int(wide), x = int(g.x), y = int(g.y);
    uint i = g.y * wide + g.x, cells = wide * wide / 4, cell = (g.y / 2) * (wide / 2) + g.x / 2, sub = 2 * (g.y %% 2) + g.x %% 2, t = 0;
    float sum = 0.0f, u = flat[i], v = now[i], w = old[i];      // every filter adds up to nothing, so what is even may be taken off first
    half mix[%(kinds)d];
    for (uint k = 0; k < %(kinds)d; ++k) mix[k] = taps[(4 * k + sub) * cells + cell];
    for (int dy = -%(half)d; dy <= %(half)d; ++dy) {
        int row = clamp(y + dy, 0, S - 1) * S;
        for (int dx = -%(half)d; dx <= %(half)d; ++dx) {
            int at = row + clamp(x + dx, 0, S - 1);
            half a = half(0), b = half(0), c = half(0);
            for (uint k = 0; k < %(first)d; ++k) a += mix[k] * f[t + k];
            for (uint k = %(first)d; k < %(second)d; ++k) b += mix[k] * f[t + k];
            for (uint k = %(second)d; k < %(kinds)d; ++k) c += mix[k] * f[t + k];
            sum += float(a) * (flat[at] - u) + float(b) * (now[at] - v) + float(c) * (old[at] - w);
            t += %(kinds)d;
        }
    }
    out[i] = bound(bound(u + sum, flat, flat, x, y, S), low, high, x, y, S);
}
// How far a picture shows something else than the first one: ``zoom.denied`` in three steps.
kernel void sheet_half(device const float *x, device float *out, constant uint &w, constant uint &hw, constant uint &hh, uint3 g [[thread_position_in_grid]]) {
    int W = int(w), H = 2 * int(hh);
    device const float *p = x + g.z * w * uint(H);
    float sum = 0.0f;
    for (int j = -1; j <= 2; ++j) {
        int row = clamp(2 * int(g.y) + j, 0, H - 1) * W;
        for (int i = -1; i <= 2; ++i) sum += p[row + clamp(2 * int(g.x) + i, 0, W - 1)];
    }
    out[(g.z * hh + g.y) * hw + g.x] = sum / 16.0f;
}
kernel void sheet_off(device const float *s, device float *out, constant uint &w, constant uint &h, uint3 g [[thread_position_in_grid]]) {
    float a = 1.0e9f, b = -1.0e9f;
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        float v = s[uint(clamp(int(g.y) + j, 0, int(h) - 1)) * w + uint(clamp(int(g.x) + i, 0, int(w) - 1))];
        a = min(a, v); b = max(b, v);
    }
    uint at = g.y * w + g.x;
    out[g.z * w * h + at] = max(abs(s[g.z * w * h + at] - s[at]) - 0.03f - 0.5f * (b - a), 0.0f);
}
kernel void sheet_wide(device const float *s, device float *out, constant uint &w, constant uint &h, uint3 g [[thread_position_in_grid]]) {
    float b = 0.0f;
    device const float *p = s + g.z * w * h;
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i)
        b = max(b, p[uint(clamp(int(g.y) + j, 0, int(h) - 1)) * w + uint(clamp(int(g.x) + i, 0, int(w) - 1))]);
    out[(g.z * h + g.y) * w + g.x] = b;
}
// What is shown: the answer and the sheet (``zoom.mixed``), then its fine contrast (``zoom.crisp``).
kernel void sheet_trust(device const float *many, device const float *share, device const float *odd, device float *out, constant uint &side,
                        uint2 g [[thread_position_in_grid]]) {
    uint S = 2 * side, i = 2 * g.y * S + 2 * g.x, at = g.y * side + g.x;
    out[at] = 0.25f * (many[i] + many[i + 1] + many[i + S] + many[i + S + 1]) * max(exp(-200.0f * odd[side * side + at]), 1.0e-13f);
    float sum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx) {
        uint q = 2 * uint(clamp(int(g.y) + dy, 0, int(side) - 1)) * S + 2 * uint(clamp(int(g.x) + dx, 0, int(side) - 1));
        sum += share[q] + share[q + 1] + share[q + S] + share[q + S + 1];
    }
    out[side * side + at] = sum * 0.01f;
}
kernel void sheet_blend(device const float *made, device const float *old, device const float *told, device float *out, constant uint &side,
                        uint2 g [[thread_position_in_grid]]) {
    uint i = g.y * 2 * side + g.x;
    Tap t = halfway(g.x, g.y, side, side);
    float n = take(told, t), trust = take(told + side * side, t);
    out[i] = made[i] + min(%(how)sf * trust, %(upto)sf) * n / (n + 1.0f) * (old[i] - made[i]);
}
kernel void sheet_blur(device const float *a, device const float *b, device float *out, constant float *f, constant int &r, constant uint &S,
                       uint3 g [[thread_position_in_grid]]) {
    device const float *p = g.z == 0 ? a : b;
    float sum = 0.0f;
    for (int k = -r; k <= r; ++k) sum += f[k + r] * p[g.y * S + uint(clamp(int(g.x) + k, 0, int(S) - 1))];
    out[(g.z * S + g.y) * S + g.x] = sum;
}
kernel void sheet_fine(device const float *a, device const float *b, device const float *soft, device float *out, constant float *f, constant int &r,
                       constant uint &S, uint3 g [[thread_position_in_grid]]) {
    device const float *p = soft + g.z * S * S;
    float sum = 0.0f;
    for (int k = -r; k <= r; ++k) sum += f[k + r] * p[uint(clamp(int(g.y) + k, 0, int(S) - 1)) * S + g.x];
    uint i = g.y * S + g.x;
    out[g.z * S * S + i] = (g.z == 0 ? a[i] : b[i]) - sum;
}
kernel void sheet_power(device const float *fine, device float *out, constant uint &S, constant uint &q, uint3 g [[thread_position_in_grid]]) {
    device const float *p = fine + g.z * S * S;
    float sum = 0.0f;
    for (uint j = 0; j < 4; ++j) for (uint i = 0; i < 4; ++i) { float v = p[(4 * g.y + j) * S + 4 * g.x + i]; sum += v * v; }
    out[(g.z * q + g.y) * q + g.x] = sum / 16.0f;
}
kernel void sheet_gain(device const float *power, device float *out, constant uint &q, uint2 g [[thread_position_in_grid]]) {
    float has = 0.0f, want = 0.0f;
    for (int j = -2; j <= 2; ++j) for (int i = -2; i <= 2; ++i) {
        uint at = uint(clamp(int(g.y) + j, 0, int(q) - 1)) * q + uint(clamp(int(g.x) + i, 0, int(q) - 1));
        has += power[at]; want += power[q * q + at];
    }
    out[g.y * q + g.x] = clamp(%(gain)sf * (sqrt((want * 0.04f + 1.0e-6f) / (has * 0.04f + 1.0e-6f)) - %(from)sf), 0.0f, %(strongest)sf);
}
kernel void sheet_show(device const float *v, device const float *fine, device const float *gain, device const float *low, device const float *high,
                       device float *out, constant uint &S, constant uint &q, uint2 g [[thread_position_in_grid]]) {
    uint i = g.y * S + g.x;
    float k = soft(gain, float2(0.25f * float(g.x) - 0.375f, 0.25f * float(g.y) - 0.375f), q, q);
    out[i] = bound(v[i] + k * fine[i], low, high, int(g.x), int(g.y), int(S));
}
// ``zoom.kept``: the two pictures that are compared, then the new mean.
kernel void sheet_pair(device const float *sheet, device const float *gain, device const float *fresh, device const float *there, device float *out, constant uint &all,
                       uint i [[thread_position_in_grid]]) {
    float v = clamp(sheet[i] * gain[0], 0.0f, 1.0f);
    out[i] = there[i] > 0.5f ? fresh[i] : v;
    out[all + i] = sheet[3 * all + i] > 0.05f ? v : fresh[i];
}
kernel void sheet_keep(device const float *sheet, device const float *gain, device const float *fresh, device const float *there, device const float *odd, device float *out,
                       constant float &weight, constant uint &T, uint2 g [[thread_position_in_grid]]) {
    uint i = g.y * T + g.x, all = T * T;
    float q = there[i], n = sheet[3 * all + i] * (1.0f - q + q * exp(-200.0f * odd[all / 4 + (g.y / 2) * (T / 2) + g.x / 2]));
    q *= weight;
    float d = 1.0f / max(n + q, 1.0e-3f);
    for (uint k = 0; k < 3; ++k) {
        float v = sheet[k * all + i] * gain[0];
        out[k * all + i] = ((k == 0 ? clamp(v, 0.0f, 1.0f) : v) * n + fresh[k * all + i] * q) * d;
    }
    out[3 * all + i] = min(n + q, %(most)sf);
}
""" % dict(video=repr(VIDEO), tint=repr(TINT), reach=zoom.REACH, taps=zoom.TAPS, room=float(zoom.ROOM), oldest=float(zoom.OLDEST), most=float(zoom.MOST),
           how=zoom.HOW, upto=zoom.UP_TO, gain=zoom.GAIN, strongest=zoom.STRONGEST, **{'from': zoom.FROM},
           half=zoom.SIZE // 2, first=zoom.KINDS[0], second=sum(zoom.KINDS[:2]), kinds=sum(zoom.KINDS))


class Fused(Plain):
    name = 'metal'

    def __init__(self, device, library=None):
        super().__init__(device)
        self.lib = torch.mps.compile_shader(METAL) if library is None else library
        self.filters, self.bell = None, zoom.bell(zoom.FINE, 'cpu').tolist()

    def _new(self, *shape):
        return torch.empty(shape, dtype=torch.float32, device=self.device)

    def _maps(self, maps, lights):
        """Plain numbers, which travel inside the command.  A tensor made here
        would be a blocking upload: it waits for everything given to the GPU so far."""
        rows = [np.append((np.asarray(m, np.float64) / m[2][2]).ravel(), (1.0 / a, b)) for m, (a, b) in zip(maps, lights)]
        return np.concatenate(rows).tolist()

    def fit_start(self, now):
        return now.contiguous()

    def _sums(self, calm, others, K, mean=None, spread=None):
        """The sums of one round, n x 68, and the mean difference; all on the GPU."""
        n, h, w = len(others), *calm.shape[-2:]
        rows = h * ((w + 31) // 32)
        r, sums = self._new(n, h, w), self._new(n, rows, 68)
        self.lib.fit_residual(others, calm, r, K, w, h, threads=(w, h, n))
        if mean is None:
            level, far = self._new(n, rows, 2), self._new(n, rows)
            self.lib.fit_level(r, level, w, threads=n * rows)
            level = level.sum(1)
            count = level[:, 1].clamp_min(1.0)
            mean = (level[:, 0] / count).contiguous()
            self.lib.fit_spread(r, mean, far, w, h, threads=n * rows)
            spread = (1.5 + 2.0 * far.sum(1) / count).contiguous()
        self.lib.fit_sums(r, calm, mean, spread, sums, w, h, threads=n * rows)
        return sums.sum(1).contiguous(), mean

    def fit_round(self, calm, others, backs, lights, rough=None):
        n = len(backs)
        known = () if rough is None else ([float(v) for v in rough[0]], [1.5 + 2.0 * float(v) for v in rough[1]])
        got, mean = self._sums(calm, others.contiguous(), self._maps(backs, lights), *known)
        got = (torch.cat([got, mean[:, None]], 1) if rough is None else got).cpu().numpy().astype(np.float64)
        middle = got[:, 68] if rough is None else np.array(rough[0], np.float64)
        out = np.zeros((n, 10, 14))
        a, b = np.triu_indices(10)
        out[:, a, b] = out[:, b, a] = got[:, :55]
        count = np.maximum(got[:, 66], 1.0)
        out[:, :, 10] = got[:, 55:65]
        out[:, :, 11], out[:, :, 12], out[:, :, 13] = (v[:, None] for v in (got[:, 65] / count, middle, got[:, 67] / count))
        return out

    def lay(self, y, c, past, real=None):
        h, w = y.shape[-2:]
        rh, rw = (h, w) if real is None else real
        n, hh, hw = len(past), h // 2, w // 2
        ys, cs = self._new(n, 1, h, w), self._new(n, 2, hh, hw)
        eye = np.eye(3)
        lights = [(1.0, 0.0) if p is None else p[3] for p in past]
        K = self._maps([eye if p is None else p[2] for p in past], lights)
        half = self._maps([eye if p is None else COLOUR @ p[2] @ np.linalg.inv(COLOUR) for p in past], lights)
        y, c = y.contiguous(), c.contiguous()
        for k, p in enumerate(past):
            if p is None:
                ys[k], cs[k] = y[0], c[0]
                continue
            self.lib.lay_luma(p[0], y, ys, K, k, 0, w, h, w, h, rw, rh, threads=(w, h))
            self.lib.lay_colour(p[1], c, cs, half, half, k, 0, hw, hh, hw, hh, (rw + 1) // 2, (rh + 1) // 2, threads=(hw, hh, 2))
        return ys, cs

    def seen(self, ys, cs):
        n, h, w = len(ys), ys.shape[-2], ys.shape[-1]
        if n != len(watch.LAGS):
            return super().seen(ys, cs)
        out = self._new(1, watch.INPUTS, h // 4, w // 4)
        self.lib.net_input(ys.contiguous(), cs.contiguous(), out, n, w, h, EARLY, LATE, threads=(w // 4, h // 4, watch.INPUTS))
        return out

    def blend(self, ys, cs, share):
        n, h, w = len(ys), ys.shape[-2], ys.shape[-1]
        s, c, looks, y = self._new(n, 1, h // 2, w // 2), self._new(1, 2, h // 2, w // 2), self._new(1, 1, h // 2, w // 2), self._new(1, 1, h, w)
        self.lib.blend_colour(cs.contiguous(), share.contiguous(), s, c, looks, n, w // 2, h // 2, threads=(w // 2, h // 2))
        self.lib.blend_luma(ys.contiguous(), s, y, n, w, h, threads=(w, h))
        return y, c, looks

    def window(self, past, side, real=None, colour=True):
        S, n = 2 * side, len(past)
        ys, cs = self._new(n, 1, S, S), self._new(n, 2, S, S) if colour else None
        lights = [p[3] for p in past]
        K, half = self._maps([p[2] for p in past], lights), self._maps([COLOUR @ p[2] for p in past], lights)
        for k, (y, c, _, _) in enumerate(past):
            h, w = y.shape[-2:]
            rh, rw = (real[k] if isinstance(real, list) else real) or (h, w)
            self.lib.lay_luma(y.contiguous(), ys, ys, K, k, int(k == 0), w, h, S, S, rw, rh, threads=(S, S))
            if colour:
                self.lib.lay_colour(c.contiguous(), cs, cs, half, K, k, int(k == 0), w // 2, h // 2, S, S, rw, rh, threads=(S, S, 2))
        return ys, cs

    def phase(self, maps, side):
        out = self._new(1, 4 * len(maps), side, side)
        K = self._maps([whole_off(m) for m in maps], [(1.0, 0.0)] * len(maps))
        self.lib.window_phase(K, out, side, threads=(side, side, 4 * len(maps)))
        return out

    def zoomed(self, luma, cs, share, taps):
        n, S = len(cs), luma.shape[-1]
        s, c, looks, made = self._new(n, 1, S, S), self._new(1, 2, S, S), self._new(1, 1, S, S), self._new(1, 1, S, S)
        self.lib.blend_colour(cs.contiguous(), share.contiguous(), s, c, looks, n, S, S, threads=(S, S))
        flat = (luma.transpose(0, 1) * s).sum(0, keepdim=True).contiguous()
        self.lib.window_filter(flat, luma[:, :1].contiguous(), taps.contiguous(), made, S, threads=(S, S))
        return made, c, looks.mean()

    def recall(self, sheet, m, now, colour):
        S, T = now.shape[-1], sheet.shape[-1]
        old, many = self._new(1, 3, S, S), self._new(1, 1, S, S)
        self.lib.sheet_read(sheet, now.contiguous(), colour.contiguous(), old, many, self._maps([m], [(1.0, 0.0)]), T, S, threads=(S, S))
        return self._matched(old, many, now)

    def lay_down(self, sheet, m, gain, made, colour, weight):
        S, T = made.shape[-1], sheet.shape[-1]
        fresh, there, gain = self._new(1, 3, T, T), self._new(1, 1, T, T), gain.view(1).contiguous()
        self.lib.sheet_lay(made, colour, fresh, there, self._maps([np.linalg.inv(m)], [(1.0, 0.0)]), S, T, threads=(T, T))
        pair, out = self._new(1, 2, T, T), self._new(1, 4, T, T)
        self.lib.sheet_pair(sheet, gain, fresh, there, pair, T * T, threads=T * T)
        self.lib.sheet_keep(sheet, gain, fresh, there, self._denied(pair), out, float(weight), T, threads=(T, T))
        return out

    def _denied(self, stack):
        _, n, S, _ = stack.shape
        h, a, b, c = S // 2, *(self._new(1, n, S // 2, S // 2) for _ in range(3))
        self.lib.sheet_half(stack, a, S, h, h, threads=(h, h, n))
        self.lib.sheet_off(a, b, h, h, threads=(h, h, n))
        self.lib.sheet_wide(b, c, h, h, threads=(h, h, n))
        return c

    def turned(self, sheet, m):
        out, T = self._new(*sheet.shape), sheet.shape[-1]
        self.lib.sheet_turn(sheet, out, self._maps([m], [(1.0, 0.0)]), T, threads=(T, T))
        return out

    def seen2(self, stack, many):
        n, side = stack.shape[1], stack.shape[-1] // 2
        out = self._new(1, 4 * n + 1, side, side)
        self.lib.sheet_input(stack.contiguous(), many, out, n, side, threads=(side, side, 4 * n + 1))
        return out

    def zoomed2(self, stack, cs, share, taps, filters, many):
        n, S = len(cs), stack.shape[-1]
        side, stack = S // 2, stack.contiguous()
        odd = self._denied(stack)
        share = (share - 200.0 * odd.repeat_interleave(4, 1)).contiguous()
        s, c, looks = self._new(n, 1, S, S), self._new(1, 2, S, S), self._new(1, 1, S, S)
        self.lib.blend_colour(cs.contiguous(), share, s, c, looks, n, S, S, threads=(S, S))
        flat, low, high, made, shown = (self._new(1, 1, S, S) for _ in range(5))
        self.lib.sheet_mean(stack, s, odd, flat, low, high, n, len(zoom.LAGS2), S, threads=(S, S))
        if self.filters is None or self.filters[0] is not filters:
            self.filters = filters, (filters - filters.mean((2, 3), keepdim=True)).flatten(1).T.half().contiguous()
        now, sheet = stack[:, :1], stack[:, -1:].contiguous()
        self.lib.sheet_mix(flat, now, sheet, self.filters[1], taps.half().contiguous(), low, high, made, S, threads=(S, S))
        told, blend = self._new(1, 2, side, side), self._new(1, 1, S, S)
        self.lib.sheet_trust(many, s[-1:].contiguous(), self._denied(torch.cat([made, sheet], 1)), told, side, threads=(side, side))
        self.lib.sheet_blend(made, sheet, told, blend, side, threads=(S, S))
        soft, fine, q = self._new(1, 2, S, S), self._new(1, 2, S, S), S // 4
        power, gain = self._new(1, 2, q, q), self._new(1, 1, q, q)
        self.lib.sheet_blur(blend, now, soft, self.bell, len(self.bell) // 2, S, threads=(S, S, 2))
        self.lib.sheet_fine(blend, now, soft, fine, self.bell, len(self.bell) // 2, S, threads=(S, S, 2))
        self.lib.sheet_power(fine, power, S, q, threads=(q, q, 2))
        self.lib.sheet_gain(power, gain, q, threads=(q, q))
        self.lib.sheet_show(blend, fine, gain, low, high, shown, S, q, threads=(S, S))
        return made, shown, c, looks.mean()


def verify(ops, seed=5):
    """Every step of ``ops`` against the reference on the processor.  Returns
    the largest differences; raises ``RuntimeError`` naming the first step that
    disagrees."""
    ref = Plain('cpu')
    rng, dev, found = np.random.default_rng(seed), ops.device, {}

    def same(name, a, b, limit, share=1.0):
        a, b = (torch.as_tensor(v).cpu().double() for v in (a, b))
        worst = math.inf
        # A pixel on the border may fall on either side of it; none may be garbage or no number.
        if a.shape == b.shape and float((a - b).abs().max()) < 1000.0:
            d = (a - b).abs().flatten()
            worst = float(d.max() if share >= 1.0 else d.kthvalue(max(1, int(share * d.numel()))).values)
        found[name] = worst
        if not worst <= limit:
            raise RuntimeError('GPU step "%s" differs from the reference by %.4g (limit %.4g)' % (name, worst, limit))
    h, w = 96, 160
    soft = lambda a, k: F.avg_pool2d(F.pad(torch.from_numpy(a).float(), (k,) * 4, mode='reflect'), 2 * k + 1, 1)
    y = soft(rng.uniform(0, 255, (4, 1, h, w)), 2) * 2 - 100
    c = soft(rng.uniform(-90, 90, (4, 2, h // 2, w // 2)), 1)
    a = math.radians(0.8)
    turn = np.array([[math.cos(a), -math.sin(a), 2.3], [math.sin(a), math.cos(a), -1.7], [1e-5, -2e-5, 1.0]])
    backs = [turn, np.linalg.inv(turn), np.array([[1.01, 0, -3.4], [0, 1.01, 2.2], [0, 0, 1.0]])]
    lights = [(0.93, 4.0), (1.0, 0.0), (1.08, -3.0)]
    to = lambda v: v.to(dev)
    for name, rough in (('first fit', None), ('fit', ([0.0, 0.3, -0.2], [2.0, 9.0, 5.0]))):
        ra, rb = (o.fit_round(o.fit_start(v[:1]), v[1:], backs, lights, rough) for o, v in ((ref, y), (ops, to(y))))
        scale = np.sqrt(np.einsum('kii->ki', ra[:, :, :10]))
        same(name + ', matrix', ra[:, :, :10] / scale[:, :, None] / scale[:, None], rb[:, :, :10] / scale[:, :, None] / scale[:, None], 2e-3)
        same(name + ', right side', ra[:, :, 10] / scale, rb[:, :, 10] / scale, 2e-3 * float(np.abs(ra[:, :, 10] / scale).max()))
        same(name + ', cost', ra[:, :, 11:], rb[:, :, 11:], 0.02)
    past = [None] + [(y[k:k + 1], c[k:k + 1], b, l) for k, b, l in zip((1, 2, 3), backs, lights)]
    there = [None if p is None else (to(p[0]), to(p[1]), p[2], p[3]) for p in past]
    ys, cs = ref.lay(y[:1], c[:1], past, (h - 8, w))
    for name, p, q, limit in zip(('brightness of the past', 'colour of the past'), (ys, cs), ops.lay(to(y[:1]), to(c[:1]), there, (h - 8, w)), (0.05, 0.05)):
        same(name, p, q, limit, 0.998)               # a pixel exactly on the border may fall on either side
    share = 2 * torch.randn(1, 16, h // 4, w // 4, generator=torch.Generator().manual_seed(seed))
    for name, p, q in zip(('mean, brightness', 'mean, colour', 'mean, frames'), ref.blend(ys, cs, share), ops.blend(to(ys), to(cs), to(share))):
        same(name, p, q, 0.01)
    five = [torch.cat([v, v[:1].flip(-1)]) for v in (ys, cs)]
    same('input of the movement net', ref.seen(*five), ops.seen(*(to(v) for v in five)), 1e-4)
    side = 24
    dense = lambda x, y: np.array([[0.5, 0, x - 0.25], [0, 0.5, y - 0.25], [0, 0, 1.0]])
    maps = [dense(130, 0)] + [b @ dense(130, 0) for b in backs]
    past = [(y[k:k + 1], c[k:k + 1], m, l) for k, (m, l) in enumerate(zip(maps, [(1.0, 0.0)] + lights))]
    there = [(to(p[0]), to(p[1]), p[2], p[3]) for p in past]
    ys, cs = ref.window(past, side, (h - 8, w))
    for name, p, q in zip(('window, brightness', 'window, colour'), (ys, cs), ops.window(there, side, (h - 8, w))):
        same(name, p, q, 0.05, 0.998)
    same('window, phase', ref.phase(maps, side), ops.phase(maps, side), 2e-3)
    share, taps = (s * torch.randn(1, k, side, side, generator=torch.Generator().manual_seed(seed + k)) for s, k in ((2, 16), (0.2, 8 * zoom.TAPS)))
    luma = (ys / 255).clamp(0, 1).transpose(0, 1)
    for name, p, q, limit in zip(('zoom, brightness', 'zoom, colour', 'zoom, frames'), ref.zoomed(luma, cs, share, taps),
                                 ops.zoomed(to(luma), to(cs), to(share), to(taps)), (2e-4, 0.01, 0.01)):
        same(name, p, q, limit)
    # The sheet: read where the window is, asked about, mixed, laid down again, and moved to another grid.
    T, S, n = 72, 2 * side, len(zoom.LAGS2) + 1
    sheet = torch.cat([soft(rng.uniform(0, 1, (1, 1, T, T)), 1), soft(rng.uniform(-60, 60, (1, 2, T, T)), 1), soft(rng.uniform(-6, 18, (1, 1, T, T)), 3).clamp_min(0)], 1)
    m = turn @ np.array([[1.02, 0, 9.3], [0, 1.02, 11.2], [0, 0, 1.0]])
    seen = ref.recall(sheet, m, luma[:, :1], cs[:1])
    old, many, gain = seen
    for name, p, q, limit in zip(('sheet, seen', 'sheet, answers in it', 'sheet, exposure'), seen, ops.recall(to(sheet), m, to(luma[:, :1].contiguous()), to(cs[:1])), (0.05, 5e-3, 1e-3)):
        same(name, p, q, limit, 0.998)
    stack = torch.cat([(luma[:, :1] + 0.05 * soft(rng.normal(0, 1, (1, n - 1, S, S)), 1)).clamp(0, 1), old[:, :1].clamp(0, 1) * 0.2 + luma[:, :1] * 0.8], 1)
    colours = torch.cat([cs[:1] + k for k in range(n - 1)] + [old[:, 1:]])
    same('sheet, input of the net', ref.seen2(stack, many), ops.seen2(to(stack), to(many)), 1e-4)
    r = torch.Generator().manual_seed(seed + 1)
    share, taps, filters = 2 * torch.randn(1, 4 * n, side, side, generator=r), 0.3 * torch.randn(1, 4 * sum(zoom.KINDS), side, side, generator=r), 0.03 * torch.randn(sum(zoom.KINDS), 1, zoom.SIZE, zoom.SIZE, generator=r)
    answer = ref.zoomed2(stack, colours, share, taps, filters, many)
    for name, p, q, limit in zip(('sheet, answer', 'sheet, shown', 'sheet, colour', 'sheet, frames'), answer,
                                 ops.zoomed2(to(stack), to(colours), to(share), to(taps), to(filters), to(many)), (1e-3, 1e-3, 0.01, 0.01)):
        same(name, p, q, limit)
    same('sheet, laid down', ref.lay_down(sheet, m, gain, answer[0], answer[2], 0.25), ops.lay_down(to(sheet), m, to(gain), to(answer[0]), to(answer[2]), 0.25), 0.05, 0.998)
    same('sheet, moved', ref.turned(sheet, m), ops.turned(to(sheet), m), 0.05, 0.998)
    return found


def best(device):
    """``(ops, note)``: the kernels where they run and agree."""
    device = torch.device(device)
    if device.type != 'mps':
        return Plain(device), ''
    try:
        ops = Fused(device)
        verify(ops)
        return ops, ''
    except (RuntimeError, AttributeError, TypeError, SyntaxError, ValueError) as exc:
        note = 'One Vision kernels not used (%s): running the slower path' % str(exc).strip().splitlines()[0]
        print(note, flush=True)
        slower = Plain(device)
        verify(slower)
        return slower, note
