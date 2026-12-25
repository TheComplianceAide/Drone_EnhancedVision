"""Pixel work of Clear Air, in two forms that must agree.

The video link sends brightness at full size and colour at half size, so the
picture is held the same way: ``y`` (1x1xHxW) and ``c`` (1x2xH/2xW/2), in code
units, BT.709.  Heights and widths are multiples of 16 (``padded``).

``TorchOps`` is the reference: plain tensor arithmetic that runs anywhere.
``ShaderOps`` does the full-size steps in one Metal pass each, which is what
keeps 1080p live on a laptop GPU.  Before the shaders are used every kernel is
run against the reference on a small picture (``verify``); if one is missing
or disagrees, the reference is used instead and the reason is reported.

Matrices map output pixels to input pixels, pixel centres on integers.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from clear_air_atmosphere import MAX_VEIL

COLOUR_DOUBT = 0.022             # one-sigma error of airlight colour and coded colour, relative
LUMA = (0.0722, 0.7152, 0.2126)
TO_YCC = np.array([[0.0722, 0.7152, 0.2126],
                   [0.5, -0.38543, -0.11457],
                   [-0.04585, -0.45415, 0.5]], dtype=np.float32) * 255.0     # rows Y Cb Cr, columns B G R
TO_BGR = np.linalg.inv(TO_YCC.astype(np.float64)).astype(np.float32)

# Layout of the control block, the one small upload each frame needs.
AIR, GAMMA, STRENGTH, EASE, POSE, BACK, POSE_HALF, BACK_HALF, SAME, COEF = 0, 3, 6, 7, 8, 17, 26, 35, 44, 56
HALF = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])


def padded(h, w):
    """Working size: a multiple of 16, and room for the largest filter."""
    return max(64, (h + 15) // 16 * 16), max(64, (w + 15) // 16 * 16)


def control_block(airlight, gamma, strength, coef, pose=None):
    """``coef`` is planes x cells: veil slope and offset, three tint planes,
    then the two sky planes.  ``pose`` maps memory pixels to frame pixels."""
    head = np.zeros(COEF, np.float32)
    head[AIR:AIR + 3], head[GAMMA:GAMMA + 3], head[STRENGTH] = airlight, gamma, strength
    head[EASE] = min(1.0, 2.0 * strength)
    pose = np.eye(3) if pose is None else pose
    back = np.linalg.inv(pose)
    half = np.linalg.inv(HALF)
    for at, m in ((POSE, pose), (BACK, back), (POSE_HALF, half @ pose @ HALF), (BACK_HALF, half @ back @ HALF),
                  (SAME, np.eye(3))):
        head[at:at + 9] = (m / m[2, 2]).ravel()
    return np.concatenate([head, np.asarray(coef, np.float32).ravel()])


def box(x, r):
    """Mean over ``2 r + 1`` squared with repeated borders, one direction at a time."""
    if r <= 0:
        return x
    k = 2 * r + 1
    x = F.avg_pool2d(F.pad(x, (r, r, 0, 0), mode='replicate'), (1, k), 1)
    return F.avg_pool2d(F.pad(x, (0, 0, r, r), mode='replicate'), (k, 1), 1)


def up(x, like):
    return F.interpolate(x, size=like.shape[-2:], mode='bilinear', align_corners=False)


def linear(x):
    """BT.709 code value -> linear light."""
    x = x.clamp_min(0.0)
    return torch.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1.0 / 0.45))


def encode(x):
    """Linear light -> BT.709 code value."""
    x = x.clamp_min(0.0)
    return torch.where(x < 0.018, 4.5 * x, 1.099 * x.clamp_min(1e-6) ** 0.45 - 0.099)


def shoulder(x, share=1.0):
    """Unit slope up to 0.72, then a smooth approach to 1."""
    k = 0.28
    return torch.where(x > 0.72, x + share * (0.72 + k * (1.0 - torch.exp(-(x - 0.72) / k)) - x), x)


class TorchOps:
    """Reference arithmetic."""
    name = 'reference'

    def __init__(self, device):
        self.device = device
        self.luma = torch.tensor(LUMA, device=device).view(1, 3, 1, 1)
        self.to_ycc = torch.from_numpy(TO_YCC).view(3, 3, 1, 1).to(device)
        self.to_bgr = torch.from_numpy(TO_BGR).view(3, 3, 1, 1).to(device)
        d = torch.tensor([1.0, 5.0, 10.0, 10.0, 5.0, 1.0], device=device) / 32.0
        self.down_x, self.down_y = d.view(1, 1, 1, 6), d.view(1, 1, 6, 1)
        self.K, self.cells = None, None
        self._lattice = {}

    def set_control(self, block, cells):
        """``cells`` is planes, rows, columns of the coefficient grid."""
        self.K, self.cells = torch.from_numpy(block).to(self.device), tuple(int(v) for v in cells)

    # -- shared by both forms ------------------------------------------------
    def bgr(self, ycc):
        return F.conv2d(ycc, self.to_bgr)

    def ycc(self, bgr):
        return F.conv2d(bgr, self.to_ycc)

    def down(self, x):
        """Half size through a binomial of the width of a unit Gaussian."""
        n, c, h, w = x.shape
        x = F.pad(x.reshape(n * c, 1, h, w), (2, 2, 2, 2), mode='replicate')
        x = F.conv2d(F.conv2d(x, self.down_x, stride=(1, 2)), self.down_y, stride=(2, 1))
        return x.reshape(n, c, h // 2, w // 2)

    # -- full-size steps -----------------------------------------------------
    def split(self, frame):
        """uint8 BGR frame -> brightness and half-size colour."""
        x = torch.from_numpy(frame).to(self.device).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
        return F.conv2d(x, self.to_ycc[:1]), F.conv2d(F.avg_pool2d(x, 2), self.to_ycc[1:])

    def _grid(self, at, h, w):
        """Input coordinates of every output pixel, and whether they lie inside."""
        if (h, w) not in self._lattice:
            ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32, device=self.device),
                                    torch.arange(w, dtype=torch.float32, device=self.device), indexing='ij')
            self._lattice[(h, w)] = xs, ys
        xs, ys = self._lattice[(h, w)]
        m = self.K[at:at + 9]
        d = m[6] * xs + m[7] * ys + m[8]
        x, y = (m[0] * xs + m[1] * ys + m[2]) / d, (m[3] * xs + m[4] * ys + m[5]) / d
        inside = ((x >= -0.01) & (x <= w - 0.99) & (y >= -0.01) & (y <= h - 0.99)).to(torch.float32)
        return x, y, inside[None, None]

    @staticmethod
    def _fetch(x, px, py):
        """Bilinear fetch with repeated borders.  The coordinates are clamped
        here because Metal builds before torch 2.11 refuse border padding."""
        h, w = x.shape[-2:]
        u, v = px.clamp(0.0, w - 1.0), py.clamp(0.0, h - 1.0)
        grid = torch.stack(((2.0 * u + 1.0) / w - 1.0, (2.0 * v + 1.0) / h - 1.0), -1)[None]
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False), u, v

    def warp(self, x, at, cubic=True):
        """Resample through the matrix at ``at`` of the control block.

        Catmull-Rom at fraction ``a`` equals bilinear at ``a`` followed by the
        second difference weighted with ``-a (1 - a) / 2``, in each direction.
        """
        px, py, _ = self._grid(at, *x.shape[-2:])
        out, u, v = self._fetch(x, px, py)
        if not cubic:
            return out
        a, b = u - torch.floor(u), v - torch.floor(v)
        p = F.pad(out, (1, 1, 0, 0), mode='replicate')
        out = out - 0.5 * a * (1.0 - a) * (p[..., :-2] + p[..., 2:] - 2.0 * out)
        p = F.pad(out, (0, 0, 1, 1), mode='replicate')
        return out - 0.5 * b * (1.0 - b) * (p[..., :-2, :] + p[..., 2:, :] - 2.0 * out)

    def inside(self, at, h, w):
        return self._grid(at, h, w)[2]

    def compare(self, y, picture):
        """Over 2x2 pixels: mean difference and mean squared difference."""
        d = y - picture
        return F.avg_pool2d(torch.cat([d, d * d], 1), 2)

    def merge(self, picture, y, rate, at):
        """Move the picture towards ``y`` by the half-size map ``rate``."""
        h, w = y.shape[-2:]
        r = rate if rate.shape[-2:] == (h, w) else up(rate, y)
        return picture + (y - picture) * r * self.inside(at, h, w)

    def view(self, now, picture, looks, at):
        """The memory seen from the current frame; a pixel seen once is shown
        exactly as decoded, not resampled."""
        look = looks if looks.shape[-2:] == now.shape[-2:] else up(looks, now)
        blend = ((look - 1.0) / 2.0).clamp(0.0, 1.0)
        return now + (self.warp(picture, at) - now) * blend

    def energy(self, y, half):
        """Mean square over 2x2 pixels of what ``half`` does not carry."""
        d = y - up(half, y)
        return F.avg_pool2d(d * d, 2)

    def _air(self):
        return self.K[AIR:AIR + 3].view(1, 3, 1, 1), self.K[GAMMA:GAMMA + 3].view(1, 3, 1, 1), self.K[STRENGTH]

    def _coef(self, first, count, like):
        n, h, w = self.cells
        x = self.K[COEF + first * h * w:COEF + (first + count) * h * w].view(1, count, h, w)
        return up(x, like)

    def clear(self, light):
        """Take the air out of linear light."""
        airlight, gamma, strength = self._air()
        c = self._coef(0, 5, light)
        guide = light[:, 1:2] / airlight[:, 1:2]
        veil = (c[:, 0:1] * guide + c[:, 1:2]).clamp(0.0, MAX_VEIL) * strength
        t = (1.0 - veil) ** gamma
        added = airlight * (1.0 - t + c[:, 2:5] * strength)
        # Light cannot be negative.  Close to that limit the subtraction eases
        # off, so a shadow stays a shadow with shape in it, not a black hole.
        # What it leaves in is air, so it stays as brightness without the
        # colour of the air.
        full = added / light.clamp_min(1e-4)
        share = torch.where(full > 0.80, 0.80 + 0.17 * torch.tanh(((full - 0.80) / 0.17).clamp_max(8.0)), full)
        left = light * (full.clamp_max(1.0) - share) / t
        clear = light * (1.0 - share) / t - left + (left * self.luma).sum(1, keepdim=True)
        # The airlight colour is known to about two percent.  Dividing by a
        # small ``t`` turns that into a colour cast of known size; colour that
        # does not rise above it is not evidence of anything, so it fades to
        # neutral while strong colour passes untouched.
        grey = (clear * self.luma).sum(1, keepdim=True)
        chroma = clear - grey
        doubt = (COLOUR_DOUBT * airlight[:, 1:2] * (1.0 - t[:, 1:2]) / t[:, 1:2]) ** 2
        strong = (chroma * chroma).mean(1, keepdim=True)
        return (grey + chroma * strong / (strong + doubt + 1e-9)).clamp_min(0.0)

    def lift(self, code):
        """Cleared brightness (linear) of a small picture in code values."""
        return (self.clear(linear(code)) * self.luma).sum(1, keepdim=True)

    def finish(self, code, exposure):
        """Code values -> cleared and exposed code values, all the same size."""
        return encode(shoulder(self.clear(linear(code)) * torch.exp2(exposure), self.K[EASE]))

    def develop(self, y, half, done, keep, exposure, change, crop):
        """The full-size picture as uint8 BGR.

        ``half`` is what the half-size level says about ``y`` and ``done`` the
        processed half-size picture; the detail between them is weighted with
        ``keep`` and joined on.  Restored brightness may pass the range of its
        neighbourhood only a little, so an edge gets steeper without growing a
        bright or dark outline."""
        ycc = up(done, y)
        high = F.max_pool2d(F.pad(y, (2, 2, 2, 2), mode='replicate'), 5, 1)
        low = -F.max_pool2d(F.pad(-y, (2, 2, 2, 2), mode='replicate'), 5, 1)
        slack = 0.18 * (high - low) + 0.5
        fine = ycc[:, 0:1] + (y - up(half, y)) * up(keep, y)
        fine = torch.minimum(torch.maximum(fine, low - slack), high + slack)
        code = self.bgr(torch.cat([fine, ycc[:, 1:3]], 1)).clamp(0.0, 1.0)
        out = self.finish(code, up(exposure, y)) + up(change, y)
        out = (out.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)[0, :, :crop[0], :crop[1]]
        return out.permute(1, 2, 0).contiguous().cpu().numpy()


METAL = """
#include <metal_stdlib>
using namespace metal;

constant float MAX_VEIL = %(max_veil)sf;
constant float DOUBT = %(doubt)sf;

struct Tap { uint a, b, c, d; float fx, fy; };

// Where pixel (x, y) of a w x h picture falls on a small sw x sh plane.
inline Tap tap(uint x, uint y, uint w, uint h, uint sw, uint sh) {
    float u = clamp((float(x) + 0.5f) * float(sw) / float(w) - 0.5f, 0.0f, float(sw - 1));
    float v = clamp((float(y) + 0.5f) * float(sh) / float(h) - 0.5f, 0.0f, float(sh - 1));
    uint x0 = uint(u), y0 = uint(v);
    uint x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
    Tap t;
    t.a = y0 * sw + x0; t.b = y0 * sw + x1; t.c = y1 * sw + x0; t.d = y1 * sw + x1;
    t.fx = u - float(x0); t.fy = v - float(y0);
    return t;
}
inline float take(device const float *p, uint start, Tap t) {
    float top = p[start + t.a] + (p[start + t.b] - p[start + t.a]) * t.fx;
    float low = p[start + t.c] + (p[start + t.d] - p[start + t.c]) * t.fx;
    return top + (low - top) * t.fy;
}
inline float3 take3(device const float *p, uint start, uint plane, Tap t) {
    return float3(take(p, start, t), take(p, start + plane, t), take(p, start + 2 * plane, t));
}
inline float grey_of(float3 v) { return dot(v, float3(0.0722f, 0.7152f, 0.2126f)); }

inline float to_linear(float x) {
    x = max(x, 0.0f);
    return x < 0.081f ? x / 4.5f : pow((x + 0.099f) / 1.099f, 1.0f / 0.45f);
}
inline float to_code(float x) {
    x = max(x, 0.0f);
    return x < 0.018f ? 4.5f * x : 1.099f * pow(x, 0.45f) - 0.099f;
}
inline float ease(float x, float share) {
    return x > 0.72f ? x + share * (0.72f + 0.28f * (1.0f - exp(-(x - 0.72f) / 0.28f)) - x) : x;
}

// Take the air out of one pixel of linear light.
inline float3 clear_pixel(float3 light, device const float *K, uint plane, Tap t) {
    float3 air = float3(K[0], K[1], K[2]);
    float strength = K[6];
    uint at = %(coef)du;
    float veil = clamp(take(K, at, t) * (light.y / air.y) + take(K, at + plane, t), 0.0f, MAX_VEIL) * strength;
    float3 tint = take3(K, at + 2 * plane, plane, t);
    float3 pass = float3(pow(1.0f - veil, K[3]), pow(1.0f - veil, K[4]), pow(1.0f - veil, K[5]));
    float3 kept, left;
    for (int i = 0; i < 3; ++i) {
        float added = air[i] * (1.0f - pass[i] + tint[i] * strength);
        float full = added / max(light[i], 1e-4f);
        float share = full > 0.80f ? 0.80f + 0.17f * tanh(min((full - 0.80f) / 0.17f, 8.0f)) : full;
        left[i] = light[i] * (min(full, 1.0f) - share) / pass[i];
        kept[i] = light[i] * (1.0f - share) / pass[i] - left[i];
    }
    kept = kept + grey_of(left);
    float grey = grey_of(kept);
    float3 chroma = kept - grey;
    float doubt = DOUBT * air.y * (1.0f - pass.y) / pass.y;
    float strong = dot(chroma, chroma) / 3.0f;
    float3 out = grey + chroma * (strong / (strong + doubt * doubt + 1e-9f));
    return max(out, float3(0.0f));
}
inline float3 finish_pixel(float3 code, float exposure, device const float *K, uint plane, Tap t) {
    float3 light = float3(to_linear(code.x), to_linear(code.y), to_linear(code.z));
    float3 v = clear_pixel(light, K, plane, t) * exp2(exposure);
    return float3(to_code(ease(v.x, K[7])), to_code(ease(v.y, K[7])), to_code(ease(v.z, K[7])));
}

inline float cubic(float d) {
    d = abs(d);
    if (d < 1.0f) return (1.5f * d - 2.5f) * d * d + 1.0f;
    if (d < 2.0f) return ((-0.5f * d + 2.5f) * d - 4.0f) * d + 2.0f;
    return 0.0f;
}
inline float2 through(device const float *m, uint x, uint y) {
    float fx = float(x), fy = float(y);
    float d = m[6] * fx + m[7] * fy + m[8];
    return float2((m[0] * fx + m[1] * fy + m[2]) / d, (m[3] * fx + m[4] * fy + m[5]) / d);
}
inline float within(float2 p, uint w, uint h) {
    return (p.x >= -0.01f && p.x <= float(w) - 0.99f && p.y >= -0.01f && p.y <= float(h) - 0.99f) ? 1.0f : 0.0f;
}
// Catmull-Rom value of a plane at p, borders repeated.
inline float sharp(device const float *p, float2 at, int w, int h) {
    float u = clamp(at.x, 0.0f, float(w - 1)), v = clamp(at.y, 0.0f, float(h - 1));
    int x0 = int(floor(u)), y0 = int(floor(v));
    float fx = u - float(x0), fy = v - float(y0), sum = 0.0f;
    if (fx == 0.0f && fy == 0.0f) return p[y0 * w + x0];
    for (int j = -1; j <= 2; ++j) {
        int row = clamp(y0 + j, 0, h - 1) * w;
        float line = 0.0f;
        for (int i = -1; i <= 2; ++i)
            line += p[row + clamp(x0 + i, 0, w - 1)] * cubic(fx - float(i));
        sum += line * cubic(fy - float(j));
    }
    return sum;
}

// One 2x2 block of the uint8 BGR frame: four brightness values, one colour.
kernel void split_frame(device const uchar *raw, device float *y, device float *c, constant uint &w, constant uint &h,
                        uint i [[thread_position_in_grid]]) {
    uint hw = w / 2, bx = i %% hw, by = i / hw;
    float3 sum = float3(0.0f);
    for (uint dy = 0; dy < 2; ++dy) {
        for (uint dx = 0; dx < 2; ++dx) {
            uint k = (2 * by + dy) * w + 2 * bx + dx;
            float3 v = float3(float(raw[3 * k]), float(raw[3 * k + 1]), float(raw[3 * k + 2]));
            y[k] = grey_of(v);
            sum = sum + v;
        }
    }
    sum = sum * 0.25f;
    c[i] = dot(sum, float3(0.5f, -0.38543f, -0.11457f));
    c[i + hw * (h / 2)] = dot(sum, float3(-0.04585f, -0.45415f, 0.5f));
}

kernel void warp_planes(device const float *src, device float *dst, device const float *K, constant uint &at,
                        constant uint &smooth, constant uint &w, constant uint &h,
                        uint i [[thread_position_in_grid]]) {
    uint size = w * h, plane = i / size, k = i %% size;
    float2 p = through(K + at, k %% w, k / w);
    device const float *from = src + plane * size;
    if (smooth == 0) {
        dst[i] = sharp(from, p, int(w), int(h));
        return;
    }
    float u = clamp(p.x, 0.0f, float(w - 1)), v = clamp(p.y, 0.0f, float(h - 1));
    uint x0 = uint(u), y0 = uint(v), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = u - float(x0), fy = v - float(y0);
    float top = from[y0 * w + x0] * (1.0f - fx) + from[y0 * w + x1] * fx;
    float low = from[y1 * w + x0] * (1.0f - fx) + from[y1 * w + x1] * fx;
    dst[i] = top * (1.0f - fy) + low * fy;
}

kernel void compare_pictures(device const float *y, device const float *picture, device float *out,
                             constant uint &w, constant uint &h, uint i [[thread_position_in_grid]]) {
    uint hw = w / 2, hh = h / 2, bx = i %% hw, by = i / hw;
    float d = 0.0f, dd = 0.0f;
    for (uint dy = 0; dy < 2; ++dy) {
        for (uint dx = 0; dx < 2; ++dx) {
            uint k = (2 * by + dy) * w + 2 * bx + dx;
            float e = y[k] - picture[k];
            d += e; dd += e * e;
        }
    }
    out[i] = 0.25f * d; out[i + hw * hh] = 0.25f * dd;
}

kernel void merge_look(device const float *picture, device const float *y, device const float *rate,
                       device float *out, device const float *K, constant uint &at, constant uint &w,
                       constant uint &h, constant uint &rw, constant uint &rh, uint i [[thread_position_in_grid]]) {
    uint size = w * h, k = i %% size, px = k %% w, py = k / w;
    float r = take(rate, 0, tap(px, py, w, h, rw, rh)) * within(through(K + at, px, py), w, h);
    out[i] = picture[i] + (y[i] - picture[i]) * r;
}

kernel void view_memory(device const float *now, device const float *picture, device const float *looks,
                        device float *out, device const float *K, constant uint &at, constant uint &w,
                        constant uint &h, constant uint &lw, constant uint &lh, uint i [[thread_position_in_grid]]) {
    uint size = w * h, k = i %% size, px = k %% w, py = k / w;
    float look = take(looks, 0, tap(px, py, w, h, lw, lh));
    float blend = clamp((look - 1.0f) / 2.0f, 0.0f, 1.0f);
    float then = blend > 0.0f ? sharp(picture + (i / size) * size, through(K + at, px, py), int(w), int(h)) : 0.0f;
    out[i] = now[i] + (then - now[i]) * blend;
}

kernel void fine_energy(device const float *y, device const float *half_, device float *out, constant uint &w,
                        constant uint &h, uint i [[thread_position_in_grid]]) {
    uint hw = w / 2, hh = h / 2, bx = i %% hw, by = i / hw;
    float sum = 0.0f;
    for (uint dy = 0; dy < 2; ++dy) {
        for (uint dx = 0; dx < 2; ++dx) {
            uint px = 2 * bx + dx, py = 2 * by + dy;
            float d = y[py * w + px] - take(half_, 0, tap(px, py, w, h, hw, hh));
            sum += d * d;
        }
    }
    out[i] = 0.25f * sum;
}

kernel void lift_small(device const float *code, device float *out, device const float *K, constant uint &w,
                       constant uint &h, constant uint &cw, constant uint &ch, uint i [[thread_position_in_grid]]) {
    uint size = w * h;
    float3 light = float3(to_linear(code[i]), to_linear(code[i + size]), to_linear(code[i + 2 * size]));
    out[i] = grey_of(clear_pixel(light, K, cw * ch, tap(i %% w, i / w, w, h, cw, ch)));
}

kernel void finish_small(device const float *code, device const float *exposure, device float *out,
                         device const float *K, constant uint &w, constant uint &h, constant uint &cw,
                         constant uint &ch, uint i [[thread_position_in_grid]]) {
    uint size = w * h;
    float3 v = finish_pixel(float3(code[i], code[i + size], code[i + 2 * size]), exposure[i], K, cw * ch,
                            tap(i %% w, i / w, w, h, cw, ch));
    out[i] = v.x; out[i + size] = v.y; out[i + 2 * size] = v.z;
}

kernel void develop_picture(device const float *y, device const float *half_, device const float *done,
                            device const float *keep, device const float *exposure, device const float *change,
                            device const float *K, device uchar *out, constant uint &w, constant uint &h,
                            constant uint &cw, constant uint &ch, constant uint &out_w,
                            uint i [[thread_position_in_grid]]) {
    uint px = i %% out_w, py = i / out_w;
    Tap two = tap(px, py, w, h, w / 2, h / 2), four = tap(px, py, w, h, w / 4, h / 4);
    float here = y[py * w + px], high = here, low = here;
    for (int dy = -2; dy <= 2; ++dy) {
        int row = clamp(int(py) + dy, 0, int(h) - 1) * int(w);
        for (int dx = -2; dx <= 2; ++dx) {
            float v = y[row + clamp(int(px) + dx, 0, int(w) - 1)];
            high = max(high, v); low = min(low, v);
        }
    }
    float slack = 0.18f * (high - low) + 0.5f;
    float3 ycc = take3(done, 0, (w / 2) * (h / 2), two);
    float fine = clamp(ycc.x + (here - take(half_, 0, two)) * take(keep, 0, two), low - slack, high + slack);
    float3 code = float3(fine * %(b0)sf + ycc.y * %(b1)sf + ycc.z * %(b2)sf,
                         fine * %(g0)sf + ycc.y * %(g1)sf + ycc.z * %(g2)sf,
                         fine * %(r0)sf + ycc.y * %(r1)sf + ycc.z * %(r2)sf);
    code = clamp(code, float3(0.0f), float3(1.0f));
    float3 v = finish_pixel(code, take(exposure, 0, four), K, cw * ch, tap(px, py, w, h, cw, ch));
    v = clamp(v + take3(change, 0, (w / 4) * (h / 4), four), float3(0.0f), float3(1.0f)) * 255.0f + 0.5f;
    out[3 * i] = uchar(v.x); out[3 * i + 1] = uchar(v.y); out[3 * i + 2] = uchar(v.z);
}
""" % dict(max_veil=MAX_VEIL, doubt=COLOUR_DOUBT, coef=COEF,
           **{'bgr'[r] + str(c): '%.9g' % TO_BGR[r, c] if '.' in '%.9g' % TO_BGR[r, c] or 'e' in '%.9g' % TO_BGR[r, c]
              else '%.9g.0' % TO_BGR[r, c] for r in range(3) for c in range(3)})


class ShaderOps(TorchOps):
    """Full-size steps as single Metal passes; everything else is inherited."""
    name = 'metal'

    def __init__(self, device, library=None):
        super().__init__(device)
        self.lib = torch.mps.compile_shader(METAL) if library is None else library

    def _new(self, *shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def split(self, frame):
        h, w = frame.shape[:2]
        y, c = self._new(1, 1, h, w), self._new(1, 2, h // 2, w // 2)
        self.lib.split_frame(torch.from_numpy(frame).to(self.device), y, c, w, h, threads=h * w // 4)
        return y, c

    def warp(self, x, at, cubic=True):
        h, w = x.shape[-2:]
        out = self._new(*x.shape)
        self.lib.warp_planes(x.contiguous(), out, self.K, at, 0 if cubic else 1, w, h, threads=x.numel())
        return out

    def compare(self, y, picture):
        h, w = y.shape[-2:]
        out = self._new(1, 2, h // 2, w // 2)
        self.lib.compare_pictures(y, picture, out, w, h, threads=h * w // 4)
        return out

    def merge(self, picture, y, rate, at):
        h, w = y.shape[-2:]
        out = self._new(*y.shape)
        self.lib.merge_look(picture, y.contiguous(), rate.contiguous(), out, self.K, at, w, h, rate.shape[-1],
                            rate.shape[-2], threads=y.numel())
        return out

    def view(self, now, picture, looks, at):
        h, w = now.shape[-2:]
        out = self._new(*now.shape)
        self.lib.view_memory(now.contiguous(), picture, looks.contiguous(), out, self.K, at, w, h, looks.shape[-1],
                             looks.shape[-2], threads=now.numel())
        return out

    def energy(self, y, half):
        h, w = y.shape[-2:]
        out = self._new(1, 1, h // 2, w // 2)
        self.lib.fine_energy(y, half.contiguous(), out, w, h, threads=h * w // 4)
        return out

    def lift(self, code):
        h, w = code.shape[-2:]
        out = self._new(1, 1, h, w)
        self.lib.lift_small(code.contiguous(), out, self.K, w, h, self.cells[2], self.cells[1], threads=h * w)
        return out

    def finish(self, code, exposure):
        h, w = code.shape[-2:]
        out = self._new(1, 3, h, w)
        self.lib.finish_small(code.contiguous(), exposure.contiguous(), out, self.K, w, h, self.cells[2],
                              self.cells[1], threads=h * w)
        return out

    def develop(self, y, half, done, keep, exposure, change, crop):
        h, w = y.shape[-2:]
        out = self._new(crop[0], crop[1], 3, dtype=torch.uint8)
        self.lib.develop_picture(y, half.contiguous(), done.contiguous(), keep.contiguous(), exposure.contiguous(),
                                 change.contiguous(), self.K, out, w, h, self.cells[2], self.cells[1], crop[1],
                                 threads=crop[0] * crop[1])
        return out.cpu().numpy()


def verify(ops, seed=5):
    """Run every full-size step of ``ops`` against the reference on the CPU.

    Returns ``{step: largest difference}`` in code units (or the step's own
    unit) and raises ``RuntimeError`` naming the first step that disagrees."""
    ref = TorchOps(torch.device('cpu'))
    rng = np.random.default_rng(seed)
    h, w, cells = 96, 160, (7, 14, 21)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wave = 120 + 60 * np.sin(xx / 9.0) * np.cos(yy / 7.0) + 0.3 * yy
    frame = np.clip(wave[..., None] * [1.0, 0.95, 0.85] + rng.normal(0, 3, (h, w, 3)), 0, 255).astype(np.uint8)
    frame[20:30, 40:60], frame[60:70, 100:120], frame[70:80, 20:40] = 0, 255, (20, 30, 220)
    ramp = np.linspace(0.8, 0.1, cells[1])[:, None] * np.ones((1, cells[2]))
    coef = np.stack([0.15 * np.ones_like(ramp), ramp - 0.1, 0.02 * ramp, 0 * ramp, 0.01 * ramp, 0 * ramp, 1 - ramp])
    turn = math.radians(0.7)
    pose = np.array([[math.cos(turn), -math.sin(turn), 2.3], [math.sin(turn), math.cos(turn), -1.6], [1e-6, 2e-6, 1.0]])
    block = control_block((0.70, 0.66, 0.62), (1.15, 1.0, 0.88), 0.97, coef, pose)
    for o in (ref, ops):
        o.set_control(block, cells)
    found = {}

    def same(name, a, b, limit, share=1.0):
        a, b = (torch.as_tensor(v).to('cpu', torch.float32) for v in (a, b))
        d = (a - b).abs().flatten()
        worst = float(d.max()) if share >= 1.0 else float(d.kthvalue(max(1, int(share * d.numel()))).values)
        found[name] = worst
        if a.shape != b.shape or not math.isfinite(worst) or worst > limit:
            raise RuntimeError('GPU step "%s" differs from the reference by %.4g (limit %.4g)' % (name, worst, limit))

    y, c = ref.split(frame)
    dev = lambda v: v.to(ops.device)
    for name, a, b in zip(('brightness', 'colour'), ref.split(frame), ops.split(frame)):
        same(name, a, b, 0.01)
    soft = box(y, 2)
    # The reference takes its second difference from neighbouring outputs, so
    # the two are equal only where the picture is smooth.
    same('resample', ref.warp(soft, POSE), ops.warp(dev(soft), POSE), 0.6, 0.98)
    same('resample colour', ref.warp(c, POSE_HALF, False), ops.warp(dev(c), POSE_HALF, False), 0.05)
    same('compare', ref.compare(y, soft), ops.compare(dev(y), dev(soft)), 0.5)
    rate = 0.2 + 0.6 * torch.rand(1, 1, h // 2, w // 2, generator=torch.Generator().manual_seed(seed))
    same('merge', ref.merge(soft, y, rate, POSE), ops.merge(dev(soft), dev(y), dev(rate), POSE), 0.02, 0.999)
    same('view', ref.view(y, soft, 1 + 3 * rate, BACK), ops.view(dev(y), dev(soft), dev(1 + 3 * rate), BACK), 0.6, 0.98)
    half = ref.down(y)
    same('half size', half, ops.down(dev(y)), 0.02)
    same('box mean', box(y, 6), box(dev(y), 6), 0.05)
    same('fine energy', ref.energy(y, half), ops.energy(dev(y), dev(half)), 0.5)
    code = ref.bgr(ref.down(torch.cat([half, c], 1))).clamp(0.0, 1.0)
    exposure = 0.4 * torch.sin(torch.arange(h * w // 16, dtype=torch.float32) / 40.0).view(1, 1, h // 4, w // 4)
    same('lift', 255 * ref.lift(code), 255 * ops.lift(dev(code)), 0.15)
    same('finish', 255 * ref.finish(code, exposure), 255 * ops.finish(dev(code), dev(exposure)), 0.15)
    done, keep = torch.cat([half, c], 1), 0.5 + rate
    change = 0.03 * torch.cat([exposure, -exposure, 0.5 * exposure], 1)
    a = ref.develop(y, half, done, keep, exposure, change, (h - 3, w - 5))
    b = ops.develop(dev(y), dev(half), dev(done), dev(keep), dev(exposure), dev(change), (h - 3, w - 5))
    same('develop', a.astype(np.float32), b.astype(np.float32), 1.0)
    return found


def best_ops(device):
    """The shaders if they are present and agree, else the reference.
    Returns ``(ops, note)``; ``note`` is empty when nothing is wrong."""
    if device.type != 'mps':
        return TorchOps(device), ''
    if not hasattr(torch.mps, 'compile_shader'):
        return TorchOps(device), 'This torch build has no Metal shaders: running the slower path'
    try:
        ops = ShaderOps(device)
        verify(ops)
        return ops, ''
    except (RuntimeError, AttributeError, TypeError, SyntaxError, ValueError) as exc:
        note = 'Metal shaders not used (%s): running the slower path' % str(exc).strip().splitlines()[0]
        print('Clear Air: ' + note, flush=True)
        slower = TorchOps(device)
        verify(slower)                          # what both paths share must be right too, or the app stops
        return slower, note
