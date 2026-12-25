"""Self-calibrating atmosphere model for Clear Air.

The solver looks at one small copy of a decoded frame and works out what the
air between the camera and the ground added to it.  Nothing is learned and no
sky, horizon or user input is required.

Physics (linear light, per colour channel ``c``)::

    I_c(x) = J_c(x) * t_c(x) + A_c * (1 - t_c(x)),   t_c = exp(-g_c * tau(x))

``J`` is the scene without air, ``A`` the airlight and ``tau`` the optical
depth of the path, proportional to distance.  Four facts make it solvable from
a single picture:

1.  Dark-ray.  Every neighbourhood contains something nearly black (a shadow
    between leaves, a wheel, a window).  What such a point shows is the veil
    itself, ``A_c (1 - t_c)``.  Over the picture those points trace a curve in
    colour space that starts at black and ends at ``A``.
2.  One-parameter colour.  Scattering follows a power of wavelength, so the
    three channels share one exponent: ``g_c = (lambda_G / lambda_c)**alpha``.
3.  Affine inverse depth.  For any plane, seen by any pinhole camera at any
    tilt and roll, inverse distance is an affine function of pixel position.
    So ``u = 1/tau`` is a *straight ramp* across the ground, zero on the
    horizon even when the horizon is outside the frame.
4.  One-sided bound.  Radiance is not negative, so the veil can never exceed
    the picture.  The veil is therefore the largest surface of bounded slope
    that fits underneath the picture's dark level (its Pasch-Hausdorff
    envelope), capped by the ground ramp of fact 3.

``Atmosphere`` carries the estimate from frame to frame; ``solve`` is the
single-frame measurement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

# Effective wavelengths of the camera's B, G, R channels in nanometres.
WAVELENGTH_BGR = np.array([465.0, 540.0, 610.0])
ALPHA_PRIOR = 1.3            # continental aerosol
WORK_WIDTH = 480             # the solver sees a copy this wide
STAND_DARK = 0.35            # least darkness of a thing standing against the sky, share of the ground's
STAND_CRISP = 0.42           # step at most of the outline of a thing standing against the sky, share of its depth
CELL = 2                     # dark-level cell, in work pixels
MAX_VEIL = 0.94
LOST_VEIL = 0.70             # most that is taken out where nothing but air is left
AIR_COLOUR = np.log([1.08, 1.0, 0.92])      # usual colour of daylight haze, B G R
DAYLIGHT = 0.05              # spread of that colour, log
OTHER_AIR = (0.3, 0.06, 0.1) # any other air: spread from blue to brown and from green to magenta, log; how likely
MOSTLY_GROUND = (0.5, 0.1, 0.1)   # what looks like air is ground: share of ground, spread, log; how likely
ALPHA_SPREAD = (0.4, 0.7)    # spread of the exponent, for daylight haze and for any other air
AS_SEEN = 0.3                # how far the light is taken out in the colour it was seen in rather than in the air's
COLOUR_NOISE = (0.08, 0.5)   # error of the measured colour, log: at least, and per unit the windows disagree
COLOUR_DOUBT = (0.05, 0.6)   # what is still wrong with the colour of the added light, log; how colourful ground is
AIR_PRIOR = (0.55, 0.5)       # airlight in a daylight exposure: linear level, spread in stops
GROUND_SHARE = (0.28, 0.8)     # light of the ground itself as a share of the airlight, spread in stops
BANK_SLOPE = 1.2             # steepest change of a local bank against the ramp, per picture width
EDGE_GAIN = 0.65             # share of a step in the dark level the veil may follow at once
RAMP_ROOM = 1.5              # how much thicker than the ground ramp a local bank may be
SHADE_BLUE = 0.012           # blue that open shade may honestly show, relative to the airlight
MAX_TINT = 0.12              # largest local departure of the veil colour, relative


def decode_transfer(x):
    """BT.709 code value in [0, 1] -> linear light."""
    x = np.asarray(x, dtype=np.float32)
    return np.where(x < 0.081, x / 4.5, ((np.maximum(x, 0.0) + 0.099) / 1.099) ** (1.0 / 0.45)).astype(np.float32)


_LUT = decode_transfer(np.arange(256) / 255.0)


@dataclass
class AirEstimate:
    airlight: np.ndarray                 # B, G, R linear
    alpha: float                         # spectral exponent
    gamma: np.ndarray                    # per-channel optical depth ratio, G = 1
    plane: np.ndarray                    # u = p0 + p1 * X + p2 * Y
    veil: np.ndarray                     # hxw green veil fraction 1 - t_G, cell grid
    guide: np.ndarray                    # hxw green level / A_G, cell grid
    sky: np.ndarray                      # hxw 0..1, cell grid
    tint: np.ndarray                     # hxwx3 local departure of the veil colour, over airlight
    sky_fraction: float = 0.0
    ground_tau: tuple = (0.0, 0.0)       # 10th and 90th percentile on the ground
    plane_error: float = 0.0
    horizon: float | None = None         # row / height where u = 0 at mid-width
    valid: bool = True
    notes: list = field(default_factory=list)
    before: tuple | None = None          # last airlight, gamma and veil, moved to this frame; exposure change
    change: float = 1.0                  # how much brighter the same ground is than one frame ago
    held: float | None = None            # light the camera held back because of the air, in stops, if it was measured


def _erode(a, r):
    return cv2.erode(a, np.ones((2 * r + 1, 2 * r + 1), np.uint8), borderType=cv2.BORDER_REPLICATE)


def _dilate(a, r):
    return cv2.dilate(a, np.ones((2 * r + 1, 2 * r + 1), np.uint8), borderType=cv2.BORDER_REPLICATE)


def _box(a, r):
    return cv2.blur(a, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)


def axes(h, w):
    """Centred image coordinates, both in units of the picture width."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return (x - (w - 1) / 2.0) / w, (y - (h - 1) / 2.0) / w


def envelope(level, edge, slope_x, slope_y, edge_gain):
    """Largest V <= level with |V(p)-V(q)| <= slope*|p-q| + edge_gain*|edge(p)-edge(q)|.

    Min-plus (tropical) convolution with a cone, run coarse to fine and twice,
    so that one dark point is felt across the whole picture.  Each pass can
    only lower V, and it never drops below the true envelope.
    """
    v = level.copy()
    h, w = v.shape
    steps = [2 ** k for k in range(int(math.log2(max(2, max(h, w) - 1))), -1, -1)]
    for s in steps + steps:
        for dy, dx in ((0, s), (s, 0), (s, s), (s, -s)):
            if dy >= h or abs(dx) >= w:
                continue
            ya, yb = slice(dy, h), slice(0, h - dy)
            if dx >= 0:
                xa, xb = slice(dx, w), slice(0, w - dx)
            else:
                xa, xb = slice(0, w + dx), slice(-dx, w)
            cost = slope_x * abs(dx) + slope_y * dy + edge_gain * np.abs(edge[ya, xa] - edge[yb, xb])
            a, b = v[ya, xa], v[yb, xb]
            low_a, low_b = np.minimum(a, b + cost), np.minimum(b, a + cost)
            v[ya, xa] = low_a
            v[yb, xb] = np.minimum(v[yb, xb], low_b)
    return v


def outline(small, sky, noise=0.7):
    """The sky cut out exactly around trees, masts and towers that stand on the
    ground and reach into it.  ``sky`` is the mask above the skyline.

    They are darker than the sky around them, their outline is a step, and they
    touch the ground.  A dark cloud has a soft outline, and a gap of blue
    between clouds is far bluer than the air.  A skyline that climbs over a
    mast like a tent leaves sky beside it on the ground side; what is as bright
    as the sky there, touches it and lies above the horizon is given back.
    """
    H, W = sky.shape
    found = np.zeros((H, W), bool)
    rows = np.nonzero(sky.max(1) > 0.5)[0]
    if not len(rows):
        return sky
    end = min(int(rows[-1]) + 10, H)
    small, inside = small[:end], sky[:end] > 0.5
    luma = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0.6)
    wide = np.ones((max(9, H // 3) | 1, max(9, W // 5) | 1), np.uint8)
    # The sky as it would look with nothing in front of it.
    behind = cv2.dilate(np.where(inside, luma, 0).astype(np.uint8), wide, borderValue=0)
    behind = cv2.erode(np.where(inside, behind, 255).astype(np.uint8), wide, borderValue=255).astype(np.float32)
    behind = cv2.blur(behind, (W // 12, H // 12), borderType=cv2.BORDER_REPLICATE)
    depth = np.where(inside, np.maximum(behind - luma, 0.0), 0.0).astype(np.float32)
    foot = (cv2.dilate((~inside).astype(np.uint8), np.ones((5, 1), np.uint8)) > 0) & inside
    relative = np.where(depth > 4.0 * noise, depth / np.maximum(behind, 1.0), 0.0).astype(np.float32)
    # The ground right under the sky tells how much darker than the sky things
    # are out there.  On a clear day that is a lot, and cloud is far from it.
    below = _erode((~inside).astype(np.uint8), 1) > 0
    under = below & (cv2.dilate(foot.astype(np.uint8), np.ones((13, 1), np.uint8)) > 0)
    ground = 1.0 - float(np.median(luma[under])) / max(float(np.median(behind[foot])), 1.0) if under.any() else 0.0
    levels = [v for v in (0.50, 0.33, 0.22, 0.15, 0.10, 0.067, 0.045, 0.030)
              if v >= STAND_DARK * ground and (relative[foot] > v).any()]
    near = np.ones((3, 3), np.uint8)
    step = (cv2.dilate(luma, near) - cv2.erode(luma, near)).ravel()
    blue = (_LUT[small[..., 0]] / np.maximum(_LUT[small[..., 2]], 1e-3)).astype(np.float32)
    bluest = 1.7 * float(np.median(blue[inside]))
    blue, depth, on_foot = blue.ravel(), depth.ravel(), np.flatnonzero(foot)
    foot = foot.ravel()
    # From the darkest regions to the faintest.  A region grows into its
    # fainter surroundings only where the new outline is a step as well, so a
    # tree does not run out into the cloud behind it.
    for share in levels:
        dark = (relative > share).astype(np.uint8)
        count, label = cv2.connectedComponents(dark, connectivity=8)
        label = label.ravel()
        grounded = np.zeros(count, bool)
        grounded[label[on_foot]] = True
        grounded[0] = False
        at = np.flatnonzero(grounded[label])
        name = label[at]
        area = np.maximum(np.bincount(name, minlength=count), 1)
        mean_depth = np.maximum(np.bincount(name, depth[at], count) / area, 1.0)
        rim = (cv2.erode(dark, near, borderValue=1).ravel()[at] == 0) & ~foot[at]
        known = cv2.dilate(found[:end].astype(np.uint8), np.ones((5, 5), np.uint8)).ravel()[at] > 0
        fresh = rim & ~known
        fresh_length = np.bincount(name[fresh], minlength=count)
        sharp = step[at[fresh]] > STAND_CRISP * mean_depth[name[fresh]]
        crisp = np.bincount(name[fresh], sharp, count) / np.maximum(fresh_length, 1)
        settled = fresh_length < 0.1 * np.bincount(name[rim], minlength=count)
        keep = grounded & (area >= 6) & (settled | (crisp > 0.5)) \
            & (np.bincount(name, blue[at], count) < bluest * area)
        found[:end].ravel()[at[keep[name]]] = True
    lowest = end - np.argmax(inside[::-1], axis=0)
    line = int(np.quantile(lowest[inside.any(0)], 0.6))
    beside = ~inside & (np.abs(behind - luma) < np.maximum(0.02 * behind, 4.0 * noise))
    beside[line:] = False
    out = inside & ~found[:end]
    if beside.any():
        count, label = cv2.connectedComponents((out | beside).astype(np.uint8), connectivity=4)
        joined = np.zeros(count, bool)
        joined[label[out]] = True
        joined[0] = False
        out |= beside & joined[label]
    result = np.zeros_like(sky)
    result[:end] = out
    return result


def find_sky(small, noise=0.7):
    """Sky mask on the work grid, from a globally optimal skyline.

    Each column is cut once.  Sky above the cut carries no side-to-side fine
    structure (cloud is soft, and layers of haze only change with height);
    ground does.  Brightness should fall across the cut.  Dynamic programming
    finds the best cut for the whole picture.  The gimbal holds the horizon
    level, so sky never reaches far below the level where the ground starts
    elsewhere: that keeps a smooth lake or a distant hazy ridge on the ground
    side.  Returns ``(mask, confidence)``.
    """
    luma = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = luma.shape
    s = max(2, W // 120)
    h, w = H // s, W // s
    side = np.abs(luma - cv2.blur(luma, (7, 1)))          # structure along the row only
    side = cv2.resize(cv2.blur(side, (15, 3)), (w, h), interpolation=cv2.INTER_AREA)
    level = cv2.resize(luma, (w, h), interpolation=cv2.INTER_AREA)
    texture = np.clip((side - 0.45 * noise) / (0.8 * noise), 0.0, 1.0)
    # Broken cloud has texture too, but it is bright.  Whatever lies on the
    # dark side of the picture's own two-class split counts fully as ground;
    # on the bright side texture counts for less.
    split, _ = cv2.threshold(np.clip(level, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = np.clip((1.04 * split - level) / max(0.16 * split, 4.0), 0.0, 1.0)
    texture = np.maximum(texture * (0.30 + 0.70 * dark), 0.9 * dark)
    band = max(2, h // 30)
    rows = np.arange(h + 1)
    integral = np.vstack([np.zeros((1, w), np.float32), np.cumsum(level, 0)])
    up0, dn1 = np.maximum(rows - band, 0), np.minimum(rows + band, h)
    above = (integral[rows] - integral[up0]) / np.maximum(rows - up0, 1)[:, None]
    below = (integral[dn1] - integral[rows]) / np.maximum(dn1 - rows, 1)[:, None]
    drop = np.clip((above - below) / np.maximum(below, 12.0), -0.2, 0.35)
    drop[:band] = drop[h - band + 1:] = 0.0
    tex_above = np.vstack([np.zeros((1, w), np.float32), np.cumsum(texture, 0)])
    calm_below = np.zeros_like(tex_above)
    calm_below[:-1] = np.cumsum((1.0 - texture)[::-1], 0)[::-1]
    cost = (tex_above + 0.25 * calm_below) / h - 0.6 * drop

    def seam(cost, reach=3, bend=0.012):
        total = np.empty_like(cost)
        back = np.empty(cost.shape, np.int8)
        total[:, 0] = cost[:, 0]
        pad = np.full(reach, 1e6, np.float32)
        moves = np.arange(-reach, reach + 1)
        index = np.arange(cost.shape[0])
        for x in range(1, cost.shape[1]):
            options = np.lib.stride_tricks.sliding_window_view(
                np.concatenate([pad, total[:, x - 1], pad]), 2 * reach + 1) + bend * np.abs(moves)
            k = options.argmin(1)
            back[:, x] = moves[k]
            total[:, x] = cost[:, x] + options[index, k]
        path = np.empty(cost.shape[1], int)
        path[-1] = int(total[:, -1].argmin())
        for x in range(cost.shape[1] - 1, 0, -1):
            path[x - 1] = path[x] + back[path[x], x]
        return path, float(total[:, -1].min())

    def judge(path, best):
        gain = float((cost[0].sum() - best) / w)
        cut = cv2.resize(path[None].astype(np.float32), (W, 1), interpolation=cv2.INTER_LINEAR)[0] * s
        mask = (np.arange(H, dtype=np.float32)[:, None] < cut[None]).astype(np.float32)
        fraction = float(mask.mean())
        if fraction < 0.03 or gain <= 0.0:
            return np.zeros_like(mask), 0.0
        if fraction > 0.97:
            return mask, 0.0
        # The air is never brighter than the sky at the horizon, so a true sky is
        # brighter than most of the ground.  Limits below come from 28 views with
        # sky and 6 overhead views that fooled the cut: brightness 16 or more
        # against 4 or less, texture ratio 0.24 or less against 0.70 or more.
        bright = float(np.median(luma[mask > 0]) - np.percentile(luma[mask == 0], 70))
        inside = (path > band) & (path < h - band)
        here = drop[np.clip(path, 0, h), np.arange(w)]
        agree = float(np.mean(here[inside] > 0.01)) if np.any(inside) else 0.0
        # A skyline is a step.  Ground that fades into thick haze has none: there the
        # best cut gained 0.022 at most, on true skies 0.057 or more.
        # And smoother than the ground: planks and lawns seen from above are not sky.
        over = np.arange(h)[:, None] < path[None]
        ratio = float(np.median(side[over]) / max(float(np.median(side[~over])), 0.3 * noise)) if over.any() else 1.0
        # Ground that fades into thick haze gets darker all the way down, and the cut
        # falls somewhere on that slope.  A skyline is where the darkness begins: the
        # fall inside a true sky was at most 1.0 times the step at its foot, on
        # fading ground 1.3 or more.
        deep = path > 2 * band
        fading = 1.0
        if deep.any():
            x, cut_at = np.nonzero(deep)[0], path[deep]
            upper = integral[np.maximum(cut_at // 3, 1), x] / np.maximum(cut_at // 3, 1)
            over_it, under_it = above[cut_at - band, x], below[np.minimum(cut_at + band, h - band), x]
            fall, step = float(np.median(upper - over_it)), float(np.median(over_it - under_it))
            fading = float(np.clip((1.22 - fall / max(step, 0.1)) / 0.2, 0.0, 1.0))
        confidence = float(fading * np.clip((agree - 0.4) / 0.3, 0.0, 1.0) * np.clip((bright - 8.0) / 12.0, 0.0, 1.0)
                           * np.clip((0.55 - ratio) / 0.2, 0.0, 1.0)
                           * np.clip((gain - 0.022) / 0.020, 0.0, 1.0))
        return mask, confidence

    first = seam(cost)
    # Second pass with the horizon known: nothing below it can be sky.  Tall
    # trees or buildings in most columns put the first line too high; then a
    # lower one is tried.
    found = np.zeros((H, W), np.float32), 0.0
    for share in (35, 70):
        limit = int(np.percentile(first[0], share)) + max(2, h // 25)
        if first[0].max() > limit:
            bounded = cost.copy()
            bounded[min(limit, h):] += 10.0
            path, best = seam(bounded)
        else:
            path, best = first
        mask, confidence = judge(path, best)
        if confidence > found[1] + (0.1 if share > 35 else 0.0):
            found = mask, confidence
        if confidence >= 0.9 or first[0].max() <= limit:
            break
    return found



def _plane_value(p, X, Y):
    return np.maximum(p[0] + p[1] * X + p[2] * Y, 0.03)


def fit_plane(veil, weight, X, Y, start=None, quantile=0.12, curvature=2e-4, samples=1800):
    """Quantile fit of ``1 - exp(-1/u)`` with ``u`` affine in the picture.

    The low quantile makes it a fit to the *darkest* points, which are the ones
    that show the veil.  Levenberg-Marquardt on iteratively reweighted least
    squares; the two slopes are lightly damped so a featureless telephoto view
    falls back to a constant.  Given a ``start`` that already explains the
    picture, only that start is refined.

    The gimbal holds the horizon level, and from above, whatever lies lower in
    the picture is nearer.  So ``u`` never falls towards the bottom.  Without
    that rule a bright lake in front of dark trees reads as thick air close by.
    """
    keep = np.flatnonzero(weight.ravel() > 0.05)
    if keep.size < 60:
        return None, 1.0
    if keep.size > samples:
        # A fixed low-discrepancy subset: repeatable, and even over the picture.
        keep = keep[np.unique((np.modf(np.arange(samples) * 0.6180339887498949)[0] * keep.size).astype(np.int64))]
    d = veil.ravel()[keep].astype(np.float64)
    wt = weight.ravel()[keep].astype(np.float64)
    M = np.stack([np.ones(keep.size), X.ravel()[keep], Y.ravel()[keep]], 1).astype(np.float64)
    total = wt.sum()

    def value(p):
        u = np.maximum(M @ p, 0.03)
        return 1.0 - np.exp(-1.0 / u), u

    def loss(p):
        r = d - value(p)[0]
        return float((wt * np.where(r > 0, quantile, 1 - quantile) * np.abs(r)).sum() / total
                     + curvature * 1e-3 * ((4 * p[1]) ** 2 + p[2] ** 2) / (1.0 + abs(p[0])))

    def refine(p, rounds):
        cur, damp = loss(p), 1e-3
        for _ in range(rounds):
            v, u = value(p)
            r = d - v
            g = wt * np.where(r > 0, quantile, 1 - quantile) / np.maximum(np.abs(r), 0.004)
            J = (-np.exp(-1.0 / u) / u ** 2)[:, None] * M
            free = slice(0, 2 if p[2] <= 0.0 and float(J[:, 2] @ (g * r)) < 0.0 else 3)
            J = J[:, free]
            H = J.T @ (g[:, None] * J) / total
            b = J.T @ (g * r) / total
            moved = 0.0
            for _ in range(6):
                try:
                    step = np.linalg.solve(H + damp * np.diag(np.diag(H) + 1e-7), b)
                except np.linalg.LinAlgError:
                    damp *= 8            # singular normal matrix: damp harder, then retry
                    continue
                there = p.copy()
                there[free] += step
                there[2] = max(there[2], 0.0)
                trial = loss(there)
                if trial < cur:
                    moved, cur, p, damp = cur - trial, trial, there, max(damp * 0.3, 1e-7)
                    break
                damp *= 6
            if moved < 1e-6:
                break
        return p, cur

    best, best_loss = None, np.inf
    if start is not None:
        start = np.array(start, dtype=np.float64)
        start[2] = max(start[2], 0.0)
        best, best_loss = refine(start, 6)
    q0 = float(np.clip(np.quantile(d, 0.25), 0.01, 0.9))
    flat = np.array([-1.0 / math.log1p(-q0), 0.0, 0.0])
    if best is not None and best_loss < 0.8 * loss(flat):
        return best, best_loss
    starts = [flat]
    # A ramp through the row profile is the best start for an oblique view.
    y = M[:, 2]
    bins = np.linspace(y.min(), y.max() + 1e-6, 7)
    pts = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (y >= lo) & (y < hi)
        if k.sum() > 20:
            pts.append((0.5 * (lo + hi),
                        -1.0 / math.log1p(-float(np.clip(np.quantile(d[k], quantile), 0.004, 0.95)))))
    if len(pts) >= 3:
        pts = np.array(pts)
        c = np.polyfit(pts[:, 0], pts[:, 1], 1, w=1.0 / np.maximum(pts[:, 1], 0.5) ** 2)
        starts.append(np.array([c[1], 0.0, max(c[0], 0.0)]))
    for p in starts:
        p, cur = refine(p, 25)
        if cur < best_loss:
            best, best_loss = p, cur
    return best, best_loss


def move_plane(p, motion, frame_shape):
    """The same ground ramp after the camera moved by ``motion``."""
    h, w = frame_shape[:2]
    X, Y = np.array([-0.4, 0.4, 0.0]), np.array([-0.2, -0.2, 0.2])
    q = motion @ np.stack([X * w + (w - 1) / 2.0, Y * w + (h - 1) / 2.0, np.ones(3)])
    x, y = (q[0] / q[2] - (w - 1) / 2.0) / w, (q[1] / q[2] - (h - 1) / 2.0) / w
    M = np.stack([np.ones(3), x, y], 1)
    if abs(np.linalg.det(M)) < 1e-3:
        return p
    return np.linalg.solve(M, p[0] + p[1] * X + p[2] * Y)


class _Cells:
    """Dark level and mean of a frame on the cell grid, linear light."""

    __slots__ = ('small', 'dark', 'mean', 'shape')

    def __init__(self, frame, ignore=None):
        H, W = frame.shape[:2]
        w = WORK_WIDTH if W >= WORK_WIDTH else max(2 * CELL, W // CELL * CELL)
        h = max(2 * CELL, int(round(H * w / W / CELL)) * CELL)
        self.small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        linear = _LUT[self.small]
        hc, wc = h // CELL, w // CELL
        self.shape = (hc, wc)
        parts = [linear[j::CELL, i::CELL] for j in range(CELL) for i in range(CELL)]
        self.dark = np.minimum.reduce(parts)
        self.mean = sum(parts) / len(parts)
        if ignore is not None:
            self._fill(ignore, h, w)

    def _fill(self, ignore, h, w):
        """Take burned-in graphics out of the statistics."""
        bad = cv2.resize(ignore.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) > 0
        hole = cv2.resize(bad.astype(np.uint8) * 255, self.shape[::-1], interpolation=cv2.INTER_AREA) > 0
        self.small = cv2.inpaint(self.small, bad.astype(np.uint8), 2, cv2.INPAINT_TELEA)
        for name in ('dark', 'mean'):
            plane = getattr(self, name)
            keep = (~hole).astype(np.float32)
            weight = cv2.GaussianBlur(keep, (0, 0), 3.0)
            filled = cv2.GaussianBlur(plane * keep[..., None], (0, 0), 3.0) / np.maximum(weight, 1e-3)[..., None]
            setattr(self, name, np.where(hole[..., None], filled, plane).astype(np.float32))


def _ranks(a):
    r = np.empty(a.shape, np.float64)
    order = np.argsort(a, axis=-1, kind='stable')
    np.put_along_axis(r, order, np.broadcast_to(np.arange(a.shape[-1], dtype=np.float64), a.shape), -1)
    return r - r.mean(-1, keepdims=True)


def _windows(cells, on_ground):
    """Over half-overlapping windows of ground: the dark level of each channel
    and the contrast of the finest detail, one row per window."""
    n = max(8, cells.shape[1] // 20)
    size, half = (n, n), n // 2
    luma = cells.mean @ np.array([0.0722, 0.7152, 0.2126], np.float32)
    detail = luma - cv2.blur(luma, (3, 3))
    power = cv2.blur(detail * detail, size)[half::half, half::half]
    share = cv2.blur(on_ground.astype(np.float32), size)[half::half, half::half]
    level = _erode(cells.dark, 1)
    # Low quantile of the dark level per window, from its lower half-moment.
    mean = cv2.blur(level, size)
    under = cv2.blur(np.maximum(mean - level, 0.0), size)
    low = np.maximum(mean - 3.0 * under, _erode(cells.dark, half))[half::half, half::half]
    use = (share > 0.98) & (power > 1e-9)
    light = cv2.blur(cells.mean, size)[half::half, half::half]
    return low[use].astype(np.float64), np.sqrt(power[use]).astype(np.float64), light[use].astype(np.float64)


def veil_colour(level, light):
    """Colour of the light the air adds, from dark level and mean per window.

    The dark level of a window is the veil and a little of the ground's own
    light: ``D = V + e (M - V)`` with ``M`` the mean.  The ground has another
    colour in every window, the air has the same in all of them.  So on the
    line from ``M`` through ``D`` and on, away from the ground's colour, the
    windows meet in the colour of the air.  How far to go on is ``e``, and
    where they agree best tells it: nothing has to be assumed about how dark
    the darkest things on the ground are.

    Returns ``(colour, error, ground)``, natural logarithms of blue and red
    over green; ``ground`` is the usual colour of the ground's own light.  Or
    ``(None, inf, None)``.
    """
    found = []
    for reach in np.linspace(0.0, 0.7, 15):
        rest = level - reach * light
        use = rest[:, 1] > 0.15 * level[:, 1]
        if use.sum() < max(20, len(level) // 2):
            break
        rest, weight = rest[use], rest[use, 1] / level[use, 1]
        colour, spread = [], []
        for c in (0, 2):
            ratio = rest[:, c] / rest[:, 1]
            order = np.argsort(ratio)
            run = np.cumsum(weight[order])
            middle = max(float(ratio[order][np.searchsorted(run, 0.5 * run[-1])]), 0.05)
            colour.append(math.log(middle))
            spread.append(1.48 * float(np.median(np.abs(ratio - middle))) / middle)
        found.append((*colour, max(math.hypot(*spread), 1e-3)))
    if not found:
        return None, math.inf, None
    found = np.array(found)
    # A sharp average instead of the single best, so it moves without jumps.
    weight = (found[:, 2] / found[:, 2].min()) ** -16.0
    blue, red, spread = weight @ found / weight.sum()
    own = np.maximum(light - level, 1e-6)
    ground = np.median(np.log(own[:, [0, 2]] / own[:, 1:2]), axis=0)
    return np.array([blue, red]), math.hypot(COLOUR_NOISE[0], COLOUR_NOISE[1] * spread), ground


def added_colour(colour, alpha, veil):
    """Colour of the light that air of a given airlight colour adds at a green
    veil of ``veil``: thin air scatters more blue than its airlight shows."""
    share = 1.0 - (1.0 - veil) ** (WAVELENGTH_BGR[1] / WAVELENGTH_BGR[[0, 2]]) ** alpha
    return colour + np.log(share / veil)


def air_colour(seen, error, ground, veil, known=None):
    """The airlight's colour and the exponent that best explain the colour of
    the light the air adds at a green veil of ``veil``.

    Either the air is daylight haze, whose colour is known well, or it is
    something else: smoke, dust, fog in a low sun.  That runs from blue to
    brown and is never green or magenta.  And either the air was seen, or
    what was seen is half ``ground``, as over a lawn or bare red soil, where
    all windows have one colour and agree on the wrong one.  How well each of
    these explains the measurement decides between them.  Averaged over every
    exponent, because one colour cannot tell a blue airlight from air that
    scatters blue.  ``known`` is the airlight's colour where the airlight
    itself is in view.
    """
    if seen is None:
        return (AIR_COLOUR[[0, 2]] if known is None else known), ALPHA_PRIOR
    turn = np.array([[1.0, -1.0], [1.0, 1.0]]) / math.sqrt(2.0)       # blue to brown, green to magenta
    kinds = [(turn @ AIR_COLOUR[[0, 2]], np.array([DAYLIGHT, DAYLIGHT]), 1.0 - OTHER_AIR[2], ALPHA_SPREAD[0]),
             (np.zeros(2), np.array(OTHER_AIR[:2]), OTHER_AIR[2], ALPHA_SPREAD[1])]
    if known is not None:
        kinds = [(turn @ known, np.array([0.03, 0.03]), 1.0, ALPHA_SPREAD[1])]
    exponents = np.linspace(0.0, 2.6, 27)
    bent = np.array([added_colour(np.zeros(2), a, veil) for a in exponents]) @ turn.T
    seen, ground = turn @ seen, turn @ ground
    total, chance = np.zeros(3), 0.0
    for centre, spread, share, bend in kinds:
        for leak, noise, odds in ((0.0, error, 1.0 - MOSTLY_GROUND[2]), MOSTLY_GROUND):
            off = seen - (1.0 - leak) * (centre + bent) - leak * ground
            both = ((1.0 - leak) * spread) ** 2 + noise ** 2
            weight = share * odds / (bend * math.sqrt(both.prod())) * np.exp(
                -0.5 * ((off ** 2 / both).sum(1) + ((exponents - ALPHA_PRIOR) / bend) ** 2))
            total += weight @ np.column_stack([centre + off * (1.0 - leak) * spread ** 2 / both, exponents])
            chance += weight.sum()
    if chance < 1e-200:
        return kinds[0][0] @ turn, ALPHA_PRIOR
    colour, alpha = total[:2] / chance, float(total[2] / chance)
    if known is None:
        # The veil is read off the darkest things, which are not quite black,
        # so a little of the ground's own light goes with it.  Taken out in the
        # air's colour that would turn a lawn garish; taken out in the colour
        # it was seen in, the ground gets darker and keeps its hue.
        colour = colour + AS_SEEN * (seen - turn @ added_colour(np.zeros(2), alpha, veil) - colour)
    return colour @ turn, alpha


def vanishing_airlight(low, contrast, usual=None, light=None):
    """Brightness of the airlight when no sky is in view, green channel.

    Air takes contrast away in exact proportion to the light it adds: a window
    whose darkest level is ``V`` keeps ``1 - V/A`` of its contrast.  Aerial
    ground carries about the same contrast at every size, hence at every
    distance, so over the picture contrast runs down as a straight line in
    ``V`` and *reaches zero at the airlight*.  ``A`` is the value that leaves
    contrast / (A - V) without any trend in ``V`` (rank correlation, so a
    bright roof or a lake does not steer it), combined with what is likely and
    with the bound ``A >= V``.

    What is likely must not depend on the camera's exposure.  A scene of mean
    brightness ``light`` behind a typical veil ``V`` has ground that is itself
    ``(light - V) / (A - V)`` as bright as the air, and in that ratio the
    exposure cancels.  Where the sky gave ``A`` in real flights it was 0.18 to
    0.26.  A fixed brightness for daylight air instead puts it several times
    too high in a dark picture; a real veil then passes for a thin one and is
    given the wrong colour.

    ``usual`` is the airlight this flight has shown so far; it takes the place
    of the general expectation.

    Returns ``(brightness, veil colour, trust)``; the colour is that of the
    veil in the hazier windows, the few brightest left out because they are
    walls and roofs rather than air.  ``trust`` is near 1 when some airlight
    explains the run of contrast, near 0 when none does.
    """
    grid = np.geomspace(0.05, 1.1, 90)
    if usual is None and light is not None and len(low) >= 40:
        level = float(np.median(low[:, 1]))
        share = max(light - level, 0.1 * light) / np.maximum(grid - level, 0.02 * grid)
        score = -0.5 * (np.log2(share / GROUND_SHARE[0]) / GROUND_SHARE[1]) ** 2
        score -= 0.5 * (np.log2(grid / AIR_PRIOR[0]) / (2.0 * AIR_PRIOR[1])) ** 2
    else:
        score = -0.5 * (np.log2(grid / (AIR_PRIOR[0] if usual is None else usual)) / AIR_PRIOR[1]) ** 2
    if len(low) < 40:
        return float(grid[score.argmax()]), None, 0.0
    v, c = low[:, 1], contrast
    top = float(np.quantile(v, 0.97))
    score -= 0.5 * (np.minimum(np.log2(grid / (1.03 * top)), 0.0) / 0.06) ** 2
    rv = _ranks(v)
    rc = _ranks(c / np.maximum(grid[:, None] - v, 0.03 * grid[:, None]))
    rho = (rc * rv).sum(-1) / np.sqrt((rc * rc).sum(-1) * (rv * rv).sum() + 1e-12)
    # Where no airlight explains the picture, the best of them says little.
    score -= 0.5 * rho ** 2 / (0.12 ** 2 + float((rho ** 2).min()))
    weight = np.exp(score - score.max())
    hazier = (v >= np.quantile(v, 0.60)) & (v <= np.quantile(v, 0.95))
    best = float(np.exp((weight * np.log(grid)).sum() / weight.sum()))
    trust = math.exp(-0.5 * (float(np.interp(best, grid, rho)) / 0.12) ** 2)
    return best, np.maximum(np.median(low[hazier], axis=0), 1e-3), trust


def haziest(cells, on_ground):
    """Light of the haziest ground in view, per channel.  Dark things there show
    the air alone, so the air is at least this bright."""
    wide = _erode(cells.dark, 3)[on_ground]
    return np.array([np.quantile(wide[:, c], 0.995) for c in range(3)])


def lost_in_air(cells, noise=0.7):
    """Colour of the top of the picture where the ground is lost in the air.

    Smoke and thick haze have no skyline: the ground fades until nothing is
    left of it.  Where the last structure is gone the air is opaque, and its
    colour is the airlight itself, so nothing needs to be guessed.  Four
    things set this apart from a smooth lake or a wall at the top of the
    picture: no structure over a band of rows, one colour all along it, a dark
    level that has come up to that colour before the band begins, and
    structure that returns little by little.  An edge shows it all at once: a
    quarter or more of the usual within four rows, against 0.18 at most where
    ground is lost in air.

    Returns ``(colour, confidence)``.
    """
    luma = cv2.cvtColor(cells.small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    side = cv2.blur(np.abs(luma - cv2.blur(luma, (7, 1))), (15, 3))
    calm = np.quantile(side, 0.7, axis=1) < 0.9 * noise
    hc, wc = cells.shape
    first = len(calm) if calm.all() else int(np.argmin(calm))
    rows = first * hc // len(calm)
    if not 2 <= rows <= hc // 2 or hc - rows < 10:
        return None, 0.0
    along = np.median(side, axis=1)
    returns = float(along[first:first + 4].mean() / max(float(np.median(along[(2 * first + len(along)) // 3:])), 1e-3))
    band = cells.mean[:(rows + 1) // 2]          # its lower part may still hold ground too faint to see
    colour = np.median(band.reshape(-1, 3), axis=0)
    spread = float(np.subtract(*np.quantile(band[..., 1], (0.95, 0.05)))) / max(float(colour[1]), 1e-3)
    dark = np.median(_erode(cells.dark, 3)[..., 1], axis=1) / max(float(colour[1]), 1e-3)
    risen = float(dark[rows + 3:rows + 7].mean())
    # From there on down the veil thins, and never thickens again by much.
    below = dark[rows + 3:]
    thins = float(below[-max(2, len(below) // 6):].mean())
    back = float((below - np.minimum.accumulate(below)).max())
    confidence = (np.clip((rows / hc - 0.04) / 0.03, 0.0, 1.0) * np.clip((0.09 - spread) / 0.04, 0.0, 1.0) *
                  np.clip((risen - 0.60) / 0.12, 0.0, 1.0) * np.clip((risen - thins - 0.08) / 0.1, 0.0, 1.0) *
                  np.clip((0.35 - back) / 0.15, 0.0, 1.0) * np.clip((0.24 - returns) / 0.05, 0.0, 1.0))
    return colour, float(confidence)


def measure_globals(cells, noise=0.7, start=None, usual=None):
    """Airlight, spectral exponent, ground ramp and sky from one frame."""
    dark, mean = cells.dark, cells.mean
    hc, wc = cells.shape
    notes = []
    sky, sky_conf = find_sky(cells.small, noise)
    open_sky = None
    if sky_conf >= 0.35:
        open_sky = cv2.resize(outline(cells.small, sky, noise), (wc, hc), interpolation=cv2.INTER_AREA)
    sky = cv2.resize(sky, (wc, hc), interpolation=cv2.INTER_AREA)
    if open_sky is None:
        sky, sky_conf = np.zeros_like(sky), 0.0
    # What stands against the sky is not flat ground, and has no part in the
    # ramp.  There is haze in front of it all the same.
    ground = (np.maximum(sky, 0.0 if open_sky is None else open_sky) <= 0.02).astype(np.float32)
    if sky_conf:
        ground = _erode(ground, 1)
    on_ground = ground > 0.5
    if on_ground.sum() < 50:
        on_ground = np.ones_like(on_ground)
        notes.append('no ground in view')
    X, Y = axes(hc, wc)

    low, contrast, light = _windows(cells, on_ground)
    seen = veil_colour(low, light)

    # -- airlight ---------------------------------------------------------
    wide = _erode(dark, 3)
    order = wide[..., 1][on_ground]
    dark_top = haziest(cells, on_ground)
    pick = on_ground & (wide[..., 1] >= np.quantile(order, 0.985))
    airlight = np.median(mean[pick], axis=0)
    trusted, lost, alpha = 1.0, 0.0, ALPHA_PRIOR
    # A sliver of sky over a near roof or tree is not the sky at the horizon.
    from_sky = sky_conf * float(np.clip((float(sky.mean()) - 0.03) / 0.08, 0.0, 1.0))
    if from_sky < 1.0:
        # No sky, or no certain one.  The thickest veil in view gives the
        # colour; its depth, and so how much colour the air itself adds,
        # follows from the airlight's brightness.
        green, veil, trusted = vanishing_airlight(low, contrast, usual, float(mean[..., 1][on_ground].mean()))
        if veil is None:
            veil = np.maximum(np.median(wide[pick], axis=0), 1e-3)
        green = max(green, 1.01 * dark_top[1])
        typical = float(np.clip((np.median(low[:, 1]) if len(low) else veil[1]) / green, 0.02, 0.9))
        colour, alpha = air_colour(*seen, typical)
        airlight = green * np.exp(np.array([colour[0], 0.0, colour[1]]))
        colour, lost = lost_in_air(cells, noise)
        if lost > 0.0:
            airlight = np.exp((1.0 - lost) * np.log(airlight) + lost * np.log(np.maximum(colour, 1e-3)))
            trusted = max(trusted, lost)
            # What is brighter than the opaque air is a pale field or a roof,
            # not haze.
            dark_top = (1.0 - lost) * dark_top + lost * np.minimum(dark_top, colour)
            notes.append('airlight where the ground is lost')
    if from_sky > 0.0:
        # Looking level, the air is opaque: the sky just above the skyline is
        # the airlight.
        rim = (sky > 0.9) & (_dilate(ground, max(3, hc // 22)) > 0.5) & (_erode(open_sky, 1) > 0.9)
        if rim.sum() >= 20:
            airlight = from_sky * np.median(mean[rim], axis=0) + (1 - from_sky) * airlight
            notes.append('airlight from the skyline')
    airlight = np.maximum(np.maximum(airlight, dark_top * 1.01), 0.02).astype(np.float64)

    # -- spectral exponent ------------------------------------------------
    # Where the airlight itself is in view, the colour of the light the air
    # adds to the ground gives the exponent alone.
    fraction = np.clip(cells.dark / airlight, 0.0, 0.985)
    tau = -np.log1p(-fraction)
    direct = max(from_sky, lost)
    if direct > 0.0:
        typical = float(np.clip((np.median(low[:, 1]) if len(low) else 0.0) / airlight[1], 0.02, 0.9))
        alpha += direct * (air_colour(*seen, typical, np.log(airlight[[0, 2]] / airlight[1]))[1] - alpha)

    # -- ground ramp ------------------------------------------------------
    gamma = (WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** alpha
    veil_cap = 1.0 - np.exp(-(tau / gamma).min(-1))
    plane, error = fit_plane(veil_cap, on_ground.astype(np.float32), X, Y, start)
    if plane is None:
        plane, error = np.array([50.0, 0.0, 0.0]), 1.0
        notes.append('no ground to fit')
    if open_sky is not None:
        sky = open_sky
    return dict(airlight=airlight, alpha=float(alpha), plane=np.asarray(plane, dtype=np.float64),
                error=float(error), sky=sky.astype(np.float32), sky_conf=sky_conf, notes=notes, trusted=trusted,
                lost=lost)


def _upright(low, sky):
    """Where something reaches above the line at which the sky ends, and the
    veil in front of it, column by column.  ``(None, None)`` if nothing does."""
    h, w = low.shape
    open_sky = sky > 0.5
    columns = open_sky.any(0)
    if columns.mean() < 0.3:
        return None, None
    lowest = h - np.argmax(open_sky[::-1], axis=0)
    line = int(np.quantile(lowest[columns], 0.6))
    stands = (sky <= 0.5) & (np.arange(h)[:, None] < line)
    count = stands.sum(0)
    if not count.any():
        return None, None
    ranked = np.sort(np.where(stands, low, 1.0), axis=0)
    own = np.where(count > 0, ranked[(0.2 * count).astype(int), np.arange(w)], 1.0).astype(np.float32)[None]
    span = max(3, w // 27) | 1
    own = cv2.blur(cv2.erode(own, np.ones((1, span), np.uint8), borderType=cv2.BORDER_REPLICATE), (span, 1),
                   borderType=cv2.BORDER_REPLICATE)
    return stands, own


def veil_tint(cells, A, gamma, veil, sky):
    """How far the veil is off the colour of the air from place to place."""
    # Under open sky no large shaded area is violet.  Where taking the veil out
    # leaves shadows with more blue or red than green, the veil itself was that
    # much off colour there.
    share = 1.0 - (1.0 - veil)[..., None] ** gamma
    left = np.maximum(_erode(cells.dark, 2) / A - share, 0.0) / (1.0 - share)
    tint = np.maximum(left - left[..., 1:2] - SHADE_BLUE, 0.0) * (1.0 - share)
    tint = np.minimum(cv2.GaussianBlur(tint, (0, 0), 3.0), MAX_TINT * share).astype(np.float32)
    # The colour of the air is never known exactly, and what is left of the
    # ground is divided by the light that got through.  So the thicker the
    # air, the less its colour can be trusted: behind a tenth of the light a
    # small error of the air's colour looks like a yellow or a violet field.
    # A broad colour is shown as far as it exceeds that error; the rest is grey.
    through = 1.0 - share
    lit = cv2.GaussianBlur(cells.mean, (0, 0), 3.0) - A * share
    grey = np.maximum(lit[..., 1:2] / through[..., 1:2], 0.0)
    error = COLOUR_DOUBT[0] * A * share
    own = COLOUR_DOUBT[1] * grey * through
    unknown = error ** 2 / (error ** 2 + own ** 2 + 1e-9) * (1.0 - sky[..., None])
    doubt = np.clip(unknown * (lit - grey * through) / A, -MAX_TINT * share, MAX_TINT * share)
    doubt[..., 1] = 0.0
    return np.where(tint > 0.0, np.maximum(tint, doubt), doubt).astype(np.float32)


def measure_veil(cells, airlight, alpha, plane, sky, lost=0.0):
    """The veil of this frame given the slowly varying quantities."""
    hc, wc = cells.shape
    X, Y = axes(hc, wc)
    gamma = ((WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** alpha).astype(np.float32)
    A = np.asarray(airlight, dtype=np.float32)
    fraction = np.clip(cells.dark / A, 0.0, 0.985)
    # Every channel bounds the optical depth; the tightest one counts.
    veil_cap = 1.0 - np.exp(-(-np.log1p(-fraction) / gamma).min(-1))
    ramp = (1.0 / _plane_value(plane, X, Y)).astype(np.float32)
    expected = np.maximum(1.0 - np.exp(-ramp), 0.03)
    # A small spot far darker than the air there allows is in front of the air
    # and not in it: a bird, a rotor, a mark on the screen.
    around = _erode(_dilate(veil_cap, 4), 4)
    spot = (veil_cap < 0.5 * np.minimum(around, expected)) & (expected > 0.15) & (_dilate(sky, 4) <= 0.02)
    if spot.any():
        veil_cap = np.where(_dilate(spot.astype(np.uint8), 1) > 0, around, veil_cap)
    low = _erode(veil_cap, 1)
    ceiling = 1.0 - np.exp(-ramp * RAMP_ROOM)
    # What stands against the sky is not on the ramp.  It is upright, so one
    # column of it has one distance and one veil, set by its darker parts.
    stands, own = _upright(low, sky)
    if stands is not None:
        expected = np.where(stands, np.maximum(expected, own), expected)
        ceiling = np.where(stands, np.maximum(ceiling, own), ceiling)
    if lost > 0.0:
        # From the top down to where the first thing shows there is only air.
        # Any veil leaves it the colour it has; a thick one would only enlarge
        # the traces of compression.
        off = np.maximum(np.abs(cells.mean[..., 1] / A[1] - 1.0), 1.0 - cells.dark[..., 1] / A[1])
        nothing = np.minimum.accumulate(np.clip((0.12 - _dilate(off.astype(np.float32), 2)) / 0.06, 0.0, 1.0), axis=0)
        nothing = lost * cv2.GaussianBlur(nothing.astype(np.float32), (0, 0), 2.0)
        ceiling = ceiling - nothing * np.maximum(ceiling - LOST_VEIL, 0.0)
    edge = cv2.GaussianBlur(_erode(veil_cap, 2), (0, 0), 1.2)
    # The envelope is taken of the veil *relative to the ground ramp*, whose
    # own steepness near the horizon then costs nothing.
    slope = BANK_SLOPE / wc
    local = envelope(low / expected, edge / expected, 0.27 * slope, slope, EDGE_GAIN) * expected
    veil = np.minimum(local, ceiling)
    veil = np.minimum(cv2.GaussianBlur(veil, (0, 0), 1.6), _dilate(low, 2))
    # Above the skyline there is no ground to clear.  Half of what every part
    # of the sky has in common is taken out, which brings cloud into view
    # without claiming a distance.
    above = 0.0
    if (sky > 0.9).sum() >= 50:
        above = 0.5 * float(np.quantile(veil_cap[sky > 0.9], 0.05))
    veil = np.clip(veil * (1.0 - sky) + above * sky, 0.0, MAX_VEIL).astype(np.float32)
    tint = veil_tint(cells, A, gamma, veil, sky)
    ground = sky <= 0.02
    if ground.sum() < 50:
        ground = np.ones_like(ground)
    ground_tau = tuple(float(v) for v in np.percentile(-np.log1p(-veil[ground]), (10, 90)))
    horizon = float((-plane[0] / plane[2]) * wc / hc + 0.5) if abs(plane[2]) > 1e-3 else None
    return AirEstimate(A, float(alpha), gamma, np.array(plane), veil, (cells.mean[..., 1] / A[1]).astype(np.float32),
                       sky, tint, float(sky.mean()), ground_tau, 0.0, horizon, True, [])


def solve(frame, previous=None, noise=0.7, ignore=None):
    """Measure the atmosphere in one uint8 BGR frame, without memory.

    ``previous`` is an earlier :class:`AirEstimate` used only as a starting
    point.  ``ignore`` marks pixels that are not scene (burned-in graphics).
    """
    cells = _Cells(frame, ignore)
    g = measure_globals(cells, noise, None if previous is None else previous.plane)
    air = measure_veil(cells, g['airlight'], g['alpha'], g['plane'], g['sky'], g['lost'])
    air.plane_error, air.notes = g['error'], g['notes']
    return air


def possible(veil, cells, airlight, gamma):
    """A remembered veil, thinned where this picture is too dark to lie behind it."""
    fraction = np.clip(cells.dark / airlight, 0.0, 0.985)
    most = 1.0 - np.exp(-(-np.log1p(-fraction) / gamma).min(-1))
    most = cv2.GaussianBlur(_erode(most, 1), (0, 0), 1.6).astype(np.float32)
    wrong = np.clip((veil / np.maximum(_dilate(most, 2), 1e-3) - 1.1) / 0.3, 0.0, 1.0)
    wrong = cv2.GaussianBlur(_dilate(wrong.astype(np.float32), 2), (0, 0), 2.0)
    return np.minimum(veil, (1.0 - wrong) * veil + wrong * 0.75 * most)


def exposure_change(old, new):
    """Factor by which the camera's exposure changed between two frames.

    ``old`` and ``new`` are the light of the same ground, cell by cell.
    Exposure multiplies dark and bright ground alike.  Flying nearer or
    farther changes the air in between, and that moves dark ground much more
    than bright ground; so does a picture that was laid on slightly beside the
    last one.  Only what all three thirds of the brightness range agree on is
    exposure.
    """
    ratio, level = np.log(new / old), old * new
    cuts = np.quantile(level, (1 / 3, 2 / 3))
    parts = [np.median(ratio[k]) for k in (level <= cuts[0], (level > cuts[0]) & (level <= cuts[1]), level > cuts[1])
             if k.any()]
    common = float(np.median(parts))
    spread = float(max(parts) - min(parts))
    agreed = float(np.clip(2.0 - 2.0 * spread / max(abs(common), 1e-6), 0.0, 1.0))
    return float(np.clip(np.exp(agreed * common), 0.7, 1.4))


class Atmosphere:
    """The estimate carried through a stream.

    Airlight, colour exponent and ground ramp belong to the weather and the
    view, so they are measured every few frames and eased in over about a
    second.  When new measurements disagree strongly twice in a row (a zoom
    step, a new scene) the state follows in a few frames instead.

    What the camera itself does needs no such patience, because it is known:
    its motion moves the ground ramp and the veil, and its automatic exposure
    scales the airlight.  Both are applied to everything remembered before
    anything new is measured, so a pan, a zoom or an exposure change leaves the
    estimate as good as it was.

    The veil is measured in every frame.  It belongs to the place, so the new
    one settles into the one carried along; a dark object passing through does
    not make the air around it flicker.  What is remembered is the *light* the
    air adds, so a new airlight changes its colour and not its amount.
    """

    def __init__(self, every=4, settle=1.0, noise=0.7, veil_settle=0.35):
        self.every, self.settle, self.noise = int(every), float(settle), float(noise)
        self.veil_settle = float(veil_settle)
        self.usual = None
        self.reset()

    def forget(self):
        """Start over: nothing learned in this flight is kept."""
        self.usual = None
        self.reset()

    def reset(self):
        """A new scene.  The air of the flight is still the same air, but the
        picture may come from another camera with another exposure, so what is
        usual counts for half."""
        if self.usual is not None:
            self.usual = math.sqrt(self.usual * AIR_PRIOR[0])
        self.state = self.goal = None
        self.count = 0
        self.stamp = None
        self.jumps = self.odd_sky = 0
        self.pace = self.settle
        self.cells = self.last = self.mean = self.haziest = None

    def _globals(self, cells):
        """The slowly varying quantities as this frame alone shows them."""
        return measure_globals(cells, self.noise, None if self.state is None else self.state['plane'], self.usual)

    def _veil(self, cells, s):
        """The veil of this frame, given the slowly varying quantities."""
        return measure_veil(cells, s['airlight'], s['alpha'], s['plane'], s['sky'], s['lost'])

    def _disagreement(self, g):
        s = self.state
        colour = float(np.max(np.abs(np.log(g['airlight'] / s['airlight'])))) / 0.18
        X = np.array([-0.4, 0.0, 0.4, -0.4, 0.0, 0.4])
        Y = np.array([-0.2, -0.2, -0.2, 0.2, 0.2, 0.2])
        now, old = (1.0 - np.exp(-1.0 / _plane_value(p, X, Y)) for p in (g['plane'], s['plane']))
        return max(colour, float(np.max(np.abs(now - old))) / 0.15)

    def _accept(self, g):
        """A new target for the slow quantities.  Returns the sky mask to use
        from now on, or ``None`` to keep the present one."""
        if self.state is None:
            self.state, self.goal = dict(g), g
            return None
        # Sky does not come and go.  Near the limit of what can be told the
        # finding flips from frame to frame, so a change has to be repeated:
        # twice to appear, for about a second to disappear while the place it
        # was seen in is still in view.
        had, has = float(self.state['sky'].mean()) > 0.01, g['sky_conf'] > 0.0
        self.odd_sky = self.odd_sky + 1 if had != has else 0
        if 0 < self.odd_sky < (8 if had else 2):
            return None
        off = self._disagreement(g)
        # One odd frame is ignored; a repeated disagreement is a new scene.
        self.jumps = self.jumps + 1 if off > 1.0 else 0
        if self.jumps == 1:
            return None
        if self.jumps >= 2:
            self.pace = min(self.settle, 0.15)
        elif off < 0.35:
            self.pace = self.settle
        self.goal = g
        return g['sky']

    def _follow_camera(self, cells, motion, frame_shape):
        """Move everything remembered along with the camera; returns the moved
        cell planes, where they are valid, by what factor the same ground
        changed, and how much of that is the camera's exposure."""
        before = self.last
        past = np.dstack([before.veil, before.tint, self.state['sky'], self.mean])
        valid = None
        if motion is not None:
            past, valid = self._carry(past, motion, frame_shape)
            if valid is not None:
                for q in (self.state, self.goal):
                    q['plane'] = move_plane(q['plane'], motion, frame_shape)
        # The same ground before and after.
        old, new = past[..., 5], cells.mean[..., 1]
        use = (old > 0.01) & (new > 0.01) & (old < 0.9) & (new < 0.9)
        if valid is not None:
            use &= valid
        change = exposure = 1.0
        if motion is not None and use.sum() > 0.2 * use.size:
            change = float(np.clip(np.exp(np.median(np.log(new[use] / old[use]))), 0.7, 1.4))
            exposure = exposure_change(old[use], new[use])
        for q in (self.state, self.goal):
            q['airlight'] = q['airlight'] * exposure
            if 'held' in q:
                q['held'] = q['held'] - math.log2(exposure)
        # What is usual is learned slowly, so nothing would correct a small
        # error repeated in every frame.  It follows clear steps only.
        if self.usual is not None and abs(math.log(exposure)) > 0.02:
            self.usual *= exposure
        return past, valid, change, exposure

    def contradicted(self, frame):
        """Share of the structured ground that is darker than the light the
        present air would add there: impossible in the same scene."""
        cells = _Cells(frame)
        air = self.last
        if air is None or cells.shape != air.veil.shape:
            return 1.0
        light = air.airlight[1] * air.veil
        level = cells.mean[..., 1]
        structured = np.abs(level - _box(level, 1)) > 0.004
        if structured.sum() < 0.05 * structured.size:
            return 0.0
        return float((level < 0.92 * light - 0.004)[structured].mean())

    def glimpse(self, frame):
        """The present air for one frame that does not seem to belong to it.

        Nothing is learned.  But air cannot add more light than a place shows,
        so where this frame is darker than the present air allows there is
        less of it; without that limit the place would come out black.  Some
        haze is left on purpose: the colour of this air may be another one."""
        cells, air = _Cells(frame), self.last
        if cells.shape != air.veil.shape:
            return air
        veil = possible(air.veil, cells, air.airlight, air.gamma)
        return replace(air, veil=veil, tint=air.tint * (veil / np.maximum(air.veil, 1e-4))[..., None], before=None)

    @staticmethod
    def _carry(planes, motion, frame_shape):
        """Move cell planes along with the camera; also where they are valid."""
        h, w = planes.shape[:2]
        S = np.array([[w / frame_shape[1], 0, 0.5 * w / frame_shape[1] - 0.5],
                      [0, h / frame_shape[0], 0.5 * h / frame_shape[0] - 0.5], [0, 0, 1.0]])
        M = S @ motion @ np.linalg.inv(S)
        corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64).T
        q = M @ corners
        if np.max(np.abs(q[:2] / q[2] - corners[:2])) < 0.05:
            return planes, None
        moved = cv2.warpPerspective(planes, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = cv2.warpPerspective(np.ones((h, w), np.float32), M, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return moved, inside > 0.98

    def update(self, frame, stamp=None, cut=False, ignore=None, motion=None):
        """``motion`` is a function that returns the 3x3 motion from the last
        frame to this one, or ``None`` if it is not known.  It is called after
        the measurements that do not need it, so it may still be running."""
        cells = _Cells(frame, ignore)
        if cut or (self.state is not None and self.state['sky'].shape != cells.shape):
            self.reset()
        dt = 1.0 / 30.0 if stamp is None or self.stamp is None else float(np.clip(stamp - self.stamp, 0.0, 1.0))
        self.stamp = stamp
        self.cells = cells
        new = None
        if self.state is None or self.count % self.every == 0:
            new = self._globals(cells)
            # What the air of this flight looks like, learned where it shows clearly.
            level = float(new['airlight'][1])
            self.usual = level if self.usual is None and new['trusted'] > 0.5 else self.usual
            if self.usual is not None:
                self.usual *= (level / self.usual) ** (0.12 * new['trusted'])
        self.count += 1
        before, past, valid, found, change, exposure = self.last, None, None, None, 1.0, 1.0
        if before is not None:
            found = motion() if motion is not None else None
            past, valid, change, exposure = self._follow_camera(cells, found, frame.shape)
            self.state['sky'] = past[..., 4]
        was = None if past is None else (self.state['airlight'].copy(), before.gamma, past[..., 0].copy(), exposure)
        sky = self._accept(new) if new is not None else None
        s, g = self.state, self.goal
        rate = 1.0 - math.exp(-dt / self.pace)
        s['airlight'] = np.exp((1 - rate) * np.log(s['airlight']) + rate * np.log(g['airlight']))
        # A zoom or a turn can bring ground into view that is hazier than any
        # before.  It would come out brighter than white until the air follows.
        # Two frames in a row must show it, so one damaged frame does nothing.
        ground = s['sky'] <= 0.02
        seen = haziest(cells, ground) if ground.sum() >= 50 else None
        if seen is not None and self.haziest is not None:
            least = np.minimum(seen, self.haziest * exposure)
            # Unless the air itself was measured: then brighter ground is just pale.
            least = (1.0 - g['lost']) * least + g['lost'] * np.minimum(least, g['airlight'] * g.get('roof', 1.0))
            s['airlight'] = s['airlight'] * max(1.0, float((least / s['airlight']).max()))
        self.haziest = seen
        s['alpha'] = (1 - rate) * s['alpha'] + rate * g['alpha']
        s['plane'] = (1 - rate) * s['plane'] + rate * g['plane']
        s['lost'] = (1 - rate) * s['lost'] + rate * g['lost']
        if 'held' in g:
            s['held'] = (1 - rate) * s['held'] + rate * g['held']
        s['error'], s['notes'], s['sky_conf'] = g['error'], g['notes'], g['sky_conf']
        if sky is not None:
            s['sky'] = s['sky'] + 0.6 * (sky - s['sky'])
            s['sky'][s['sky'] < 0.01] = 0.0
        air = self._veil(cells, s)
        if past is not None:
            # Without a known motion the past counts for less.
            k = 1.0 - math.exp(-dt / self.veil_settle)
            k = np.float32(k if found is not None or motion is None else max(k, 0.5))
            k = k if valid is None else np.where(valid, k, np.float32(1.0))
            known = past[..., 0] * np.float32(was[0][1] / s['airlight'][1])
            air.veil = np.clip(known + k * (air.veil - known), 0.0, MAX_VEIL).astype(np.float32)
            air.tint = past[..., 1:4] + (k if np.ndim(k) == 0 else k[..., None]) * (air.tint - past[..., 1:4])
            air.before = was
        air.change = change
        self.mean = cells.mean[..., 1]
        air.plane_error, air.notes = s['error'], list(s['notes'])
        self.last = air
        return air
