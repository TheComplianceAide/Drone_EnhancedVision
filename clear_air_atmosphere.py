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
from dataclasses import dataclass, field

import cv2
import numpy as np

# Effective wavelengths of the camera's B, G, R channels in nanometres.
WAVELENGTH_BGR = np.array([465.0, 540.0, 610.0])
ALPHA_PRIOR = 1.3            # continental aerosol
WORK_WIDTH = 480             # the solver sees a copy this wide
CELL = 2                     # dark-level cell, in work pixels
MAX_VEIL = 0.94
AIR_COLOUR = np.log([1.08, 1.0, 0.92])      # usual colour of daylight haze, B G R
AIR_PRIOR = (0.55, 0.5)       # airlight in a daylight exposure: linear level, spread in stops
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

    path, best = seam(cost)
    # Second pass with the horizon known: nothing below it can be sky.
    limit = int(np.percentile(path, 35)) + max(2, h // 25)
    if path.max() > limit:
        cost = cost.copy()
        cost[min(limit, h):] += 10.0
        path, best = seam(cost)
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
    confidence = float(np.clip((agree - 0.4) / 0.3, 0.0, 1.0) * np.clip((bright - 8.0) / 12.0, 0.0, 1.0)
                       * np.clip((0.55 - ratio) / 0.2, 0.0, 1.0)
                       * np.clip((gain - 0.022) / 0.020, 0.0, 1.0))
    return mask, confidence


def _plane_value(p, X, Y):
    return np.maximum(p[0] + p[1] * X + p[2] * Y, 0.03)


def fit_plane(veil, weight, X, Y, start=None, quantile=0.12, curvature=2e-4, samples=1800):
    """Quantile fit of ``1 - exp(-1/u)`` with ``u`` affine in the picture.

    The low quantile makes it a fit to the *darkest* points, which are the ones
    that show the veil.  Levenberg-Marquardt on iteratively reweighted least
    squares; the two slopes are lightly damped so a featureless telephoto view
    falls back to a constant.  Given a ``start`` that already explains the
    picture, only that start is refined.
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
            H = J.T @ (g[:, None] * J) / total
            b = J.T @ (g * r) / total
            moved = 0.0
            for _ in range(6):
                try:
                    step = np.linalg.solve(H + damp * np.diag(np.diag(H) + 1e-7), b)
                except np.linalg.LinAlgError:
                    damp *= 8            # singular normal matrix: damp harder, then retry
                    continue
                trial = loss(p + step)
                if trial < cur:
                    moved, cur, p, damp = cur - trial, trial, p + step, max(damp * 0.3, 1e-7)
                    break
                damp *= 6
            if moved < 1e-6:
                break
        return p, cur

    best, best_loss = None, np.inf
    if start is not None:
        best, best_loss = refine(np.asarray(start, dtype=np.float64), 6)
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
        starts.append(np.array([c[1], 0.0, c[0]]))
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
    return low[use].astype(np.float64), np.sqrt(power[use]).astype(np.float64)


def vanishing_airlight(low, contrast, usual=None):
    """Brightness of the airlight when no sky is in view, green channel.

    Air takes contrast away in exact proportion to the light it adds: a window
    whose darkest level is ``V`` keeps ``1 - V/A`` of its contrast.  Aerial
    ground carries about the same contrast at every size, hence at every
    distance, so over the picture contrast runs down as a straight line in
    ``V`` and *reaches zero at the airlight*.  ``A`` is the value that leaves
    contrast / (A - V) without any trend in ``V`` (rank correlation, so a
    bright roof or a lake does not steer it), combined with what a daylight
    exposure makes likely and with the bound ``A >= V``.

    ``usual`` is the airlight this flight has shown so far; it takes the place
    of the general expectation.

    Returns ``(brightness, veil colour, trust)``; the colour is that of the
    veil in the hazier windows, the few brightest left out because they are
    walls and roofs rather than air.  ``trust`` is near 1 when some airlight
    explains the run of contrast, near 0 when none does.
    """
    grid = np.geomspace(0.05, 1.1, 90)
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


def measure_globals(cells, noise=0.7, start=None, usual=None):
    """Airlight, spectral exponent, ground ramp and sky from one frame."""
    dark, mean = cells.dark, cells.mean
    hc, wc = cells.shape
    notes = []
    sky, sky_conf = find_sky(cells.small, noise)
    sky = cv2.resize(sky, (wc, hc), interpolation=cv2.INTER_AREA)
    if sky_conf < 0.35:
        sky, sky_conf = np.zeros_like(sky), 0.0
    ground = (sky <= 0.02).astype(np.float32)
    if sky_conf:
        ground = _erode(ground, 1)
    on_ground = ground > 0.5
    if on_ground.sum() < 50:
        on_ground = np.ones_like(on_ground)
        notes.append('no ground in view')
    X, Y = axes(hc, wc)

    low, contrast = _windows(cells, on_ground)

    # -- airlight ---------------------------------------------------------
    wide = _erode(dark, 3)
    order = wide[..., 1][on_ground]
    dark_top = np.array([np.quantile(wide[..., c][on_ground], 0.995) for c in range(3)])
    pick = on_ground & (wide[..., 1] >= np.quantile(order, 0.985))
    airlight = np.median(mean[pick], axis=0)
    trusted = 1.0
    if sky_conf < 1.0:
        # No sky, or no certain one.  The thickest veil in view gives the
        # colour; its depth, and so how much colour the air itself adds,
        # follows from the airlight's brightness.
        green, veil, trusted = vanishing_airlight(low, contrast, usual)
        if veil is None:
            veil = np.maximum(np.median(wide[pick], axis=0), 1e-3)
        depth = -math.log(max(1.0 - veil[1] / green, 0.02))
        airlight = veil / (1.0 - np.exp(-depth * (WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** ALPHA_PRIOR))
        # A thin veil says little about colour; then daylight haze decides.
        trust = (veil[1] / green) ** 2
        trust /= trust + 0.35 ** 2
        airlight = np.exp(trust * np.log(airlight / airlight[1]) + (1.0 - trust) * AIR_COLOUR)
        airlight *= max(green, 1.01 * dark_top[1])
    if sky_conf:
        # Looking level, the air is opaque: the sky just above the skyline is
        # the airlight.
        rim = (sky > 0.9) & (_dilate(ground, max(3, hc // 22)) > 0.5)
        if rim.sum() >= 20:
            airlight = sky_conf * np.median(mean[rim], axis=0) + (1 - sky_conf) * airlight
            notes.append('airlight from the skyline')
    airlight = np.maximum(np.maximum(airlight, dark_top * 1.01), 0.02).astype(np.float64)

    # -- spectral exponent ------------------------------------------------
    # From the colour of the dark level in every window.  A shadow that is not
    # quite black is lit foliage or soil, which is warm and pulls the value
    # down, so the purest windows are the upper ones.
    fraction = np.clip(cells.dark / airlight, 0.0, 0.985)
    tau = -np.log1p(-fraction)
    alpha = ALPHA_PRIOR
    dark_tau = -np.log1p(-np.clip(low / airlight, 1e-4, 0.95))
    probe = (dark_tau[:, 1] > 0.15) & (dark_tau[:, 1] < 2.5)
    if probe.sum() >= 20:
        ratio = np.log(dark_tau[probe][:, (0, 2)] / dark_tau[probe][:, 1:2])
        scale = np.log(WAVELENGTH_BGR[1] / WAVELENGTH_BGR[[0, 2]])
        seen = float(np.quantile(ratio @ scale / (scale @ scale), 0.75))
        trust = 0.6 * float(np.clip((np.median(dark_tau[probe, 1]) - 0.15) / 0.5, 0.0, 1.0) *
                            np.clip(probe.mean() / 0.2, 0.0, 1.0))
        alpha = ALPHA_PRIOR + trust * (float(np.clip(seen, 0.0, 2.6)) - ALPHA_PRIOR)

    # -- ground ramp ------------------------------------------------------
    gamma = (WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** alpha
    veil_cap = 1.0 - np.exp(-(tau / gamma).min(-1))
    plane, error = fit_plane(veil_cap, on_ground.astype(np.float32), X, Y, start)
    if plane is None:
        plane, error = np.array([50.0, 0.0, 0.0]), 1.0
        notes.append('no ground to fit')
    return dict(airlight=airlight, alpha=float(alpha), plane=np.asarray(plane, dtype=np.float64),
                error=float(error), sky=sky.astype(np.float32), sky_conf=sky_conf, notes=notes, trusted=trusted)


def measure_veil(cells, airlight, alpha, plane, sky):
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
    spot = (veil_cap < 0.5 * np.minimum(around, expected)) & (expected > 0.15)
    if spot.any():
        veil_cap = np.where(_dilate(spot.astype(np.uint8), 1) > 0, around, veil_cap)
    low = _erode(veil_cap, 1)
    edge = cv2.GaussianBlur(_erode(veil_cap, 2), (0, 0), 1.2)
    # The envelope is taken of the veil *relative to the ground ramp*, whose
    # own steepness near the horizon then costs nothing.
    slope = BANK_SLOPE / wc
    local = envelope(low / expected, edge / expected, 0.27 * slope, slope, EDGE_GAIN) * expected
    veil = np.minimum(local, 1.0 - np.exp(-ramp * RAMP_ROOM))
    veil = np.minimum(cv2.GaussianBlur(veil, (0, 0), 1.6), _dilate(low, 2))
    # Above the skyline there is no ground to clear.  Half of what every part
    # of the sky has in common is taken out, which brings cloud into view
    # without claiming a distance.
    above = 0.0
    if (sky > 0.9).sum() >= 50:
        above = 0.5 * float(np.quantile(veil_cap[sky > 0.9], 0.05))
    veil = np.clip(veil * (1.0 - sky) + above * sky, 0.0, MAX_VEIL).astype(np.float32)
    # Under open sky no large shaded area is violet.  Where taking the veil out
    # leaves shadows with more blue or red than green, the veil itself was that
    # much off colour there.
    share = 1.0 - (1.0 - veil)[..., None] ** gamma
    left = np.maximum(_erode(cells.dark, 2) / A - share, 0.0) / (1.0 - share)
    tint = np.maximum(left - left[..., 1:2] - SHADE_BLUE, 0.0) * (1.0 - share)
    tint = np.minimum(cv2.GaussianBlur(tint, (0, 0), 3.0), MAX_TINT * share).astype(np.float32)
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
    air = measure_veil(cells, g['airlight'], g['alpha'], g['plane'], g['sky'])
    air.plane_error, air.notes = g['error'], g['notes']
    return air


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

    def reset(self):
        """A new scene.  The air of the flight is still the same air."""
        self.state = self.goal = None
        self.count = 0
        self.stamp = None
        self.jumps = self.odd_sky = 0
        self.pace = self.settle
        self.cells = self.last = self.mean = None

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
        cell planes, where they are valid, and the exposure change."""
        before = self.last
        past = np.dstack([before.veil, before.tint, self.state['sky'], self.mean])
        valid = None
        if motion is not None:
            past, valid = self._carry(past, motion, frame_shape)
            if valid is not None:
                for q in (self.state, self.goal):
                    q['plane'] = move_plane(q['plane'], motion, frame_shape)
        # The same ground before and after: a common factor is the exposure.
        old, new = past[..., 5], cells.mean[..., 1]
        use = (old > 0.01) & (new > 0.01) & (old < 0.9) & (new < 0.9)
        if valid is not None:
            use &= valid
        change = 1.0
        if motion is not None and use.sum() > 0.2 * use.size:
            change = float(np.clip(np.exp(np.median(np.log(new[use] / old[use]))), 0.7, 1.4))
        for q in (self.state, self.goal):
            q['airlight'] = q['airlight'] * change
        if self.usual is not None:
            self.usual *= change
        return past, valid, change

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
            new = measure_globals(cells, self.noise, None if self.state is None else self.state['plane'], self.usual)
            # What the air of this flight looks like, learned where it shows clearly.
            level = float(new['airlight'][1])
            self.usual = level if self.usual is None and new['trusted'] > 0.5 else self.usual
            if self.usual is not None:
                self.usual *= (level / self.usual) ** (0.12 * new['trusted'])
        self.count += 1
        before, past, valid, found, change = self.last, None, None, None, 1.0
        if before is not None:
            found = motion() if motion is not None else None
            past, valid, change = self._follow_camera(cells, found, frame.shape)
            self.state['sky'] = past[..., 4]
        was = None if past is None else (self.state['airlight'].copy(), before.gamma, past[..., 0].copy(), change)
        sky = self._accept(new) if new is not None else None
        s, g = self.state, self.goal
        rate = 1.0 - math.exp(-dt / self.pace)
        s['airlight'] = np.exp((1 - rate) * np.log(s['airlight']) + rate * np.log(g['airlight']))
        s['alpha'] = (1 - rate) * s['alpha'] + rate * g['alpha']
        s['plane'] = (1 - rate) * s['plane'] + rate * g['plane']
        s['error'], s['notes'], s['sky_conf'] = g['error'], g['notes'], g['sky_conf']
        if sky is not None:
            s['sky'] = s['sky'] + 0.6 * (sky - s['sky'])
            s['sky'][s['sky'] < 0.01] = 0.0
        air = measure_veil(cells, s['airlight'], s['alpha'], s['plane'], s['sky'])
        if past is not None:
            # Without a known motion the past counts for less.
            k = 1.0 - math.exp(-dt / self.veil_settle)
            k = np.float32(k if found is not None or motion is None else max(k, 0.5))
            k = k if valid is None else np.where(valid, k, np.float32(1.0))
            known = past[..., 0] * np.float32(was[0][1] / s['airlight'][1])
            air.veil = np.clip(known + k * (air.veil - known), 0.0, MAX_VEIL).astype(np.float32)
            air.tint = past[..., 1:4] + (k if np.ndim(k) == 0 else k[..., None]) * (air.tint - past[..., 1:4])
            air.before = was
        self.mean = cells.mean[..., 1]
        air.plane_error, air.notes = s['error'], list(s['notes'])
        self.last = air
        return air
