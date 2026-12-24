"""Clear Air renderer: removes the measured air from every frame of a stream.

The atmosphere solver (``clear_air_atmosphere``) says how much light the air
added in front of each part of the ground.  This module takes that light away
and gives the ground its own contrast back.  Undoing the air multiplies
contrast by ``1/t``; whatever the video link damaged would be multiplied too.
What keeps the picture clean is the *evidence law*, measured on real drone
footage sent through H.264 at the link's rate: the share of a detail that is
real depends on almost nothing but how strong it is in the decoded picture,

    w_k = E_k / (E_k + N_k)

with ``E_k`` the local energy of size band ``k`` and one fixed floor ``N_k``
per band, over quantisers 20 to 40.  Each band is therefore amplified by

    a_k = w_k * gain + (1 - w_k)

so detail that is proven gets the full physical gain and detail that is not
stays exactly as strong as it was decoded.  Nothing is invented: the output is
a pointwise curve of a reweighted sum of decoded pixels.

Images are float32 NCHW, B G R, in [0, 1].
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from clear_air_atmosphere import AirEstimate, Atmosphere, MAX_VEIL
from clear_air_memory import SceneMemory
from fable_view_gpu import box_blur, download_bgr, gaussian_blur, select_device, smoothstep, upload_bgr
from fable_view_registration import EgoMotion

BANDS = 4
# Evidence floors in full-range 8-bit code units squared, fitted on four
# truth/H.264 pairs (clear_air_evidence.py repeats the fit).
FLOOR_LUMA = (1.02, 0.110, 0.061, 0.045)
FLOOR_CHROMA = (4.0, 0.52, 0.13, 0.045)
COLOUR_STEP = 1.2                # coarse colour error of the decoded picture, code units
COLOUR_DOUBT = 0.022             # one-sigma error of airlight colour and coded colour, relative
# Contrast per octave in sharp aerial footage: level from size to size.
SHARP_RATIO = (0.92, 0.92)
HAZY_LEVEL = 0.25                # share of the hazy picture's own brightness in the exposure of the clear one
LEAST_SLOPE = 0.46               # least brightness range kept between ground and horizon
CRISP_LIMIT = (2.8, 1.75)        # most any band may be restored

_TO_YCC = np.array([[0.0722, 0.7152, 0.2126],
                    [0.5, -0.38543, -0.11457],
                    [-0.04585, -0.45415, 0.5]], dtype=np.float32)      # rows Y Cb Cr, columns B G R
_TO_BGR = np.linalg.inv(_TO_YCC).astype(np.float32)


def linear(x):
    """BT.709 code value -> linear light."""
    x = x.clamp_min(0.0)
    return torch.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1.0 / 0.45))


def encode(x):
    """Linear light -> BT.709 code value."""
    x = x.clamp_min(0.0)
    return torch.where(x < 0.018, 4.5 * x, 1.099 * x.clamp_min(1e-6) ** 0.45 - 0.099)


def _mix(image, matrix):
    return F.conv2d(image, matrix)


def _down(x):
    if x.shape[-1] % 2 or x.shape[-2] % 2:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode='replicate')
    return F.avg_pool2d(gaussian_blur(x, 1.0, 3), 2)


def _shrink(x, like):
    if x.shape[-1] % 2 or x.shape[-2] % 2:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode='replicate')
    return F.avg_pool2d(x, 2)


def _up(x, like):
    return F.interpolate(x, size=like.shape[-2:], mode='bilinear', align_corners=False)


def split_bands(x, count=BANDS):
    bands = []
    for _ in range(count):
        low = _down(x)
        bands.append(x - _up(low, x))
        x = low
    return bands, x


def join_bands(bands, low):
    x = low
    for band in reversed(bands):
        x = _up(x, band) + band
    return x


@dataclass
class Tone:
    """Exposure of the cleared picture, eased over time."""
    pivot_in: float = -2.5          # log2 linear
    pivot_out: float = -2.5
    slope: float = 1.0
    sky: float = 0.0                # log2 gain of the sky


@dataclass
class ClearFrame:
    image: np.ndarray               # uint8 BGR, same size as the input
    air: AirEstimate
    gain: float                     # median contrast gain over the hazy quarter
    evidence: float                 # share of finest-band detail that was proven
    stacked: float = 1.0            # frames of evidence behind the median pixel
    notes: list = field(default_factory=list)


class ClearAir:
    """Frame in, clear frame out.  ``strength`` 0 returns the decoded picture."""

    def __init__(self, device='auto', require_mps=False, strength=1.0, crisp=1.0, brighten=1.0, settle=1.0,
                 steady=True):
        self.device = device if isinstance(device, torch.device) else select_device(device, require_mps)
        self.strength, self.crisp, self.brighten = float(strength), float(crisp), float(brighten)
        self.atmosphere = Atmosphere(settle=settle)
        self.memory = SceneMemory(self.device) if steady else None
        self.motion = EgoMotion()
        self.helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix='clear-air-motion')
        self.to_ycc = torch.from_numpy(_TO_YCC * 255.0).view(3, 3, 1, 1).to(self.device)
        self.to_bgr = torch.from_numpy(_TO_BGR / 255.0).view(3, 3, 1, 1).to(self.device)
        self.floors = [torch.tensor([y, c, c], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
                       for y, c in zip(FLOOR_LUMA, FLOOR_CHROMA)]
        self.luma = torch.tensor([0.0722, 0.7152, 0.2126], device=self.device).view(1, 3, 1, 1)
        self.reset()

    def reset(self):
        self.atmosphere.reset()
        self.motion.reset()
        if self.memory is not None:
            self.memory.reset()
        self.softness = None            # measured contrast ratios of the two finest bands
        self.frames = 0
        self.tone = None
        self.stamp = None
        self.size = None
        self.coarse = None

    # -- control (CPU, small grids) ----------------------------------------
    def _measure_tone(self, air, mean, stamp):
        t = (1.0 - air.veil * self.strength)[..., None] ** air.gamma
        clear = np.maximum((mean - air.airlight * (1.0 - t)) / t, 0.0)
        y = clear @ np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)
        y0 = mean @ np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)
        ground = air.sky <= 0.5
        if ground.sum() < 50:
            ground = np.ones_like(ground)
        log = np.log2(np.maximum(y, 2e-3))
        lo, mid = np.percentile(log[ground], (4, 50))
        top = float(np.percentile(log[ground], 99.3))
        mid0 = float(np.log2(max(float(np.median(y0)), 2e-3)))
        # The cleared ground is shown about as bright as the hazy picture was,
        # within limits, so the operator does not lose the shadows.
        target = float(np.clip(HAZY_LEVEL * mid0 + (0.5 - HAZY_LEVEL) * mid + 0.5 * math.log2(0.17),
                               math.log2(0.08), math.log2(0.40)))
        lift = float(np.clip(target - mid, 0.0, 2.2)) * self.brighten
        room = math.log2(0.90) - (mid + lift)
        slope = float(np.clip(min(room / max(top - mid, 0.5), 3.6 / max(mid - lo, 0.5)), 0.55, 1.0))
        sky_gain = lift
        if (~ground).sum() >= 50:
            # The sky keeps the brightness it was decoded with.
            sky_gain = float(np.clip(np.median(np.log2(np.maximum(y0[~ground], 2e-3))) - np.median(log[~ground]),
                                     -1.0, 2.0))
            # Ground at the horizon *is* air.  The tone line of the ground
            # passes through the same point the sky uses, so the two meet
            # without a step wherever the skyline is hard to place.
            meet = math.log2(max(float(air.airlight @ np.array([0.0722, 0.7152, 0.2126])), 2e-3))
            if meet - mid > 0.5:
                # Lift the shadows only as far as leaves the ground its shape.
                lift = max(min(lift, (1.0 - LEAST_SLOPE) * (meet - mid) + sky_gain), 0.0)
                slope = float(np.clip((meet + sky_gain - mid - lift) / (meet - mid), LEAST_SLOPE, 1.0))
        now = Tone(float(mid), float(mid + lift), slope, sky_gain)
        if self.tone is None:
            self.tone = now
        else:
            dt = 1.0 / 30.0 if stamp is None or self.stamp is None else float(np.clip(stamp - self.stamp, 0.0, 1.0))
            k = 1.0 - math.exp(-dt / 0.8)
            if abs(now.pivot_in - self.tone.pivot_in) > 1.5:
                k = max(k, 0.35)
            for name in ('pivot_in', 'pivot_out', 'slope', 'sky'):
                setattr(self.tone, name, (1 - k) * getattr(self.tone, name) + k * getattr(now, name))
        self.stamp = stamp
        return self.tone

    # -- picture (GPU) -----------------------------------------------------
    def _veil_plane(self, air):
        """Guided-filter coefficients of the veil, on the cell grid."""
        guide = torch.from_numpy(air.guide)[None, None].to(self.device)
        veil = torch.from_numpy(air.veil)[None, None].to(self.device)
        r = max(3, air.veil.shape[1] // 48)
        mg, mv = box_blur(guide, r), box_blur(veil, r)
        a = (box_blur(guide * veil, r) - mg * mv) / ((box_blur(guide * guide, r) - mg * mg).clamp_min(0.0) + 2e-3)
        b = mv - a * mg
        tint = torch.from_numpy(air.tint).permute(2, 0, 1)[None].to(self.device)
        planes = [box_blur(a, r), box_blur(b, r), box_blur(tint, r)]
        if air.sky_fraction > 0.0:
            sky = torch.from_numpy(air.sky)[None, None].to(self.device)
            ms = box_blur(sky, r)
            c = (box_blur(guide * sky, r) - mg * ms) / ((box_blur(guide * guide, r) - mg * mg).clamp_min(0.0) + 2e-3)
            planes += [box_blur(c, r), box_blur(ms - c * mg, r)]
        return torch.cat(planes, 1)

    def _clear(self, light, coef, airlight, gamma):
        """Take the veil out of linear light."""
        c = _up(coef, light)
        guide = light[:, 1:2] / airlight[:, 1:2]
        veil = (c[:, 0:1] * guide + c[:, 1:2]).clamp(0.0, MAX_VEIL) * self.strength
        t = (1.0 - veil) ** gamma
        added = airlight * (1.0 - t + c[:, 2:5] * self.strength)
        # Light cannot be negative.  Close to that limit the subtraction eases
        # off, so a shadow stays a shadow with shape in it, not a black hole.
        # What it leaves in is air, so it stays as brightness without the
        # colour of the air.
        full = added / light.clamp_min(1e-4)
        share = torch.where(full > 0.80, 0.80 + 0.17 * torch.tanh((full - 0.80) / 0.17), full)
        left = light * (full.clamp_max(1.0) - share) / t
        clear = light * (1.0 - share) / t - left + (left * self.luma).sum(1, keepdim=True)
        # The airlight colour is known to about two percent.  Dividing by a
        # small ``t`` turns that into a colour cast of known size; colour that
        # does not rise above it is not evidence of anything, so it fades to
        # neutral while strong colour passes untouched.
        weights = self.luma
        grey = (clear * weights).sum(1, keepdim=True)
        chroma = clear - grey
        doubt = (COLOUR_DOUBT * airlight[:, 1:2] * (1.0 - t[:, 1:2]) / t[:, 1:2]) ** 2
        strong = (chroma * chroma).mean(1, keepdim=True)
        return (grey + chroma * strong / (strong + doubt + 1e-9)).clamp_min(0.0), veil

    @staticmethod
    def _shoulder(x):
        """Unit slope up to 0.72, then a smooth approach to 1."""
        k = 0.28
        return torch.where(x > 0.72, 0.72 + k * (1.0 - torch.exp(-(x - 0.72) / k)), x)

    def _tone_gain(self, clear, tone):
        """log2 gain that moves the smooth part of the picture onto the tone line."""
        log = torch.log2((clear * self.luma).sum(1, keepdim=True).clamp_min(1.5e-3))
        r, eps = max(4, log.shape[-1] // 60), 0.35
        mean = box_blur(log, r)
        var = (box_blur(log * log, r) - mean * mean).clamp_min(0.0)
        a = var / (var + eps)
        b = mean * (1.0 - a)
        base = box_blur(a, r) * log + box_blur(b, r)
        out = tone.pivot_out + tone.slope * (base - tone.pivot_in)
        return (out - base).clamp(-2.0, 3.0)

    def render(self, x, air, tone, looks=None):
        """``x`` is the decoded picture (1x3xHxW, code values); ``looks`` the
        number of frames that agree at each pixel."""
        dev = self.device
        A = torch.from_numpy(air.airlight).view(1, 3, 1, 1).to(dev)
        gamma = torch.from_numpy(air.gamma).view(1, 3, 1, 1).to(dev)
        coef = self._veil_plane(air)

        ycc = _mix(x, self.to_ycc)
        bands, low = split_bands(ycc)
        if self.crisp > 0.0 and self.frames % 6 == 0:
            self._measure_softness(bands)

        # Operating point on the quarter-size picture: exposure and local gain.
        small = _mix(join_bands(bands[2:], low), self.to_bgr).clamp(0.0, 1.0)
        lifted, _ = self._clear(linear(small), coef, A, gamma)
        exposure = self._tone_gain(lifted, tone)
        if coef.shape[1] > 5:
            c = _up(coef[:, 5:7], small)
            sky = (c[:, 0:1] * linear(small[:, 1:2]) / A[:, 1:2] + c[:, 1:2]).clamp(0.0, 1.0)
            exposure = exposure + sky * (tone.sky - exposure)

        def finish(code, exp_map):
            clear, veil = self._clear(linear(code), coef, A, gamma)
            return encode(self._shoulder(clear * torch.exp2(exp_map))), veil

        step = 3.0 / 255.0
        weights = self.to_ycc[0:1] / 255.0
        up_, _ = finish((small + step).clamp_max(1.0), exposure)
        dn_, veil_small = finish((small - step).clamp_min(0.0), exposure)
        gain = (F.conv2d(up_ - dn_, weights) / (2.0 * step)).clamp(0.25, 16.0)
        gain = box_blur(gain, 2)

        proven, restore = None, self._crispness()
        for k, band in enumerate(bands):
            energy = box_blur(band * band, 3)
            energy = torch.cat([energy[:, 0:1], (energy[:, 1:2] + energy[:, 2:3]).mul(0.5).expand(-1, 2, -1, -1)], 1)
            floor = self.floors[k]
            if looks is not None and k < 2:
                floor = floor * SceneMemory.evidence(looks if k == 0 else _shrink(looks, band))[k]
            w = energy / (energy + floor)
            g = _up(gain, band) if k < 2 else (gain if k == 2 else _up(F.avg_pool2d(gain, 2), band))
            rest = (1.0 - w) / g.clamp_min(1.0)
            if k < 2:
                keep = torch.cat([w[:, 0:1] * restore[k], w[:, 1:3]], 1) + rest
            else:
                keep = w + rest
            if k == 0:
                proven = w[:, 0:1]
            bands[k] = band * keep
        ycc = self._hold(join_bands(bands, low), ycc)
        code = _mix(ycc, self.to_bgr).clamp(0.0, 1.0)
        out, _ = finish(code, _up(exposure, code))
        return self._settle_colour(out, gain), gain, proven, veil_small

    def _settle_colour(self, out, gain):
        """Colour that the clearing amplified out of coding error.

        The link sends colour at half size and in coarse steps; multiplied by
        the local gain those steps show as patches.  Within a neighbourhood
        colour follows brightness almost linearly, so the prediction from that
        line is the reference, and what departs from it survives in proportion
        to how far it rises above the amplified step.  Strong small colour (a
        flag, a boat, a jacket) is far above it and stays.
        """
        ycc = _mix(F.avg_pool2d(out, 4, ceil_mode=True, count_include_pad=False), self.to_ycc)
        if gain.shape[-2:] != ycc.shape[-2:]:
            gain = _up(gain, ycc)
        y, c = ycc[:, 0:1], ycc[:, 1:3]
        r = max(3, ycc.shape[-1] // 40)
        my, mc = box_blur(y, r), box_blur(c, r)
        a = (box_blur(y * c, r) - my * mc) / ((box_blur(y * y, r) - my * my).clamp_min(0.0) + 40.0)
        line = box_blur(a, r) * y + box_blur(mc - a * my, r)
        rest = c - line
        power = box_blur((rest * rest).sum(1, keepdim=True), 1)
        step = 2.0 * (COLOUR_STEP * gain) ** 2
        change = -rest * step / (power + step)
        change = _mix(torch.cat([torch.zeros_like(y), change], 1), self.to_bgr)
        return (out + _up(change, out)).clamp(0.0, 1.0)

    def _measure_softness(self, bands):
        """How much contrast the finest two sizes have lost.

        Aerial scenes carry about the same contrast at every size (their
        spectrum has no scale of its own).  Lens, zoom, air and codec break
        that rule at the fine end, so the shortfall from band to band *is* the
        blur, measured on the picture itself.
        """
        tiles = [F.avg_pool2d(b[:, 0:1] ** 2, 64 >> k) for k, b in enumerate(bands[:3])]
        h, w = min(t.shape[-2] for t in tiles), min(t.shape[-1] for t in tiles)
        if h * w < 12:
            return
        e = torch.cat([t[..., :h, :w].reshape(1, -1) for t in tiles]).cpu().numpy()
        floor = np.array(FLOOR_LUMA[:3])[:, None]
        solid = (e[0] > 2 * floor[0]) & (e[1] > 8 * floor[1])
        if solid.sum() < max(6, 0.02 * solid.size):
            solid = e[1] > 4 * floor[1]
        if solid.sum() < max(6, 0.02 * solid.size):
            return                      # nothing with structure in view: keep the last value
        e = np.maximum(e - floor, 1e-3)[:, solid]
        now = np.clip(np.median(np.sqrt(e[:2] / e[1:3]), axis=1), 0.2, 1.5)
        self.softness = now if self.softness is None else 0.85 * self.softness + 0.15 * now

    def _crispness(self):
        """Restoring gain of the two finest bands."""
        if self.softness is None or self.crisp <= 0.0:
            return 1.0, 1.0
        second = np.clip(SHARP_RATIO[1] / self.softness[1], 1.0, CRISP_LIMIT[1])
        first = np.clip(second * SHARP_RATIO[0] / self.softness[0], 1.0, CRISP_LIMIT[0])
        return float(first ** self.crisp), float(second ** self.crisp)

    @staticmethod
    def _hold(ycc, source):
        """Restored brightness may pass its neighbourhood's range only a little,
        so an edge gets steeper without growing a bright or dark outline."""
        y, was = ycc[:, 0:1], source[:, 0:1]
        high = F.max_pool2d(F.pad(was, (2, 2, 2, 2), mode='replicate'), 5, 1)
        low = -F.max_pool2d(F.pad(-was, (2, 2, 2, 2), mode='replicate'), 5, 1)
        slack = 0.18 * (high - low) + 0.5
        return torch.cat([torch.minimum(torch.maximum(y, low - slack), high + slack), ycc[:, 1:3]], 1)

    def close(self):
        self.helper.shutdown(wait=True)

    def set_steady(self, on):
        self.memory = SceneMemory(self.device) if on else None
        self.motion.reset()

    def _is_cut(self, frame):
        """A different scene, not a camera move: the coarse picture changed."""
        now = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        before, self.coarse = self.coarse, now
        return before is not None and float(np.abs(now - before).mean()) > 18.0

    def process(self, frame, stamp=None, cut=False, ignore=None):
        """Clear one uint8 BGR frame.  ``stamp`` is its time in seconds."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError('Clear Air expects uint8 BGR frames')
        if self.size is not None and self.size != frame.shape:
            self.reset()
        self.size = frame.shape
        if self._is_cut(frame) or cut or (stamp is not None and self.stamp is not None and
                                          not -0.001 <= stamp - self.stamp <= 2.0):
            cut = True
            self.motion.reset()
            self.tone = None
            if self.memory is not None:
                self.memory.reset()
        # Camera motion and atmosphere are independent; measure them side by side.
        motion = self.helper.submit(self.motion.update, frame) if self.memory is not None else None
        air = self.atmosphere.update(frame, stamp, cut, ignore)
        tone = self._measure_tone(air, self.atmosphere.cells.mean, stamp)
        found = motion.result() if motion is not None else None
        if self.strength <= 0.0:
            if self.memory is not None:
                self.memory.reset()             # its pose would go stale while it is not fed
            return ClearFrame(frame.copy(), air, 1.0, 1.0)
        with torch.no_grad():
            x, looks = upload_bgr(frame, self.device), None
            if self.memory is not None:
                x, looks = self.memory.update(x, found.H if found.ok else None)
            out, gain, proven, _ = self.render(x, air, tone, looks)
            stats = torch.stack([gain.mean(), proven.mean(),
                                 gain.new_ones(()) if looks is None else looks.mean()]).cpu().numpy()
            image = download_bgr(out)
        self.frames += 1
        return ClearFrame(image, air, float(stats[0]), float(stats[1]), float(stats[2]))
