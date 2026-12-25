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

from clear_air_atmosphere import AirEstimate, Atmosphere
from clear_air_memory import SceneMemory
from clear_air_ops import best_ops, box, control_block, linear, padded, up
from fable_view_gpu import select_device
from fable_view_registration import EgoMotion

# Evidence floors in full-range 8-bit code units squared, fitted on four
# truth/H.264 pairs (clear_air_evidence.py repeats the fit).
FLOOR_LUMA = (1.02, 0.110, 0.061, 0.045)
FLOOR_CHROMA = (4.0, 0.52, 0.13, 0.045)      # the first is never used: the link sends no colour that fine
# Colour of dark places, as shown: below the first level, over the second, how
# many times the amplified step it has to exceed to be believed.
SHADE_TOP, SHADE_SPAN, SHADE_DOUBT = 90.0, 50.0, 5.0
COLOUR_STEP = 1.2                # coarse colour error of the decoded picture, code units
# Contrast per octave in sharp aerial footage: level from size to size.
SHARP_RATIO = (0.92, 0.92)
HAZY_LEVEL = 0.25                # share of the hazy picture's own brightness in the exposure of the clear one
GIVE_BACK = 0.75                # least share, in stops, of the light an automatic exposure held back for the haze
LIGHTS = 0.6, 0.8               # brightness from which bright surroundings are held back, and the most they get
LEAST_SLOPE = 0.46               # least brightness range kept between ground and horizon
CRISP_LIMIT = (2.8, 1.75)        # most any band may be restored
SCENE_CHANGE = 18.0              # mean change of the coarse picture that is no camera move, code units
WIDEST = 1920                    # wider pictures are processed at this width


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
    stacked: float = 1.0            # mean number of agreeing frames
    settings: dict = field(default_factory=dict)    # what this picture was made with
    notes: list = field(default_factory=list)


class ClearAir:
    """Frame in, clear frame out.  ``strength`` 0 returns the decoded picture."""

    def __init__(self, device='auto', require_mps=False, strength=1.0, crisp=1.0, brighten=1.0, settle=1.0,
                 steady=True, max_width=WIDEST, ops=None):
        self.device = device if isinstance(device, torch.device) else select_device(device, require_mps)
        self.strength, self.crisp, self.brighten = float(strength), float(crisp), float(brighten)
        self.max_width = int(max_width)
        self.shade = SHADE_DOUBT        # how much colour of dark places has to prove itself
        self.keep_lights = False        # True where the exposure is given back whatever the lights do
        self.ops, self.warning = (ops, '') if ops is not None else best_ops(self.device)
        self.atmosphere = Atmosphere(settle=settle)
        self.memory = SceneMemory(self.ops) if steady else None
        self.motion = EgoMotion()
        self.helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix='clear-air-motion')
        self.floors = [torch.tensor([y, c, c], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
                       for y, c in zip(FLOOR_LUMA, FLOOR_CHROMA)]
        self.reset()

    def reset(self):
        """Start over with nothing remembered."""
        self.atmosphere.forget()
        self.motion.reset()
        if self.memory is not None:
            self.memory.reset()
        self.softness = None            # measured contrast ratios of the two finest bands
        self.frames = 0
        self.tone = None
        self.stamp = None
        self.size = None
        self.coarse = self.thumb = self.previous = self.result = None
        self.suspect = self.repeated = False

    # -- control (CPU, small grids) ----------------------------------------
    @staticmethod
    def _ground_level(mean, airlight, gamma, veil, strength):
        """Luminance of the cells with the air taken out."""
        t = (1.0 - veil * strength)[..., None] ** gamma
        clear = np.maximum((mean - airlight * (1.0 - t)) / t, 0.0)
        return clear @ np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)

    @staticmethod
    def wanted_tone(air, mean, strength=1.0, brighten=1.0):
        """The tone this frame alone asks for."""
        y = ClearAir._ground_level(mean, air.airlight, air.gamma, air.veil, strength)
        y0 = mean @ np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)
        ground = air.sky <= 0.5
        if ground.sum() < 50:
            ground = np.ones_like(ground)
        log = np.log2(np.maximum(y, 2e-3))
        lo, mid = np.percentile(log[ground], (4, 50))
        top = float(np.percentile(log[ground], 99.3))
        mid0 = float(np.log2(max(float(np.median(y0)), 2e-3)))
        # A level at which the shadows can be read, whatever the air took.
        target = float(np.clip(HAZY_LEVEL * mid0 + (0.5 - HAZY_LEVEL) * mid + 0.5 * math.log2(0.17),
                               math.log2(0.08), math.log2(0.40)))
        # Haze adds light, and an automatic exposure answers by closing down.
        # With the haze gone the ground is too dark by just that much: the
        # light the camera held back is given back.  Not all of it, because
        # the camera may have been at its limit or set by hand.
        held = math.log2(max(float(y0.mean()), 2e-3) / max(float(np.where(ground, y, y0).mean()), 2e-3))
        # Never more than all of it, though: a dark scene is shown as dark as
        # it is.  The ground alone counts, since the sky keeps its light.
        same = math.log2(max(float(y0[ground].mean()), 2e-3) / max(float(y[ground].mean()), 2e-3))
        target = min(max(target, mid + GIVE_BACK * held), mid + max(same, 0.0))
        lift = float(np.clip(target - mid, 0.0, 2.2)) * brighten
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
        if air.held is not None:
            # The light the camera held back is known: give back just that and
            # leave the range alone.  The shoulder at the end keeps the lights.
            lift, slope = float(np.clip(air.held, 0.0, 2.2)) * brighten, 1.0
        # Less clearing also means less exposure change, down to none at all.
        share = strength
        return Tone(float(mid), float(mid + share * lift), 1.0 + share * (slope - 1.0), share * sky_gain), mid, ground

    def _measure_tone(self, air, mean, stamp):
        now, mid, ground = self.wanted_tone(air, mean, self.strength, self.brighten)
        if self.tone is None:
            self.tone = now
        else:
            dt = 1.0 / 30.0 if stamp is None or self.stamp is None else float(np.clip(stamp - self.stamp, 0.0, 1.0))
            if air.before is not None or self.toned_at != self.strength:
                # What a new estimate of the air, the camera's own exposure or
                # another strength does to the brightness of this very picture
                # is taken out at once.  Only what comes into view is adapted
                # to with time.
                light, gamma, veil, change = air.before or (air.airlight, air.gamma, air.veil, 1.0)
                old = self._ground_level(mean / change, light / change, gamma, veil, self.toned_at)
                shift = float(mid - np.percentile(np.log2(np.maximum(old, 2e-3))[ground], 50))
                self.tone.pivot_in += shift
            # Slowly while the picture is about right, quickly when a fast
            # turn has brought in ground that is shown far too bright or dark.
            shown = self.tone.pivot_out + self.tone.slope * (now.pivot_in - self.tone.pivot_in)
            k = 1.0 - math.exp(-dt / 0.8 * (1.0 + ((shown - now.pivot_out) / 0.4) ** 2))
            for name in ('pivot_in', 'pivot_out', 'slope', 'sky'):
                setattr(self.tone, name, (1 - k) * getattr(self.tone, name) + k * getattr(now, name))
        self.stamp, self.toned_at = stamp, self.strength
        return self.tone

    # -- picture (GPU) -----------------------------------------------------
    @staticmethod
    def _coefficients(air):
        """Guided-filter coefficients of the veil and the sky, on the cell
        grid: planes x rows x columns, smooth enough to be read in between."""
        r = max(3, air.veil.shape[1] // 48)
        mean = lambda a: cv2.blur(np.asarray(a, np.float32), (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)
        g = np.asarray(air.guide, np.float32)
        mg = mean(g)
        spread = np.maximum(mean(g * g) - mg * mg, 0.0) + 2e-3

        def follow(v):
            mv = mean(v)
            a = (mean(g * v) - mg * mv) / spread
            return [mean(a), mean(mv - a * mg)]

        planes = follow(air.veil) + list(np.moveaxis(mean(air.tint), -1, 0))
        return np.stack(planes + (follow(air.sky) if air.sky_fraction > 0.0 else []))

    def _tone_gain(self, light, tone):
        """log2 gain that moves the smooth part of the picture onto the tone line."""
        log = torch.log2(light.clamp_min(1.5e-3))
        r, eps = max(4, log.shape[-1] // 60), 0.35
        mean, square = box(torch.cat([log, log * log], 1), r).split(1, 1)
        var = (square - mean * mean).clamp_min(0.0)
        a = var / (var + eps)
        a, b = box(torch.cat([a, mean * (1.0 - a)], 1), r).split(1, 1)
        base = a * log + b
        out = tone.pivot_out + tone.slope * (base - tone.pivot_in)
        if self.keep_lights:
            # What would come out brighter than white is held at white as a
            # whole; the small differences on it stay.
            level, (low, most) = torch.exp2(out.clamp(-12.0, 6.0)), LIGHTS
            held = torch.where(level > low, torch.log2(most - (most - low) * torch.exp((low - level) / (most - low))), out)
            # Snow under a clear sky is as bright as it was decoded.
            out = out + min(max(2.0 * (tone.pivot_out - tone.pivot_in), 0.0), 1.0) * (held - out)
        return (out - base).clamp(-2.0, 3.0)

    def render(self, y, c, air, tone, looks, crop):
        """``y`` and ``c`` are the picture's planes; ``looks`` the number of
        frames that agree, at half size, or ``None``.  The control block must
        be set.  Returns the uint8 picture and small maps for the read-outs."""
        ops = self.ops
        # Sizes of detail.  Colour starts at half size: that is all the link sends.
        half = ops.down(y)
        z1 = torch.cat([half, c], 1)
        z2 = ops.down(z1)
        z3 = ops.down(z2)
        z4 = ops.down(z3)
        bands = [z1 - up(z2, z1), z2 - up(z3, z2), z3 - up(z4, z3)]
        power = [ops.energy(y, half)] + [F.avg_pool2d(b * b, 2) for b in bands]
        if self.crisp > 0.0 and self.softness is None:
            self._read_softness(self._softness_tiles(power).cpu().numpy())
        restore = self._crispness()

        # Operating point on the quarter-size picture: exposure and local gain.
        small = ops.bgr(z2).clamp(0.0, 1.0)
        exposure = self._tone_gain(ops.lift(small), tone)
        if air.sky_fraction > 0.0:
            s = ops._coef(5, 2, small)
            sky = (s[:, 0:1] * linear(small[:, 1:2]) / float(air.airlight[1]) + s[:, 1:2]).clamp(0.0, 1.0)
            exposure = exposure + sky * (tone.sky - exposure)
        step = 3.0 / 255.0
        rise = ops.finish((small + step).clamp_max(1.0), exposure) - ops.finish((small - step).clamp_min(0.0), exposure)
        gain = (rise * ops.luma).sum(1, keepdim=True) / (2.0 * step)
        gain = box(gain.clamp(0.25, 16.0), 2)

        # How strongly each size may be shown, at half its own resolution.
        keep = []
        for k, e in enumerate(power):
            e = box(e, 1)
            floor = self.floors[k]
            if k == 0:
                floor = floor[:, :1]
            else:
                e = torch.cat([e[:, 0:1], (e[:, 1:2] + e[:, 2:3]).mul(0.5).expand(-1, 2, -1, -1)], 1)
            if looks is not None and k < 2:
                floor = floor * SceneMemory.evidence(looks if k == 0 else F.avg_pool2d(looks, 2))[k]
            w = e / (e + floor)
            g = up(gain, e) if k == 0 else (gain if k == 1 else F.avg_pool2d(gain, 2 ** (k - 1)))
            rest = (1.0 - w) / g.clamp_min(1.0)
            if k == 0:
                proven = w
                keep.append(w * restore[0] + rest)
            elif k == 1:
                keep.append(torch.cat([w[:, 0:1] * restore[1], w[:, 1:3]], 1) + rest)
            else:
                keep.append(w + rest)
        z = up(z4, z3) + bands[2] * up(keep[3], z3)
        z = up(z, z2) + bands[1] * up(keep[2], z2)
        change = self._settle_colour(ops.finish(ops.bgr(z).clamp(0.0, 1.0), exposure), gain)
        self.placed = exposure, change          # the close view takes the same
        z = up(z, z1) + bands[0] * up(keep[1], z1)
        image = lambda: ops.develop(y, half, z, keep[0], exposure, change, crop)
        return image, gain, proven, power

    def _settle_colour(self, out, gain):
        """Correction for colour that the clearing amplified out of coding error.

        The link sends colour at half size and in coarse steps; multiplied by
        the local gain those steps show as patches.  Within a neighbourhood
        colour follows brightness almost linearly, so the prediction from that
        line is the reference, and what departs from it survives in proportion
        to how far it rises above the amplified step.  Strong small colour (a
        flag, a boat, a jacket) is far above it and stays.

        In dark places the same steps cover whole trees with violet or green.
        There a colour has to exceed the amplified step by itself; what does
        not turns grey, which is what is known about it.
        """
        ycc = self.ops.ycc(out)
        y, c = ycc[:, 0:1], ycc[:, 1:3]
        r = max(3, ycc.shape[-1] // 40)
        m = box(torch.cat([y, c, y * y, y * c], 1), r)
        my, mc = m[:, 0:1], m[:, 1:3]
        a = (m[:, 4:6] - my * mc) / ((m[:, 3:4] - my * my).clamp_min(0.0) + 40.0)
        line = box(torch.cat([a, mc - a * my], 1), r)
        rest = c - (line[:, 0:2] * y + line[:, 2:4])
        power = box((rest * rest).sum(1, keepdim=True), 1)
        step = 2.0 * (COLOUR_STEP * gain) ** 2
        kept = c - rest * step / (power + step)
        broad = box(kept, 2)
        dark = ((SHADE_TOP - y) / SHADE_SPAN).clamp(0.0, 1.0)
        doubt = self.shade * step * dark
        kept = kept * (1.0 - doubt / ((broad * broad).sum(1, keepdim=True) + doubt + 1e-6))
        return self.ops.bgr(torch.cat([torch.zeros_like(y), kept - c], 1))

    @staticmethod
    def _softness_tiles(power):
        """Energy of the three finest sizes over 64-pixel tiles, 3 x tiles."""
        tiles = [F.avg_pool2d(p[:, 0:1], 32 >> k) for k, p in enumerate(power[:3])]
        h, w = min(t.shape[-2] for t in tiles), min(t.shape[-1] for t in tiles)
        return torch.cat([t[..., :h, :w].reshape(1, -1) for t in tiles])

    def _read_softness(self, e):
        """How much contrast the finest two sizes have lost.

        Aerial scenes carry about the same contrast at every size (their
        spectrum has no scale of its own).  Lens, zoom, air and codec break
        that rule at the fine end, so the shortfall from band to band *is* the
        blur, measured on the picture itself.
        """
        if e.shape[1] < 12:
            return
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
        share = self.crisp * self.strength
        return float(first ** share), float(second ** share)

    def close(self):
        self.helper.shutdown(wait=True)

    def set_steady(self, on):
        self.memory = SceneMemory(self.ops) if on else None

    def _judge(self, frame):
        """``'same'`` scene, ``'odd'`` or ``'cut'``.

        A damaged video frame and the first frame of a new scene look alike:
        the coarse picture changes at once.  If the air already known cannot
        lie over this picture, because its ground would be darker than nothing,
        it is a new scene.  Otherwise the first such frame is shown with that
        air and changes nothing; if the next one still does not match the scene
        from before, that is a new scene too."""
        now = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        changed = False
        if self.coarse is not None:
            # The camera's exposure scales the whole picture; that is no new scene.
            exposure = float(np.clip(np.median((now + 1.0) / (self.coarse + 1.0)), 0.75, 1.33))
            changed = float(np.abs(now - exposure * self.coarse).mean()) > SCENE_CHANGE
        if changed and not self.suspect and self.atmosphere.contradicted(frame) < 0.08:
            self.suspect = True
            return 'odd'
        self.coarse, self.suspect = now, False
        return 'cut' if changed else 'same'

    def process(self, frame, stamp=None, cut=False, ignore=None):
        """Clear one uint8 BGR frame.  ``stamp`` is its time in seconds."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError('Clear Air expects uint8 BGR frames')
        original = frame
        if frame.shape[1] > self.max_width:
            size = self.max_width, max(1, round(frame.shape[0] * self.max_width / frame.shape[1]))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        if self.size is not None and self.size != frame.shape:
            self.reset()
        self.size = frame.shape
        crop = frame.shape[:2]
        h, w = padded(*crop)
        if (h, w) != crop:
            frame = cv2.copyMakeBorder(frame, 0, h - crop[0], 0, w - crop[1], cv2.BORDER_REPLICATE)
            if ignore is not None:
                ignore = np.pad(np.asarray(ignore), ((0, h - ignore.shape[0]), (0, w - ignore.shape[1])), mode='edge')
        frame = np.ascontiguousarray(frame)
        settings = {'strength': self.strength, 'steady': self.memory is not None, 'crisp': self.crisp,
                    'brighten': self.brighten, 'size': (crop[1], crop[0]), 'path': self.ops.name}
        # A frozen feed repeats its last frame.  That is no new evidence.
        thumb = frame[::7, ::7].copy()
        repeated = (self.thumb is not None and np.array_equal(thumb, self.thumb) and
                    np.array_equal(frame, self.previous))
        self.thumb, self.previous, self.repeated = thumb, frame, repeated
        if repeated and self.result is not None and self.result.settings == settings and not cut:
            self.stamp = self.atmosphere.stamp = stamp
            return self.result
        judged = self._judge(frame)
        if judged == 'cut' or cut or (stamp is not None and self.stamp is not None and
                                      not -0.001 <= stamp - self.stamp <= 2.0):
            cut, judged = True, 'cut'
            self.motion.reset()
            self.tone = None
            if self.memory is not None:
                self.memory.reset()
        found = None
        if judged == 'odd' and self.tone is not None:
            air, tone = self.atmosphere.glimpse(frame), self.tone
        else:
            # Camera motion and atmosphere are independent; measure them side by side.
            motion = self.helper.submit(self.motion.update, frame)
            air = self.atmosphere.update(frame, stamp, cut, ignore,
                                         lambda: motion.result().H if motion.result().ok else None)
            tone = self._measure_tone(air, self.atmosphere.cells.mean, stamp)
            found = motion.result()
        if self.strength <= 0.0:
            if self.memory is not None:
                self.memory.reset()             # its pose would go stale while it is not fed
            self.result = ClearFrame(original.copy(), air, 1.0, 1.0, settings=settings)
            return self.result
        steady = self.memory is not None and judged != 'odd'
        step, pose = 'start', None
        if steady:
            step, pose = self.memory.plan(found.H if found.ok else None, h, w)
        coef = self._coefficients(air)
        with torch.no_grad():
            self.ops.set_control(control_block(air.airlight, air.gamma, self.strength, coef, pose), coef.shape)
            (y, c), looks = self.ops.split(frame), None
            if steady:
                y, c, looks = self.memory.update(y, c, step, air.change)
            develop, gain, proven, power = self.render(y, c, air, tone, looks, crop)
            read = [torch.stack([gain.mean(), proven.mean(), gain.new_ones(()) if looks is None else looks.mean()])]
            fresh = self.crisp > 0.0 and self.frames % 6 == 0
            if fresh:
                read.append(self._softness_tiles(power).flatten())
            image = develop()
            read = torch.cat(read).cpu().numpy()
        if not np.isfinite(read).all():
            raise RuntimeError('the picture arithmetic produced invalid numbers on %s' % self.device)
        if fresh:
            self._read_softness(read[3:].reshape(3, -1))
        self.frames += 1
        self.result = ClearFrame(image, air, float(read[0]), float(read[1]), float(read[2]), settings=settings)
        return self.result
