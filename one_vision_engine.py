"""One Vision: one pass over every frame that finds what moves, takes the air
out, calms the noise and zooms.

Three small nets make the decisions, on the Neural Engine where there is one:

* ``air`` looks at the whole picture, small, and says how much light the air
  added where, and what colour that light has;
* ``watch`` sees five frames laid on top of each other and says what moves over
  the ground, and which of the frames may be averaged at each place;
* ``zoom`` sees a window from eight frames on a grid of double density and says
  how to combine them.

The GPU lays the frames exactly onto each other and makes the picture from the
decoded pixels with the arithmetic of Clear Air.  A net never outputs a
brightness.  Nothing shown is fed back into the finding of movement.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import clear_air_atmosphere as sky_and_air
import fable_view_gpu as G
import one_vision_watch as watch
import one_vision_zoom as zoom
from clear_air_atmosphere import AirEstimate, Atmosphere, WAVELENGTH_BGR, _dilate, _erode
from clear_air_engine import ClearAir, Tone
from clear_air_ops import box, control_block, linear, padded
from fable_view_registration import EgoMotion
from one_vision_air import GRID, SIZE, corrected, guess
from one_vision_align import History, scaled
from one_vision_run import WEIGHTS, Net
from one_vision_tracks import Tracker

LOOKS = ('natural', 'clear', 'night')
WINDOW = 320                    # live pixels the zoom net sees at once
VIDEO = 219.0 / 255.0           # range of the link's brightness, of ours


# -- the air ----------------------------------------------------------------
def measured(cells, noise=0.7):
    """Clear Air's measurement of this one picture, in the terms of the net:
    maps (veil, sky) on its grid, and its five numbers."""
    g = sky_and_air.measure_globals(cells, noise)
    air = sky_and_air.measure_veil(cells, g['airlight'], g['alpha'], g['plane'], g['sky'], g['lost'])
    tone = ClearAir.wanted_tone(air, cells.mean)[0]
    A = np.maximum(air.airlight, 1e-3)
    maps = [cv2.resize(m.astype(np.float32), GRID[::-1], interpolation=cv2.INTER_AREA) for m in (air.veil, air.sky)]
    return np.stack(maps), np.array([math.log(A[1]), math.log(A[0] / A[1]), math.log(A[2] / A[1]), air.alpha,
                                     tone.pivot_out - tone.pivot_in], np.float32)


class AirReader:
    def __init__(self, net):
        self.net = net

    @torch.no_grad()
    def read(self, cells):
        """Veil, sky and the five numbers of the picture behind ``cells``."""
        small = cells.small
        if small.shape[:2] != SIZE:
            small = cv2.resize(small, SIZE[::-1], interpolation=cv2.INTER_AREA)
        seen = torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1)[None].float() / 255.0
        maps, value = measured(cells)
        maps, value = torch.from_numpy(maps)[None], torch.from_numpy(value).view(1, -1, 1, 1)
        told = guess(seen, maps, value)
        more, change = self.net(torch.nn.functional.pad(seen, (0, 0, 1, 1), mode='replicate'), told)
        maps, value = corrected((more.float().cpu(), change.float().cpu()), maps, value)
        return maps[0, 0].numpy(), maps[0, 1].numpy(), value[0, :, 0, 0].numpy()


class NetAtmosphere(Atmosphere):
    """Takes the net's answers in place of the measurements; everything that
    follows the camera and the time stays as it is in Clear Air."""

    def __init__(self, reader, every=1, cap=True, **options):
        self.reader, self.cap = reader, cap
        self.seen = None
        super().__init__(every=every, **options)

    def _globals(self, cells):
        veil, sky, value = self.reader.read(cells)
        h, w = cells.shape
        self.seen = cv2.resize(veil, (w, h), interpolation=cv2.INTER_LINEAR)
        sky = np.clip(cv2.resize(sky, (w, h), interpolation=cv2.INTER_LINEAR) * 1.1 - 0.05, 0.0, 1.0).astype(np.float32)
        if (sky > 0.5).mean() < 0.01:
            sky[:] = 0.0
        light = math.exp(value[0]) * np.exp(np.array([value[1], 0.0, value[2]], np.float64))
        return dict(airlight=np.maximum(light, 0.01), alpha=float(np.clip(value[3], 0.0, 2.5)),
                    plane=np.array([50.0, 0.0, 0.0]), error=0.0, sky=sky, sky_conf=float(sky.any()), notes=[],
                    trusted=1.0, lost=0.0, held=float(value[4]))

    def _veil(self, cells, s):
        gamma = ((WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** s['alpha']).astype(np.float32)
        A = np.asarray(s['airlight'], np.float32)
        veil = self.seen
        fraction = np.clip(cells.dark / A, 0.0, 0.985)
        most = 1.0 - np.exp(-(-np.log1p(-fraction) / gamma).min(-1))
        if self.cap:
            # Air never adds more light than the darkest things around show.
            veil = np.minimum(veil, _dilate(_erode(most, 1), 2))
        sky, above = s['sky'], 0.0
        if (sky > 0.9).sum() >= 50:
            above = 0.5 * float(np.quantile(most[sky > 0.9], 0.05))
        veil = np.clip(veil * (1.0 - sky) + above * sky, 0.0, sky_and_air.MAX_VEIL).astype(np.float32)
        ground = sky <= 0.02
        if ground.sum() < 50:
            ground = np.ones_like(ground)
        tau = tuple(float(v) for v in np.percentile(-np.log1p(-veil[ground]), (10, 90)))
        return AirEstimate(A, float(s['alpha']), gamma, np.array(s['plane']), veil, (cells.mean[..., 1] / A[1]).astype(np.float32),
                           sky, np.zeros((*veil.shape, 3), np.float32), float(sky.mean()), tau, 0.0, None, True, [],
                           held=s['held'])


class SeeingAir(ClearAir):
    """Clear Air with the net's eyes, and otherwise unchanged."""

    def __init__(self, net, device='auto', cap=True, **options):
        super().__init__(device, **options)
        self.atmosphere = NetAtmosphere(AirReader(net), cap=cap, settle=options.get('settle', 1.0))
        self.reset()


# -- the whole ----------------------------------------------------------------
@dataclass
class ZoomView:
    image: np.ndarray           # what the net made of eight frames, uint8, twice the density
    raw: np.ndarray             # the same window of the present frame alone, enlarged
    x: float                    # middle, in pixels of the frame
    y: float
    width: float                # of the window, in pixels of the frame
    looks: float                # frames that went into it, on average
    lost: bool = False
    note: str = ''


@dataclass
class Vision:
    image: np.ndarray           # the picture as chosen
    raw: np.ndarray             # the decoded frame
    tracks: list
    zoom: ZoomView | None
    air: AirEstimate | None
    looks: float                # frames that went into a pixel, on average
    registered: bool
    cues: np.ndarray            # rows x, y, certainty of this frame alone
    ms: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)


class OneVision:
    def __init__(self, device='auto', require_mps=False, folder=WEIGHTS, shape=None, try_coreml=True, look='clear', detect=True):
        self.device = G.select_device(device, require_mps)
        self.nets = {n: Net(n, self.device, folder, try_coreml=try_coreml and self.device.type == 'mps') for n in ('air', 'watch', 'zoom')}
        self.smaller = None
        if try_coreml and self.device.type == 'mps':
            self.smaller = Net('watch_720', self.device, folder)
        self.clear = SeeingAir(self.nets['air'], self.device, steady=False)
        self.ops = self.clear.ops
        self.warning = self.clear.warning
        self.motion, self.history, self.tracker = EgoMotion(), History(self.device), Tracker()
        self.grids = G.GridCache(self.device)
        self.helper = ThreadPoolExecutor(max_workers=2, thread_name_prefix='one-vision')
        self.look, self.detect, self.calm = look, detect, True
        self.target, self.width = None, WINDOW          # ('point', x, y) in the present frame, or ('track', id)
        self.fresh = True
        self.reset()

    def reset(self):
        self.motion.reset()
        self.clear.reset()
        self.stamp = self.size = self.coarse = None
        self.frames = 0
        self._forget()

    def _forget(self):
        """Everything that belongs to the scene."""
        self.history.reset()
        self.tracker.reset()
        self.clear.tone = self.night = None
        # A chosen place stays where it is on the screen; a followed thing is gone.
        self.where = self.target[1:] if self.target is not None and self.target[0] == 'point' else None
        self.fresh = True

    def close(self):
        self.helper.shutdown(wait=True)
        self.clear.close()

    # -- what to look at -----------------------------------------------------
    def look_at(self, x, y):
        self.target, self.where, self.fresh = ('point', float(x), float(y)), (float(x), float(y)), True

    def follow(self, number):
        self.target, self.where = ('track', int(number)), None

    def release(self):
        self.target = self.where = None

    # -- one frame -------------------------------------------------------------
    def process(self, frame, stamp=None):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError('One Vision expects uint8 BGR frames')
        start = last = time.perf_counter()
        ms = {}

        def mark(name):
            nonlocal last
            now = time.perf_counter()
            ms[name], last = 1000.0 * (now - last), now

        full = frame
        if frame.shape[1] > self.clear.max_width:
            k = self.clear.max_width / frame.shape[1]
            frame = cv2.resize(frame, (self.clear.max_width, max(1, round(frame.shape[0] * k))), interpolation=cv2.INTER_AREA)
        stamp = (0.0 if self.stamp is None else self.stamp + 1.0 / 30.0) if stamp is None else float(stamp)
        cut = self.size is not None and self.size != frame.shape
        if self.stamp is not None and not 0.0 < stamp - self.stamp <= 1.0:
            cut = True
        now = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        changed = False
        if cut:
            self.reset()
        elif self.coarse is not None:
            light = float(np.clip(np.median((now + 1.0) / (self.coarse + 1.0)), 0.75, 1.33))
            changed = float(np.abs(now - light * self.coarse).mean()) > 18.0
        self.coarse, self.stamp, self.size = now, stamp, frame.shape

        crop = frame.shape[:2]
        # The nets halve the picture up to three times after a cell of four.
        h, w = padded(*crop)
        h, w = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        whole = frame if (h, w) == crop else cv2.copyMakeBorder(frame, 0, h - crop[0], 0, w - crop[1], cv2.BORDER_REPLICATE)
        whole = np.ascontiguousarray(whole)
        moved = self.helper.submit(self.motion.update, whole)
        air = None
        if self.look == 'clear' or (self.look == 'night' and self.frames % 8 == 0):
            air = self.helper.submit(self._air, whole, stamp, moved, changed)
        with torch.no_grad():
            y, c = self.ops.split(whole)
        found = moved.result()
        motion = found.H if found.ok else None
        self.cut = cut
        if changed and self._new_scene(found):
            self._forget()
            self.cut, motion = True, None
        self.history.add(full, y, c, stamp, motion)
        mark('camera')
        with torch.no_grad():
            y, c, looks, cues = self._watch(y, c)
        mark('watch')
        tracks = []
        if self.detect:
            tracks = self.tracker.update(cues, motion, stamp, crop)
        mark('tracks')
        image, mean = self._picture(frame, whole, y, c, looks, None if air is None else air.result(), stamp, crop)
        mark('picture')
        view = self._zoom(full, frame, image, motion, tracks)
        mark('zoom')
        self.frames += 1
        ms['total'] = 1000.0 * (time.perf_counter() - start)
        p = cues[0]
        at = np.argwhere(p > 0.3)[:200]
        return Vision(image, frame, tracks, view, self.clear.atmosphere.last, mean, motion is not None,
                      np.array([[4 * x + 1.5, 4 * yy + 1.5, p[yy, x]] for yy, x in at]).reshape(-1, 3), ms,
                      {'look': self.look, 'size': (crop[1], crop[0]), 'device': str(self.device),
                       'nets': {n: net.used for n, net in self.nets.items()} | {'watch': self.watched_on}})

    @staticmethod
    def _new_scene(found):
        """A fast pan changes the picture as much as a new scene does; there
        the ground can still be followed."""
        return not (found.ok and found.model != 'translation' and found.inlier_ratio > 0.3)

    def _air(self, whole, stamp, moved, changed):
        def motion():
            r = moved.result()
            return r.H if r.ok else None
        cut = changed and self._new_scene(moved.result())
        return self.clear.atmosphere.update(whole, stamp, cut, None, motion)

    def _watch(self, y, c):
        """Lays the past on the present and asks the net."""
        chosen = self.history.pick(watch.LAGS)
        self.history.settle(chosen)
        ys, cs = self.history.lay(chosen)
        n = len(watch.LAGS)
        luma = (ys.view(1, n, *y.shape[-2:]) * VIDEO + 16.0) / 255.0
        colour = cs * (224.0 / 255.0 / 255.0)
        early, late = watch.LAGS.index(3), watch.LAGS.index(16)
        chroma = torch.cat([colour[:1], colour[early:early + 1] - colour[:1], colour[late:late + 1] - colour[:1]], 1)
        ask = self.nets['watch']
        if self.smaller is not None and tuple(luma.shape) == self.smaller.shapes[0]:
            ask = self.smaller
        cue, share = ask(luma, chroma)
        self.watched_on = ask.used
        s = torch.softmax(share.float().view(n, 4, *share.shape[-2:]), 0)
        s = F.pixel_shuffle(s, 2)                       # one share per frame and colour pixel
        looks = 1.0 / (s * s).sum(0, keepdim=True)
        if self.calm:
            full = F.interpolate(s, scale_factor=2, mode='bilinear', align_corners=False)
            y, c = (ys * full).sum(0, keepdim=True), (cs * s).sum(0, keepdim=True)
        else:
            looks = torch.ones_like(looks)
        self.calmed = y, c
        return y, c, looks, cue[0].float().cpu().numpy()

    # -- the picture -------------------------------------------------------------
    def _picture(self, frame, whole, y, c, looks, air, stamp, crop):
        e, mean = self.clear, float(looks.mean())
        if self.look == 'natural':
            self.night = None
            return frame, mean
        if self.look == 'clear':
            tone = e._measure_tone(air, e.atmosphere.cells.mean, stamp)
        else:
            air = e.atmosphere.last if air is None else air
            air, tone = self._night(air, whole, stamp)
        coef = e._coefficients(air)
        with torch.no_grad():
            self.ops.set_control(control_block(air.airlight, air.gamma, e.strength, coef), coef.shape)
            develop, gain, proven, power = e.render(y, c, air, tone, looks, crop)
            if self.look == 'clear' and self.frames % 6 == 0:
                e._read_softness(e._softness_tiles(power).cpu().numpy())
            image = develop()
        if not np.isfinite(float(gain.mean())):
            raise RuntimeError('the picture arithmetic produced invalid numbers on %s' % self.device)
        return image, mean

    def _night(self, air, whole, stamp):
        """The same arithmetic with no air to take out: only the exposure, as
        far up as a dark picture needs, and no further than about four stops."""
        small = cv2.resize(whole, (160, 90), interpolation=cv2.INTER_AREA)
        light = linear(torch.from_numpy(small).float() / 255.0).numpy()
        level = np.log2(np.maximum(light @ np.array([0.0722, 0.7152, 0.2126], np.float32), 1.0e-3))
        mid, top = np.percentile(level, (50, 99))
        lift = float(np.clip(math.log2(0.10) - mid, 0.0, 4.0))
        slope = float(np.clip((math.log2(0.8) - mid - lift) / max(top - mid, 0.5), 0.5, 1.0))
        goal = Tone(float(mid), float(mid + lift), slope, 0.0)
        if self.night is None:
            self.night = goal
        else:
            for name in ('pivot_in', 'pivot_out', 'slope'):
                setattr(self.night, name, 0.96 * getattr(self.night, name) + 0.04 * getattr(goal, name))
        return replace(air, veil=np.zeros_like(air.veil), tint=np.zeros_like(air.tint), sky=np.zeros_like(air.sky),
                       sky_fraction=0.0), self.night

    # -- the zoom ----------------------------------------------------------------
    def _zoom(self, full, frame, image, motion, tracks):
        if self.target is None:
            return None
        lost, note, step = False, '', np.zeros(2)
        if self.target[0] == 'track':
            t = next((t for t in tracks if t.id == self.target[1]), None)
            if t is not None:
                self.where, step = (t.x, t.y), np.array([t.vx, t.vy])
            elif self.where is None:
                self.target = None
                return None
            else:
                lost, note = True, 'TARGET LOST'
                self._carry(motion)
        else:
            if not self.fresh:
                self._carry(motion)
        self.fresh = False
        k = full.shape[1] / frame.shape[1]              # live pixels per pixel of the picture
        side = WINDOW
        hh, ww = full.shape[:2]
        cx = float(np.clip((self.where[0] + 0.5) * k - 0.5, side / 2, ww - side / 2 - 1)) if ww > side else ww / 2
        cy = float(np.clip((self.where[1] + 0.5) * k - 0.5, side / 2, hh - side / 2 - 1)) if hh > side else hh / 2
        # Pixel of the double grid -> live pixel of the present frame.  The
        # corner sits on a whole pixel, so that the present frame is only
        # enlarged and not moved.
        x0, y0 = math.floor(cx - side / 2), math.floor(cy - side / 2)
        dense = np.array([[0.5, 0, x0 - 0.25], [0, 0.5, y0 - 0.25], [0, 0, 1.0]])
        chosen = self.history.pick(zoom.LAGS)
        self.history.settle([p for p in chosen if p.light == (1.0, 0.0)])
        stamp = chosen[0].stamp
        with torch.no_grad():
            pieces, maps = [], []
            margin = 12
            for p in chosen:
                back = scaled(p.back, 1.0 / k)
                move = np.eye(3)
                move[:2, 2] = -step * k * (stamp - p.stamp)     # a followed thing was elsewhere then
                m = back @ move @ dense
                m /= m[2, 2]
                maps.append(m)
            sizes = 2 * side
            stack, tint, phase = [], [], []
            for p, m in zip(chosen, maps):
                corners = m @ np.array([[0, sizes - 1, 0, sizes - 1], [0, 0, sizes - 1, sizes - 1], [1, 1, 1, 1.0]])
                q = corners[:2] / corners[2]
                xa, ya = np.maximum(np.floor(q.min(1)).astype(int) - margin, 0)
                xb, yb = np.minimum(np.ceil(q.max(1)).astype(int) + margin, (ww, hh))
                if xb - xa < 32 or yb - ya < 32:
                    stack.append(None)
                    continue
                y, c = self._planes(p.frame[ya:yb, xa:xb])
                local = np.array([[1, 0, -xa], [0, 1, -ya], [0, 0, 1.0]]) @ m
                grid, valid = self.grids.grid(local, (sizes, sizes), y.shape[-2:])
                a, b = p.light
                stack.append((torch.where(valid > 0.5, (G.sample(y, grid, 'bicubic') - b) / a, torch.nan),
                              torch.where(valid > 0.5, G.sample(c, grid, 'bilinear') / a, torch.nan)))
                pieces.append((p, m))
            base = stack[0]
            if base is None or bool(torch.isnan(base[0]).any()):
                base = tuple(torch.nan_to_num(v, nan=0.0) for v in base) if base is not None else None
            if base is None:
                return None
            ys = torch.cat([base[0] if s is None else torch.where(torch.isnan(s[0]), base[0], s[0]) for s in stack])
            cs = torch.cat([base[1] if s is None else torch.where(torch.isnan(s[1]), base[1], s[1]) for s in stack])
            for m in maps:
                phase.append(self._phase(m, side))
            luma = ((ys * VIDEO + 16.0) / 255.0).clamp(0.0, 1.0).transpose(0, 1)
            share, taps = self.nets['zoom'](luma, torch.cat(phase, 1))
            share, taps = share.float(), taps.float()
            made = zoom.make(luma, share, taps)
            s = F.pixel_shuffle(torch.softmax(share.view(1, len(zoom.LAGS), 4, side, side), 1).view(-1, 4, side, side), 2)
            colour = (cs * s).sum(0, keepdim=True)
            grey = (made * 255.0 - 16.0) / VIDEO
            looks = float((1.0 / (s * s).sum(0)).mean())
            shown, raw = self._coat(grey, colour, dense, k, frame, image), self._coat(ys[:1], cs[:1], dense, k, frame, frame)
        width = min(float(self.width), side)
        inset = int(round((side - width)))              # of the double grid, on each side
        if inset:
            shown, raw = shown[inset:-inset, inset:-inset], raw[inset:-inset, inset:-inset]
        return ZoomView(shown, raw, (x0 + side / 2 + 0.5) / k - 0.5, (y0 + side / 2 + 0.5) / k - 0.5, width / k, looks, lost, note)

    def _carry(self, motion):
        if motion is None or self.where is None:
            return
        x, y, z = motion @ np.array([*self.where, 1.0])
        self.where = x / z, y / z
        if self.target[0] == 'point':
            self.target = ('point', *self.where)

    def _planes(self, piece):
        x = torch.from_numpy(np.ascontiguousarray(piece)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        ycc = self.ops.ycc(x)
        return ycc[:, :1], ycc[:, 1:]

    def _phase(self, m, side):
        ax = torch.arange(side, device=self.device, dtype=torch.float32) * 2.0
        yy, xx = torch.meshgrid(ax, ax, indexing='ij')
        m = np.array(m, np.float64)
        z = m[2, 0] * xx + m[2, 1] * yy + m[2, 2]
        # Whole pixels say nothing here and would cost precision.
        ox, oy = math.floor(m[0, 2]), math.floor(m[1, 2])
        sx = (m[0, 0] * xx + m[0, 1] * yy + (m[0, 2] - ox * m[2, 2]) - ox * (m[2, 0] * xx + m[2, 1] * yy)) / z
        sy = (m[1, 0] * xx + m[1, 1] * yy + (m[1, 2] - oy * m[2, 2]) - oy * (m[2, 0] * xx + m[2, 1] * yy)) / z
        return torch.stack([torch.sin(2 * math.pi * sx), torch.sin(2 * math.pi * sy)])[None]

    def _coat(self, y, c, dense, k, before, after):
        """The window in the look of the picture: what the picture did to
        brightness and colour around each place, applied to the zoom."""
        x = self.ops.bgr(torch.cat([y, c], 1)).clamp(0.0, 1.0)
        if before is not after:
            h, w = before.shape[:2]
            x0, y0 = (dense[0, 2] + 0.25) / k, (dense[1, 2] + 0.25) / k
            span = WINDOW / k
            r = 24
            xa, ya = max(0, int(x0) - r), max(0, int(y0) - r)
            xb, yb = min(w, int(x0 + span) + r), min(h, int(y0 + span) + r)
            piece = lambda v: torch.from_numpy(np.ascontiguousarray(v[ya:yb, xa:xb])).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            a, b = F.avg_pool2d(piece(before), 2), F.avg_pool2d(piece(after), 2)
            n = 6
            ma, mb = box(a, n), box(b, n)
            slope = ((box(a * b, n) - ma * mb).sum(1, keepdim=True) /
                     ((box(a * a, n) - ma * ma).sum(1, keepdim=True) + 6e-5)).clamp(0.0, 16.0)
            slope = box(slope, n)
            rest = box(mb - slope * ma, n)
            m = dense.copy()
            m[:2] /= k
            local = np.array([[0.5, 0, -0.25 - 0.5 * xa], [0, 0.5, -0.25 - 0.5 * ya], [0, 0, 1.0]]) @ np.array(
                [[1, 0, 0.5 / k - 0.5], [0, 1, 0.5 / k - 0.5], [0, 0, 1.0]]) @ m
            grid, _ = self.grids.grid(local, x.shape[-2:], slope.shape[-2:])
            x = x * G.sample(slope, grid) + G.sample(rest, grid)
        return G.download_bgr(x)
