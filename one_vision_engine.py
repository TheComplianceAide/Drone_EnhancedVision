"""One Vision: one pass over every frame that finds what moves, takes the air
out, calms the noise and zooms.

Three small nets make the decisions, on the Neural Engine where there is one:

* ``air`` looks at the whole picture, small, and says how much light the air
  added where, and what colour that light has;
* ``watch`` sees five frames laid on top of each other and says what moves over
  the ground, and which of the frames may be averaged at each place;
* ``zoom`` sees a window from eight frames on a grid of double density and says
  how to combine them.  Its successor, taken when ``zoom2.pt`` is there, sees nine
  frames and all its own earlier answers, which lie on a sheet fixed to the ground.

The GPU lays the frames exactly onto each other and makes the picture from the
decoded pixels with the arithmetic of Clear Air.  A net never outputs a
brightness.  Nothing shown is fed back into the finding of movement.
"""
from __future__ import annotations

import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import clear_air_atmosphere as sky_and_air
import fable_view_gpu as G
import one_vision_ops as kernels
import one_vision_looks as wide
import one_vision_watch as watch
import one_vision_zoom as zoom
from clear_air_atmosphere import AirEstimate, Atmosphere, WAVELENGTH_BGR, _dilate, _erode, veil_tint
from clear_air_engine import SHADE_DOUBT, ClearAir, Tone
from clear_air_ops import box, control_block, linear, padded
from one_vision_air import GRID, SIZE, corrected, guess, held_back
from one_vision_align import Camera, History, nearby, scaled
from one_vision_coreml import NARROW, WINDOW
from one_vision_night import NightMemory
import one_vision_names as naming
import one_vision_rest as resting
import one_vision_trust as trust
import one_vision_things as things
from one_vision_ops import VIDEO
from one_vision_run import WEIGHTS, Net
from one_vision_doubt import Doubter
from one_vision_hidden import HiddenCar
from one_vision_tracks import Marks, Tracker, peaks

LOOKS = ('natural', 'clear', 'night')
EDGE = 32                       # of its window: so far from the border the zoom net's answer no longer knows of it
WHOLE = 160                     # a close view this wide or wider shows a whole thing whole
NIGHT_DOUBT = 1.5               # as SHADE_DOUBT, where no air was taken out
AIR = 'net'                     # who says how much haze there is: 'net', or 'measured' as in Clear Air
HEED = 1.0                      # how much of the net's correction of Clear Air's measurement is taken
DEEPER = 1.1                    # share of the haze taken out: the net's answer is on the careful side
LONG = 32                       # frames in a pixel of the night look, at most; more did not help
# What the long memory of the night look may change in the picture of the last
# five frames: a difference beyond DOUBT times what is usual in this picture is
# somebody dim who walks, not grain.  On 12 night scenes made for the check only,
# of 20 dim walkers that one frame shows this lost 2, Fable View's strongest 13.
TRUST, DOUBT, STEEP, USUAL, QUIET = -0.293, 0.323, 5.5, 5.0, 0.15
GHOST = 1.0, 5.0                # an older picture may differ by so many levels, or so many times what is usual here
DIM = 52.0, 58.0                # mean brightness of the picture, 0 to 255: below the first the movement net for the dark takes over, above the second it gives back
UNSEEN = 0.5                    # seconds without a mark after which a followed mover is said not to be seen


def _calm(x):
    """Blurred at half size: wide enough for grain to go, not for a person."""
    return F.avg_pool2d(F.pad(F.avg_pool2d(x, 2), (1, 1, 1, 1), mode='replicate'), 3, 1)


def no_ghosts(ys, share):
    """The shares of the movement net, without what the newest picture denies.
    Where an older picture differs from it by more than grain does, over more
    than a pixel, something went or came: that picture has no say there."""
    differ = _calm(ys - ys[:1]).abs()
    unit = torch.clamp(GHOST[1] * differ[1:, :, ::4, ::4].median(), min=GHOST[0])
    return share - F.pixel_unshuffle(3.0 * F.relu(differ / unit - 1.0), 2).reshape(share.shape)


def kept_apart(few, many, usual):
    """The picture of few frames, with that of many mixed in as far as the two
    agree.  Both are (brightness, colour, frames in it), ``usual`` the median
    difference that was found in the picture before; returns the mixture and
    the median of this one."""
    differ = _calm(many[0] - few[0]).abs()
    unit = max(QUIET, USUAL * usual)
    share = torch.sigmoid(TRUST + torch.log(many[2]) - STEEP * F.relu(differ / unit - DOUBT))
    fine = F.interpolate(share, size=few[0].shape[-2:], mode='bilinear', align_corners=False)
    mixed = tuple(a + w * (b - a) for a, b, w in zip(few, many, (fine, share, share)))
    return mixed, differ[..., ::4, ::4].median()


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
        net, number = corrected((more.float().cpu(), change.float().cpu()), maps, value)
        # Two measurements of the same air: the net's, and Clear Air's it started from.
        maps, value = torch.cat([maps[:, :1] + HEED * (net[:, :1] - maps[:, :1]), net[:, 1:]], 1), value + HEED * (number - value)
        maps[:, :1] = 1.0 - (1.0 - maps[:, :1].clamp(0.0, 0.985)) ** DEEPER
        # Last, because more haze taken out means more light the camera had held back.
        value = held_back(None, maps, value, torch.from_numpy(cells.mean).permute(2, 0, 1)[None].float())
        return maps[0, 0].numpy(), maps[0, 1].numpy(), value[0, :, 0, 0].numpy()


class NetAtmosphere(Atmosphere):
    """Takes the net's answers in place of the measurements; everything that
    follows the camera and the time stays as it is in Clear Air.

    Reading the air is the longest thing the processor does for a picture, and
    air changes slowly.  So every ``every``-th picture is read, beside the
    pictures that follow (``beside``), and what was read is used at the next
    reading, moved with the camera and scaled with its exposure.  Which picture
    uses which reading does not depend on the clock."""

    def __init__(self, reader, every=2, cap=True, beside=True, **options):
        self.reader, self.cap = reader, cap
        self.helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix='one-vision-air') if beside else None
        super().__init__(every=every, **options)

    def reset(self):
        super().reset()
        self.used = self.asked = self.new = None        # each reading: what was read, camera and exposure since then
        self.frame_shape = None

    def close(self):
        if self.helper is not None:
            self.helper.shutdown(wait=True)

    def _read(self, cells):
        veil, sky, value = self.reader.read(cells)
        h, w = cells.shape
        veil = cv2.resize(veil, (w, h), interpolation=cv2.INTER_LINEAR)
        sky = np.clip(cv2.resize(sky, (w, h), interpolation=cv2.INTER_LINEAR) * 1.1 - 0.05, 0.0, 1.0).astype(np.float32)
        if (sky > 0.5).mean() < 0.01:
            sky[:] = 0.0
        light = math.exp(value[0]) * np.exp(np.array([value[1], 0.0, value[2]], np.float64))
        return veil, dict(airlight=np.maximum(light, 0.01), alpha=float(np.clip(value[3], 0.0, 2.5)),
                          plane=np.array([50.0, 0.0, 0.0]), error=0.0, sky=sky, sky_conf=float(sky.any()), notes=[],
                          trusted=1.0, lost=1.0, roof=1.07, held=float(value[4]))

    def _globals(self, cells):
        first = self.last is None
        if self.helper is None or first:
            read = self._read(cells)
            now = [lambda: read, np.eye(3) if first else None, 1.0]
        else:
            now = [self.helper.submit(self._read, cells).result, None, 1.0]
        self.used, self.asked = now if self.helper is None or first else self.asked, now
        new = dict(self.used[0]()[1])
        self.new = None if first else new               # brought to this picture in ``_follow_camera``
        return new

    def _follow_camera(self, cells, motion, frame_shape):
        out = super()._follow_camera(cells, motion, frame_shape)
        self.frame_shape = frame_shape
        for reading in (self.used,) if self.used is self.asked else (self.used, self.asked):
            if reading[1] is None:                      # of this very picture
                reading[1] = np.eye(3)
                continue
            if motion is not None:
                reading[1] = motion @ reading[1]
            reading[2] *= out[3]
        if self.new is not None:
            self.new['sky'] = self._since(self.new['sky'], self.used)
            self.new['airlight'] = self.new['airlight'] * self.used[2]
            self.new['held'] = self.new['held'] - math.log2(self.used[2])
            self.new = None
        return out

    def _since(self, plane, reading):
        return plane if self.frame_shape is None else self._carry(plane, reading[1], self.frame_shape)[0]

    def _veil(self, cells, s):
        gamma = ((WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** s['alpha']).astype(np.float32)
        A = np.asarray(s['airlight'], np.float32)
        veil = self._since(self.used[0]()[0], self.used)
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
                           sky, veil_tint(cells, A, gamma, veil, sky), float(sky.mean()), tau, 0.0, None, True, [],
                           held=s['held'])


class SeeingAir(ClearAir):
    """Clear Air with the net's eyes, and otherwise unchanged."""

    def __init__(self, net, device='auto', cap=True, **options):
        super().__init__(device, **options)
        self.atmosphere = NetAtmosphere(AirReader(net), cap=cap, settle=options.get('settle', 0.35))
        self.reset()


# -- the whole ----------------------------------------------------------------
@dataclass
class ZoomView:
    image: np.ndarray           # what the net made of its frames, uint8, twice the density
    raw: np.ndarray             # the same window of the present frame alone, enlarged
    x: float                    # middle, in pixels of the frame
    y: float
    width: float                # of the window, in pixels of the frame
    looks: float                # frames that went into it, on average
    lost: bool = False
    note: str = ''
    rest: tuple = (0.0, 0.0)    # the chosen place minus the middle, at most a quarter of a live pixel: for showing it without a tremble


@dataclass
class NotSeen:
    """A followed mover that nothing shows: a fact, never a guess where it is."""
    seconds: float
    x: float | None             # where it was really seen last, on this picture; None if the ground could not be followed since
    y: float | None
    size: float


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
    stamp: float = 0.0          # as given to the engine
    motion: np.ndarray | None = None    # from the picture before to this one, 3 x 3; None if it could not be followed
    rest: list = field(default_factory=list)    # marks that are not shown; a click finds them
    guess: object = None        # where a followed thing that went out of sight probably is; a prediction, never a sighting
    unseen: NotSeen | None = None       # the followed mover, while nothing shows it


class OneVision:
    def __init__(self, device='auto', require_mps=False, folder=WEIGHTS, shape=None, try_coreml=True, look='clear', detect=True, air=None):
        self.device = G.select_device(device, require_mps)
        self.air = air or AIR
        if self.air not in ('net', 'measured'):
            raise ValueError(f'air: {self.air!r} is neither net nor measured')
        names = ('air',) * (self.air == 'net') + ('watch', 'zoom')
        self.owl = (Path(folder) / 'dark.pt').exists()  # whether there is a movement net for the dark
        names += ('dark',) * self.owl
        # The second zoom net if it is there, else the first.  It goes by the same name: what asks for it need not know.
        self.sheets = (Path(folder) / 'zoom2.pt').exists()
        kind = lambda n: n.replace('zoom', 'zoom2') if self.sheets else n
        self.nets = {n: Net(kind(n), self.device, folder, try_coreml=try_coreml and self.device.type == 'mps') for n in names}
        # A Core ML model has one size, so what is asked in two sizes exists twice.
        if try_coreml and self.device.type == 'mps':
            self.nets |= {n: Net(kind(n), self.device, folder) for n in ('watch_720', 'zoom_224') + ('dark_720',) * self.owl}
        self.clear = SeeingAir(self.nets['air'], self.device, steady=False) if self.air == 'net' else ClearAir(self.device, steady=False)
        self.clear.keep_lights = True
        self.ops = self.clear.ops
        self.dark = NightMemory(self.ops)       # the night look averages as long as the ground stays the same
        self.warning = self.clear.warning
        self.fast, note = kernels.best(self.device)
        if note and not self.warning:
            self.warning = note
        # No package, no model file, or an answer that differs: it costs speed, so say it.
        why = {}
        for q in self.nets.values():
            for k in ('Core ML', 'neural engine'):
                if 'not used' in q.report.get(k, {}):
                    why.setdefault(q.report[k]['not used'], []).append(q.name)
        if why and not self.warning:
            self.warning = 'Neural Engine not used: ' + '; '.join('%s (%s)' % (k, ', '.join(v)) for k, v in why.items())
        self.motion, self.tracker = Camera(), Doubter(beside=True)
        self.history = History(self.fast, max(zoom.LAGS2)) if self.sheets else History(self.fast)
        self.settled, self.nearing = threading.Event(), None        # the camera's motion is known exactly; the ground around the watched place
        self.found = None                               # the same while the nets take turns: found with the picture before
        self.sheet = self.sheet_of = None               # all answers of the close view so far, and what they are of
        self.marks, self.single = Marks(), False
        self.grids = G.GridCache(self.device)
        self.helper = ThreadPoolExecutor(max_workers=4, thread_name_prefix='one-vision')
        self.look, self.detect, self.calm = look, detect, True
        self.large, self.few = True, None               # whether large movers are looked for; the net's answer for the small picture
        self.closer, self.parts = True, 1               # whether tiny movers are looked for, and in how many parts of the picture (0 to 4) at a time
        self.finer, self.tiny = wide.Finer(), []        # which parts; what was seen there
        self.on = {}                                    # what each net last ran on
        self.eye = 'watch'                              # the movement net that looks: this one, or ``dark``
        self.repeated = False                           # the last picture given was the one before it again
        self.turns = False                              # the two large nets take turns, for a chip that is too slow for both in every picture
        self.where = self.held = None                   # its place now; a followed thing when last marked: stamp, vx, vy, size
        self.way, self.pace = [], 0.0   # its places over the last second, on the present picture; how fast it went when last marked
        self.faces = []                                 # when it was learned anew what it looks like
        self.face = self.at = self.sure = self.moved = None     # what it looks like, when it was where ``where`` says, was last really seen, last moved
        self.fit = None                                 # what the close view of a whole large thing shows, followed calmly
        self.target, self.width = None, WINDOW          # ('point', x, y) in the present frame, or ('track', id)
        self.things = things.ready(folder) if try_coreml and self.device.type == 'mps' else None       # whole animals, people, vehicles
        self.large = self.things is None                # it takes a flock for one large thing; the finder does not
        self.judge = naming.ready(folder) if try_coreml and self.device.type == 'mps' else None         # what a mark looks like
        if self.judge is not None:
            self.judge.trust = trust.ready(folder)      # which marks to believe
        self.resting = resting.Resting()                # what was recognised stays marked when it stops
        if self.judge is not None:
            self.tracker.USUAL = self.judge.FAINT
        # The two that need Core ML, and what went wrong beside the picture: said in the window and the receipt.
        self.beside = {'finder': 'on' if self.things is not None else 'not there', 'names': 'on' if self.judge is not None else 'not there'}
        self.troubles = {}
        self.holds = None, ()           # a followed whole thing and the marks inside it, for when the finder loses it
        self.can = False                # whether the camera's step to the next picture can be begun early
        self.peek = self.early = None   # who gives the next picture and its time if it is there already; its camera step, begun early
        self.looked = None, None, 0.0   # number and look of what is followed, and how real it looked
        self.hidden, self.guess, self.true = HiddenCar(), None, None     # ``true``: where it was last really seen, while the close view shows the guess
        self.last_seen = None                           # a followed thing when it was really seen last: stamp, place on the present picture, size
        self.reset()

    def reset(self, camera=True):
        self._put_back()
        self.hidden.reset()
        self.guess = None
        if camera:
            self.motion.reset()
        self.clear.reset()
        self.stamp = self.size = self.coarse = self.last = None
        self.frames, self.suspect = 0, False
        self.view = None                # the last close view and what it was made for
        self.aired = -1                 # the last frame whose air was measured
        self._forget()

    def _ahead(self, frame, stamp):
        """The camera's step to the next picture, if that is there already, while the nets are at this one."""
        self.can = frame.shape[1] <= self.clear.max_width
        if self.peek is None or self.early is not None or not self.can:
            return
        got = self.peek()
        if got is None:
            return
        after, then = got
        if after.shape != frame.shape or not 0.0 < then - stamp <= 1.0 or np.array_equal(after[::7, ::7], frame[::7, ::7]):
            return                                      # a cut or a repeated picture: nothing to gain
        kept, whole = dict(self.motion.__dict__), self._filled(after)
        self.early = after, whole, kept, self.helper.submit(self.motion.update, whole)

    def _trouble(self, what, exc):
        """Said once; the picture goes on."""
        count, why = self.troubles.get(what, (0, ''))
        why = why or ('%s: %s' % (type(exc).__name__, exc))[:200]
        self.troubles[what] = count + 1, why
        if not count:
            print('One Vision: %s stopped (%s), the picture goes on' % (what, why), file=sys.stderr, flush=True)
            self.warning = self.warning or '%s stopped: %s' % (what, why)

    def _without(self):
        """A finder or a naming net that failed is not asked again: it would fail again."""
        if self.things is not None and self.things.broken is not None:
            self._trouble('the finder of whole things', self.things.broken)
            gone, self.things, self.beside['finder'] = self.things, None, 'stopped'
            self.large = True
            gone.close()
        if self.judge is not None and self.judge.broken is not None:
            self._trouble('the naming net', self.judge.broken)
            gone, self.judge, self.beside['names'] = self.judge, None, 'stopped'
            gone.close()
            self.tracker.USUAL = type(self.tracker).USUAL           # nobody sorts out the faint ones any more
            self.resting.reset()
            self.hidden.alike, self.hidden.weak = None, ()

    def _put_back(self):
        """The step was taken to a picture that does not come: the camera is where it was."""
        early, self.early = self.early, None
        if early is not None:
            try:
                early[3].result()
            except Exception:                           # it would have been said with its picture
                pass
            self.motion.__dict__.clear()
            self.motion.__dict__.update(early[2])

    @staticmethod
    def _filled(frame):
        """The picture, filled up to what the nets need: they halve it up to three times after a cell of four."""
        h, w = padded(*frame.shape[:2])
        h, w = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        whole = frame if (h, w) == frame.shape[:2] else cv2.copyMakeBorder(frame, 0, h - frame.shape[0], 0, w - frame.shape[1], cv2.BORDER_REPLICATE)
        return np.ascontiguousarray(whole)

    def _forget(self):
        """Everything that belongs to the scene."""
        self.history.reset()
        self.sheet = None
        self.dark.forget()
        self.usual = 0.4                        # median difference between the five frames and the long memory
        self.lit, self.light = 0.0, {}          # exposure so far, in stops, by time
        self.tracker.reset()
        if self.things is not None:
            self.things.reset()
        self.resting.reset()
        if self.judge is not None:
            self.judge.reset()
        self.marks.reset()
        self.clear.tone = self.night = None
        # What was chosen stays: a place where it is on the screen, a followed
        # thing where it was last seen, and there it is said to be lost.

    def close(self):
        self.helper.shutdown(wait=True)
        self.tracker.close()
        if self.things is not None:
            self.things.close()
        if self.judge is not None:
            self.judge.close()
        if self.air == 'net':
            self.clear.atmosphere.close()
        self.clear.close()

    # -- what to look at -----------------------------------------------------
    def look_at(self, x, y, stamp=None):
        """A place in the picture of time ``stamp``; without it, in the last one."""
        p = next((p for p in self.history.past if p.stamp == stamp), None)
        if p is not None:                               # a picture or two may have been made since the click
            x, y, z = np.linalg.solve(p.back, (x, y, 1.0))
            x, y = x / z, y / z
        self.target, self.where = ('point', float(x), float(y)), (float(x), float(y))      # in the last picture shown
        self.sheet = self.history.spot = None

    def follow(self, number):
        self.target, self.where, self.held, self.last_seen = ('track', int(number)), None, None, None
        self.sheet = self.history.spot = None
        self.hidden.follow(int(number))
        self.guess = None
        self.face = self.at = self.sure = self.moved = None
        self.faces = []
        self.way = []

    def release(self):
        self.target = self.where = self.guess = self.sheet = self.history.spot = None
        self.hidden.release()

    def _resize(self, k):
        """The picture comes ``k`` times as large: what was chosen stays where it is in it."""
        if self.where is not None:
            self.where = tuple((v + 0.5) * k - 0.5 for v in self.where)
        if self.target is not None and self.target[0] == 'point':
            self.target = ('point', *self.where)
        if self.held is not None:
            self.held = (self.held[0], *(v * k for v in self.held[1:]))
        if self.last_seen is not None:
            at, place, size = self.last_seen
            self.last_seen = at, None if place is None else tuple((v + 0.5) * k - 0.5 for v in place), size * k
        self.face = self.sheet = self.history.spot = None
        self.faces = []

    def _pace(self, t):
        """How fast a followed thing goes over the ground, from its places over
        the last second.  What it seems to do this moment is wrong while a feed
        stalls and catches up, and then it is looked for in the wrong place."""
        return self._along(t.x, t.y, 0.3) or (t.vx, t.vy)

    def _along(self, x, y, least):
        """One more place on its way; the speed over the last second, if ``least`` of it is known."""
        self.way = [p for p in self.way if self.stamp - p[0] <= 1.0] + [[self.stamp, x, y]]
        (then, u, v), now = self.way[0], self.stamp
        return ((x - u) / (now - then), (y - v) / (now - then)) if now - then > least else None

    def _again(self, tracks, stamp):
        """The followed thing under a new number: a track that began about when it was
        last seen or later, where it must be by now, as fast and as large.  With a second
        one like it near, or before all around have been found again, none."""
        since, vx, vy, size = self.held
        gap, speed = stamp - (since if self.at is None else self.at), math.hypot(vx, vy)
        unseen = stamp - (since if self.sure is None else self.sure)
        if unseen > 2.5:
            return None
        reach = max(2.0 * size, 0.02 * self.size[1]) + 0.2 * speed * unseen
        # Its speed on the way: half of what it had and half of what it has now.
        off = lambda t: math.hypot(t.x - self.where[0] - 0.5 * (vx + t.vx) * gap, t.y - self.where[1] - 0.5 * (vy + t.vy) * gap)
        like = sorted((off(t), t.id, t) for t in tracks
                      if not t.coasting and stamp - t.age > since - 0.15 and 0.6 < t.size / size < 1.6
                      and math.hypot(t.vx - vx, t.vy - vy) < 0.3 * speed + 12.0)
        if not like or like[0][0] > reach or like[0][2].age < 0.4 or (like[1:] and like[1][0] < 2.0 * like[0][0] + size):
            return None
        return like[0][2]

    def _face(self, frame, x, y, size):
        """What a followed thing looks like, to know it by while the net marks
        nothing.  None if its ground looked the same before it came: then
        that would be the look of the ground.  One that still fits is kept: it
        has shown that nothing else around here looks like it."""
        if self.face is not None:
            half, off = self.face.shape[0] // 2, 4 + math.ceil(0.25 * size)
            x0, y0 = round(x) - half - off, round(y) - half - off
            part = frame[max(y0, 0):max(round(y) + half + off + 1, 0), max(x0, 0):max(round(x) + half + off + 1, 0)]
            if min(part.shape[:2]) >= self.face.shape[0] and cv2.matchTemplate(
                    cv2.cvtColor(np.ascontiguousarray(part), cv2.COLOR_BGR2GRAY), self.face, cv2.TM_CCOEFF_NORMED).max() > 0.85:
                return self.face
        half = min(max(round(0.75 * size), 6), 48)      # of a large thing its middle
        while True:                                     # large enough to be the only one of its kind around here
            x0, y0, side = round(x) - half, round(y) - half, 2 * half + 1
            if half > 48 or min(x0, y0) < 0 or x0 + side > frame.shape[1] or y0 + side > frame.shape[0]:
                return None
            xa, ya, near = max(x0 - 24, 0), max(y0 - 24, 0), half // 2
            part = cv2.cvtColor(np.ascontiguousarray(frame[ya:y0 + side + 24, xa:x0 + side + 24]), cv2.COLOR_BGR2GRAY)
            like = cv2.matchTemplate(part, part[y0 - ya:y0 - ya + side, x0 - xa:x0 - xa + side], cv2.TM_CCOEFF_NORMED)
            like[max(y0 - ya - near, 0):y0 - ya + near + 1, max(x0 - xa - near, 0):x0 - xa + near + 1] = -1.0
            if like.max() < 0.85:
                break
            half = math.ceil(1.35 * half)
        before = next((p for p in self.history.past if self.stamp - p.stamp > 0.25), None)
        if before is None:
            return None
        k = before.frame.shape[1] / frame.shape[1]
        back = scaled(before.back, 1.0 / k) @ np.array([[k, 0, k * (x0 + 0.5) - 0.5], [0, k, k * (y0 + 0.5) - 0.5], [0, 0, 1.0]])
        ground = cv2.warpPerspective(before.frame, back, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        face, ground = (cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in (np.ascontiguousarray(frame[y0:y0 + side, x0:x0 + side]), ground))
        if face.std() < 4.0 or cv2.matchTemplate(face, ground, cv2.TM_CCOEFF_NORMED)[0, 0] > 0.6:
            return None
        return face

    def _by_its_look(self, frame, stamp):
        """The followed thing found again by what it looked like when it was
        last marked, near where it must be by now.  Not if it is hidden, if it
        has changed, or if something beside it looks nearly the same."""
        if self.held is not None and self.faces:        # what was learned while it went under a tree is the tree
            self.face = next((f for at, f in reversed(self.faces) if at <= self.held[0] - 0.25 and f is not None), self.face)
            self.faces = []
        if self.face is None or self.held is None or self.where is None or stamp - self.held[0] > 10.0:
            return False
        since, vx, vy, size = self.held
        gap, unseen = stamp - self.at, stamp - self.sure
        if unseen > 2.5:
            return False
        side, half = self.face.shape[0], self.face.shape[0] // 2
        # A feed that stalls repeats its picture and then catches up: standing
        # still says nothing about the speed, and a leap is as long as the stall was.
        speed, still = math.hypot(vx, vy), min(stamp - self.moved, 0.7)
        reach = int(math.ceil(4.0 + 0.5 * size + speed * still + 0.35 * speed * (unseen - gap)))
        x, y = self.where[0] + vx * gap, self.where[1] + vy * gap
        x0, y0 = max(round(x) - half - reach, 0), max(round(y) - half - reach, 0)
        part = frame[y0:max(round(y) + half + reach + 1, 0), x0:max(round(x) + half + reach + 1, 0)]
        if min(part.shape[:2]) < side + 2:
            return False
        like = cv2.matchTemplate(cv2.cvtColor(np.ascontiguousarray(part), cv2.COLOR_BGR2GRAY), self.face, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(like)
        other = like.copy()
        other[max(v - half, 0):v + half + 1, max(u - half, 0):u + half + 1] = -1.0
        # Every picture is one more chance for something that only looks a little like it.
        if not best > (0.65 if gap < 0.35 else 0.82) or other.max() > best - 0.1:
            return False
        def between(a, b, c):                           # the top of the parabola through three neighbours
            bend = a - 2.0 * b + c
            return 0.0 if bend > -1e-6 else float(np.clip(0.5 * (a - c) / bend, -0.5, 0.5))
        du = between(*like[v, u - 1:u + 2]) if 0 < u < like.shape[1] - 1 else 0.0
        dv = between(*like[v - 1:v + 2, u]) if 0 < v < like.shape[0] - 1 else 0.0
        now = float(x0 + u + half + du), float(y0 + v + half + dv)
        pace = self._along(*now, 0.8)
        if pace is not None and math.hypot(*pace) < 0.3 * self.pace:
            # It went, and this has stood on the ground for longer than a feed
            # stalls: it is the ground's look.  Back to when it last went on.
            self.face, self.at, self.sure = None, self.moved, self.moved
            return False
        if still > 1e-3 and math.hypot(now[0] - self.where[0], now[1] - self.where[1]) > 0.2 * self.pace * gap:
            vx, vy = (a + 0.3 * ((b - c) / still - a) for a, b, c in zip((vx, vy), now, self.where))
            self.moved = stamp
        self.where, self.at, self.sure, self.held = now, stamp, stamp, (since, vx, vy, size)
        return True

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
        # A frozen feed repeats its last picture.  That is no new evidence, and
        # after a second of it the scene starts over, as after any gap.
        old = None if cut or self.last is None else self.last[1]
        self.repeated = old is not None and np.array_equal(frame[::7, ::7], old.raw[::7, ::7]) and np.array_equal(frame, old.raw)
        if self.repeated and self.last[0] == (self.look, self.calm, self.width, self.target):
            return replace(old, raw=frame, image=frame if old.image is old.raw else old.image, ms={}, motion=np.eye(3))
        if self.stamp is not None and not 0.0 < stamp - self.stamp <= 1.0:
            cut = True
        now = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        changed = False
        if cut:
            if self.size != frame.shape:
                self._resize(frame.shape[1] / self.size[1])
            gap = self.size == frame.shape              # the camera can often be followed across it
            self.reset(not gap)
        elif self.coarse is not None:
            light = float(np.clip(np.median((now + 1.0) / (self.coarse + 1.0)), 0.75, 1.33))
            changed = float(np.abs(now - light * self.coarse).mean()) > 18.0

        crop = frame.shape[:2]
        if self.early is not None and self.early[0] is not full:
            self._put_back()
        if self.early is not None:
            (_, whole, kept, moved), self.early = self.early, None
        else:
            whole, kept = self._filled(frame), dict(self.motion.__dict__)
            moved = self.helper.submit(self.motion.update, whole)
        if changed and not self.suspect and self._new_scene(moved.result()):
            # A damaged picture and the first of a new scene look alike.  This
            # one is shown as it came and changes nothing; the next one tells.
            self.motion.__dict__.update(kept)
            self.suspect = True
            return Vision(frame, frame, [], None, self.clear.atmosphere.last, 1.0, False, np.zeros((0, 3)),
                          {'total': 1000.0 * (time.perf_counter() - start)}, {'look': self.look, 'odd': True})
        self.coarse, self.stamp, self.size = now, stamp, frame.shape
        if self.owl:
            light = float((now @ np.array([0.114, 0.587, 0.299], np.float32)).mean())
            self.eye = 'dark' if light < DIM[self.eye == 'dark'] else 'watch'
        air = None
        if self.look == 'clear':
            air = self.helper.submit(self._air, whole, stamp, moved, changed)
        with torch.no_grad():
            y, c = self.ops.split(whole)
        found = moved.result()
        motion = found.H if found.ok else None
        self.cut = cut
        if cut:
            if gap and motion is not None and not self._new_scene(found):
                self._carry(motion)
                self._keep(motion)
            elif gap:
                self.held = self.face = None            # nobody knows where it is by now
                self.faces = []
                self._keep(None)
            motion = None
        else:
            self._keep(None if changed and self._new_scene(found) else motion)
        if changed and self._new_scene(found):
            self._forget()
            self.motion._gain = None                    # a black picture must not leave the next ones overexposed
            self.cut, motion = True, None
        self.suspect = motion is None                   # only after a picture that could be followed is one called odd
        self.history.real = crop
        self.history.add(full, y, c, stamp, motion)
        mark('camera')
        # Taking turns, the movement net looks at every second picture and the zoom
        # net at the others.  A calmed look needs the shares of the first in every one.
        rest = self.turns and motion is not None and self.frames % 2 == 1 and self.look == 'natural'
        (self.settled.set if rest else self.settled.clear)()
        asked = None if rest else self.helper.submit(self._watch, y, c, motion)
        # The ground around the watched place is fitted by itself, while the movement net runs.
        point = self.sheets and motion is not None and self.target is not None and self.target[0] == 'point'
        self.nearing = self.helper.submit(self._near, motion, self.where, full.shape[1] / frame.shape[1], rest) if point else None
        # What needs no marks is done while the net looks for them.
        if self.detect and self.things is not None:
            try:
                self.things.follow(frame, motion, stamp, self.where)
            except Exception as exc:
                self._trouble('following whole things', exc)
                self.things.reset()
        if self.detect:
            self.tracker.look(frame, None if self.things is None else self.things.gray)
        mark('beside')
        self._ahead(full, stamp)
        if rest:
            looks, cues = torch.ones_like(c[:, :1]), None
            self.calmed = y, c
        else:
            y, c, looks, cues = asked.result()
            cues = cues[:, :(crop[0] + 3) // 4, :(crop[1] + 3) // 4]     # nothing moves below the picture
        mark('watch')
        self._ahead(full, stamp)
        tracks, asked = [], []
        if self.detect:
            self.finer.travel(motion, stamp, crop)
            if not rest:
                asked = self._look_closer(motion, crop)
                if asked:
                    mark('finer')
            tracks = self.tracker.update(cues if rest else self._cues(cues, crop), motion, stamp, crop, asked)
        mark('tracks')
        if self.detect:
            try:
                tracks = self._named(tracks, frame, full, motion, stamp)
            except Exception as exc:                    # the plain marks are better than no picture
                self._trouble('naming what is marked', exc)
                for part in (self.things, self.judge, self.resting):
                    if part is not None:
                        part.reset()
            self._without()
        mark('things')
        air = None if air is None else air.result()
        mark('air wait')                                # what the haze takes longer than all of the above
        image, mean = self._picture(frame, whole, y, c, looks, air, stamp, crop, motion)
        mark('picture')
        try:
            self._predict(tracks, motion, stamp, crop, frame)
        except Exception as exc:
            self._trouble('the guess of what is hidden', exc)
            self.hidden, self.guess = HiddenCar(), None
        mark('hidden')
        view = self._zoom(full, frame, image, motion, tracks, self.turns and motion is not None and self.frames % 2 == 0)
        if self.true is not None:                       # the close view showed the guess; what is known stays what it was
            self.where, self.true = self.true, None
        unseen = self._unseen(stamp)
        mark('zoom')
        self.frames += 1
        ms['total'] = 1000.0 * (time.perf_counter() - start)
        p = np.zeros((1, 1)) if rest else cues[0]
        at = np.argwhere(p > 0.3)[:200]
        if self.judge is None or self.single:           # with names the finder and the decision net have settled what is one thing and what is not seen
            tracks = self.marks(tracks, self.target[1] if self.target and self.target[0] == 'track' else None)
        seen = Vision(image, frame, tracks, view, self.clear.atmosphere.last, mean, motion is not None,
                      np.array([[4 * x + 1.5, 4 * yy + 1.5, p[yy, x]] for yy, x in at]).reshape(-1, 3), ms,
                      {'look': self.look, 'size': (crop[1], crop[0]), 'device': str(self.device),
                       'nets': {n: self.on.get(n, self.nets[n].used) for n in ('air', 'watch', 'zoom') if n in self.nets},
                       'beside': dict(self.beside),
                       'eye': 'for the dark' if self.eye == 'dark' else 'usual', 'sat out': 'watch' if rest else 'zoom' if view is not None and self.view is None else '',
                       'tiny movers': 'switched off' if not self.closer else self.finer.why or self.parts}, stamp, motion, [] if self.judge is None else self.judge.rest, self.guess, unseen)
        self.last = (self.look, self.calm, self.width, self.target), seen
        return seen

    def _named(self, tracks, frame, full, motion, stamp):
        """The marks with whole things and what rests among them, believed or doubted, and with names."""
        followed = lambda: self.target[1] if self.target is not None and self.target[0] == 'track' else None
        if self.things is not None:
            number = followed()
            tracks = self.things._among(tracks, stamp, self._number, number, self.judge)
            holder = next((t for t in tracks if number is not None and number in getattr(t, 'holds', ())), None)
            if holder is not None:                      # what was followed turned out to be a part of it
                self.target = 'track', holder.id
            self._held_marks(tracks, followed())
        if self.judge is not None:
            tracks = self.resting.add(frame, motion, stamp, tracks, self.judge)
            tracks = self.judge.update(frame, stamp, tracks, followed(), full, motion)
            self.resting.learn(frame, stamp, tracks, self.judge, self.tracker)
            if self.things is not None:
                self.judge.scout.known = tuple((t.x, t.y, max(t.w, t.h)) for t in self.things.things if t.key or t.number)
                if self.judge.scout.found:
                    self.things.propose(self.judge.scout.found, stamp)
            self.judge.scout.found = []
        return tracks

    def _held_marks(self, tracks, number):
        """A followed whole thing that the finder loses is again the mark it was: the largest inside it."""
        if number is None:
            return
        whole = next((t for t in tracks if t.id == number), None)
        if whole is not None:
            if getattr(whole, 'holds', ()):
                self.holds = number, whole.holds
        elif self.holds[0] == number:
            left = [t for t in tracks if t.id in self.holds[1] and not t.coasting]
            if left:
                self.target = 'track', max(left, key=lambda t: t.size).id

    @staticmethod
    def _new_scene(found):
        """A fast pan changes the picture as much as a new scene does; there
        the ground can still be followed."""
        return not (found.ok and found.model != 'translation' and found.inlier_ratio > 0.3)

    def _air(self, whole, stamp, moved, changed):
        def motion():
            r = moved.result()
            return r.H if r.ok else None
        # Another look was on: what is remembered did not follow the camera.
        late, self.aired = self.aired != self.frames - 1, self.frames
        if late:
            self.clear.tone = None
        cut = late or (changed and self._new_scene(moved.result()))
        return self.clear.atmosphere.update(whole, stamp, cut, None, motion)

    @torch.no_grad()
    def _watch(self, y, c, motion):
        """Lays the past on the present and asks the net."""
        dark = self.eye == 'dark'
        chosen = self.history.pick(watch.DARK if dark else watch.LAGS)
        last = self.history.pick((1,)) if dark else []  # its average is made now
        self.laid = self.dark.expected(motion) if self.look == 'night' and self.calm else None
        # The older ones the close view needs are fitted along with these: that hardly takes longer.
        far = []
        if self.sheets and self.target is not None:
            far = zoom.LAGS2[-3:] if self.target[0] == 'point' or not self.turns else zoom.LAGS2[2:]
            far = self.history.pick([g - self.turns for g in far])      # taking turns, the close view follows one picture later
        try:
            self.history.settle(chosen + last + [self.laid] * (self.laid is not None) + far)
        finally:
            self.settled.set()
        if dark:
            self.history.three()
        ys, cs = self.history.lay(chosen, 1 if dark else None)
        # A thing of 40 pixels or more is one the net knows at a quarter of its size.
        few = self.nets[self.eye].beside(*self.fast.asked(*wide.small(ys, cs)))[0] if self.detect and self.large else None
        got, net = None, self._form(self.eye, (1, len(watch.LAGS), *y.shape[-2:]))
        if net.quick((1, len(watch.LAGS), *y.shape[-2:])):
            got = net.given(self.fast.seen(ys, cs))
            self.on['watch'] = net.used
        cue, share = self._ask(self.eye, *self.fast.asked(ys, cs)) if got is None else got
        self.on['watch'] = self.on.get(self.eye, 'watch') if got is None else net.used
        if self.calm:
            y, c, looks = self.fast.blend(ys, cs, no_ghosts(ys, share.float()))
        else:
            looks = torch.ones_like(c[:, :1])
        self.calmed = y, c
        cue = cue[0] if isinstance(cue, np.ndarray) else cue[0].float().cpu().numpy()
        if not np.isfinite(cue.sum()):
            raise RuntimeError('the movement net gave invalid numbers on the %s' % self.on['watch'])
        self.few, self.given = None, (ys, cs)
        if few is not None:
            self.few = few[0].float().cpu().numpy()
            if not np.isfinite(self.few.sum()):
                raise RuntimeError('the movement net gave invalid numbers for the small picture on the %s' % self.nets['watch'].plain)
        return y, c, looks, cue

    def _near(self, motion, where, k, rest):
        """Where the earlier pictures show the ground around the watched place; see ``History.near``.  Taking turns,
        the close view is asked while the movement net rests, and nothing would hide the time this takes.  So it is
        found one picture ahead, beside that net."""
        self.settled.wait()
        if rest:
            self.history.settle([self.history.past[1]])
            told = self._told()
            if told is not None:
                return told
        self.found = None
        x, y, z = motion @ np.array([*where, 1.0])
        h, w = self.history.real
        if z < 0.1:
            return {}
        # Small, so that as little as possible of something nearer or farther is in it; 200 pixels lost the place on a tower.
        size = int(np.clip(0.8 * self.width / k, 96, 320)) // 16 * 16
        # Outside the picture its edge is shown, so the ground there is what counts.
        x, y = (z * float(np.clip(p / z, min(size, m) / 2, m - 1 - min(size, m) / 2)) for p, m in ((x, w), (y, h)))
        if rest or not self.turns or self.sheet is None:
            return self.history.near(self.history.pick(zoom.LAGS2), (x / z, y / z), size, self.sheet)
        chosen, at = self.history.pick([0] + [g - 1 for g in zoom.LAGS2 if g > 1]), np.array([x / z, y / z, 1.0])
        near, now = self.history.near(chosen, at[:2], size, self.sheet), chosen[0]
        # How fast the place goes against the camera's motion, over the last fifth of a second.
        p = min((p for p in chosen if id(p) in near), key=lambda p: abs(now.stamp - p.stamp - 0.2), default=None)
        if p is not None:
            u, v, w = np.linalg.solve(p.back, near[id(p)] @ at)
            self.found = now, [(p, near[id(p)]) for p in chosen if id(p) in near], (np.array([u / w, v / w]) - at[:2]) / (now.stamp - p.stamp)
        return near

    def _told(self):
        """What was found with the picture before, carried on to this one; None if a picture that is needed was not looked at."""
        past = self.history.past
        if self.found is None or len(past) < 2 or self.found[0] is not past[1]:
            return None
        step = np.eye(3)
        step[:2, 2] = self.found[2] * (past[0].stamp - past[1].stamp)
        step = past[1].back @ step
        near = {id(p): m @ step for p, m in self.found[1]}
        near[id(past[1])] = step
        return near if all(id(p) in near for p in self.history.pick(zoom.LAGS2) if p is not past[0]) else None
    def _cue(self, asked):
        """The movement net's marks for this input, the short way if there is one."""
        net = self._form(self.eye, asked[0].shape)
        got = net.given(watch.pack(*asked)) if net.quick(asked[0].shape) else None
        cue = (self._ask(self.eye, *asked) if got is None else got)[0]
        return cue[0] if isinstance(cue, np.ndarray) else cue[0].float().cpu().numpy()

    def _look_closer(self, motion, crop):
        """Asks the net about some parts of the picture at twice their size.  Returns the parts."""
        self.tiny, focus = [], None
        if self.target is not None and self.where is not None and motion is not None:
            x, y, z = motion @ np.array([*self.where, 1.0])
            focus = x / z, y / z
        asked = self.finer.plan(self.given[0].shape[-2:], self.parts, focus) if self.closer else []
        with torch.no_grad():
            for part in asked:
                cue = self._cue(wide.larger(*self.fast.asked(*wide.cut(*self.given, part)), wide.Part(0, 0, part.w, part.h)))
                if not np.isfinite(cue.sum()):
                    raise RuntimeError('the movement net gave invalid numbers for a part of the picture on the %s' % self.on['watch'])
                self.tiny.append(wide.back(peaks(cue, Tracker.LOW, 200), part, crop))
        self.given = None
        return asked

    def _cues(self, cue, crop):
        """The cues of all looks as rows, one for each thing."""
        rows = peaks(cue, Tracker.LOW)
        rows = rows[(rows[:, 0] < crop[1]) & (rows[:, 1] < crop[0])]
        if self.few is not None:
            k = 4 * wide.SHRINK
            few = self.few[:, :(crop[0] + k - 1) // k, :(crop[1] + k - 1) // k]      # nothing moves below the picture
            rows = wide.one_each(rows, wide.grown(peaks(few, Tracker.LOW), crop))
        return wide.beside(rows, self.tiny, Tracker.USUAL)

    # -- the picture -------------------------------------------------------------
    def _picture(self, frame, whole, y, c, looks, air, stamp, crop, motion):
        e, mean = self.clear, looks.mean()
        usual = mean
        if self.look != 'night':
            self.dark.reset()                   # its pose would go stale while it is not fed
            self.night = None                   # and its exposure
        if self.look == 'natural':
            mean = float(mean)
            self._valid(mean)
            return frame, mean
        if self.look == 'clear':
            tone = e._measure_tone(air, e.atmosphere.cells.mean, stamp)
            e.crisp, e.shade, step, pose = 1.0, SHADE_DOUBT, None, None
        else:
            change = self._brighter()
            air, tone = self._night(whole, stamp, change)
            # Grain is not to be made crisp, and no air was taken out whose
            # colour could be wrong.
            e.crisp, e.shade = 0.0, NIGHT_DOUBT
            step = pose = None
            if self.calm:
                # In better light there is less grain, and long averages would smear water and leaves.
                self.dark.depth = 5.0 + (LONG - 5.0) * float(np.clip((tone.pivot_out - tone.pivot_in) / 1.5, 0.0, 1.0))
                step, pose = self.dark.plan(motion, *y.shape[-2:], self.laid)
            else:
                self.dark.reset()
        coef = e._coefficients(air)
        with torch.no_grad():
            self.ops.set_control(control_block(air.airlight, air.gamma, e.strength, coef, pose), coef.shape)
            if step is not None:
                now = self.history.past[0]
                many = self.dark.update(now.y, now.c, step, 2.0 ** change)
                (y, c, looks), usual = kept_apart((y, c, looks), many, self.usual)
                mean = looks.mean()
            self.calmed = y, c
            develop, gain, proven, power = e.render(y, c, air, tone, looks, crop)
            told = torch.stack([gain.mean(), mean, usual])      # every number read makes the processor wait, so all at once
            if self.look == 'clear' and self.frames % 6 == 0:
                e._read_softness(e._softness_tiles(power).cpu().numpy())
            image = develop()
        gain, mean, usual = told.tolist()
        self._valid(mean)
        if step is not None:
            self.usual += 0.2 * (usual - self.usual)
        if not np.isfinite(gain):
            raise RuntimeError('the picture arithmetic produced invalid numbers on %s' % self.device)
        return image, mean

    def _form(self, name, shape):
        return next((q for n, q in self.nets.items() if n.startswith(name + '_') and shape == q.shapes[0]), self.nets[name])

    def _ask(self, name, *x):
        """The net in the form made for this size, if there is one."""
        ask = self._form(name, tuple(x[0].shape))
        out = ask(*x)
        self.on[name] = ask.used
        return out

    def _valid(self, looks):
        if not math.isfinite(looks):
            net = self.nets[self.eye]
            if net.kind != net.plain:                   # one picture is lost; the next is made by PyTorch
                net._stopped(ValueError('it gave invalid shares'))
            raise RuntimeError('the movement net gave invalid shares on the %s' % self.on['watch'])

    def _brighter(self):
        """How much brighter the camera shows the same ground than one frame
        ago, in stops.  A step is read against the last frame.  A slow change
        is less than a code value a frame and is read over a quarter of a second."""
        past = self.history.past
        level = float(past[0].small[..., ::4, ::4].median())
        stops = lambda v: math.log2(float(linear(torch.tensor(max(v, 1.0) / 255.0))))

        def since(p):
            then = p.light[0] * level + p.light[1]
            return 0.0 if abs(then - level) < 0.8 else stops(level) - stops(then)
        change = since(past[1]) if len(past) > 1 else 0.0
        if change == 0.0:
            old = self.history.pick((8,))[0]
            if old is not past[0] and old is not past[1] and old.stamp in self.light:
                total = since(old)
                if total != 0.0:
                    change = float(np.clip(0.5 * (total - (self.lit - self.light[old.stamp])), -0.1, 0.1))
        change = float(np.clip(change, -2.0, 2.0))
        self.lit += change
        self.light[past[0].stamp] = self.lit
        while len(self.light) > 40:
            self.light.pop(next(iter(self.light)))
        return change

    def _night(self, whole, stamp, change=0.0):
        """The same arithmetic with no air to take out: only the exposure, as
        far up as a dark picture needs, and no further than three stops."""
        small = cv2.resize(whole, (160, 90), interpolation=cv2.INTER_AREA)
        light = linear(torch.from_numpy(small).float() / 255.0).numpy()
        level = np.log2(np.maximum(light @ np.array([0.0722, 0.7152, 0.2126], np.float32), 1.0e-3))
        mid, top = np.percentile(level, (50, 99))
        lift = float(np.clip(math.log2(0.10) - mid, 0.0, 3.0))
        slope = float(np.clip((math.log2(0.8) - mid - lift) / max(top - mid, 0.5), 0.5, 1.0))
        goal = Tone(float(mid), float(mid + lift), slope, 0.0)
        if self.night is None:
            self.night = goal
        else:
            # What the camera's own exposure does is taken out at once.
            self.night.pivot_in += change
            k = 1.0 - math.exp(-float(np.clip(stamp - self.toned, 0.0, 1.0)) / 0.8)
            for name in ('pivot_in', 'pivot_out', 'slope'):
                setattr(self.night, name, (1.0 - k) * getattr(self.night, name) + k * getattr(goal, name))
        self.toned = stamp
        none = np.zeros(((whole.shape[0] + 7) // 8, (whole.shape[1] + 7) // 8), np.float32)
        return AirEstimate(np.ones(3), 0.0, np.ones(3), np.zeros(3), none, none, none, np.zeros((*none.shape, 3), np.float32)), self.night

    # -- the zoom ----------------------------------------------------------------
    def _number(self):
        self.tracker.next += 1
        return self.tracker.next - 1

    def _predict(self, tracks, motion, stamp, crop, frame):
        """Where a followed thing is while nothing shows it, and which new mover it probably is."""
        self.guess = None
        if not self.detect:
            return
        number = self.target[1] if self.target is not None and self.target[0] == 'track' else None
        if self.hidden.number != number:                # chosen anew, or found again by the engine itself
            self.hidden.follow(number) if number is not None else self.hidden.release()
        if self.judge is None:
            seen = [t for t in tracks if not getattr(t, 'unsure', False) or t.id == number]
        else:
            # What it looked like is remembered while it is seen; a mark that looks like it may be it, whatever the judge says of it.
            now = self.judge.told.get(number) if any(t.id == number and not t.coasting for t in tracks) else None
            now = None if now is None or now.look is None else (number, now.look.copy(), now.real)
            if number != self.looked[0] or now is not None:
                self.looked = now or (number, None, 0.0)
            _, look, real = self.looked
            self.hidden.alike = None if look is None else lambda k: self.judge.like(look, real, k)
            seen = tracks + self.judge.rest
            self.hidden.weak = {t.id for t in seen if t.id != number and (getattr(t, 'unsure', False) or t in self.judge.rest)}
        g = self.hidden.update(stamp, seen, motion, crop, frame)
        if g is None or number is None or g.state == 'seen':
            return
        if self.at is not None and stamp - self.at < 0.3:
            return                                      # its look still tells where it is
        if g.state == 'again':
            t = next((t for t in tracks + ([] if self.judge is None else self.judge.rest) if t.id == g.number), None)
            if t is not None:
                self.target, self.where = ('track', t.id), (t.x, t.y)
                self.held, self.face, self.faces, self.way = None, None, [], []
                self.hidden.follow(t.id)
                return
        self.guess = g

    def _zoom(self, full, frame, image, motion, tracks, rest=False):
        """``rest``: show the last one again, on its place in this picture, if it still answers the question."""
        view, self.view = self.view, None
        if self.target is None:
            return None
        lost, note, step, thing, places = False, '', np.zeros(2), None, ()
        if motion is None:
            self.way = []
        elif self.way:                                  # its places so far, on this picture
            way = np.array(self.way)
            on = way[:, 1:] @ motion[:, :2].T + motion[:, 2]
            self.way = np.column_stack([way[:, 0], on[:, :2] / on[:, 2:]]).tolist()
        if self.target[0] == 'track':
            t = next((t for t in tracks if t.id == self.target[1]), None)
            if t is None:
                self._carry(motion)
                t = None if self.held is None else self._again(tracks, self.stamp)
            if t is not None and not t.coasting:
                self.target, self.where, step = ('track', t.id), (t.x, t.y), np.array([t.vx, t.vy])
                thing, places = t.size * full.shape[1] / frame.shape[1], t.trail
                self.held, self.at = (self.stamp, *self._pace(t), t.size), self.stamp
                self.sure, self.pace = self.stamp, math.hypot(*self.held[1:3])
                then = self.way[-2] if len(self.way) > 1 else None
                if then is None or math.hypot(t.x - then[1], t.y - then[2]) > 0.2 * self.pace * (self.stamp - then[0]):
                    self.moved = self.stamp             # a mark on a repeated picture is no move
                self.face = self._face(frame, t.x, t.y, t.size)
                if not self.faces or self.faces[-1][1] is not self.face:
                    self.faces = self.faces[-7:] + [(self.stamp, self.face)]
            elif t is None and self.where is None:
                self.target = None
                return None
            elif self._sought(frame, motion if t is not None else None):
                step, thing = np.array(self.held[1:3]), self.held[3] * full.shape[1] / frame.shape[1]
                note = 'Mover %d, by its look' % self.target[1]
            elif t is not None:                         # not marked now, but not long ago: where its speed takes it
                self.where, step = (t.x, t.y), np.array([t.vx, t.vy])
                thing, places = t.size * full.shape[1] / frame.shape[1], t.trail
                self.at = self.stamp
            else:
                lost, note = True, 'TARGET LOST'
                g = self.guess
                if g is not None and g.state == 'hidden' and 0 <= g.x < frame.shape[1] and 0 <= g.y < frame.shape[0]:
                    note, self.true, self.where = 'HIDDEN %.0f s, A GUESS' % g.hidden, self.where, (g.x, g.y)
        else:
            self._carry(motion)
            h, w = frame.shape[:2]
            if not (-0.5 <= self.where[0] < w and -0.5 <= self.where[1] < h):
                lost, note = True, 'OUT OF VIEW'
            if max(abs(self.where[0] / w - 0.5), abs(self.where[1] / h - 0.5)) > 1.5:
                self.release()                          # too far out to be found again
                return None
        near = {} if self.nearing is None else self.nearing.result()
        if self.target[0] == 'point' and near and not lost:
            self._stay(near, full.shape[1] / frame.shape[1])
        whole = next((t for t in tracks if getattr(t, 'box', ()) and self.target == ('track', t.id)), None)
        wide = self.width
        if whole is not None and wide >= WHOLE:         # nearer than that the pilot wants a part of it
            fit = 1.25 * max(whole.box) * full.shape[1] / frame.shape[1]
            if fit > WINDOW - 2 * EDGE:
                return self._all_of(whole, frame, image, lost, note)
            wide = max(wide, math.ceil(fit / 32) * 32)
        self.fit = None
        asked = self.look, self.calm, wide, lost, full.shape, self.target[1] if self.target[0] == 'track' else None
        if rest and view is not None and view[1] == asked:
            old, _, x, y = view                         # one picture old, never two
            return replace(old, x=old.x + self.where[0] - x, y=old.y + self.where[1] - y)
        k = full.shape[1] / frame.shape[1]              # live pixels per pixel of the picture
        # What is shown and a border around it; the net is asked no more than that.
        side = NARROW if wide <= NARROW - 2 * EDGE else WINDOW
        hh, ww = full.shape[:2]
        cx = float(np.clip((self.where[0] + 0.5) * k - 0.5, side / 2, ww - side / 2 - 1)) if ww > side else ww / 2
        cy = float(np.clip((self.where[1] + 0.5) * k - 0.5, side / 2, hh - side / 2 - 1)) if hh > side else hh / 2
        # Pixel of the double grid -> live pixel of the present frame.  The
        # corner sits on a whole pixel, so that the present frame is only
        # enlarged and not moved.
        x0, y0 = math.floor(cx - side / 2), math.floor(cy - side / 2)
        dense = np.array([[0.5, 0, x0 - 0.25], [0, 0.5, y0 - 0.25], [0, 0, 1.0]])
        chosen = self.history.pick(zoom.LAGS2 if self.sheets else zoom.LAGS)
        stamp = chosen[0].stamp
        # The movement net's step fits the last 16 pictures; older ones have drifted since.
        self.history.settle([p for p in chosen if (p.fitted is None or stamp - p.fitted > 0.2) and id(p) not in near])
        self.history.spot = cx, cy, side / 2 + 64
        with torch.no_grad():
            pieces, maps, real, gone = [], [], [], []
            margin, sizes = 12, 2 * side
            for p in chosen:
                back = scaled(near.get(id(p), p.back), 1.0 / k)
                move = np.eye(3)
                # A followed thing was elsewhere then: where its trail says, or
                # as far back as its speed says if it was not followed yet.
                n = next(i for i, q in enumerate(self.history.past) if q is p)
                move[:2, 2] = k * (np.subtract(places[-1 - n], places[-1]) if n < len(places) else -step * (stamp - p.stamp))
                m = back @ move @ dense
                m /= m[2, 2]
                maps.append(m)
                gone.append(False)
                if k == 1.0:
                    piece, rows = self.history.cut(p, m, sizes, margin)
                    gone[-1] = piece is None
                    pieces.append(pieces[0] if piece is None else piece)
                    maps[-1] = maps[0] if piece is None else m
                    real.append(real[0] if piece is None else rows)
                    continue
                # A feed larger than the picture: only the part that is needed.
                corners = m @ np.array([[0, sizes - 1, 0, sizes - 1], [0, 0, sizes - 1, sizes - 1], [1, 1, 1, 1.0]])
                q = corners[:2] / corners[2]
                u, v = p.part
                here = (0, 0, ww, hh) if not p.old else (0,) * 4 if p.frame is None else (u, v, u + p.frame.shape[1], v + p.frame.shape[0])
                xa, ya = np.maximum(np.floor(q.min(1)).astype(int) - margin, here[:2]) // 2 * 2
                xb, yb = np.minimum(np.ceil(q.max(1)).astype(int) + margin, here[2:]) // 2 * 2
                if xb - xa < 32 or yb - ya < 32:
                    pieces.append(pieces[0])                    # it did not show the place
                    maps[-1], gone[-1] = maps[0], True
                    real.append(real[0])
                    continue
                y, c = self.ops.split(np.ascontiguousarray(p.frame[ya - v:yb - v, xa - u:xb - u]))
                pieces.append((y, c, np.array([[1, 0, -xa], [0, 1, -ya], [0, 0, 1.0]]) @ m, p.light))
                real.append(None)
            if thing is not None or wide <= 120 and not near:
                # What moves by itself or stands up is not where the ground's motion puts it.
                half, margin = int(np.clip(thing / 2, 8, 64)) if thing is not None else int(wide) // 2, 24
                px, py = ((v + 0.5) * k - 0.5 for v in self.where)      # near the border not the middle of the window
                live = np.array([[1, 0, round(px) - half - margin], [0, 1, round(py) - half - margin], [0, 0, 1.0]])
                back = np.linalg.inv(dense)
                laid, _ = self.fast.window([(y, c, m @ back @ live, light) for y, c, m, light in pieces], half + margin, real)
                off = nearby(laid[:, 0].cpu().numpy(), margin, [30.0 * (stamp - p.stamp) for p in chosen], thing)
                for i, d in enumerate(off):
                    if d.any():
                        move = back @ np.array([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1.0]]) @ dense
                        y, c, m, light = pieces[i]
                        pieces[i], maps[i] = (y, c, m @ move, light), maps[i] @ move
            ys, cs = self.fast.window(pieces, side, real)
            luma = ((ys * VIDEO + 16.0) / 255.0).clamp(0.0, 1.0).transpose(0, 1).contiguous()
            if self.sheets:
                made, colour, looks = self._with_sheet((self.width, side, *asked[3:]), chosen, maps, gone, luma, cs)
            else:
                share, taps = self._ask('zoom', luma, self.fast.phase(maps, side))
                made, colour, looks = self.fast.zoomed(luma, cs, zoom.agree(luma, share.float()), taps.float())
            grey = (made * 255.0 - 16.0) / VIDEO
            both = torch.cat([self._coat(grey, colour, dense, k, frame, image), self._coat(ys[:1], cs[:1], dense, k, frame, frame)], 3)
            shown, raw = np.split(G.download_bgr(both), 2, axis=1)
            looks, level = torch.stack([looks.reshape(()), made.mean()]).tolist()
            if not (math.isfinite(looks) and math.isfinite(level)):
                self.sheet = None
                raise RuntimeError('the zoom net gave invalid numbers on the %s' % self.on['zoom'])
        width = int(round(min(float(wide), side)))
        spare = 2 * (side - width)                      # of the double grid, in all
        # The net's window stops at the edge of the frame; the part shown goes on to the place itself.
        place = [(p + 0.5) * k - 0.5 for p in self.where]
        u, v = (int(np.clip(round(2 * (p - o) + 1 - width), 0, spare)) for p, o in zip(place, (x0, y0)))
        rest = tuple(float(np.clip(p - (o + (q + width) / 2 - 0.5), -0.25, 0.25)) for p, o, q in zip(place, (x0, y0), (u, v)))
        shown, raw = (p[v:v + 2 * width, u:u + 2 * width] for p in (shown, raw))
        made = ZoomView(shown, raw, (x0 + (u + width) / 2) / k - 0.5, (y0 + (v + width) / 2) / k - 0.5, width / k, looks, lost, note, rest)
        self.view = made, asked, *self.where
        return made

    def _stay(self, near, k):
        """The camera's motion alone lets a place that stands up slide away, on a real circle flight by 100 pixels in
        three seconds.  Where it lies on the sheet does not change, and every earlier picture says where that is now."""
        if self.sheet is None or self.sheet.spot is None:
            return
        at = []
        for p in self.history.past:
            if id(p) in near and p.ground is not None and p.ground[0] is self.sheet:
                x, y, z = np.linalg.solve(p.ground[1] @ scaled(near[id(p)], 1.0 / k), self.sheet.spot)
                at.append(((x / z + 0.5) / k - 0.5, (y / z + 0.5) / k - 0.5))
        if at:
            x, y = np.median(at, 0)
            if math.hypot(x - self.where[0], y - self.where[1]) < 6.0:
                self.where = float(x), float(y)
                self.target = ('point', *self.where)
            else:
                self.sheet.spot = None                  # that is no small error: from here on it is this place

    def _with_sheet(self, of, chosen, maps, gone, luma, cs):
        """The second zoom net: asked with all its earlier answers of the same place, laid where they are now."""
        side, maps = luma.shape[-1] // 2, [None if g else m for g, m in zip(gone, maps)]
        if self.sheet is None or self.sheet_of != of or not self.sheet.lie(chosen, maps, self.history.past):
            self.sheet, self.sheet_of = zoom.Sheet(self.fast, side), of
        old, many = self.sheet.recall(luma[:, :1], cs[:1])
        stack, colours = torch.cat([luma, old[:, :1]], 1), torch.cat([cs, old[:, 1:]])
        phase = zoom.where([maps[0] if m is None else m for m in maps], side)
        net = self._form('zoom', tuple(stack.shape))
        got = net.given(self.fast.seen2(stack, many), phase, numbers=0, half=True) if net.quick(stack.shape) else None
        if got is None:
            got = net(stack, many, phase)
        self.on['zoom'] = net.used
        share, taps = got
        made, shown, colour, looks = self.fast.zoomed2(stack, colours, share.float(), taps, net.module.filters.float(), many)
        self.sheet.add(chosen, maps, made, colour)
        if self.sheet.spot is None and self.target[0] == 'point':
            k = of[3][1] / self.history.real[1]
            self.sheet.spot = chosen[0].ground[1] @ np.array([(self.where[0] + 0.5) * k - 0.5, (self.where[1] + 0.5) * k - 0.5, 1.0])
        return shown, colour, looks

    def _all_of(self, t, frame, image, lost, note):
        """The close view of a thing larger than the zoom net's window: all of it, out of the picture as it is."""
        h, w = frame.shape[:2]
        now = np.array([t.x, t.y, 1.25 * max(t.box)])
        if self.fit is None or self.fit[0] != t.id or np.hypot(*(self.fit[1] - now)[:2]) > 0.5 * now[2]:
            self.fit = t.id, now
        self.fit = t.id, self.fit[1] + np.array([0.5, 0.5, 0.15]) * (now - self.fit[1])      # it grows and shrinks calmly
        x, y, side = self.fit[1]
        side = min(side, h, w)
        x, y = float(np.clip(x, side / 2 - 0.5, w - side / 2 - 0.5)), float(np.clip(y, side / 2 - 0.5, h - side / 2 - 0.5))
        k = side / (2 * WINDOW)
        m = np.array([[k, 0, x - side / 2 + k / 2], [0, k, y - side / 2 + k / 2]])
        how = (cv2.INTER_AREA if k > 1.5 else cv2.INTER_CUBIC if k < 1 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
        shown, raw = (cv2.warpAffine(v, m, (2 * WINDOW, 2 * WINDOW), flags=how, borderMode=cv2.BORDER_REPLICATE) for v in (image, frame))
        return ZoomView(shown, raw, x, y, side, 1.0, lost, note)

    def _sought(self, frame, motion):
        """``_by_its_look`` after the ground's motion, if that was not taken yet."""
        self._carry(motion)
        if self._by_its_look(frame, self.stamp):
            return True
        if self.face is None or self.held is None or self.where is None or self.stamp - self.sure > 0.2:
            return False
        # A picture or two in which it cannot be made out: where its speed takes it.
        gap = self.stamp - self.at
        self.where, self.at = tuple(a + v * gap for a, v in zip(self.where, self.held[1:3])), self.stamp
        return True

    def _carry(self, motion):
        if motion is None or self.where is None:
            return
        x, y, z = motion @ np.array([*self.where, 1.0])
        z = max(z, 0.1)                                 # behind the camera: far out, not back from the other side
        self.where = float(np.clip(x / z, -1e5, 1e5)), float(np.clip(y / z, -1e5, 1e5))
        if self.target[0] == 'point':
            self.target = ('point', *self.where)

    def _keep(self, motion):
        """The place where a followed thing was really seen last goes with the ground."""
        if self.last_seen is None or self.last_seen[1] is None:
            return
        at, place, size = self.last_seen
        x, y, z = (0.0, 0.0, 0.0) if motion is None else motion @ np.array([*place, 1.0])
        self.last_seen = at, (float(x / z), float(y / z)) if z > 0.1 else None, size

    def _unseen(self, stamp):
        if self.target is None or self.target[0] != 'track':
            self.last_seen = None
        elif self.sure == stamp and self.where is not None and self.held is not None:     # marked, or known by its look
            self.last_seen = stamp, self.where, self.held[3]
        elif self.last_seen is not None:
            at, place, size = self.last_seen
            if self.sure is not None:
                at = min(at, self.sure)                 # ``_by_its_look`` may find that it had been the ground for a while
            if stamp - at > UNSEEN:
                return NotSeen(stamp - at, *(place or (None, None)), size)
        return None

    def _coat(self, y, c, dense, k, before, after):
        """The window in the look of the picture: what the picture did to
        brightness and colour around each place, applied to the zoom."""
        x = self.ops.bgr(torch.cat([y, c], 1)).clamp(0.0, 1.0)
        if before is not after and self.look == 'night':
            # No air to take out: the picture's own exposure and colour, read where the window lies.
            exposure, change = self.clear.placed
            m = dense.copy()
            m[:2] /= k
            m = np.array([[1, 0, 0.5 / k - 0.5], [0, 1, 0.5 / k - 0.5], [0, 0, 1.0]]) @ m
            m = np.array([[0.25, 0, -0.375], [0, 0.25, -0.375], [0, 0, 1.0]]) @ m
            grid, _ = self.grids.grid(m, x.shape[-2:], exposure.shape[-2:])
            x = self.ops.finish(x.contiguous(), G.sample(exposure, grid, 'bilinear')) + G.sample(change, grid, 'bilinear')
            return x
        if before is not after:
            h, w = before.shape[:2]
            x0, y0 = (dense[0, 2] + 0.25) / k, (dense[1, 2] + 0.25) / k
            span = x.shape[-1] / 2 / k
            r = 24
            xa, ya = max(0, int(x0) - r), max(0, int(y0) - r)
            xb, yb = min(w, int(x0 + span) + r), min(h, int(y0 + span) + r)
            pair = torch.from_numpy(np.stack([v[ya:yb, xa:xb] for v in (before, after)])).to(self.device)
            a, b = F.avg_pool2d(pair.permute(0, 3, 1, 2).float() / 255.0, 2).split(1)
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
        return x
