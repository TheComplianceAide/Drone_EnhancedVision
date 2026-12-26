"""One Vision: one window for what moves, what the haze hides, what the dark
hides and what is too small to see.

The picture is almost everything.  Things that move over the ground carry a
small mark; clicking one opens a close view that stays on it.  Clicking the
ground opens the close view there.  Space shows the untouched feed.

Run ``_OneVision.py`` (the launcher entry) rather than this module.
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import clear_air_app as shell
import fable_view_gpu as G
from clear_air_app import BASE_H, BASE_W, BAR_H, SLOW_MS, feed_state, haze_word
from fable_view_app import (ACCENT, AMBER, BG, BORDER, DEFAULT_URL, FG, RED, SECONDARY, SURFACE, Saver, aspect_fit, chip,
                            in_rect, is_stream, place, shadow_text, text, text_width)
from one_vision_changes import Places, heading
import one_vision_looks as wide
from one_vision_feed import FeedMeter
from one_vision_engine import LOOKS, WINDOW as ZOOM_PIXELS, OneVision
from one_vision_run import WEIGHTS

WINDOW = 'One Vision'
ROOT = Path(__file__).resolve().parent
WORDS = {'natural': 'Natural', 'clear': 'Clear air', 'night': 'Night'}
FEED_MS = 1000.0 / 30.0                       # the feed brings a picture this often
PARTS = 2                                     # parts of a picture looked at for tiny movers at most: four found nothing more and marked more that was nothing
AGAIN = 900                                   # pictures after which more parts are tried again for tiny movers
TRAVELS = wide.TRAVELS
WIDTHS = (1280, 960)                        # to fall back to; the first has a Core ML model of its own
MANY = {'Person': 'people', 'Deer': 'deer', 'Aircraft': 'aircraft', 'Bus': 'buses'}
CLOSE = (320, 240, 160, 120, 80)            # live pixels across the close view
GUESS = (235, 170, 70)                      # where something out of sight probably is
NEW = (255, 196, 120)                       # what looks different from last time


@dataclass(frozen=True)
class Shown:
    frame: np.ndarray
    result: object
    pts: float
    at: float
    frozen: bool = False
    failed: str = ''
    decoded: np.ndarray = None              # as it came; ``frame`` is what was worked on and may be smaller


SOON = 5.0                      # seconds after a place was kept before it is compared with


class Memory:
    """Places the pilot asked to remember, and what looks different there now.
    The comparison takes longer than a picture may, so it runs beside them about
    once a second; what it found is moved along with the camera.  Keys are pressed
    in the window's thread, pictures come in another."""

    def __init__(self, folder=WEIGHTS):
        self.places, self.helper = Places(folder), ThreadPoolExecutor(max_workers=1, thread_name_prefix='one-vision-places')
        self.lock = threading.Lock()
        self.kept, self.began, self.failed = 0, -1e9, ''
        self.asked = None               # the comparison that runs, and the way of the camera since its picture
        self.result = None              # what the last one found, and the way of the camera since: always replaced together
        self.since, self.fresh = 0.0, False             # when the last place was kept, and whether that was just now
        self.said = self.advice = ''                    # where to fly: said by the last comparison; said twice running

    @property
    def found(self):
        now = self.result
        return None if now is None else now[0]

    def _start_over(self):
        """What still runs was asked about other places: nobody waits for it any more."""
        self.asked, self.result, self.said, self.advice = None, None, '', ''

    def remember(self, picture, when):
        with self.lock:
            self._start_over()
            self.kept, self.since, self.fresh = self.kept + 1, when, True
            self.helper.submit(self.places.remember, picture.copy(), when, time.strftime('%H:%M')).add_done_callback(self._told)

    def _told(self, job):
        if job.exception() is not None:
            self._say(job.exception())

    def _say(self, error):
        now = (str(error).strip() or type(error).__name__).splitlines()[0]
        if now != self.failed:
            print('One Vision: the place could not be compared: %s' % now, file=sys.stderr, flush=True)
        self.failed = now

    def step(self, picture, motion, when):
        """Once per picture, also for one that could not be worked on: its ``motion`` is None."""
        with self.lock:
            if not self.kept:
                return
            on = lambda way: None if motion is None or way is None else motion @ way
            if self.result is not None:
                way = on(self.result[1])                # not known: nor is where its marks belong
                self.result = None if way is None else (self.result[0], way)
            if self.asked is not None:
                self.asked = self.asked[0], on(self.asked[1])
                if self.asked[0].done():
                    self._take(*self.asked)
                    self.asked = None
            self.fresh = 0.0 <= when - self.since < SOON    # nothing to tell yet but what moves anyway
            if self.asked is None and not self.fresh and time.monotonic() - self.began >= 1.0:
                self.began = time.monotonic()
                self.asked = self.helper.submit(self.places.compare, picture.copy(), when), np.eye(3)

    def _take(self, job, way):
        self.result = None
        try:
            found, self.failed = job.result(), ''
        except Exception as exc:
            self._say(exc)
            return
        if way is not None:
            self.result = found, way
        # In a hover that drifts a little, one comparison alone may say to move.
        now = '' if way is None or found.move is None else heading(found.move)
        self.said, self.advice = now, now if now == self.said else ''

    def forget(self):
        with self.lock:
            self._start_over()
            self.helper.submit(self.places.forget).add_done_callback(self._told)
            self.kept, self.failed = 0, ''

    def close(self):
        self.helper.shutdown(wait=True)


class Session:
    """Engine, source state and operator settings; ``Pump`` drives it."""

    def __init__(self, device='auto', require_mps=False, captures=None, look='clear', folder=WEIGHTS, engine=None, air=None):
        self.engine = engine or OneVision(device, require_mps, folder=folder, air=air)
        self.device = self.engine.device
        self.lock = threading.RLock()
        self.saver = Saver(captures if captures is not None else ROOT / 'snapshots' / 'one_vision')
        self.paused = False
        self.memory = Memory(folder)
        self.mode = 'done'                      # or 'raw', 'compare', 'then'
        self.look, self.marks, self.calm, self.tiny = look, True, True, True
        self.wipe, self.wipe_goal, self.wipe_rate = 0.5, 0.5, 0.0
        self.more, self.large = False, False
        self.close_width = CLOSE[2]             # about 3x; wider would shrink what the net made
        self.shown = self.first_pts = self.source = self.clock = None
        self.waiting = None                     # the next picture, its time, and its time for the engine: taken early
        self.wish = deque()                     # what the pilot asked for, carried out between two frames
        self.frames, self.governed, self.slow_since = 0, True, None
        self.widest = None                      # working width before it was made smaller
        self.enough, self.enough_at = PARTS, 0      # parts looked at for tiny movers that this chip has time for, and since which picture
        self.hinted = False                     # that tiny movers need a hover is said once
        self.times, self.finished = deque(maxlen=600), deque(maxlen=60)
        self.stages = {}
        self.numbers, self.most = set(), 0
        self.failures, self.last_failure, self.unregistered = 0, '', 0
        self.message, self.message_until = '', 0.0
        self.lost_since = None
        self.meter, self.advised, self.told = None, '', 0.0      # what the feed is worth, what was said about it, and when that was asked last
        if self.engine.warning:
            self.notice(self.engine.warning, 15)

    frame = property(lambda self: None if self.shown is None else self.shown.frame)
    result = property(lambda self: None if self.shown is None else self.shown.result)
    pts = property(lambda self: None if self.shown is None else self.shown.pts)

    def notice(self, value, seconds=2.5):
        self.message, self.message_until = value, time.monotonic() + seconds

    def age(self):
        return 0.0 if self.shown is None else time.monotonic() - self.shown.at

    def fps(self):
        if len(self.finished) < 5:
            return 0.0
        return (len(self.finished) - 1) / max(1e-3, self.finished[-1] - self.finished[0])

    def process(self, frame, pts):
        engine = self.engine
        if self.shown is not None and pts == self.shown.pts:
            return                              # the same picture again: nothing new was seen
        engine.look, engine.calm, engine.width, engine.closer = self.look, self.calm, self.close_width, self.tiny
        while self.wish:
            name, *what = self.wish.popleft()
            if name == 'reset':
                self.full_size()                # on the engine's own thread, between two frames
            getattr(engine, name)(*what)
        held = engine.target
        t0 = time.perf_counter()
        failed = ''
        try:
            result = engine.process(frame, self.clock[2] if self.clock is not None and self.clock[0] == pts else self._taken(pts))
        except Exception as exc:
            if self.shown is None:
                raise                           # it never worked: stop visibly
            failed = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            if failed != self.last_failure:
                print('One Vision: a picture could not be made: %s' % failed, file=sys.stderr, flush=True)
            self.failures, self.last_failure = self.failures + 1, failed
            engine.reset()
            old = self.shown.result
            result = type(old)(frame.copy(), frame, [], None, None, 1.0, False, np.zeros((0, 3)), {}, {'failed': failed})
        if held is not None and engine.target is None:
            self.notice('TARGET LOST, choose again', 6)
        self.times.append(1000.0 * (time.perf_counter() - t0))
        for name, ms in result.ms.items():
            if name != result.settings.get('sat out'):
                self.stages.setdefault(name, deque(maxlen=300)).append(ms)
        self.finished.append(time.monotonic())
        self.unregistered += not result.registered
        sure = [t.id for t in result.tracks if not getattr(t, 'unsure', False)]
        self.numbers.update(sure)
        self.most = max(self.most, len(sure))
        if self.first_pts is None:
            self.first_pts = pts
        if self.wipe_rate and self.pts is not None:
            step = self.wipe_rate * max(0.0, pts - self.pts)
            self.wipe += float(np.clip(self.wipe_goal - self.wipe, -step, step))
        if result.zoom is not None and result.zoom.lost:
            self.lost_since = pts if self.lost_since is None else self.lost_since
        else:
            self.lost_since = None
        still = not failed and engine.repeated and self.shown is not None       # nothing new was seen
        self.shown = Shown(result.raw, result, pts, self.shown.at if still else time.monotonic(), still, failed, frame)
        self.frames += 1
        self.memory.step(result.raw, result.motion, pts)
        if not self.hinted and self.frames > 60 and result.settings.get('tiny movers') == TRAVELS:
            self.hinted = True
            self.notice('Hover to find tiny movers', 5)
        self._feed(frame, still)
        self._govern()

    def look_ahead(self, source):
        """If the next picture is there before this one is done, its first step runs beside the last ones of this.
        Whoever asks the source next gets that picture, and none is passed over for it."""
        ask = getattr(source, 'poll', None)
        if ask is None:
            return

        def poll(block=False):
            waiting, self.waiting = self.waiting, None
            return ask(block) if waiting is None else (*waiting[:2], True)

        def peek():
            if self.waiting is None and self.governed:
                frame, pts, fresh = ask()
                if fresh:
                    self.waiting = frame, pts, self._taken(pts)
            return None if self.waiting is None else (self.waiting[0], self.waiting[2])
        source.poll, self.engine.peek = poll, peek
    def _feed(self, frame, still):
        """Measures a live feed and says in one sentence what to change about it."""
        if not getattr(self.source, 'live', False):
            return
        self.meter = self.meter or FeedMeter(self.source.name)
        moved, now = None if self.shown.failed else self.shown.result.motion, time.time()
        moving = moved is not None and np.hypot(*np.asarray(moved)[:2, 2]) > 0.0005 * frame.shape[1]
        self.meter.add(frame.shape, list(getattr(getattr(self.source, 'inner', None), 'times', ())), now, still, moving)
        if not 0.0 <= now - self.told < 1.0:
            self.told, word = now, self.meter.advice()
            if word and not self.advised:       # once a flight, and only after a minute of it
                self.advised = word
                self.notice(word, 10)

    def _taken(self, came):
        """The time for the engine: it goes on by the steps of the stream's own
        clock, because a network delivers in bunches; by those of the arrival
        when the stream's clock stands still, runs back or runs at another pace."""
        times = list(getattr(getattr(self.source, 'inner', None), 'times', ()))
        at = next((i for i in range(len(times) - 1, -1, -1) if times[i][0] == came), None)
        now = None if at is None else times[at]
        last, taken = self.clock, came
        if last is not None:
            real = step = came - last[0]
            if now is not None and last[1] is not None and last[1][2] == now[2]:
                same = [t for t in times[:at + 1] if t[2] == now[2]]
                went, took = now[1] - same[0][1], came - same[0][0]
                if all(b[1] - a[1] > 0.004 for a, b in zip(same, same[1:])) and (took < 2.0 or 0.5 < went / took < 2.0):
                    step = now[1] - last[1][1]
            taken = last[2] + (step if 0.0 < step and real - step < 1.0 else real)
        self.clock = came, now, taken
        return taken

    def _govern(self):
        """Keep it live: if pictures take longer than the feed brings them, fewer parts
        are looked at for tiny movers and the two large nets take turns; if that is
        not enough, work on a smaller picture.  With time to spare more parts are."""
        if not self.governed or self.frames < 24:
            return
        self.slow_since = self.frames if self.slow_since is None else self.slow_since
        if self.frames - self.slow_since < 20:
            return
        engine, clear = self.engine, self.engine.clear
        took = float(np.mean(sorted(list(self.times)[-16:])[2:-2]))
        late = lambda name: float(np.median(list(self.stages.get(name, (0.0,)))[-8:]))
        finer = engine.closer and engine.parts > 0 and not engine.finer.why
        whole = sum(late(n) for n in ('camera', 'beside', 'watch', 'tracks', 'things', 'air wait', 'picture', 'hidden')) + late('finer') * finer + (late('zoom') if engine.target else 0.0)
        early = engine.peek is not None and engine.can
        if early:                                       # when there is much to do, the camera's step runs beside the picture before
            whole -= max(0.0, late('camera') - 1.0)
        # What is extra goes first.  A movement net that rests every second picture marks 65
        # instead of 73 of 100 movers, on eight test clips; no extra look makes up for that.
        if took > FEED_MS and finer and engine.parts > 0:
            engine.parts, self.slow_since = engine.parts - 1, self.frames
            self.enough, self.enough_at = engine.parts, self.frames
            return
        if took > FEED_MS and engine.large and engine.things is not None:       # the finder knows most of what is large
            engine.large, self.slow_since = False, self.frames
            return
        if engine.turns != (took > FEED_MS or engine.turns and whole > (0.92 if early else 0.8) * FEED_MS):
            engine.turns, self.slow_since = not engine.turns, self.frames
            return
        if self.frames - self.enough_at > AGAIN:
            self.enough = PARTS                             # it may have been something else that took the time
        if not engine.large and not engine.turns and took < 0.75 * FEED_MS:
            engine.large, self.slow_since = True, self.frames
            return
        each = late('finer') / engine.parts if finer else late('watch')
        if engine.closer and engine.parts < self.enough and engine.finer.why in ('', wide.NO_TIME) and took + each < 0.75 * FEED_MS:
            engine.parts, self.slow_since = engine.parts + 1, self.frames
            return
        width = min(clear.max_width, self.shown.frame.shape[1])
        smaller = [w for w in WIDTHS if w < width]
        if took > SLOW_MS and smaller:
            self.widest = self.widest or clear.max_width
            clear.max_width, self.slow_since = smaller[0], self.frames
            self.notice('Working at %d wide to stay live, R tries full size again' % smaller[0], 6)

    def full_size(self):
        if self.widest is not None:
            self.engine.clear.max_width, self.widest, self.slow_since = self.widest, None, self.frames
        self.enough = PARTS

    # -- what the pilot asks for ---------------------------------------------
    def look_at(self, x, y):
        self.wish.append(('look_at', x, y, None if self.result is None else self.result.stamp))

    def follow(self, number):
        self.wish.append(('follow', number))

    def release(self):
        self.wish.append(('release',))

    def next_target(self):
        r = self.result
        if r is None or not r.tracks:
            return self.notice('No movers seen to follow')
        order = sorted(t.id for t in r.tracks if not getattr(t, 'unsure', False)) or sorted(t.id for t in r.tracks)
        now = self.engine.target[1] if self.engine.target and self.engine.target[0] == 'track' else 0
        self.follow(next((n for n in order if n > now), order[0]))

    def click(self, x, y):
        """A click on a mover follows it; anywhere else looks there."""
        r = self.result
        if r is None:
            return
        reach = 0.02 * r.raw.shape[1]
        def off(t):
            if getattr(t, 'box', ()):
                return math.hypot(max(abs(t.x - x) - 0.5 * t.box[0], 0.0), max(abs(t.y - y) - 0.5 * t.box[1], 0.0))
            return math.hypot(t.x - x, t.y - y) - 0.5 * t.size
        near = [(off(t), t.id) for t in r.tracks] or [(math.inf, 0)]
        if min(near)[0] >= reach:                       # nothing shown there: perhaps something the judge does not believe
            near = [(off(t), t.id) for t in r.rest]
        if near and min(near)[0] < reach:
            self.follow(min(near)[1])
        else:
            self.look_at(x, y)

    def save(self, view=None, source=''):
        s = self.shown
        if s is None:
            return self.notice('Nothing to save yet')
        r = s.result
        details = {'app': 'One Vision', 'source': source, 'source_time': s.pts, 'device': str(self.device), 'made_with': r.settings,
                   'frames_used': r.looks,
                   'movers': [{'number': t.id, 'x': t.x, 'y': t.y, 'size': t.size, 'pixels_per_second': [t.vx, t.vy]} for t in r.tracks],
                   'movers_are_in': 'pixels of picture.png, which can be smaller than raw.png',
                   'meaning': 'raw.png is the decoded frame, untouched. picture.png is made from it and up to four earlier '
                              'frames; close.png from nine frames and what it showed before. Nets choose the weights; every value is a weighted mean '
                              'of decoded pixels followed by a curve, held close to the range of the pixels around it. '
                              'view.png is the window.'}
        images = {'raw': s.decoded, 'picture': r.image, 'close': None if r.zoom is None else r.zoom.image,
                  'close_raw': None if r.zoom is None else r.zoom.raw, 'view': view}
        self.saver.error = None
        self.notice('Saving' if self.saver.request({k: v for k, v in images.items() if v is not None}, details) else 'Still saving the last one')

    def remember(self):
        if self.result is None:
            return self.notice('No picture yet')
        self.memory.remember(self.result.raw, self.pts)
        self.notice('Place remembered. Come back later and what looks different gets a ring', 5)

    def close(self):
        self.saver.close()
        self.memory.close()
        self.engine.close()


class View:
    def __init__(self):
        self.said = []                          # where names stand in the present picture
        self.buttons, self.video, self.inset = [], (0, 0, 1, 1), None
        self.low = False

    def render(self, s, size, source):
        W, H = size
        u = min(W / BASE_W, H / BASE_H)
        canvas = np.empty((H, W, 3), np.uint8)
        canvas[:] = BG
        bar = int(BAR_H * u)
        area = (0, 0, W, H - bar)
        self.buttons, self.inset = [], None
        shown = s.shown
        if shown is None:
            title = 'Waiting for video'
            text(canvas, title, (W - text_width(title, 30 * u, True)) // 2, H * 0.42, 30 * u, FG, True)
            for k, note in enumerate((getattr(source, 'name', ''), str(getattr(source, 'status', '')))):
                text(canvas, note, (W - text_width(note, 17 * u)) // 2, H * 0.42 + (48 + 28 * k) * u, 17 * u, SECONDARY)
        else:
            self._picture(canvas, area, u, s, source, shown)
        self._bar(canvas, (0, H - bar, W, bar), u, s)
        if s.more:
            self._drawer(canvas, area, u, s, source)
        if s.message and time.monotonic() < s.message_until:
            w = text_width(s.message, 26 * u, True) + int(28 * u)
            chip(canvas, s.message, (W - w) // 2, area[3] - 64 * u, 26 * u)
        return canvas

    def _picture(self, canvas, area, u, s, source, shown):
        r = shown.result
        h, w = r.raw.shape[:2]
        close = r.zoom
        big = close is not None and s.large
        self.whole = aspect_fit(area, w, h)[2]
        if big:                                 # the close view large, the whole picture beside it
            side = min(area[3], int(area[2] * 0.62))
            self.inset = (0, (area[3] - side) // 2, side, side)
            rect = aspect_fit((side + int(10 * u), 0, area[2] - side - int(10 * u), area[3]), w, h)
        else:
            rect = aspect_fit(area, w, h)
        self.video = rx, ry, rw, rh = rect
        found, went = s.memory.result or (None, None)
        then = found.then if s.mode == 'then' and found is not None and not found.reason else None
        if then is not None:
            then = cv2.warpPerspective(then, went, (w, h), flags=cv2.INTER_LINEAR)
            told = cv2.resize(found.seen.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            told = cv2.warpPerspective(told, went, (w, h), flags=cv2.INTER_LINEAR)      # dark: nothing can be said there
            then = (then * (0.35 + 0.65 * told[..., None])).astype(np.uint8)
        place(canvas, rect, then if then is not None else shown.decoded if s.mode == 'raw' else r.image)
        if s.mode == 'compare':
            cut = int(np.clip(round(rw * s.wipe), 0, rw))
            if cut > 0:
                part = np.empty((rh, rw, 3), np.uint8)
                place(part, (0, 0, rw, rh), shown.decoded)
                canvas[ry:ry + rh, rx:rx + cut] = part[:, :cut]
            if 0 < cut < rw:
                canvas[ry:ry + rh, max(rx, rx + cut - 1):rx + cut + 1] = (255, 255, 255)
        state, colour, dim = feed_state(s, source)
        if dim:
            view = canvas[ry:ry + rh, rx:rx + rw]
            view[:] = view // 2
        followed = s.engine.target[1] if s.engine.target and s.engine.target[0] == 'track' else None
        guess = getattr(r, 'guess', None)
        unseen = r.unseen if guess is None or guess.state != 'hidden' or not s.marks else None      # one of the two is enough
        if s.marks and then is None:
            part = canvas[ry:ry + rh, rx:rx + rw]       # marks end where the picture ends
            self._probable(part, rw / w, u, guess)
            self.said = []
            for t in sorted(r.tracks, key=lambda t: t.id != followed):
                if getattr(t, 'unsure', False) and t.id != followed:       # may be a wave, a leaf, a lamp post
                    k = rw / w
                    cv2.circle(part, (int((t.x + 0.5) * k), int((t.y + 0.5) * k)), max(3, round(4.0 * u)), SECONDARY, -1, cv2.LINE_AA)
                else:
                    self._mark(part, w, u, t, t.id == followed, big)
        if found is not None and s.mode != 'raw':
            self._rings(canvas, rect, w, u, found, went)
        if then is None and s.mode != 'raw':
            self._last_seen(canvas, rect, w, u, unseen)
        if close is not None:
            if not big:
                side = int(min(rw, rh) * 0.46)
                if close.x > 0.6 * w:          # out of the way of what it shows
                    if close.y < 0.485 * h:
                        self.low = True
                    elif close.y > 0.515 * h:
                        self.low = False
                top = ry + rh - side - int(14 * u) if self.low else ry + int(14 * u)
                self.inset = (rx + rw - side - int(14 * u), top, side, side)
            self._close(canvas, u, s, close, followed, big, dim, unseen)
            if s.mode != 'raw':
                k = rw / w
                a = int(max(6, close.width * k / 2))
                cx, cy = int(rx + (close.x + 0.5) * k), int(ry + (close.y + 0.5) * k)
                cv2.rectangle(canvas, (max(rx, cx - a), max(ry, cy - a)), (min(rx + rw - 1, cx + a), min(ry + rh - 1, cy + a)),
                              RED if close.lost else FG, 1, cv2.LINE_AA)
        after = chip(canvas, state, rx + 14 * u, ry + 12 * u, 22 * u, colour)
        if shown.failed:
            after = chip(canvas, 'NOT WORKED ON, PICTURE UNTOUCHED', after, ry + 12 * u, 22 * u, RED)
        if s.marks and not big and (r.tracks or r.registered and not shown.failed):      # without the camera nothing can be said
            n = sum(not getattr(t, 'unsure', False) for t in r.tracks)
            m = len(r.tracks) - n
            named = Counter(t.name for t in r.tracks if getattr(t, 'name', '') and not getattr(t, 'unsure', False))
            other = n - sum(named.values())
            none = 'No movers seen, too dark for most' if r.raw[::40, ::40].mean() < 60 else 'No movers seen'
            for name, count in named.most_common(4):
                after = chip(canvas, '%d %s' % (count, name.lower() if count == 1 else MANY.get(name, name.lower() + 's')), after, ry + 12 * u, 22 * u, AMBER)
            if other or not named:
                after = chip(canvas, ('%d moving' if not named else '%d other moving') % other if other else none if not m else 'None for sure', after, ry + 12 * u, 22 * u, AMBER if other else SECONDARY)
            if m:
                after = chip(canvas, '%d unsure' % m, after, ry + 12 * u, 22 * u, SECONDARY)
        if s.look == 'clear' and not shown.failed and r.air is not None and r.air.ground_tau[1] >= 0.12:
            chip(canvas, haze_word(r.air.ground_tau[1]), after, ry + 12 * u, 22 * u)      # last: it comes and goes
        if s.mode == 'raw':
            chip(canvas, 'Untouched', rx + 14 * u, ry + rh - 52 * u, 22 * u, AMBER)
        elif s.memory.kept:
            chip(canvas, self._words(s, found, then), rx + 14 * u, ry + rh - 52 * u, 22 * u, NEW)

    @staticmethod
    def _words(s, found, then):
        if s.memory.failed:
            return 'Cannot compare: %s' % s.memory.failed[:60]
        if found is None:
            return 'Place remembered' if s.memory.fresh else 'Comparing with the remembered place'
        ago = '%d min ago' % round(found.ago_seconds / 60) if found.ago_seconds >= 90 else '%d s ago' % found.ago_seconds
        if found.reason:
            return 'Cannot compare: %s' % found.reason
        if then is not None:
            return 'THEN, %s' % ago
        n, share = len(found.marks), float(found.seen.mean())
        words = '%s different from %s' % ('%d look%s' % (n, 's' * (n == 1)) if n else 'Nothing looks', ago)
        words += '' if share > 0.85 else ', %d%% of the picture compared' % (100 * share)
        return words + ('; ' + s.memory.advice if s.memory.advice else '')

    def _rings(self, canvas, rect, w, u, found, went):
        """Around what looks different; each stays on its place on the ground."""
        rx, ry, rw, rh = rect
        k = rw / w
        for m in found.marks:
            x, y, z = went @ np.array([m['x'], m['y'], 1.0])
            if z <= 0.1:
                continue
            x, y = rx + (x / z + 0.5) * k, ry + (y / z + 0.5) * k
            if not (rx <= x < rx + rw and ry <= y < ry + rh):
                continue
            a = int(max(14 * u, 0.75 * m['size'] * k + 8 * u))
            for colour, thick in (((20, 20, 20), max(4, round(5 * u))), (NEW, max(2, round(2 * u)))):
                cv2.circle(canvas, (int(x), int(y)), a, colour, thick, cv2.LINE_AA)

    MAYBE = 0.35                # chance from which a new mover is pointed out as perhaps the hidden one

    def _probable(self, part, k, u, guess):
        """Where a followed thing that went out of sight probably is: half of the
        chance inside the inner line, nine tenths inside the outer one."""
        if guess is None or guess.state != 'hidden':
            return
        h, w = part.shape[:2]
        small = max(1, round(3 * u))                    # drawn at a third of the size: it is a guess and has no sharp edge
        for share, colour, thick in ((0.9, GUESS, 2), (0.5, AMBER, 2)):
            on = np.zeros((h // small + 1, w // small + 1), np.uint8)
            for c in guess.region(share):
                cv2.fillConvexPoly(on, np.round((c + 0.5) * k / small).astype(np.int32), 255)
            on = cv2.resize(cv2.GaussianBlur(on, (0, 0), 3), (small * on.shape[1], small * on.shape[0]), interpolation=cv2.INTER_LINEAR)[:h, :w]
            lines, _ = cv2.findContours((on > 100).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(part, lines, -1, (20, 20, 20), max(3, round(2 * thick * u)), cv2.LINE_AA)
            cv2.drawContours(part, lines, -1, colour, max(1, round(thick * u)), cv2.LINE_AA)
        if guess.there and guess.chance >= self.MAYBE:      # a new mover that may be it: broken ring, and how sure
            x, y, r = (guess.there[0] + 0.5) * k, (guess.there[1] + 0.5) * k, max(13 * u, (0.8 * guess.there[2] + 6) * k)
            for thick, colour in ((max(3, round(4 * u)), (20, 20, 20)), (max(1, round(2 * u)), ACCENT)):
                for turn in range(0, 360, 60):
                    cv2.ellipse(part, (int(x), int(y)), (int(r), int(r)), turn, 0, 38, colour, thick, cv2.LINE_AA)
            shadow_text(part, 'Maybe it, %d %%' % round(100 * guess.chance), x + r + 4 * u, y - r, 18 * u, ACCENT)
        x, y, a = int((guess.x + 0.5) * k), int((guess.y + 0.5) * k), max(5, round(9 * u))
        cv2.drawMarker(part, (x, y), (20, 20, 20), cv2.MARKER_CROSS, 2 * a, max(3, round(4 * u)), cv2.LINE_AA)
        cv2.drawMarker(part, (x, y), FG, cv2.MARKER_CROSS, 2 * a, max(1, round(2 * u)), cv2.LINE_AA)

    def _mark(self, part, w, u, t, mine, small):
        """One mover on the picture.  In a small one the paths and numbers would lie on top of each other."""
        rh, rw = part.shape[:2]
        k = rw / w
        x, y = (t.x + 0.5) * k, (t.y + 0.5) * k
        if not (0 <= x < rw and 0 <= y < rh):
            return
        if small:
            u *= 0.6
        a = b = max(9 * u, (0.62 * t.size + 4) * k)
        name = getattr(t, 'name', '')
        if getattr(t, 'box', ()):
            a, b = (max(9 * u, (0.54 * v + 3) * k) for v in t.box)
        colour = ACCENT if mine else AMBER
        if len(t.trail) > 3 and (mine or not small):
            line = np.array([[(p[0] + 0.5) * k, (p[1] + 0.5) * k] for p in t.trail]).round().astype(np.int32)
            cv2.polylines(part, [line.reshape(-1, 1, 2)], False, colour, 1, cv2.LINE_AA)
        arm = 0.45 * min(a, b)
        for sx in (-1, 1):
            for sy in (-1, 1):
                px, py = int(round(x + sx * a)), int(round(y + sy * b))
                for dx, dy in ((-sx * arm, 0), (0, -sy * arm)):
                    end = int(round(px + dx)), int(round(py + dy))
                    cv2.line(part, (px, py), end, (20, 20, 20), max(3, round(4 * u)), cv2.LINE_AA)
                    cv2.line(part, (px, py), end, colour if not t.coasting else SECONDARY, max(2, round(2 * u)), cv2.LINE_AA)
        if not small:
            text = '%s %d' % (name, t.id) if name else str(t.id)
            at = x + a + 3 * u, y - b - 12 * u, 11 * u * len(text), 20 * u
            if all(abs(at[0] - q[0]) > max(at[2], q[2]) * 0.9 or abs(at[1] - q[1]) > at[3] for q in self.said):     # in a flock names would hide each other
                self.said.append(at)
                shadow_text(part, text, at[0], at[1], 20 * u, colour)

    @staticmethod
    def _last_seen(canvas, rect, w, u, unseen):
        """Where a followed mover that is not seen was seen last: a broken ring on the
        ground with nothing in it.  It says where it was and not where it is."""
        if unseen is None or unseen.x is None:
            return
        rx, ry, rw, rh = rect
        k = rw / w
        x, y = rx + (unseen.x + 0.5) * k, ry + (unseen.y + 0.5) * k
        if not (rx <= x < rx + rw and ry <= y < ry + rh):
            return
        part = canvas[ry:ry + rh, rx:rx + rw]
        at, a = (int(x - rx), int(y - ry)), int(max(14 * u, 0.75 * unseen.size * k + 8 * u))
        for colour, thick in (((20, 20, 20), max(4, round(5 * u))), (RED, max(2, round(2 * u)))):
            for turn in range(0, 360, 45):
                cv2.ellipse(part, at, (a, a), 0, turn, turn + 28, colour, thick, cv2.LINE_AA)
        shadow_text(part, 'last seen here', at[0] + a + 5 * u, at[1] - 10 * u, 18 * u, RED)

    def _close(self, canvas, u, s, close, followed, big, dim, unseen=None):
        x, y, side, _ = self.inset
        side = min(side, canvas.shape[1] - x, canvas.shape[0] - y)
        picture = close.raw if s.mode == 'raw' else close.image
        interp = cv2.INTER_AREA if picture.shape[1] > side else cv2.INTER_CUBIC
        # The view lies on half pixels of the feed; without the rest of the way it would tremble.
        still = lambda v: cv2.warpAffine(v, np.array([[1, 0, 1 + 2 * close.rest[0]], [0, 1, 1 + 2 * close.rest[1]]]),
                                         (v.shape[1] - 2, v.shape[0] - 2), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        canvas[y:y + side, x:x + side] = cv2.resize(still(picture), (side, side), interpolation=interp)
        if s.mode == 'compare':
            half = side // 2
            canvas[y:y + side, x:x + half] = cv2.resize(still(close.raw), (side, side), interpolation=cv2.INTER_CUBIC)[:, :half]
            canvas[y:y + side, x + half - 1:x + half + 1] = (255, 255, 255)
        if dim:
            canvas[y:y + side, x:x + side] //= 2
        cv2.rectangle(canvas, (x, y), (x + side - 1, y + side - 1), RED if close.lost else (ACCENT if followed else FG), max(1, round(1.5 * u)))
        times = side / (close.width * self.whole / s.frame.shape[1])       # against the whole picture filling the window
        kind = next((t.name for t in s.result.tracks if t.id == followed and getattr(t, 'name', '')), 'Mover')
        name = close.note or ('%s %d' % (kind, followed) if followed else 'Close view')
        size = (28 if close.lost else 20) * u
        chip(canvas, '%s, %.1fx' % (name, times), x + 8 * u, y + side - 1.75 * size - 8 * u, size, RED if close.lost else FG)
        if unseen is not None:
            chip(canvas, 'NOT SEEN FOR %d s' % max(1, round(unseen.seconds)), x + 8 * u, y + side - 1.75 * size - 16 * u - 1.75 * 22 * u, 22 * u, RED)

    def _bar(self, canvas, rect, u, s):
        x, y, w, h = rect
        items = [('raw', 'Untouched', s.mode == 'raw'), ('compare', 'Compare', s.mode == 'compare'),
                 ('look', WORDS[s.look], s.look != 'natural'), ('marks', 'Movers', s.marks), ('next', 'Follow next', False),
                 ('zoom', 'Zoom', False), ('large', 'Large', s.large), ('remember', 'Remember', False),
                 *([('then', 'Then', s.mode == 'then')] if s.memory.kept else []), ('save', 'Save', False), ('more', 'More', s.more)]
        gap = int(8 * u)
        width = (w - gap * (len(items) + 1)) // len(items)
        for i, (name, label, active) in enumerate(items):
            bx, by, bh = x + gap + i * (width + gap), y + int(7 * u), h - int(14 * u)
            cv2.rectangle(canvas, (bx, by), (bx + width, by + bh), (74, 78, 52) if active else SURFACE, -1)
            cv2.rectangle(canvas, (bx, by), (bx + width, by + bh), ACCENT if active else BORDER, 1)
            self.buttons.append((name, (bx, by, width, bh)))
            size = 18 * u
            text(canvas, label, bx + (width - text_width(label, size, True)) // 2, by + (bh - size * 1.35) / 2, size,
                 ACCENT if active else FG, True)

    def _drawer(self, canvas, area, u, s, source=None):
        w, h = int(470 * u), int(646 * u)
        x, y = int(16 * u), area[3] - h - int(16 * u)
        panel = canvas[y:y + h, x:x + w]
        panel[:] = (panel * 0.12 + np.array(BG) * 0.88).astype(np.uint8)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), BORDER, 1)
        row = y + int(14 * u)
        for name, on, word in (('calm', s.calm, 'Average earlier frames'), ('tiny', s.tiny, 'Look closer for tiny movers')):
            r = (x + int(14 * u), row, w - int(28 * u), int(40 * u))
            cv2.rectangle(canvas, (r[0], r[1]), (r[0] + r[2], r[1] + r[3]), ACCENT if on else BORDER, 1)
            text(canvas, word, r[0] + 12 * u, r[1] + 8 * u, 17 * u, FG, True)
            state = 'On' if on else 'Off'
            text(canvas, state, r[0] + r[2] - text_width(state, 17 * u, True) - 12 * u, r[1] + 8 * u, 17 * u, ACCENT if on else SECONDARY, True)
            self.buttons.append((name, r))
            row += int(46 * u)
        row += int(8 * u)
        lines, feed = [], getattr(getattr(source, 'inner', None), 'stats', None)
        if s.result is not None:
            v = s.result
            lines = ['%.0f pictures a second, %d x %d' % (s.fps(), *v.raw.shape[1::-1])]
            for name, word in (('air', 'Haze'), ('watch', 'Movement'), ('zoom', 'Zoom')):
                half = s.engine.turns and (name == 'zoom' or name == 'watch' and s.look == 'natural')
                no_net = 'off, measured as in Clear Air' if name == 'air' and s.engine.air == 'measured' else 'not used for this picture'
                lines.append('%s net: %s%s' % (word, v.settings.get('nets', {}).get(name, no_net), ', every second picture' * half))
            off = ['%s %s' % (word, state) for word, state in (('finder', v.settings.get('beside', {}).get('finder')), ('naming net', v.settings.get('beside', {}).get('names'))) if state not in (None, 'on')]
            if off:
                lines.append('No names: ' + ', '.join(off))
            tiny = v.settings.get('tiny movers')
            if tiny is not None:
                lines.append('Tiny movers: %s' % ('%d of 4 parts at a time' % tiny if isinstance(tiny, int) else 'not looked for, ' + tiny))
            if s.meter is not None:
                lines += s.meter.words()
            if feed:
                lines.append('Feed: %d of %d pictures worked on' % (feed['delivered'], feed['decoded']))
            lines += ['Frames used: %.1f' % v.looks, 'Camera followed: %s' % ('yes' if v.registered else 'NO')]
            if s.failures:
                lines.append(('%d not worked on: %s' % (s.failures, s.last_failure))[:56])
        if s.engine.warning:
            lines.append(s.engine.warning[:56])
        lines += ['', 'Click a mover to follow it, the ground to look there.', 'Space  untouched      C  compare      L  look',
                  'N  follow next      Z  large      X  let go', '+ / -  closer, wider      V  marks      Y  tiny movers', 'B  remember this place      T  then      F  forget', 'S  save      R  start over      P  pause      Q  quit']
        for line in lines:
            text(canvas, line, x + 16 * u, row, 15 * u, SECONDARY)
            row += int(25 * u)


class Controls:
    KEYS = {ord(' '): 'raw', ord('c'): 'compare', ord('l'): 'look', ord('v'): 'marks', ord('n'): 'next', ord('z'): 'large',
            ord('x'): 'release', ord('s'): 'save', ord('m'): 'more', ord('r'): 'reset', ord('p'): 'pause', ord('q'): 'quit',
            ord('b'): 'remember', ord('t'): 'then', ord('f'): 'forget', 27: 'quit', ord('+'): 'closer', ord('='): 'closer', ord('-'): 'wider', ord('k'): 'calm',
            ord('y'): 'tiny'}

    def __init__(self, session, view, source=None):
        self.s, self.view, self.source = session, view, source
        session.source = source
        session.look_ahead(source)
        self.quit, self.dirty, self.canvas = False, True, None
        self.actions, self.drag = 0, False
        self.before_raw = 'done'

    def act(self, name):
        s = self.s
        self.actions += 1
        self.dirty = True
        if name == 'raw':
            if s.mode == 'raw':
                s.mode = self.before_raw
            else:
                self.before_raw, s.mode = s.mode, 'raw'
        elif name == 'compare':
            s.mode = 'done' if s.mode == 'compare' else 'compare'
        elif name == 'remember':
            s.remember()
        elif name == 'then':
            if not s.memory.kept:
                s.notice('Nothing remembered yet: press B over a place first')
            else:
                s.mode = 'done' if s.mode == 'then' else 'then'
        elif name == 'forget':
            s.memory.forget()
            s.mode = 'done' if s.mode == 'then' else s.mode
            self.before_raw = 'done' if self.before_raw == 'then' else self.before_raw
            s.notice('Remembered places forgotten')
        elif name == 'look':
            s.look = LOOKS[(LOOKS.index(s.look) + 1) % len(LOOKS)]
        elif name in LOOKS:
            s.look = name
        elif name == 'marks':
            s.marks = not s.marks
        elif name == 'calm':
            s.calm = not s.calm
        elif name == 'tiny':
            s.tiny = not s.tiny
        elif name == 'next':
            s.next_target()
        elif name == 'release':
            s.release()
        elif name in ('zoom', 'closer') and s.engine.target is None and s.frame is not None:
            h, w = s.frame.shape[:2]
            s.look_at(w / 2 - 0.5, h / 2 - 0.5)     # nothing chosen yet: the middle of the picture
        elif name in ('zoom', 'closer', 'wider'):
            i = CLOSE.index(s.close_width) + (-1 if name == 'wider' else 1)
            s.close_width = CLOSE[i % len(CLOSE) if name == 'zoom' else int(np.clip(i, 0, len(CLOSE) - 1))]
        elif name == 'large':
            s.large = not s.large
            if s.large and s.engine.target is None:
                s.notice('Click the picture to choose a place')
        elif name == 'save':
            s.save(self.canvas, getattr(self.source, 'name', ''))
        elif name == 'more':
            s.more = not s.more
        elif name == 'reset':
            s.wish.append(('release',))
            s.wish.append(('reset',))
            s.notice('Started over')
        elif name == 'pause':
            s.paused = not s.paused
            if hasattr(self.source, 'hold'):
                self.source.hold()
        elif name == 'quit':
            self.quit = True
        else:
            raise ValueError('unknown action: %s' % name)

    def key(self, code):
        if code is None or code < 0:
            return
        code &= 0xFF
        name = self.KEYS.get(code) or (self.KEYS.get(code + 32) if ord('A') <= code <= ord('Z') else None)
        if name:
            self.act(name)

    def mouse(self, event, x, y, flags=0, _param=None):
        s, rect = self.s, self.view.video
        if event == cv2.EVENT_LBUTTONDOWN:
            for name, box in reversed(self.view.buttons):
                if in_rect((x, y), box):
                    return self.act(name)
            if self.view.inset is not None and in_rect((x, y), self.view.inset):
                return self.act('release')
            if s.frame is None or not in_rect((x, y), rect):
                return
            if s.mode == 'compare' and abs((x - rect[0]) - s.wipe * rect[2]) < 0.03 * rect[2]:
                self.drag = True
                return
            w = s.frame.shape[1]
            self.actions += 1
            self.dirty = True
            s.click((x - rect[0]) * w / rect[2], (y - rect[1]) * w / rect[2])
        elif event == cv2.EVENT_MOUSEMOVE and self.drag and flags & cv2.EVENT_FLAG_LBUTTON:
            s.wipe = s.wipe_goal = float(np.clip((x - rect[0]) / max(1, rect[2]), 0.0, 1.0))
            s.wipe_rate, self.dirty = 0.0, True
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = False


def fire(event, controls, session):
    """One rehearsal step: ``key``, ``action``, ``click``, ``follow``, ``look_at`` or ``wipe``."""
    if 'action' in event:
        controls.act(event['action'])
    elif 'key' in event:
        controls.key({'space': 32, 'esc': 27}.get(event['key'], ord(event['key'][0])))
    elif 'click' in event:
        session.click(*map(float, event['click']))
    elif 'follow' in event:
        session.follow(int(event['follow']))
    elif 'wipe' in event:
        session.mode, session.wipe_goal = 'compare', float(np.clip(event['wipe'], 0, 1))
        over = float(event.get('over', 0.0))
        if over <= 0:
            session.wipe, session.wipe_rate = session.wipe_goal, 0.0
        else:
            session.wipe_rate = abs(session.wipe_goal - session.wipe) / over
    else:
        raise ValueError('unknown rehearsal step: %r' % (event,))


def summarise(session, source, started, extra):
    spread = lambda v: {} if not v else {'p50': round(float(np.percentile(v, 50)), 1), 'p95': round(float(np.percentile(v, 95)), 1),
                                         'max': round(float(np.max(v)), 1)}
    live = bool(getattr(source, 'live', False))
    out = {'app': 'One Vision', 'source': getattr(source, 'name', ''), 'live': live,
           'clock': 'local receive time' if live else getattr(source, 'clock', ''), 'device': str(session.device),
           'frames_processed': session.frames, 'wall_seconds': round(time.monotonic() - started, 2),
           'source_seconds': None if session.pts is None else round(session.pts - session.first_pts, 3),
           'frame_ms': spread(list(session.times)), 'stage_ms': {k: spread(list(v)) for k, v in session.stages.items()},
           'replay_frames_skipped': getattr(source, 'dropped', 0),
           'capture_stats': dict(getattr(getattr(source, 'inner', None), 'stats', {}) or {}),
           'movers_confirmed': len(session.numbers), 'most_at_once': session.most, 'frames_without_camera_motion': session.unregistered,
           'pictures_not_worked_on': session.failures, 'last_failure': session.last_failure,
           'nets': {n: {'chosen': net.kind, 'measured': net.report} for n, net in session.engine.nets.items()},
           'nets_last_ran_on': {} if session.result is None else session.result.settings.get('nets', {}),
           'finder_and_names': dict(session.engine.beside), 'troubles': {k: {'times': n, 'first': why} for k, (n, why) in session.engine.troubles.items()},
           'feed': None if session.meter is None else session.meter.words(), 'feed_advice': session.advised,
           'gpu_path': session.engine.ops.name, 'gpu_warning': session.engine.warning,
           'saved': session.saver.saved, 'save_error': session.saver.error}
    out.update(extra)
    return out


def make(args, captures):
    session = Session(args.device, args.require_mps, captures, args.look, Path(args.weights), air=args.air)
    if args.max_width:
        session.engine.clear.max_width = args.max_width
    return session, View(), Controls


def build_parser():
    p = argparse.ArgumentParser(description='One Vision: movement, haze, darkness and zoom in one window.')
    p.add_argument('--source', '--url', dest='source', default=DEFAULT_URL, help='RTMP URL or a recorded video file')
    p.add_argument('--device', choices=('auto', 'mps', 'cpu'), default='auto')
    p.add_argument('--require-mps', action='store_true', help='stop instead of running without the Apple GPU')
    p.add_argument('--weights', default=str(WEIGHTS), help='folder with the trained nets')
    p.add_argument('--look', choices=LOOKS, default='clear')
    p.add_argument('--air', choices=('net', 'measured'), help='who says how much haze there is: the haze net, or the measurement of Clear Air')
    p.add_argument('--max-width', type=int, default=0, help='process pictures at most this wide (default 1920)')
    p.add_argument('--start-pts', type=float, help='begin a recording at this source time in seconds')
    p.add_argument('--every-frame', action='store_true', help='replay every decoded frame instead of pacing')
    p.add_argument('--headless', action='store_true', help='no window; process every frame of a recording')
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--seconds', type=float, help='close after this many wall seconds')
    p.add_argument('--output-dir', help='new directory for the receipt and captures')
    p.add_argument('--record', help='write the presented window to this MP4')
    p.add_argument('--record-fps', type=float, default=30.0)
    p.add_argument('--script', help='JSON list of timed operator actions for a rehearsal')
    p.add_argument('--print-receipt', action='store_true')
    p.add_argument('--selftest', action='store_true', help='run the built-in numerical checks and exit')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.selftest:
        from one_vision_selftest import run_selftest
        return 0 if run_selftest(args.device, args.require_mps, args.weights) else 1
    if args.headless and is_stream(args.source) and not (args.max_frames or args.seconds):
        raise SystemExit('--headless on a live stream needs --max-frames or --seconds')
    try:
        receipt = shell.run(args, WINDOW, make, fire, summarise)
    except G.BackendError as exc:
        raise SystemExit('One Vision cannot start: %s' % exc)
    return 1 if receipt['pictures_not_worked_on'] else 0
