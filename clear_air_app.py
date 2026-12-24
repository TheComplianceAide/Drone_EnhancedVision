"""Clear Air: see through haze on the live drone feed.

One window, almost entirely video.  The picture is the live feed with the air
taken out.  Space flips to the untouched feed; Compare puts both side by side
with a line that can be dragged; clicking the picture zooms in there.

Run ``_ClearAir.py`` (the launcher entry) rather than this module.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from clear_air_engine import ClearAir
from fable_view_app import (ACCENT, AMBER, BG, BORDER, DEFAULT_URL, FG, RED, SECONDARY, SURFACE, Pump, Recorder,
                            Saver, aspect_fit, chip, in_rect, is_stream, load_script, open_source, place, text,
                            text_width)
import fable_view_gpu as G

WINDOW = 'Clear Air'
BASE_W, BASE_H, BAR_H = 1600, 960, 60
ROOT = Path(__file__).resolve().parent
MODES = ('clear', 'compare', 'raw')
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
ZOOMS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def haze_word(tau):
    """Plain word for the thickness of the air over the far part of the ground."""
    for limit, word in ((0.12, 'Clear air'), (0.4, 'Light haze'), (0.9, 'Haze'), (1.8, 'Heavy haze')):
        if tau < limit:
            return word
    return 'Fog'


class Session:
    """Engine, source state and operator settings.  ``Pump`` drives it."""

    def __init__(self, device='auto', require_mps=False, captures=None, strength=1.0):
        self.engine = ClearAir(device, require_mps, strength=strength)
        self.device = self.engine.device
        self.lock = threading.RLock()
        self.saver = Saver(captures if captures is not None else ROOT / 'snapshots' / 'clear_air')
        self.paused = False
        self.mode = 'clear'
        self.wipe, self.wipe_goal, self.wipe_rate = 0.5, 0.5, 0.0
        self.zoom, self.centre = 1.0, (0.5, 0.5)
        self.more = self.air_map = False
        self.frame = self.result = None
        self.pts = self.first_pts = None
        self.frames = 0
        self.times = deque(maxlen=600)
        self.finished = deque(maxlen=60)
        self.message, self.message_until = '', 0.0

    def notice(self, value, seconds=2.5):
        self.message, self.message_until = value, time.monotonic() + seconds

    def process(self, frame, pts):
        t0 = time.perf_counter()
        result = self.engine.process(frame, pts)
        self.times.append(1000.0 * (time.perf_counter() - t0))
        self.finished.append(time.monotonic())
        if self.first_pts is None:
            self.first_pts = pts
        if self.wipe_rate and self.pts is not None:
            step = self.wipe_rate * max(0.0, pts - self.pts)
            gap = self.wipe_goal - self.wipe
            self.wipe += float(np.clip(gap, -step, step))
        self.frame, self.result, self.pts = frame, result, pts
        self.frames += 1

    def fps(self):
        if len(self.finished) < 5:
            return 0.0
        return (len(self.finished) - 1) / max(1e-3, self.finished[-1] - self.finished[0])

    def region(self):
        """Visible part of the frame: x, y, w, h in frame pixels."""
        h, w = self.frame.shape[:2]
        cw, ch = w / self.zoom, h / self.zoom
        x = float(np.clip(self.centre[0] * w - cw / 2, 0, w - cw))
        y = float(np.clip(self.centre[1] * h - ch / 2, 0, h - ch))
        return int(round(x)), int(round(y)), int(round(cw)), int(round(ch))

    def save(self, view=None, source=''):
        if self.result is None:
            return self.notice('Nothing to save yet')
        air = self.result.air
        details = {'app': 'Clear Air', 'source': source, 'source_time': self.pts, 'device': str(self.device),
                   'strength': self.engine.strength, 'steady': self.engine.memory is not None,
                   'airlight_bgr_linear': air.airlight, 'exponent': air.alpha, 'ground_ramp': air.plane,
                   'optical_depth_near_far': air.ground_tau, 'sky_fraction': air.sky_fraction,
                   'contrast_gain': self.result.gain, 'looks': self.result.stacked, 'notes': air.notes,
                   'meaning': 'raw.png is the decoded frame, untouched. clear.png is the same pixels with the '
                              'estimated air removed; it contains no generated detail.'}
        images = {'raw': self.frame, 'clear': self.result.image, 'air_map': air_picture(self), 'view': view}
        self.notice('Saving' if self.saver.request(images, details) else 'Still saving the last one')

    def close(self):
        self.saver.close()
        self.engine.close()


def air_picture(s):
    """How much of each point's light the air had taken, dark = none."""
    air = s.result.air
    veil = cv2.resize(air.veil, (s.frame.shape[1], s.frame.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.applyColorMap((veil * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


class View:
    def __init__(self):
        self.buttons = []
        self.video = (0, 0, 1, 1)

    def render(self, s, size, source):
        W, H = size
        u = min(W / BASE_W, H / BASE_H)
        canvas = np.empty((H, W, 3), np.uint8)
        canvas[:] = BG
        bar = int(BAR_H * u)
        area = (0, 0, W, H - bar)
        self.buttons = []
        if s.frame is None:
            title = 'Waiting for video'
            text(canvas, title, (W - text_width(title, 30 * u, True)) // 2, H * 0.42, 30 * u, FG, True)
            note = getattr(source, 'name', '')
            text(canvas, note, (W - text_width(note, 17 * u)) // 2, H * 0.42 + 48 * u, 17 * u, SECONDARY)
        else:
            self._picture(canvas, area, u, s, source)
        self._bar(canvas, (0, H - bar, W, bar), u, s)
        if s.more:
            self._drawer(canvas, area, u, s, source)
        if s.message and time.monotonic() < s.message_until:
            w = text_width(s.message, 20 * u, True) + int(22 * u)
            chip(canvas, s.message, (W - w) // 2, area[3] - 56 * u, 20 * u)
        return canvas

    def _picture(self, canvas, area, u, s, source):
        x, y, w, h = s.region()
        self.video = rect = aspect_fit(area, w, h)
        raw = s.frame[y:y + h, x:x + w]
        shown = air_picture(s) if s.air_map else s.result.image
        clear = shown[y:y + h, x:x + w]
        rx, ry, rw, rh = rect
        if s.mode == 'raw':
            place(canvas, rect, raw)
        else:
            place(canvas, rect, clear)
        if s.mode == 'compare':
            cut = int(np.clip(round(rw * s.wipe), 0, rw))
            if cut > 0:
                scaled = np.empty((rh, rw, 3), np.uint8)
                place(scaled, (0, 0, rw, rh), raw)
                canvas[ry:ry + rh, rx:rx + cut] = scaled[:, :cut]
            if 0 < cut < rw:
                line = rx + cut
                canvas[ry:ry + rh, max(rx, line - 1):line + 1] = (255, 255, 255)
            if cut > 130 * u:
                chip(canvas, 'Live feed', rx + 14 * u, ry + rh - 44 * u, 17 * u)
            if rw - cut > 130 * u:
                label = 'Clear Air'
                chip(canvas, label, rx + rw - text_width(label, 17 * u, True) - 36 * u, ry + rh - 44 * u, 17 * u, ACCENT)
        elif s.mode == 'raw':
            chip(canvas, 'Live feed, untouched', rx + 14 * u, ry + rh - 44 * u, 17 * u, AMBER)
        elif s.air_map:
            chip(canvas, 'Air map: bright = hidden by haze', rx + 14 * u, ry + rh - 44 * u, 17 * u, AMBER)
        # State, top left: only what the pilot needs.
        state, colour = ('LIVE', ACCENT) if getattr(source, 'live', False) else ('REPLAY', SECONDARY)
        status = str(getattr(source, 'status', ''))
        if getattr(source, 'live', False) and status and status.lower() not in ('live', 'ok', 'connected'):
            state, colour = status.upper(), RED
        if s.paused:
            state, colour = 'PAUSED', AMBER
        after = chip(canvas, state, rx + 14 * u, ry + 12 * u, 16 * u, colour)
        after = chip(canvas, haze_word(s.result.air.ground_tau[1]), after, ry + 12 * u, 16 * u)
        if s.zoom > 1:
            chip(canvas, '%.3gx zoom' % s.zoom, after, ry + 12 * u, 16 * u)

    def _bar(self, canvas, rect, u, s):
        x, y, w, h = rect
        canvas[y:y + h, x:x + w] = BG
        items = [('raw', 'Live feed', s.mode == 'raw'), ('compare', 'Compare', s.mode == 'compare'),
                 ('less', 'Less', False), ('strength', 'Clearing %d%%' % round(100 * s.engine.strength), None),
                 ('stronger', 'Stronger', False), ('zoom', 'Zoom %.3gx' % s.zoom, s.zoom > 1),
                 ('save', 'Save', False), ('more', 'More', s.more)]
        gap = int(8 * u)
        width = (w - gap * (len(items) + 1)) // len(items)
        for i, (name, label, active) in enumerate(items):
            bx = x + gap + i * (width + gap)
            by, bh = y + int(7 * u), h - int(14 * u)
            if active is not None:
                cv2.rectangle(canvas, (bx, by), (bx + width, by + bh), SURFACE if not active else (74, 78, 52), -1)
                cv2.rectangle(canvas, (bx, by), (bx + width, by + bh), ACCENT if active else BORDER, 1)
                self.buttons.append((name, (bx, by, width, bh)))
            size = 18 * u
            text(canvas, label, bx + (width - text_width(label, size, True)) // 2, by + (bh - size * 1.35) / 2, size,
                 ACCENT if active else FG, True)

    def _drawer(self, canvas, area, u, s, source):
        w, h = int(430 * u), int(470 * u)
        x, y = area[2] - w - int(16 * u), int(16 * u)
        panel = canvas[y:y + h, x:x + w]
        panel[:] = (panel * 0.12 + np.array(BG) * 0.88).astype(np.uint8)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), BORDER, 1)
        row = y + int(14 * u)
        for name, label, on in (('steady', 'Steady picture (hover)', s.engine.memory is not None),
                                ('crisp', 'Restore sharpness', s.engine.crisp > 0),
                                ('air_map', 'Show the air map', s.air_map)):
            r = (x + int(14 * u), row, w - int(28 * u), int(40 * u))
            cv2.rectangle(canvas, (r[0], r[1]), (r[0] + r[2], r[1] + r[3]), ACCENT if on else BORDER, 1)
            text(canvas, label, r[0] + 12 * u, r[1] + 8 * u, 17 * u, FG, True)
            state = 'On' if on else 'Off'
            text(canvas, state, r[0] + r[2] - text_width(state, 17 * u, True) - 12 * u, r[1] + 8 * u, 17 * u,
                 ACCENT if on else SECONDARY, True)
            self.buttons.append((name, r))
            row += int(48 * u)
        lines = []
        if s.result is not None:
            air = s.result.air
            lines = ['%.0f pictures a second on %s' % (s.fps(), str(s.device).upper()),
                     'Contrast given back: %.1fx on average' % s.result.gain,
                     'Light lost to air: %d%% near, %d%% far' % tuple(
                         round(100 * (1 - float(np.exp(-t)))) for t in air.ground_tau),
                     'Frames agreeing: %.0f' % s.result.stacked]
        lines += ['', 'Space  live feed        C  compare', 'Up/Down  clearing       + / -  zoom',
                  'S  save     R  start over     M  more', 'P  pause     Q  quit', 'Click the picture to zoom in there.']
        row += int(6 * u)
        for line in lines:
            text(canvas, line, x + 16 * u, row, 15 * u, SECONDARY)
            row += int(25 * u)


class Controls:
    def __init__(self, session, view, source=None):
        self.s, self.view, self.source = session, view, source
        self.quit = False
        self.dirty = True
        self.canvas = None
        self.actions = 0
        self.drag = None
        self.before_raw = 'clear'

    def act(self, name):
        s = self.s
        self.actions += 1
        self.dirty = True
        with s.lock:
            if name == 'raw':
                if s.mode == 'raw':
                    s.mode = self.before_raw
                else:
                    self.before_raw, s.mode = s.mode, 'raw'
            elif name == 'compare':
                s.mode = 'clear' if s.mode == 'compare' else 'compare'
            elif name in ('less', 'stronger'):
                near = int(np.argmin([abs(v - s.engine.strength) for v in STRENGTHS]))
                s.engine.strength = STRENGTHS[int(np.clip(near + (1 if name == 'stronger' else -1), 0, len(STRENGTHS) - 1))]
            elif name == 'zoom':
                self._zoom(1, wrap=True)
            elif name in ('zoom_in', 'zoom_out'):
                self._zoom(1 if name == 'zoom_in' else -1)
            elif name == 'save':
                s.save(self.canvas, getattr(self.source, 'name', ''))
            elif name == 'more':
                s.more = not s.more
            elif name == 'air_map':
                s.air_map = not s.air_map
            elif name == 'steady':
                s.engine.set_steady(s.engine.memory is None)
            elif name == 'crisp':
                s.engine.crisp = 0.0 if s.engine.crisp > 0 else 1.0
            elif name == 'reset':
                s.engine.reset()
                s.zoom, s.centre = 1.0, (0.5, 0.5)
                s.notice('Started over')
            elif name == 'pause':
                s.paused = not s.paused
                if hasattr(self.source, 'hold'):
                    self.source.hold()
            elif name == 'quit':
                self.quit = True
            else:
                raise ValueError('unknown action: %s' % name)

    def _zoom(self, step, wrap=False):
        s = self.s
        i = int(np.argmin([abs(v - s.zoom) for v in ZOOMS])) + step
        s.zoom = ZOOMS[i % len(ZOOMS)] if wrap else ZOOMS[int(np.clip(i, 0, len(ZOOMS) - 1))]
        if s.zoom == 1.0:
            s.centre = (0.5, 0.5)

    KEYS = {ord(' '): 'raw', ord('c'): 'compare', ord('s'): 'save', ord('m'): 'more', ord('r'): 'reset',
            ord('p'): 'pause', ord('q'): 'quit', 27: 'quit', ord('+'): 'zoom_in', ord('='): 'zoom_in',
            ord('-'): 'zoom_out', ord('z'): 'zoom', ord('a'): 'air_map', ord(']'): 'stronger', ord('['): 'less',
            # arrow keys: macOS, GTK, Windows
            63232: 'stronger', 63233: 'less', 65362: 'stronger', 65364: 'less', 2490368: 'stronger', 2621440: 'less'}

    def key(self, code):
        if code is None or code < 0:
            return
        name = self.KEYS.get(code) or self.KEYS.get(code & 0xFF if code < 0x10000 or code & 0xFF00 == 0 else code)
        if name is None and ord('A') <= (code & 0xFF) <= ord('Z') and code < 0x10000:
            name = self.KEYS.get((code & 0xFF) + 32)
        if name:
            self.act(name)

    def click_frame(self, fx, fy):
        """Zoom in on a point given in frame pixels; the same again zooms out."""
        s = self.s
        with s.lock:
            if s.frame is None:
                return
            h, w = s.frame.shape[:2]
            if s.zoom > 1.0:
                s.zoom, s.centre = 1.0, (0.5, 0.5)
            else:
                s.zoom, s.centre = 3.0, (float(np.clip(fx / w, 0, 1)), float(np.clip(fy / h, 0, 1)))
        self.dirty = True

    def mouse(self, event, x, y, flags=0, _param=None):
        s, rect = self.s, self.view.video
        if event == cv2.EVENT_LBUTTONDOWN:
            for name, box in reversed(self.view.buttons):
                if in_rect((x, y), box):
                    return self.act(name)
            if s.frame is None or not in_rect((x, y), rect):
                return
            near_line = s.mode == 'compare' and abs((x - rect[0]) - s.wipe * rect[2]) < 0.05 * rect[2]
            self.drag = ('wipe' if near_line else 'pan', x, y, s.centre, False)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            kind, x0, y0, centre, moved = self.drag
            moved = moved or abs(x - x0) + abs(y - y0) > 6
            if kind == 'wipe':
                s.wipe = s.wipe_goal = float(np.clip((x - rect[0]) / max(1, rect[2]), 0.0, 1.0))
                s.wipe_rate = 0.0
            elif s.zoom > 1.0 and moved:
                s.centre = (float(np.clip(centre[0] - (x - x0) / rect[2] / s.zoom, 0, 1)),
                            float(np.clip(centre[1] - (y - y0) / rect[3] / s.zoom, 0, 1)))
            self.drag = (kind, x0, y0, centre, moved)
            self.dirty = True
        elif event == cv2.EVENT_LBUTTONUP and self.drag is not None:
            kind, _, _, _, moved = self.drag
            self.drag = None
            if kind == 'pan' and not moved:
                fx, fy, fw, fh = s.region()
                self.click_frame(fx + (x - rect[0]) / rect[2] * fw, fy + (y - rect[1]) / rect[3] * fh)


def fire(event, controls, session):
    """One rehearsal step: ``key``, ``action``, ``click`` or ``wipe``."""
    if 'action' in event:
        controls.act(event['action'])
    elif 'key' in event:
        controls.key({'space': 32, 'esc': 27}.get(event['key'], ord(event['key'][0])))
    elif 'click' in event:
        controls.click_frame(*map(float, event['click']))
    elif 'wipe' in event:
        session.mode = 'compare'
        session.wipe_goal = float(np.clip(event['wipe'], 0, 1))
        over = float(event.get('over', 0.0))
        if over <= 0:
            session.wipe, session.wipe_rate = session.wipe_goal, 0.0
        else:
            session.wipe_rate = abs(session.wipe_goal - session.wipe) / over
    elif 'region' in event:
        cx, cy, zoom = map(float, event['region'])
        session.centre, session.zoom = (cx, cy), zoom
    else:
        raise ValueError('unknown rehearsal step: %r' % (event,))


def summarise(session, source, started, extra):
    times = list(session.times)
    out = {'app': 'Clear Air', 'source': getattr(source, 'name', ''), 'live': bool(getattr(source, 'live', False)),
           'clock': 'local receive time' if getattr(source, 'live', False) else getattr(source, 'clock', ''),
           'device': str(session.device), 'frames_processed': session.frames,
           'wall_seconds': round(time.monotonic() - started, 2),
           'source_seconds': None if session.pts is None else round(session.pts - session.first_pts, 3),
           'frame_ms': {} if not times else {'p50': round(float(np.percentile(times, 50)), 1),
                                              'p95': round(float(np.percentile(times, 95)), 1),
                                              'max': round(float(np.max(times)), 1)},
           'replay_frames_skipped': getattr(source, 'dropped', 0),
           'capture_stats': dict(getattr(getattr(source, 'inner', None), 'stats', {}) or {}),
           'saved': session.saver.saved, 'save_error': session.saver.error}
    if session.result is not None:
        air = session.result.air
        out['air_last'] = {'airlight_bgr_linear': np.round(air.airlight, 4).tolist(), 'exponent': round(air.alpha, 3),
                           'ground_ramp': np.round(air.plane, 3).tolist(),
                           'optical_depth_near_far': np.round(air.ground_tau, 3).tolist(),
                           'sky_fraction': round(air.sky_fraction, 3), 'notes': air.notes}
    out.update(extra)
    return out


def run(args):
    started = time.monotonic()
    source = open_source(args.source, realtime=not (args.headless or args.every_frame), start_pts=args.start_pts)
    output = Path(args.output_dir) if args.output_dir else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    session = Session(args.device, args.require_mps, None if output is None else output / 'captures',
                      strength=args.strength)
    session.mode = args.mode
    view = View()
    controls = Controls(session, view, source)
    script = load_script(args.script)
    size, recorder, window_open = (BASE_W, BASE_H), None, False

    def run_script():
        while script and session.first_pts is not None and session.pts - session.first_pts >= float(script[0]['t']):
            fire(script.popleft(), controls, session)

    pump = None if args.headless else Pump(session, source, run_script)
    fitted, measure_at, drawn_size, drawn_at = None, 0.0, None, 0.0
    extra = {}
    try:
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            window_open = True
            cv2.setMouseCallback(WINDOW, controls.mouse)
        while not controls.quit:
            if args.seconds is not None and time.monotonic() - started >= args.seconds:
                break
            if pump is not None:
                fresh = pump.fresh()
            else:
                frame, pts, fresh = source.poll(block=True)
                if fresh:
                    session.process(frame, pts)
                    run_script()
            note = session.saver.poll()
            if note:
                session.notice(note if session.saver.error is None else 'Save failed: %s' % session.saver.error, 4)
            if args.headless:
                if not fresh:
                    if source.ended:
                        break
                    if not getattr(source, 'live', False):
                        raise RuntimeError('the recording stopped delivering frames before its end')
                    time.sleep(0.002)
                    continue
                if args.record:
                    controls.canvas = view.render(session, size, source)
                    if recorder is None:
                        recorder = Recorder(args.record, size, args.record_fps)
                    recorder.write(controls.canvas)
                if args.max_frames and session.frames >= args.max_frames:
                    break
                continue
            now = time.monotonic()
            if fitted is not None and now >= measure_at:
                size, measure_at = window_size(), now + 0.5
            if fresh or controls.dirty or size != drawn_size or now - drawn_at > 0.25:
                with session.lock:
                    canvas = view.render(session, size, source)
                controls.canvas, controls.dirty, drawn_size, drawn_at = canvas, False, size, now
                if args.record and fresh:
                    if recorder is None:
                        recorder = Recorder(args.record, (BASE_W, BASE_H), args.record_fps)
                    recorder.write(canvas)
                cv2.imshow(WINDOW, canvas)
            if fitted is None:
                controls.key(cv2.waitKeyEx(1))
                fitted = fit_window()
            controls.key(cv2.waitKeyEx(1 if fresh else 6))
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if args.max_frames and session.frames >= args.max_frames:
                break
    finally:
        if pump is not None:
            pump.close()
        extra['source_closed'] = bool(source.close())
        extra['actions'] = controls.actions
        if recorder is not None:
            try:
                extra['recorded_frames'], extra['recording'] = recorder.close(), str(recorder.path)
            except Exception as exc:                    # reported in the receipt and on stderr
                extra['recording_error'] = str(exc)
                print('Recording failed: %s' % exc, flush=True)
        session.close()
        if window_open:
            cv2.destroyWindow(WINDOW)
            cv2.waitKey(1)
        receipt = summarise(session, source, started, extra)
        if output is not None:
            (output / 'receipt.json').write_text(json.dumps(receipt, indent=2, default=str) + '\n')
        if args.headless or args.print_receipt:
            print(json.dumps(receipt, indent=2, default=str))
    return receipt


def window_size():
    """Size to draw at: the window's own pixels, at most 1920 wide."""
    try:
        from motion_sketch_window import display_pixel_size
        px = display_pixel_size(WINDOW, BASE_W, BASE_H)
    except (ImportError, OSError, AttributeError, cv2.error):
        return BASE_W, BASE_H                           # no window metrics on this system
    limit = min(1.0, 1920.0 / max(1, px[0]))
    return max(640, int(px[0] * limit)), max(384, int(px[1] * limit))


def fit_window():
    try:
        from motion_sketch_window import fit_painted_window
        return fit_painted_window(WINDOW, BASE_W, BASE_H)
    except (ImportError, OSError, AttributeError, cv2.error):
        return BASE_W, BASE_H                           # keep the window the system gave


def build_parser():
    p = argparse.ArgumentParser(description='Clear Air: see through haze on the live drone feed.')
    p.add_argument('--source', '--url', dest='source', default=DEFAULT_URL, help='RTMP URL or a recorded video file')
    p.add_argument('--device', choices=('auto', 'mps', 'cpu'), default='auto')
    p.add_argument('--require-mps', action='store_true', help='stop instead of running without the Apple GPU')
    p.add_argument('--strength', type=float, default=1.0, help='0 shows the decoded picture, 1 removes all measured air')
    p.add_argument('--mode', choices=MODES, default='clear')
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
    if not 0.0 <= args.strength <= 1.0:
        raise SystemExit('--strength must be between 0 and 1')
    if args.selftest:
        from clear_air_selftest import run_selftest
        return 0 if run_selftest(args.device, args.require_mps) else 1
    if args.headless and is_stream(args.source) and not (args.max_frames or args.seconds):
        raise SystemExit('--headless on a live stream needs --max-frames or --seconds')
    try:
        run(args)
    except G.BackendError as exc:
        raise SystemExit('Clear Air cannot start: %s' % exc)
    return 0
