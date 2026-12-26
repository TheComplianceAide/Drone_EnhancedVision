"""What the feed itself is worth, and the one thing to change about it.

Before any net sees a picture, the stream has already erased most of the small
movers.  How many depends on its lines and on its bits (measured on made-up
movers with the present net, against 1080 lines at 5.5 Mbit/s: a mover has to be
1.5 times as large at 720p and 3 Mbit/s, 1.3 times at 720p and 5 and at 1080p
and 3).  The pilot can change that, so it is said once, in one sentence.  A good
feed is not mentioned.

The bytes come from the local media server, which counts them anyway and writes
them down four times a second (``nms_local_server.js``).  No second viewer of the
stream is opened for this.  Without that server the rate is simply not known.

Two things make a plain count of bytes wrong.  After a stall the stream catches up
in a burst: so bytes are held against the stream's own time, not the clock on the
wall.  And a picture that stands still needs few bits whatever is set, on the
ground above all: so the setting is judged only by a minute in which the camera
moved, and what was said is taken back when more comes after all.
"""
from __future__ import annotations

import json
import math
import os
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

STATE = Path(os.environ.get('DRONE_NMS_STATE_PATH') or Path(__file__).resolve().parent / 'logs' / 'nms_state.json')
LINES, LEAST = 1080, 4.0        # lines and Mbit/s under which something is said
OVER, SOON = 10.0, 3.0          # seconds looked back on; seconds before anything is known
WATCHED, PIECE = 90.0, 5.0      # the rate of a setting is the best of these pieces within that time
MOVED = 60.0                    # seconds of it the camera must have moved before a setting is judged


class Server:
    """What the media server on this computer has counted for this stream."""

    def __init__(self, url, state=None):
        at = urlsplit(str(url))
        self.path, self.state = at.path.rstrip('/'), Path(state or STATE)
        self.here = at.scheme == 'rtmp' and at.hostname in ('127.0.0.1', 'localhost', '::1')

    def read(self, now):
        """``(connection, seconds, bytes)``, or ``None``."""
        if not self.here:
            return None
        try:
            told = json.loads(self.state.read_text())
            sent = told.get('publisher')
            at = told['updated_at_ms'] / 1000.0
            if not sent or told.get('stream_path') != self.path or abs(now - at) > 2.0:
                return None
            return str(sent.get('session_id')), at, float(sent['in_bytes'])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None


class FeedMeter:
    def __init__(self, url, state=None):
        self.server = Server(url, state)
        self.lines = self.size = None
        self.arrived, self.same, self.counted = deque(), deque(), deque()
        self.asked = -math.inf
        self.said, self.word = ['Feed: nothing yet'], ''        # made here; the window's own thread only reads them

    def add(self, shape, arrivals, now, repeated=False, moving=True):
        """Once for every picture worked on.  ``arrivals``: the source's own list of
        the pictures decoded lately, ``(arrival, the stream's own time, connection)``;
        ``now``: of the clock of the arrivals; ``moving``: the camera moved."""
        self.size, self.lines = (shape[1], shape[0]), min(shape[:2])
        last = self.arrived[-1][0] if self.arrived else -math.inf
        self.arrived.extend(tuple(t[:3]) for t in arrivals if last < t[0] <= now)
        self.same.append((now, bool(repeated)))
        for q, t in ((self.arrived, lambda v: v[0]), (self.same, lambda v: v[0])):
            while q and now - t(q[0]) > OVER:
                q.popleft()
        if not 0.0 <= now - self.asked < 0.5:
            self.asked, told = now, self.server.read(now)
            if told is not None and (not self.counted or told[1] > self.counted[-1][1]):
                if self.counted and (told[0] != self.counted[-1][0] or told[2] < self.counted[-1][2]):
                    self.counted.clear()                # the aircraft connected anew
                self.counted.append((*told, self._stream(told[1]), bool(moving)))
            while self.counted and now - self.counted[0][1] > WATCHED:
                self.counted.popleft()
            self.said, self.word = self._words(), self._advice()

    def _stream(self, at):
        """The stream's own time of what had arrived at ``at``, with its connection."""
        return next(((t[2], t[1]) for t in reversed(self.arrived) if t[0] <= at), None)

    # -- what is known -------------------------------------------------------------
    def rate(self, over=OVER, until=None):
        """Mbit/s over the last seconds, or ``None``."""
        rows = [r for r in self.counted if until is None or r[1] <= until]
        if not rows:
            return None
        first, last = next(r for r in rows if rows[-1][1] - r[1] <= over + 0.05), rows[-1]
        took = last[1] - first[1]
        if took < min(SOON, 0.6 * over):
            return None
        if first[3] and last[3] and first[3][0] == last[3][0] and last[3][1] - first[3][1] > 0.5 * took:
            took = last[3][1] - first[3][1]
        return 8e-6 * (last[2] - first[2]) / took

    def best(self):
        """The most it sent over a few seconds within the last minute and a half, while the
        camera moved.  A picture in which nothing happens needs less than the
        setting allows, so one low reading says nothing about the setting."""
        rows = list(self.counted)
        if sum(b[1] - a[1] for a, b in zip(rows, rows[1:]) if a[4] and b[4]) < MOVED:
            return None
        rates = [self.rate(PIECE, r[1]) for r in rows if all(q[4] for q in rows if 0 <= r[1] - q[1] <= PIECE + 0.05)]
        return max((v for v in rates if v is not None), default=None)

    def pictures(self):
        """Pictures a second and the longest wait between two, over the last seconds."""
        t = [v[0] for v in self.arrived]
        if len(t) < 5 or t[-1] - t[0] < SOON:
            return None, None
        return (len(t) - 1) / (t[-1] - t[0]), max(b - a for a, b in zip(t, t[1:]))

    def words(self):
        return self.said

    def advice(self):
        """What to change, or nothing.  Only what was measured is said."""
        return self.word

    def _words(self):
        """For the panel under More: what arrives, and in a second line what is wrong with it."""
        rate, (often, wait) = self.rate(), self.pictures()
        known = ['Feed: %d x %d' % self.size, 'rate not known' if rate is None else '%.1f Mbit/s' % rate]
        if often is not None:
            known.append('%.0f a second' % often)
        bad = [] if wait is None or wait <= 0.25 else ['longest wait %.1f s' % wait]
        same = sum(r for _, r in self.same) / max(len(self.same), 1)
        if same > 0.02:
            bad.append('%.0f %% repeated' % (100 * same))
        return [', '.join(known)] + (['Feed: ' + ', '.join(bad)] if bad else [])

    def _advice(self):
        if self.lines < LINES:
            return 'Feed under %d lines: small movers are missed. Set 1080p and the highest rate' % LINES
        best = self.best()
        if best is not None and best < LEAST:
            return 'Feed under %g Mbit/s: small movers are missed. Set the highest rate' % LEAST
        return ''
