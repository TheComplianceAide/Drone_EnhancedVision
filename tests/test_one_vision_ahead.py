"""Beginning the next picture early must change nothing but the time it takes."""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault('DRONE_VISION_NO_RELAUNCH', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from one_vision_app import Session                      # noqa: E402
from one_vision_engine import OneVision                 # noqa: E402


def pictures(count=14):
    """A camera that glides over a scene with one thing that moves on its own."""
    rng = np.random.default_rng(4)
    wide = np.kron(rng.integers(40, 200, (60, 90, 3), np.uint8), np.ones((8, 8, 1), np.uint8))
    out = []
    for i in range(count):
        f = wide[20 + i:20 + i + 288, 30 + 2 * i:30 + 2 * i + 512].copy()
        f[100:112, 60 + 6 * i:80 + 6 * i] = (20, 20, 250)
        out.append(f)
    return out


class Feed:
    """A source whose next pictures are always there already."""

    def __init__(self, frames):
        self.frames, self.k = frames, 0

    def poll(self, block=False):
        if self.k >= len(self.frames):
            return None, None, False
        self.k += 1
        return self.frames[self.k - 1], 10.0 + self.k / 30.0, True


class Ahead(unittest.TestCase):
    def engine(self):
        e = OneVision(device='cpu', look='natural', try_coreml=False)
        e.judge = e.things = None
        self.addCleanup(e.close)
        return e

    def ways(self, order, peeks):
        """The camera's way from picture to picture; ``peeks``: picture -> the one that is looked at early."""
        e, frames, out = self.engine(), pictures(), []
        for i in order:
            j = peeks.get(i)
            e.peek = None if j is None else lambda j=j: (frames[j], j / 30.0)
            out.append(e.process(frames[i], i / 30.0).motion)
        return out

    def test_the_camera_is_followed_the_same(self):
        plain = self.ways(range(14), {})
        early = self.ways(range(14), {i: i + 1 for i in range(13)})
        for a, b in zip(plain[1:], early[1:]):
            np.testing.assert_allclose(a, b, atol=1e-9)

    def test_a_picture_that_never_comes_leaves_no_trace(self):
        order = [0, 1, 2, 3, 6, 7, 8]
        plain = self.ways(order, {})
        early = self.ways(order, {3: 4, 6: 7})
        for a, b in zip(plain[1:], early[1:]):
            np.testing.assert_allclose(a, b, atol=1e-9)

    def test_no_picture_is_passed_over_and_none_comes_twice(self):
        s = Session('cpu', False, None, 'natural')
        self.addCleanup(s.close)
        s.engine.judge = s.engine.things = None
        frames, feed, came = pictures(), None, []
        feed = Feed(frames)
        s.look_ahead(feed)
        while True:
            f, pts, fresh = feed.poll()
            if not fresh:
                break
            came.append(next(i for i, g in enumerate(frames) if g is f))
            s.process(f, pts)
        self.assertEqual(came, list(range(14)))
        self.assertEqual((s.frames, s.failures), (14, 0))


if __name__ == '__main__':
    unittest.main()
