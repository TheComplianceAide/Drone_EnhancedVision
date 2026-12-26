"""The second look of the movement net, at a quarter of the size."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import one_vision_looks as L                                       # noqa: E402
from one_vision_tracks import Tracker                              # noqa: E402


def row(x, y, vx, vy, size, sure):
    return [x, y, vx, vy, size, sure]


class Looks(unittest.TestCase):
    def test_the_small_picture_fits_the_net_and_shows_the_same(self):
        luma = torch.rand(1, 5, 736, 1280)
        chroma = torch.rand(1, 6, 368, 640) - 0.5
        a, b = L.small(luma, chroma)
        self.assertEqual(a.shape, (1, 5, 192, 320))
        self.assertEqual(b.shape, (1, 6, 96, 160))
        self.assertAlmostEqual(float(a[0, 0, 0, 0]), float(luma[0, 0, :4, :4].mean()), places=5)
        self.assertAlmostEqual(float(b[0, 1, 5, 7]), float(chroma[0, 1, 20:24, 28:32].mean()), places=5)
        self.assertTrue(torch.equal(a[:, :, 184], a[:, :, 183]))            # filled up below with its last row

    def test_a_place_in_the_small_picture_is_the_middle_of_what_it_shows(self):
        # Pixel 10 of the small picture covers 40 to 43.
        r = L.grown([row(10, 20, 1, -0.5, 12, 0.9), row(3, 3, 1, 0, 9, 0.9)], (720, 1280))
        self.assertEqual(len(r), 1)                                         # 36 pixels: the usual look's
        np.testing.assert_allclose(r[0], [41.5, 81.5, 4, -2, 48, 0.9])

    def test_nothing_below_the_picture(self):
        self.assertEqual(len(L.grown([row(10, 181, 1, 0, 12, 0.9)], (720, 1280))), 0)

    def test_the_parts_of_a_large_thing_are_one_cue(self):
        large = np.array([row(200, 200, 4, 0, 120, 0.8)])
        usual = np.array([row(160, 200, 3.8, 0.1, 20, 0.95), row(240, 205, 4.1, 0, 25, 0.9),
                          row(205, 180, -3, 0, 10, 0.7),                   # goes the other way: a thing of its own
                          row(400, 200, 4, 0, 20, 0.6)])                   # beside it
        r = L.one_each(usual, large)
        self.assertEqual(sorted(r[:, 0].tolist()), [200, 205, 400])
        self.assertTrue((np.diff(r[:, 5]) <= 0).all())

    def test_without_a_large_thing_nothing_changes(self):
        usual = np.array([row(160, 200, 3.8, 0.1, 20, 0.95)])
        np.testing.assert_array_equal(L.one_each(usual, np.zeros((0, 6))), usual)
        self.assertEqual(L.one_each(np.zeros((0, 6)), np.array([row(1, 1, 1, 1, 50, .5)])).shape, (1, 6))

    def test_the_tracker_takes_rows(self):
        t, seen = Tracker(), []
        for i in range(12):
            seen = t.update(np.array([row(100 + 4 * i, 200, 4, 0, 120, 0.9)]), np.eye(3), i / 30.0, (720, 1280))
        self.assertEqual(len(seen), 1)
        self.assertAlmostEqual(seen[0].size, 120, delta=1)
        self.assertEqual(len(t.update(np.zeros((0, 6)), np.eye(3), 12 / 30.0, (720, 1280))), 1)     # it coasts


class InTheEngine(unittest.TestCase):
    """With the trained net: a thing of 130 pixels that goes over textured ground."""

    def go(self, large):
        import cv2
        from one_vision_engine import OneVision
        rng = np.random.default_rng(3)
        ground = cv2.GaussianBlur(cv2.resize(rng.integers(0, 256, (120, 180, 3), np.uint8), (960, 640), interpolation=cv2.INTER_CUBIC), (0, 0), 1.2)
        thing = cv2.resize(rng.integers(0, 256, (6, 7, 3), np.uint8), (130, 110), interpolation=cv2.INTER_CUBIC)
        e = OneVision('cpu', look='natural')
        e.large = large
        got = 0
        try:
            for i in range(32):
                f = ground[:512, :896].copy()
                x = 200 + 5 * i
                f[200:310, x:x + 130] = thing
                f = np.clip(f + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8)
                r = e.process(f, i / 30.0)
                got += i >= 20 and any(abs(t.x - x - 65) < 30 and abs(t.y - 255) < 30 and t.size > 80 for t in r.tracks)
        finally:
            e.close()
        return got

    def test_a_large_thing_is_marked_as_one(self):
        self.assertGreaterEqual(self.go(True), 8)             # it is confirmed a few frames after it has a past
        self.assertEqual(self.go(False), 0)             # what it is there for


class NotSeenAnyMore(unittest.TestCase):
    """A followed mover that nothing shows: since when, and where on the ground it was."""

    def run_it(self, gap=None, wide=640, scene=False):
        import cv2
        from unittest import mock
        from one_vision_engine import OneVision
        from one_vision_tracks import Seen
        rng = np.random.default_rng(5)
        ground = cv2.GaussianBlur(cv2.resize(rng.integers(0, 256, (100, 260, 3), np.uint8), (1300, 500), interpolation=cv2.INTER_CUBIC), (0, 0), 1.0)
        e, out, t = OneVision('cpu', look='natural'), [], 0.0
        e.width = 100
        x = lambda i: 200.0 + 5.0 * i - 3.0 * i                 # over the ground 5 a frame, the camera goes along with 3
        now = [0]
        marks = lambda *a: [Seen(1, x(now[0]), 180.0, 12.0, 150.0, 0.0, 9.0, False, 1.0)] if now[0] < 8 else []
        try:
            with mock.patch.object(e.tracker, 'update', side_effect=marks), mock.patch.object(e, '_by_its_look', return_value=False), \
                    mock.patch.object(e, '_ask', side_effect=self.no_net(e)):
                for i in range(34):
                    now[0] = i
                    if i == 6:
                        e.follow(1)
                    t += 1 / 30.0
                    f = np.ascontiguousarray(ground[60:444, 100 + 3 * i:740 + 3 * i])
                    if gap and i == 20:
                        t += gap
                    if scene and i >= 20:
                        f = 255 - f[::-1]
                    if wide != 640 and i >= 20:
                        f = cv2.resize(f, (wide, wide * 384 // 640), interpolation=cv2.INTER_AREA)
                    out.append((i, t, e.process(np.ascontiguousarray(f), t)))
        finally:
            e.close()
        return out, x(7) + 0.0

    @staticmethod
    def no_net(e):
        """Any answer will do here, and it is quick."""
        def ask(name, *x):
            e.on[name] = 'nothing'
            if name == 'watch':
                _, n, h, w = x[0].shape
                return torch.zeros(1, 6, h // 4, w // 4), torch.zeros(1, 4 * n, h // 4, w // 4)
            return e.nets[name](*x)
        return ask

    def test_since_when_and_where_on_the_ground(self):
        out, last = self.run_it()
        for i, t, r in out:
            if i < 8 + 15:
                self.assertIsNone(r.unseen, i)                  # half a second is nothing to speak of
            elif i > 8 + 15:
                self.assertAlmostEqual(r.unseen.seconds, (i - 7) / 30.0, places=3)
                self.assertAlmostEqual(r.unseen.x, last - 3.0 * (i - 7), delta=0.8)     # it lies on the ground, which goes by
                self.assertAlmostEqual(r.unseen.y, 180.0, delta=0.8)

    def test_a_feed_that_stalls_or_changes_its_size(self):
        out, last = self.run_it(gap=2.0)
        i, t, r = out[-1]
        self.assertAlmostEqual(r.unseen.seconds, (i - 7) / 30.0 + 2.0, places=3)
        self.assertAlmostEqual(r.unseen.x, last - 3.0 * (i - 7), delta=1.5)
        out, last = self.run_it(wide=512)
        i, t, r = out[-1]
        self.assertAlmostEqual(r.unseen.seconds, (i - 7) / 30.0, places=3)
        self.assertTrue(r.unseen.x is None or abs(r.unseen.x - 0.8 * (last - 3.0 * (i - 7))) < 4.0)

    def test_another_scene_has_no_place_for_it(self):
        i, t, r = self.run_it(scene=True)[0][-1]
        self.assertIsNone(r.unseen.x)
        self.assertGreater(r.unseen.seconds, 0.5)

    def test_the_ring_says_where_it_was_and_covers_nothing(self):
        from one_vision_app import View
        from one_vision_engine import NotSeen
        canvas = np.full((900, 1440, 3), 90, np.uint8)
        View._last_seen(canvas, (100, 50, 1280, 720), 1280, 1.0, NotSeen(4.0, 600.0, 300.0, 40.0))
        inside = canvas[350 - 20:350 + 21, 700 - 20:700 + 21]
        self.assertTrue((inside == 90).all())
        self.assertFalse((canvas == 90).all())
        before = canvas.copy()
        for u in (None, NotSeen(4.0, None, None, 40.0), NotSeen(4.0, 5000.0, 300.0, 40.0)):
            View._last_seen(canvas, (100, 50, 1280, 720), 1280, 1.0, u)
        self.assertTrue(np.array_equal(canvas, before))


if __name__ == '__main__':
    unittest.main()
