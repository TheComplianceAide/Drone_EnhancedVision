"""The other looks of the movement net: at a quarter of the size for large movers, and at parts of the picture twice as large for tiny ones."""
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
        a, b = L.small(torch.rand(1, 5, 2160, 3840), torch.rand(1, 6, 1080, 1920), 16)
        self.assertEqual((a.shape, b.shape), ((1, 5, 160, 256), (1, 6, 80, 128)))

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

    def test_an_unsure_large_cue_wipes_nothing_out(self):
        usual = np.array([row(200, 200, 4, 0, 29, 0.91), row(206, 230, 4, 0, 21, 0.5)])
        got = L.one_each(usual, np.array([row(203, 215, 4, 0, 95, 0.22)]))
        np.testing.assert_array_equal(got, usual)                   # as it was
        got = L.one_each(usual, np.array([row(203, 215, 4, 0, 95, 0.95)]))
        self.assertEqual(got[:, 4].tolist(), [95])                  # a sure one still makes one mark of the parts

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


class Finer(unittest.TestCase):
    SHAPE = (544, 960)

    def test_a_part_is_laid_twice_as_large_where_it_says(self):
        yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(96.0), indexing='ij')
        luma = (3.0 * xx - 2.0 * yy)[None, None].expand(1, 5, 64, 96)
        chroma = (xx[::2, ::2] + 0.5)[None, None].expand(1, 6, 32, 48)
        a, b = L.larger(luma, chroma, L.Part(16, 8, 48, 32))
        self.assertEqual((a.shape, b.shape), ((1, 5, 64, 96), (1, 6, 32, 48)))
        want = 3.0 * (16 + (torch.arange(96.0) + 0.5) / 2 - 0.5) - 2.0 * (8 + (20 + 0.5) / 2 - 0.5)
        self.assertTrue(torch.allclose(a[0, 2, 20, 8:-8], want[8:-8], atol=0.3))             # a hundredth of a pixel or so: this cubic bends a slope a little
        rng = torch.Generator().manual_seed(1)
        x = torch.rand(1, 2, 20, 24, generator=rng)
        self.assertTrue(torch.allclose(L.doubled(x), torch.nn.functional.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False), atol=1e-5))

    def test_a_place_in_a_part_is_a_place_in_the_picture(self):
        part = L.Part(480, 272, 480, 272)
        r = L.back([row(100.5, 40.5, 1.0, -0.4, 8, 0.6), row(300, 100, 1, 0, 30, 0.9)], part, self.SHAPE)
        self.assertEqual(len(r), 1)                                         # 15 pixels: the usual look's
        np.testing.assert_allclose(r[0], [530, 292, 0.5, -0.2, 4, 0.6])

    def test_what_the_rim_of_a_part_cuts_is_left_out_but_not_at_the_edge_of_the_picture(self):
        r = L.back([row(2, 200, 1, 0, 6, 0.6), row(956, 200, 1, 0, 6, 0.6)], L.Part(480, 0, 480, 272), self.SHAPE)
        self.assertEqual([round(v) for v in r[:, 0]], [958])
        self.assertEqual(len(L.back([row(200, 530, 1, 0, 6, 0.6)], L.Part(0, 272, 480, 272), (536, 960))), 0)      # below the decoded rows

    def test_every_place_gets_its_turn_with_any_number_of_parts(self):
        for count in (1, 2, 3, 4):
            for focus in (None, (700.0, 400.0)):
                f, seen = L.Finer(), np.zeros(self.SHAPE, int)
                f.speed = 0.0
                for i in range(64):
                    parts = f.plan(self.SHAPE, count, focus)
                    self.assertEqual(len(parts), count)
                    for p in parts:
                        self.assertEqual((p.w, p.h), (480, 272))
                        self.assertTrue(p.x % 4 == p.y % 4 == 0 and 0 <= p.x <= 480 and 0 <= p.y <= 272)
                        seen[p.y:p.y + p.h, p.x:p.x + p.w] += 1
                self.assertGreater(seen.min(), 3, (count, focus))
                if focus:
                    self.assertGreaterEqual(seen[400, 700], 32)             # what is followed gets every second look

    def test_it_rests_while_the_camera_travels(self):
        f = L.Finer()
        go = lambda v: np.array([[1, 0, v], [0, 1, 0], [0, 0, 1.0]])
        f.travel(None, 0.0, self.SHAPE)
        self.assertEqual(f.plan(self.SHAPE, 1), [])                         # one picture tells nothing
        for i in range(1, 30):
            f.travel(go(0.5), i / 30, self.SHAPE)
        self.assertAlmostEqual(f.speed, 0.5, places=6)
        self.assertEqual(len(f.plan(self.SHAPE, 1)), 1)
        for i in range(30, 60):
            f.travel(go(3.0 if i % 2 else -3.0), i / 30, self.SHAPE)       # it trembles
        self.assertLess(f.speed, 0.3)
        for i in range(60, 90):
            f.travel(go(2.5), i / 30, self.SHAPE)
        self.assertEqual((f.plan(self.SHAPE, 1), f.why), ([], L.TRAVELS))
        for i in range(90, 120):                                           # every second picture of the feed: the same speed
            f.travel(go(2.5), 3.0 + (i - 90) / 15, self.SHAPE)
        self.assertAlmostEqual(f.speed, 1.25, places=6)
        self.assertEqual((f.plan(self.SHAPE, 0), f.why), ([], L.NO_TIME))

    def test_what_the_usual_look_is_sure_of_stays(self):
        usual = np.array([row(100, 100, 1, 0, 6, 0.5), row(200, 100, 1, 0, 6, 0.2)])
        fine = [np.array([row(101, 100, 1, 0, 5, 0.95), row(201, 100, 1, 0, 5, 0.6), row(300, 100, 1, 0, 5, 0.4)])]
        r = L.beside(usual, fine, 0.35)
        self.assertEqual(sorted(map(tuple, r[:, [0, 5, 6]].tolist())), [(100, 0.5, 0), (201, 0.6, 1), (300, 0.4, 1)])
        np.testing.assert_array_equal(L.beside(usual, [], 0.35)[:, :6], usual)

    def follow(self, cue, parts, count=60, usual=lambda i: None):
        """A tracker that is given a cue of the finer look when ``cue(i)``; where the parts were: ``parts(i)``."""
        t, shown = Tracker(), []
        for i in range(count):
            rows = []
            if cue(i):
                rows.append(row(100 + 0.5 * i, 100, 0.5, 0, 4, 0.9) + [1])
            if usual(i):
                rows.append(row(100 + 0.5 * i, 100, 0.5, 0, 4, usual(i)) + [0])
            shown.append(t.update(np.array(rows).reshape(-1, 7), np.eye(3), i / 30.0, self.SHAPE, parts(i)))
        return shown

    def test_a_thing_is_not_given_up_while_the_finer_look_is_elsewhere(self):
        here, there = L.Part(0, 0, 480, 272), L.Part(480, 272, 480, 272)
        at = lambda i: i // 4 % 4 == 0
        shown = self.follow(at, lambda i: [here if at(i) else there])
        first = next(i for i, s in enumerate(shown) if s)
        self.assertLess(first, 25)
        for i in range(first, 60):
            self.assertEqual([(s.id, s.coasting) for s in shown[i]], [(1, False)], i)
            self.assertAlmostEqual(shown[i][0].x, 100 + 0.5 * i, delta=1.0)
        self.assertTrue(self.follow(at, lambda i: [here])[-1][0].coasting)  # it was looked for there and not seen

    def test_a_thing_that_left_is_given_up_when_its_place_is_looked_at_again(self):
        here, there = L.Part(0, 0, 480, 272), L.Part(480, 272, 480, 272)
        at = lambda i: i // 4 % 4 == 0
        shown = self.follow(lambda i: i < 36 and at(i), lambda i: [here if at(i) else there], 120)
        self.assertEqual(len(shown[40]), 1)
        self.assertEqual(shown[-1], [])
        self.assertEqual(self.follow(lambda i: i < 36 and at(i), lambda i: [here] if i < 36 else [], 66)[-1], [])   # nor without a finer look

    def test_a_weak_cue_of_the_usual_look_does_not_count_against_it(self):
        here, there = L.Part(0, 0, 480, 272), L.Part(480, 272, 480, 272)
        at = lambda i: i // 4 % 4 == 0
        shown = self.follow(at, lambda i: [here if at(i) else there], usual=lambda i: 0.12 if not at(i) else None)
        self.assertTrue(shown[-1] and shown[-1][0].sure >= shown[30][0].sure)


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

    def test_tiny_movers_are_looked_for_in_parts_and_only_when_asked(self):
        import cv2
        from unittest import mock
        from one_vision_engine import OneVision
        rng = np.random.default_rng(4)
        ground = cv2.GaussianBlur(cv2.resize(rng.integers(0, 256, (60, 90, 3), np.uint8), (640, 384), interpolation=cv2.INTER_CUBIC), (0, 0), 1.2)
        e, sizes = OneVision('cpu', look='natural'), []
        told = lambda: (r.settings['tiny movers'], len(e.tiny))
        try:
            ask = e._ask
            with mock.patch.object(e, '_ask', side_effect=lambda name, *x: (sizes.append((name, tuple(x[0].shape))), ask(name, *x))[1]):
                for i in range(6):
                    e.parts = 0 if i == 4 else 2
                    e.closer = i != 5
                    r = e.process(np.clip(ground + rng.normal(0, 2, ground.shape), 0, 255).astype(np.uint8), i / 30.0)
                    if i == 3:
                        self.assertEqual(told(), (2, 2))
                        self.assertEqual(sizes[-3:], [('watch', (1, 5, 384, 640))] * 3)     # one size: one Core ML model
                        self.assertIn('finer', r.ms)
                    if i == 4:
                        self.assertEqual(told(), (L.NO_TIME, 0))
                self.assertEqual(told(), ('switched off', 0))
                self.assertNotIn('finer', r.ms)
        finally:
            e.close()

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
