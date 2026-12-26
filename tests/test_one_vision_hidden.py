"""Where a hidden car is likely to be: a made-up road seen from above, with trees over it."""
import math
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one_vision_hidden as hidden              # noqa: E402
from one_vision_tracks import Seen              # noqa: E402

W, H, DT = 1280, 720, 0.1
CAR = 20.0                                      # pixels of the ground picture


def ground(seed=0, wood=(900, 1300)):
    """A field, a straight road from left to right, one crossing road and trees over a part of it."""
    rng = np.random.default_rng(seed)
    p = np.empty((1400, 2600, 3), np.float32)
    p[:] = (70, 120, 95)
    p += cv2.resize(rng.normal(0, 14, (140, 260)).astype(np.float32), (2600, 1400))[..., None] + rng.normal(0, 5, p.shape[:2])[..., None]
    for a, b in (((0, 700), (2600, 700)), ((1700, 0), (1700, 1400))):
        cv2.line(p, a, b, (118, 118, 116), 36)
    if wood:
        for x in range(wood[0] + 40, wood[1] - 39, 20):
            cv2.circle(p, (x, 700 + int(rng.integers(-14, 15))), 55, (38, 72, 50), -1)
        p[600:800, wood[0]:wood[1]] += rng.normal(0, 10, (200, wood[1] - wood[0]))[..., None]
    return np.clip(p, 0, 255).astype(np.uint8)


class Flight:
    """The car drives to the right at ``speed`` car lengths per second."""
    def __init__(self, seed=0, wood=(900, 1300), speed=3.0, pan=20.0, zoom=0.0, tone=(225, 225, 225)):
        self.p, self.wood, self.v, self.pan, self.zoom, self.tone = ground(seed, wood), wood, speed * CAR, pan, zoom, tone
        self.rng, self.last = np.random.default_rng(seed + 1), None

    def camera(self, t):
        k = math.exp(self.zoom * t)
        c = np.array([780.0 + self.pan * t, 690.0])
        return np.array([[k, 0, W / 2 - k * c[0]], [0, k, H / 2 - k * c[1]], [0, 0, 1.0]])

    def place(self, t):
        return np.array([500.0 + self.v * t, 709.0])

    def covered(self, x):
        return self.wood is not None and self.wood[0] < x < self.wood[1]

    def frame(self, t, others=()):
        """Tracks, motion, picture and the true place in it.  ``others``: number, x, y, vx, tone, since."""
        M = self.camera(t)
        motion = np.eye(3) if self.last is None else M @ np.linalg.inv(self.last)
        self.last = M
        f = self.p.copy()
        x = self.place(t)
        tracks = []
        out = t - (self.wood[1] - 500.0) / self.v if self.wood else 0.0
        cars = [] if self.covered(x[0]) else [(1 if out < 0 or not self.wood else 2, *x, self.v, self.tone, 0.0 if out < 0 or not self.wood else t - out)]
        for n, u, v, vx, tone, since in cars + list(others):
            cv2.rectangle(f, (int(u - 10), int(v - 5)), (int(u + 10), int(v + 5)), tone, -1)
            if t - since < 0.4 and n != 1:
                continue
            q = hidden.moved(M, np.array([[u, v], [u + 0.1 * vx, v]]))[0]
            s = M[0, 0]
            tracks.append(Seen(n, *(q[0] + self.rng.normal(0, 0.6, 2)), CAR * s, *((q[1] - q[0]) * 10.0), 9.0, False, t - since + 0.01))
        return tracks, motion, cv2.warpPerspective(f, M, (W, H)), hidden.moved(M, x[None])[0][0]


def fly(flight, until, watcher=None, others=lambda t: (), picture=True, every=DT):
    h = watcher or hidden.HiddenCar(seed=3)
    out = []
    h.follow(1)
    for k in range(int(until / every)):
        t = k * every
        tracks, motion, f, true = flight.frame(t, others(t))
        out.append((t, h.update(t, tracks, motion, (H, W), f if picture else None), true, h))
    return out


class HiddenCarTests(unittest.TestCase):
    def test_it_is_found_again_and_never_called_seen_while_hidden(self):
        for options in (dict(), dict(zoom=0.04), dict(zoom=-0.03, pan=45.0)):
            with self.subTest(**options):
                flight, inside, level = Flight(**options), 0, []
                run = fly(flight, 16.0)
                for t, g, true, h in run:
                    if flight.covered(flight.place(t)[0]):
                        self.assertIn(g.state, ('hidden', 'unknown'))
                        self.assertIn('guess', g.words)
                        self.assertAlmostEqual(float(g.chances.sum()), 1.0, places=6)
                        self.assertLess(np.hypot(g.x - true[0], g.y - true[1]), 6 * CAR * flight.last[0, 0])
                again = next(g for t, g, _, _ in run if g.state == 'again')
                self.assertEqual(again.number, 2)
                self.assertGreaterEqual(again.chance, hidden.HiddenCar.SURE)
                self.assertAlmostEqual(again.hidden, (1300 - 900) / flight.v, delta=1.2)

    def test_the_frame_rate_does_not_matter(self):
        for every in (1 / 30, 1 / 5):
            with self.subTest(every=every):
                run = fly(Flight(), 16.0, every=every)      # out of the wood after 13.4 s
                hid = [np.hypot(g.x - true[0], g.y - true[1]) / CAR for _, g, true, _ in run if g.state == 'hidden']
                self.assertLess(np.median(hid), 3.0)
                self.assertEqual(next(g.number for _, g, _, _ in run if g.state == 'again'), 2)

    def test_most_of_the_time_the_region_holds_the_car(self):
        held = []
        for seed in range(6):
            flight = Flight(seed, speed=2.2 + 0.3 * seed, pan=10.0 + 8 * seed)
            for t, g, true, h in fly(flight, (1300 - 505) / (flight.v)):
                if g.state != 'seen' and g.hidden > 0.5:
                    held.append(h.corrected(h.level_at(*true)) <= 0.9)
        self.assertGreater(np.mean(held), 0.85)

    def test_regions_lie_in_one_another(self):
        g = [g for _, g, _, _ in fly(Flight(), 9.0) if g.state == 'hidden'][-1]
        self.assertLess(len(g.region(0.5)), len(g.region(0.9)))
        self.assertTrue({tuple(c.ravel()) for c in g.region(0.5)} <= {tuple(c.ravel()) for c in g.region(0.9)})

    def test_a_car_somewhere_else_is_not_it(self):
        # It turns up on the crossing road, too early, while the followed one is hidden.
        other = lambda t: [(7, 1700.0, 300.0, 5.0, (30, 30, 150), 8.0)] if t >= 8.0 else []
        for t, g, _, _ in fly(Flight(), 12.0, others=other):
            if g.state == 'again':
                self.assertNotEqual(g.number, 7)
            self.assertLess(g.others.get(7, 0.0), 0.5)

    def test_where_it_would_be_seen_and_is_not_the_chance_goes(self):
        # The car stops under the trees.  The road behind them stays empty.
        class Stops(Flight):
            def place(self, t):
                return np.array([min(500.0 + self.v * t, 1100.0), 709.0])
        left = {}
        for denied in (True, False):
            h = hidden.HiddenCar(seed=3, denied=denied)
            run = fly(Stops(), 17.0, h)
            self.assertTrue(all(g.state != 'again' for _, g, _, _ in run))
            t, g, _, _ = run[-1]
            q = hidden.moved(np.linalg.inv(Stops().camera(t)), g.places)[0]
            left[denied] = float(g.chances[(q[:, 0] > 1340) & (np.abs(q[:, 1] - 700) < 25)].sum())
        self.assertLess(left[True], 0.4)
        self.assertGreater(left[False], 1.5 * left[True])

    def test_it_says_when_it_no_longer_knows(self):
        class Gone(Flight):
            def covered(self, x):
                return x > 900
        run = fly(Gone(wood=(900, 2590)), 45.0)
        self.assertEqual(run[-1][1].state, 'unknown')
        self.assertIn('nobody knows', run[-1][1].words)
        h, flight = hidden.HiddenCar(), Flight()
        fly(flight, 9.0, h)
        g = h.update(9.0, [], None, (H, W), None)
        self.assertEqual(g.state, 'unknown')
        self.assertTrue(math.isnan(g.x))

    def test_every_way_works_without_a_picture_too(self):
        for way in ('steady', 'kalman', 'several', 'drivers'):
            for picture in (True, False):
                with self.subTest(way=way, picture=picture):
                    run = fly(Flight(), 16.0, hidden.HiddenCar(way), picture=picture)
                    self.assertEqual(next(g.number for _, g, _, _ in run if g.state == 'again'), 2)

    def test_nobody_followed_nothing_said_and_inputs_untouched(self):
        h, flight = hidden.HiddenCar(), Flight()
        for k in range(20):
            tracks, motion, f, _ = flight.frame(k * DT)
            f.setflags(write=False)
            motion.setflags(write=False)
            self.assertIsNone(h.update(k * DT, tracks, motion, (H, W), f))
        h.follow(99)
        self.assertEqual(h.update(2.0, [], np.eye(3), (H, W), None).state, 'unknown')

    def test_it_keeps_up(self):
        h, flight, took = hidden.HiddenCar(), Flight(), []
        h.follow(1)
        for k in range(120):
            tracks, motion, f, _ = flight.frame(k * DT)
            start = time.process_time()
            g = h.update(k * DT, tracks, motion, (H, W), f)
            if g.state == 'hidden':
                took.append(time.process_time() - start)
        self.assertLess(1000 * np.median(took), 10.0)        # under 3 ms on the Mac; a busy machine gets time


if __name__ == '__main__':
    unittest.main()
