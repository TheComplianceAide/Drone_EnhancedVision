"""Which marks to believe."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one_vision_names as names
import one_vision_trust as trust
from one_vision_doubt import Marked

FOLDER = Path(__file__).resolve().parents[1] / 'one_vision_weights'
WORDS = ['Person', 'Deer', 'Dog', 'Cow', 'Horse', 'Bear', 'Animal', 'Bird', 'Car', 'Pickup', 'Truck', 'Boat', '-water', '-ground', '-built', 'Drone', 'Aircraft', 'Van', 'Bike', 'Machine', 'Coyote', '-nothing']


def mark(number=1, size=9.0, vx=60.0, went=120.0, crowd=0.5, steady=1.0, stands=False, age=3.0):
    trail = tuple((100.0 + went * i / 59, 200.0) for i in range(60))
    return Marked(id=number, x=trail[-1][0], y=200.0, size=size, vx=vx, vy=0.0, sure=14.0, coasting=False, age=age, trail=trail, crowd=crowd, steady=steady, stands=stands)


def told(real=0.1, word='-nothing', n=8):
    t = names.Told(len(WORDS))
    t.p[:] = 0.005
    t.p[WORDS.index(word)] = 0.9
    t.n, t.real, t.belief = n, real, real
    t.odds = [float(np.log(real / (1 - real)))] * 2
    return t


@unittest.skipUnless((FOLDER / trust.FILE).exists(), 'needs one_vision_trust.npz')
class Trusting(unittest.TestCase):
    def setUp(self):
        self.trust = trust.Trust(FOLDER)

    def odds(self, s, t, many=1):
        return float(self.trust([s] + [mark(i + 2) for i in range(many - 1)], [t] * many, WORDS, 1920)[0])

    def test_something_small_that_really_goes_somewhere_is_believed_though_it_looks_like_nothing(self):
        self.assertGreater(self.odds(mark(), told()), names.Judge.BAR)

    def test_what_flickers_in_a_crowd_is_not(self):
        s = mark(went=8.0, crowd=9.0, steady=0.4, age=0.8)
        self.assertLess(self.odds(s, told(word='-water'), many=50), names.Judge.BAR)

    def test_a_good_look_helps_and_standing_hurts(self):
        for size in (9.0, 24.0):
            self.assertGreater(self.odds(mark(size=size), told(0.95, 'Bird')), self.odds(mark(size=size), told(0.05)))
            self.assertLess(self.odds(mark(size=size, stands=True), told()), self.odds(mark(size=size), told()))

    def test_no_marks_no_odds(self):
        self.assertEqual(len(self.trust([], [], WORDS, 1920)), 0)

    def test_the_size_of_the_picture_does_not_matter(self):
        half = Marked(**{**mark().__dict__, 'size': 4.5, 'vx': 30.0, 'trail': tuple((x / 2, y / 2) for x, y in mark().trail)})
        a, b = self.trust([mark()], [told()], WORDS, 1920), self.trust([half], [told()], WORDS, 960)
        self.assertAlmostEqual(float(a[0]), float(b[0]), 3)


if __name__ == '__main__':
    unittest.main()
