"""What was recognised while it moved stays marked when it stops."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from one_vision_rest import Resting
from one_vision_things import Whole

LAND = cv2.GaussianBlur(np.random.default_rng(5).integers(60, 190, (400, 640, 3), np.uint8), (0, 0), 2.5)


def picture(places, slide=0.0, waves=None):
    f = LAND.copy()
    for x, y in places:
        cv2.ellipse(f, (int(round(x * 16)), int(round(y * 16))), (5 * 16, 3 * 16), 20, 0, 360, (15, 15, 20), -1, cv2.LINE_AA, 4)
        cv2.circle(f, (int(round((x + 5) * 16)), int(round((y - 4) * 16))), 2 * 16, (20, 20, 25), -1, cv2.LINE_AA, 4)
    if slide:
        f = cv2.warpAffine(f, np.float32([[1, 0, slide], [0, 1, 0]]), (640, 400), borderMode=cv2.BORDER_REFLECT)
    return f


class Judge:
    NOT = 0.6

    def __init__(self, belief=0.9):
        self.told = {7: SimpleNamespace(belief=belief, n=8)}


def mark(x, y, number=7, coasting=False, name='Bird', trail=((60.0, 200.0),)):
    return Whole(id=number, x=x, y=y, size=10.0, vx=90.0, vy=0.0, sure=9.0, coasting=coasting, age=2.0, trail=trail, name=name, box=(10.0, 10.0))


class RestingTests(unittest.TestCase):
    def fly(self, rest, judge, name='Bird', went=True, n=30):
        """It flies to the right for ``n`` pictures and the net sees it."""
        for i in range(n):
            x = 60.0 + 3 * i if went else 60.0 + i % 2
            m = mark(x, 200.0, name=name)
            f = picture([(x, 200.0)])
            shown = rest.add(f, np.eye(3), i / 30, [m], judge)
            self.assertEqual(shown, [m])                # while it moves nothing changes
            rest.learn(f, i / 30, shown, judge)
        return x, i / 30

    def test_it_stays_marked_where_it_sits_and_while_the_camera_moves(self):
        rest, judge = Resting(), Judge()
        x, at = self.fly(rest, judge)
        for i in range(1, 91):
            x += 0.2                                    # it swims on, slowly
            f = picture([(x, 200.0)], slide=2.0 * i)
            shown = rest.add(f, np.array([[1.0, 0, 2.0], [0, 1, 0], [0, 0, 1]]), at + i / 30, [], judge)
            self.assertEqual([(s.id, s.name, s.still, s.unsure) for s in shown], [(7, 'Bird', True, False)])
            self.assertLess(np.hypot(shown[0].x - x - 2.0 * i, shown[0].y - 200.0), 2.0)

    def test_a_mark_that_only_goes_on_by_itself_is_replaced(self):
        rest, judge = Resting(), Judge()
        x, at = self.fly(rest, judge)
        lost = mark(x + 40, 200.0, coasting=True)
        shown = rest.add(picture([(x, 200.0)]), np.eye(3), at + 1 / 30, [lost], judge)
        self.assertEqual(len(shown), 1)
        self.assertLess(abs(shown[0].x - x), 2.0)

    def test_it_ends_when_the_thing_is_gone_or_the_judge_disagrees(self):
        rest, judge = Resting(), Judge()
        x, at = self.fly(rest, judge)
        for i in range(1, 75):
            shown = rest.add(picture([]), np.eye(3), at + i / 30, [], judge)
            if i > 20:                                  # another spot may be put to the judge, but it is not shown
                self.assertTrue(all(q.trial for q in shown))
        self.assertEqual(shown, [])
        rest, judge = Resting(), Judge()
        x, at = self.fly(rest, judge)
        judge.told[7].belief = 0.2
        self.assertEqual(rest.add(picture([(x, 200.0)]), np.eye(3), at + 1 / 30, [], judge), [])

    def test_what_never_went_anywhere_or_has_no_name_is_not_kept(self):
        for name, went in (('Bird', False), ('', True)):
            rest, judge = Resting(), Judge()
            x, at = self.fly(rest, judge, name, went)
            for i in range(1, 25):
                self.assertEqual(rest.add(picture([(x, 200.0)]), np.eye(3), at + i / 30, [], judge), [])

    def test_a_place_that_has_a_mark_is_not_taken_for_it(self):
        """Its own picture is gone; the only thing that stands out there is its neighbour."""
        rest, judge = Resting(), Judge()
        x, at = self.fly(rest, judge)
        beside = mark(x + 16, 200.0, number=9)
        for i in range(1, 40):
            shown = rest.add(picture([(x + 16, 200.0)]), np.eye(3), at + i / 30, [beside], judge)
        self.assertEqual([s.id for s in shown], [9])

    def test_nothing_is_kept_over_a_cut(self):
        rest, judge = Resting(), Judge()
        x, at = self.fly(rest, judge)
        self.assertEqual(rest.add(picture([(x, 200.0)]), None, at + 1 / 30, [], judge), [])
        self.assertEqual(rest.kept, {})


if __name__ == '__main__':
    unittest.main()
