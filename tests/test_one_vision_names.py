"""Whole things and what they are called: the rules, with stand-ins for the two nets; the nets themselves where they run."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one_vision_names as names                # noqa: E402
import one_vision_things as things              # noqa: E402
from one_vision_doubt import Doubter, Marked    # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / 'one_vision_weights'
W, H, DT = 1280, 720, 1 / 30


def mark(number=1, x=400.0, y=300.0, size=20.0, vx=60.0, vy=0.0, unsure=False, **more):
    return Marked(id=number, x=x, y=y, size=size, vx=vx, vy=vy, sure=9.0, coasting=False, age=1.0, unsure=unsure, **more)


class ByColour:
    """Red is a deer, green a bird, everything else a wave."""
    names = ['Deer', 'Bird', '-wave']
    real = np.array([True, True, False])
    calls = 0

    def __call__(self, cut):
        self.calls += 1
        b, g, r = cut[92:132, 92:132].reshape(-1, 3).mean(0)
        k = 0 if r > g + 40 else 1 if g > r + 40 else 2
        p = np.full(3, 0.02)
        p[k] = 0.96
        v = np.zeros(8, np.float32)
        v[k] = 1.0
        return p, v


def scene(*spots):
    f = np.full((H, W, 3), 120, np.uint8)
    for x, y, size, colour in spots:
        cv2.circle(f, (int(x), int(y)), int(size), colour, -1)
    return f


RED, GREEN = (30, 30, 220), (30, 220, 30)


class Judging(unittest.TestCase):
    def judge(self, frame, tracks, pictures=60, followed=None, full=None):
        j = names.Judge(ByColour(), beside=False)
        for i in range(pictures):
            out = j.update(frame, i * DT, tracks, followed, full)
        return j, {s.id: s for s in out}

    def test_a_mark_gets_the_name_of_what_it_looks_like(self):
        _, out = self.judge(scene((400, 300, 20, RED), (800, 300, 20, GREEN)), [mark(1), mark(2, x=800.0)])
        self.assertEqual((out[1].name, out[2].name), ('Deer', 'Bird'))
        self.assertFalse(out[1].unsure or out[2].unsure)

    def test_what_looks_like_a_wave_is_not_shown_but_a_click_finds_it(self):
        j, out = self.judge(scene(), [mark(1)])
        self.assertEqual(out, {})
        self.assertEqual([s.id for s in j.rest], [1])

    def test_what_is_followed_stays_whatever_it_looks_like(self):
        _, out = self.judge(scene(), [mark(1)], followed=1)
        self.assertIn(1, out)
        self.assertTrue(out[1].unsure)

    def test_nothing_is_shown_before_it_was_looked_at(self):
        j = names.Judge(ByColour(), beside=False)
        self.assertEqual(j.update(scene((400, 300, 20, RED)), 0.0, [mark(1)]), [])

    def test_a_small_mark_needs_more_looks(self):
        f, small = scene((400, 300, 7, GREEN)), [mark(1, size=8.0)]
        when = None
        j = names.Judge(ByColour(), beside=False)
        for i in range(90):
            out = j.update(f, i * DT, small)
            if out and getattr(out[0], 'name', ''):
                when = j.told[1].n
                break
        self.assertIsNotNone(when)
        self.assertGreaterEqual(when, 6)

    def test_the_decision_is_told_of_all_marks_in_the_picture(self):
        asked = []

        def trust(marks, told, names, width, many):
            asked.append((len(marks), many))
            return np.full(len(marks), 5.0)
        j = names.Judge(ByColour(), beside=False)
        j.trust = trust
        tracks = [mark(i, x=60.0 + 30 * i) for i in range(1, 31)]
        for i in range(3):                              # it cannot have looked at all of them yet
            j.update(scene(), i * DT, tracks)
        self.assertLess(asked[-1][0], 30)
        self.assertEqual(asked[-1][1], 30)

    def test_a_standing_thing_stays_doubted(self):
        _, out = self.judge(scene((400, 300, 20, RED)), [mark(1, unsure=True, stands=True)])
        self.assertTrue(out[1].unsure)

    def test_few_looks_a_picture_however_many_marks(self):
        j = names.Judge(ByColour(), beside=False)
        many = [mark(i, x=30.0 + 12 * i) for i in range(1, 80)]
        for i in range(10):
            before = j.net.calls
            j.update(scene(), i * DT, many)
            self.assertLessEqual(j.net.calls - before, j.MOST)

    def test_a_larger_picture_is_cut_at_the_same_place(self):
        f = scene((400, 300, 20, RED))
        big = np.full((2 * H, 2 * W, 3), 120, np.uint8)
        cv2.circle(big, (800, 600), 40, GREEN, -1)              # another colour shows which of the two was looked at
        _, out = self.judge(f, [mark(1)], full=big)
        self.assertEqual(out[1].name, 'Bird')

    def test_the_same_look_speaks_for_and_another_against(self):
        a, b = np.zeros(8, np.float32), np.zeros(8, np.float32)
        a[0], b[:2] = 1.0, (0.85, 0.5)
        self.assertGreater(names.Judge.alike(a, a), 0.5)
        self.assertLess(names.Judge.alike(a, b), -1.0)
        self.assertEqual(names.Judge.alike(None, a), 0.0)

    def test_cut_out_at_every_edge(self):
        f = scene()
        for x, y, size in ((0, 0, 8), (W - 1, H - 1, 30), (W / 2, 0, 700), (-3, H + 3, 500)):
            self.assertEqual(names.cut_out(f, x, y, size).shape, (names.SIDE, names.SIDE, 3))


class Told:
    """A finder that always sees the same things: x, y, w, h, sure, group, kind of the whole picture."""

    def __init__(self, *rows):
        self.rows = rows

    def look(self, picture, corner=(0.0, 0.0), scale=(1.0, 1.0)):
        x1, y1 = corner[0] + things.SIDE * scale[0], corner[1] + things.SIDE * scale[1]
        return [r for r in self.rows if corner[0] < r[0] < x1 and corner[1] < r[1] < y1]


class Finding(unittest.TestCase):
    ANIMAL, BIRD, CAR = (things.GROUP.index(n) for n in ('Animal', 'Bird', 'Vehicle'))

    def find(self, rows, tracks, pictures=60, followed=None):
        t = things.Things(Told(*rows), beside=False)
        number = iter(range(100, 200))
        rng = np.random.default_rng(1)
        f = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), np.uint8), (0, 0), 2)
        for i in range(pictures):
            out = t.update(f, None if i == 0 else np.eye(3), i * DT, tracks, lambda: next(number), None, followed)
        return out

    def test_many_marks_on_one_animal_are_one(self):
        legs = [mark(1, 380.0, 280.0), mark(2, 430.0, 330.0), mark(3, 400.0, 350.0), mark(4, 900.0, 500.0)]
        out = self.find([(400.0, 300.0, 200.0, 180.0, 0.9, self.ANIMAL, 241)], legs)
        whole = [s for s in out if isinstance(s, things.Whole)]
        self.assertEqual(len(whole), 1)
        self.assertEqual(whole[0].name, 'Deer')
        self.assertEqual(set(whole[0].holds), {1, 2, 3})
        self.assertIn(4, [s.id for s in out])
        self.assertEqual(len(out), 2)

    def test_a_tower_takes_in_nothing(self):
        """The finder took a dam's tower for a vehicle, and it swallowed the car that was followed."""
        class Says:
            def __init__(self, yes, own=''): self.yes, self.own = yes, own
            def believes(self, number): return self.yes
            def name_of(self, number): return 'Boat' if number >= 100 else self.own
        rows = [(400.0, 300.0, 200.0, 180.0, 0.9, self.CAR, 6)]
        def held(judge):
            t = things.Things(Told(*rows), beside=False)
            f = scene((400, 300, 90, RED))
            for i in range(60):
                t.follow(f, None if i == 0 else np.eye(3), i * DT)
                out = t._among([mark(1, 380.0, 280.0)], i * DT, lambda: 100, 1, judge)
            return next((s.holds for s in out if isinstance(s, things.Whole)), None), [s.id for s in out]
        self.assertEqual(held(Says(True)), ((1,), [100]))
        self.assertEqual(held(Says(False)), ((), [1, 100]))
        self.assertEqual(held(Says(True, own='Person')), ((), [1, 100]))    # a person in a boat stays the person

    def seek(self, colour, sure=0.3, pictures=150):
        """A thing that stands, of which the finder is not sure, seen by both parts together."""
        t, j = things.Things(Told((400.0, 300.0, 60.0, 40.0, sure, self.CAR, 6)), beside=False), names.Judge(ByColour(), beside=False)
        number, f = iter(range(100, 200)), scene((400, 300, 28, colour))
        for i in range(pictures):
            t.follow(f, None if i == 0 else np.eye(3), i * DT)
            out = j.update(f, i * DT, t._among([], i * DT, lambda: next(number), None, j))
        return j, out

    def test_what_stands_is_found_when_the_judge_agrees(self):
        _, out = self.seek(RED)
        self.assertEqual([(s.id, s.name, s.still, s.unsure) for s in out], [(100, 'Deer', True, False)])

    def test_what_stands_and_looks_like_nothing_is_neither_shown_nor_clicked(self):
        j, out = self.seek((120, 120, 120))
        self.assertEqual((out, j.rest), ([], []))

    def test_a_large_thing_that_stands_keeps_its_name_beside_the_middle(self):
        class Fussy(ByColour):                                  # sees the deer only where it is just in the middle
            def __call__(self, cut):
                p, v = super().__call__(cut)
                b, g, r = cut[92:132, 20:60].reshape(-1, 3).mean(0)
                return (p, v) if (cut[92:132, 164:204].reshape(-1, 3).mean(0) - (b, g, r)).__abs__().max() < 5 else (np.array([0.02, 0.02, 0.96]), v)
        for net, want in ((ByColour(), True), (Fussy(), False)):
            j, f = names.Judge(net, beside=False), scene((400, 300, 30, RED))
            m = things.Whole(id=-1, x=400.0, y=300.0, size=60.0, vx=0.0, vy=0.0, sure=0.3, coasting=False, age=1.0, unsure=False, name='', box=(60.0, 60.0), sought=True, still=True)
            for i in range(120):
                j.update(f, i * DT, [m])
            self.assertEqual((len(j.told[-1].shaken), j.told[-1].real > 0.85), (6, True))
            self.assertEqual(j.finds(-1), want)

    def test_names_of_one_kind_count_together(self):
        j = names.Judge(ByColour(), beside=False)
        t = names.Told(4)
        j.net = type('Net', (), {'names': ['Car', 'Pickup', 'Truck', 'Bird'], 'real': np.ones(4, bool)})()
        t.p = np.array([0.3, 0.2, 0.2, 0.3])
        t.real = 0.8
        self.assertEqual(j._kind(t), 'Vehicle')
        t.p = np.array([0.7, 0.05, 0.05, 0.2])
        self.assertEqual(j._kind(t), 'Car')
        t.p = np.array([0.1, 0.1, 0.1, 0.7])
        self.assertEqual(j._kind(t), '')

    def test_the_search_leaves_known_places_alone(self):
        s = names.Scout()
        s.known = ((400.0, 300.0, 60.0),)
        s.told(410.0, 310.0, 150.0, 0.9)
        self.assertIsNone(s.best)
        s.told(900.0, 310.0, 150.0, 0.9)
        self.assertIsNotNone(s.best)

    def test_what_is_nothing_is_left_alone_for_a_while(self):
        found = (400.0, 300.0, 60.0, 40.0, 0.3, self.CAR, 6)
        t, j = things.Things(Told(found), beside=False), names.Judge(ByColour(), beside=False)
        asked, f = set(), scene((400, 300, 28, (120, 120, 120)))
        for i in range(210):
            t.follow(f, None if i == 0 else np.eye(3), i * DT)
            out = t._among([], i * DT, lambda: 100, None, j)
            asked |= {s.id for s in out}
            j.update(f, i * DT, out)
        self.assertEqual(asked, {-1})

    def test_a_standing_bird_is_not_looked_for(self):
        self.assertEqual(self.seek(GREEN)[1], [])

    def sit(self, rows, colour, tracks=(), pictures=150):
        t, j = things.Things(Told(*rows), beside=False), names.Judge(ByColour(), beside=False)
        number, f = iter(range(100, 200)), scene(*((r[0], r[1], 0.45 * max(r[2:4]), colour) for r in rows))
        for i in range(pictures):
            t.follow(f, None if i == 0 else np.eye(3), i * DT)
            out = j.update(f, i * DT, t._among(list(tracks), i * DT, lambda: next(number), None, j))
        return t, j, f, out

    def test_a_bird_that_the_finder_sees_is_marked_though_it_sits(self):
        goose = 400.0, 300.0, 60.0, 50.0, 0.5, self.BIRD, 57
        t, j, f, out = self.sit([goose], GREEN)
        self.assertEqual([(s.id, s.name, s.still, s.unsure) for s in out], [(100, 'Bird', True, False)])
        t.eyes.rows = ()                                                # it is gone; the place looks the same
        for i in range(150, 190):
            t.follow(f, np.eye(3), i * DT)
            out = j.update(f, i * DT, t._among([], i * DT, lambda: 500, None, j))
        self.assertEqual(out, [])

    def test_a_wave_that_the_finder_takes_for_a_bird_is_not(self):
        self.assertEqual(self.sit([(400.0, 300.0, 60.0, 50.0, 0.5, self.BIRD, 57)], (120, 120, 120))[3], [])
        for least in ((400.0, 300.0, 60.0, 50.0, 0.35, self.BIRD, 57), (400.0, 300.0, 22.0, 16.0, 0.5, self.BIRD, 57)):     # too unsure, too small
            self.assertEqual(self.sit([least], GREEN)[3], [])

    def test_two_birds_side_by_side_get_two_marks(self):
        rows = [(400.0, 300.0, 90.0, 60.0, 0.6, self.BIRD, 57), (440.0, 345.0, 50.0, 40.0, 0.5, self.BIRD, 57)]
        self.assertEqual(len(self.sit(rows, GREEN)[3]), 2)

    def test_an_animal_that_stands_still_is_marked(self):
        out = self.find([(400.0, 300.0, 200.0, 180.0, 0.9, self.ANIMAL, 241)], [])
        self.assertEqual([s.still for s in out], [True])

    def test_a_parked_car_is_not(self):
        self.assertEqual(self.find([(400.0, 300.0, 80.0, 40.0, 0.9, self.CAR, 6)], []), [])

    def test_a_large_bird_from_above_is_an_animal(self):
        out = self.find([(400.0, 300.0, 300.0, 200.0, 0.9, self.BIRD, 57)], [mark(1)])
        self.assertEqual([s.name for s in out], ['Animal'])

    def test_a_whitecap_does_not_fly(self):
        slow = self.find([(400.0, 300.0, 24.0, 12.0, 0.9, self.BIRD, 57)], [mark(1, vx=5.0)])
        fast = self.find([(400.0, 300.0, 24.0, 12.0, 0.9, self.BIRD, 57)], [mark(1, vx=300.0)])
        self.assertEqual([getattr(s, 'name', '') for s in slow], [''])
        self.assertEqual([getattr(s, 'name', '') for s in fast], ['Bird'])

    def test_a_cut_forgets_all(self):
        t = things.Things(Told((400.0, 300.0, 200.0, 180.0, 0.9, self.ANIMAL, 241)), beside=False)
        f = scene()
        for i in range(30):
            t.update(f, np.eye(3), i * DT, [], lambda: 100)
        self.assertTrue(t.things)
        t.update(f, None, 1.0, [], lambda: 100)
        self.assertLessEqual(max((q.looks for q in t.things), default=0), 1)


class Standing(unittest.TestCase):
    def test_no_fit_is_no_answer(self):
        # OpenCV fails instead of saying that nothing fits.  That must not cost a picture.
        rng = np.random.default_rng(1)
        old = cv2.GaussianBlur(rng.integers(0, 255, (540, 960), np.uint8), (0, 0), 2)
        old = cv2.normalize(old, None, 0, 255, cv2.NORM_MINMAX)
        now = np.where(np.arange(960)[None] < 480, old, np.roll(old, 4, 1))
        args = old, now, [np.eye(3)], (1080, 1920), [(None, (400.0, 300.0), (400.0, 300.0))]
        self.assertIsNotNone(Doubter()._compare(*args))
        with mock.patch('one_vision_doubt.cv2.findFundamentalMat', side_effect=cv2.error('!model.empty()')):
            self.assertIsNone(Doubter()._compare(*args))


@unittest.skipUnless(sys.platform == 'darwin' and (FOLDER / names.PACKAGE).exists() and (FOLDER / things.PACKAGE).exists(), 'needs the packages and Core ML')
class Nets(unittest.TestCase):
    def test_both_load_and_answer(self):
        look, eyes = names.Look(FOLDER), things.Eyes(FOLDER)
        p, v = look(names.cut_out(scene(), 400, 300, 40))
        self.assertAlmostEqual(float(p.sum()), 1.0, 3)
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, 3)
        self.assertLess(float(p[look.real].sum()), 0.6)                 # plain grey is no thing
        sure = [r[4] for r in eyes.look(np.full((640, 640, 3), 120, np.uint8))]
        self.assertLess(max(sure, default=0.0), things.Things.SHOWN)


if __name__ == '__main__':
    unittest.main()
