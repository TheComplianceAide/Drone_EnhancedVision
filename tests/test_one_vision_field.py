"""In the field a part may fail; the picture, the marks and what is followed must not go with it."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault('DRONE_VISION_NO_RELAUNCH', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one_vision_hidden as hidden                      # noqa: E402
import one_vision_names as names                        # noqa: E402
import one_vision_run as run                            # noqa: E402
import one_vision_things as things                      # noqa: E402
import one_vision_trust as trust                        # noqa: E402
from one_vision_doubt import Marked                     # noqa: E402
from one_vision_engine import OneVision                 # noqa: E402
from one_vision_tracks import Seen                      # noqa: E402

DT = 1 / 30
VEHICLE = things.GROUP.index('Vehicle')


def pictures(count=14, dark=1.0):
    rng = np.random.default_rng(4)
    wide = np.kron(rng.integers(40, 200, (60, 90, 3), np.uint8), np.ones((8, 8, 1), np.uint8))
    out = []
    for i in range(count):
        f = wide[20 + i:20 + i + 288, 30 + 2 * i:30 + 2 * i + 512].copy()
        f[100:112, 60 + 6 * i:80 + 6 * i] = (20, 20, 250)
        out.append((f * dark).astype(np.uint8))
    return out


class Eyes:
    def __init__(self, rows=(), fails=False):
        self.rows, self.fails, self.calls = list(rows), fails, 0

    def look(self, picture, corner=(0.0, 0.0), scale=(1.0, 1.0)):
        self.calls += 1
        if self.fails:
            raise RuntimeError('Core ML said no')
        return self.rows


class Words:
    names, real = ['Car', 'Bird', '-wave'], np.array([True, True, False])

    def __init__(self, fails=False, says=0):
        self.fails, self.says, self.calls = fails, says, 0

    def __call__(self, cut):
        self.calls += 1
        if self.fails:
            raise RuntimeError('Core ML said no')
        p = np.full(3, 0.02)
        p[self.says] = 0.96
        return p, np.eye(8, dtype=np.float32)[self.says]


def mark(number=1, x=300.0, y=150.0, size=20.0, vx=60.0, **more):
    return Marked(**{**dict(id=number, x=x, y=y, size=size, vx=vx, vy=0.0, sure=9.0, coasting=False, age=1.0, unsure=False), **more})


class Going(unittest.TestCase):
    def engine(self, look='natural', eyes=None, words=None):
        e = OneVision(device='cpu', look=look, try_coreml=False)
        self.addCleanup(e.close)
        e.things = things.Things(eyes or Eyes(), beside=True)
        e.judge = names.Judge(words or Words(), beside=True)
        return e

    def run_it(self, e, frames=None):
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            seen = []
            for i, f in enumerate(frames or pictures()):
                seen.append(e.process(f, i * DT))
                for part in (e.things, e.judge):        # let the threads catch up: a failure is to be met here
                    if part is not None and part.asked is not None and hasattr(part.asked[0], 'exception'):
                        part.asked[0].exception()
        return seen, said.getvalue()

    def test_every_look_works_with_the_finder_and_the_naming_net(self):
        for look in ('natural', 'clear', 'night'):
            with self.subTest(look):
                e = self.engine(look, Eyes([(300.0, 150.0, 60.0, 30.0, 0.9, VEHICLE, 0)]))
                seen, _ = self.run_it(e, pictures(8, 0.3 if look == 'night' else 1.0))
                self.assertEqual([v.image.shape for v in seen], [(288, 512, 3)] * 8)
                self.assertEqual(e.troubles, {})

    def test_a_finder_that_fails_is_left_out_and_said_once(self):
        eyes = Eyes(fails=True)
        e = self.engine(eyes=eyes)
        seen, said = self.run_it(e)
        self.assertEqual(len(seen), 14)
        self.assertIsNone(e.things)
        self.assertEqual((eyes.calls, said.count('stopped')), (1, 1))
        self.assertEqual(seen[-1].settings['beside']['finder'], 'stopped')
        self.assertIn('finder', e.warning)

    def test_without_the_naming_net_the_tracker_is_strict_again(self):
        e = self.engine(words=Words(fails=True))
        e.tracker.USUAL = names.Judge.FAINT
        seen, said = self.run_it(e)
        self.assertEqual(len(seen), 14)
        self.assertIsNone(e.judge)
        self.assertEqual(e.tracker.USUAL, type(e.tracker).USUAL)
        self.assertIsNone(e.hidden.alike)
        self.assertEqual(said.count('stopped'), 1)

    def test_an_error_in_the_guess_costs_no_picture(self):
        e = self.engine()

        def fails(*_, **__):
            raise TypeError('no line')
        e.hidden.update = fails
        seen, said = self.run_it(e)
        self.assertEqual(len(seen), 14)
        self.assertEqual(e.troubles['the guess of what is hidden'][0], 1)       # the part was made anew and works

    def test_what_the_finder_loses_is_followed_as_the_mark_it_was(self):
        e = self.engine()
        e.target = 'track', 5
        whole = things.Whole(**{**mark(10, size=80.0).__dict__, 'name': 'Car', 'box': (80.0, 40.0), 'holds': (4, 5)})
        inside = [mark(4, size=9.0), mark(5, size=30.0)]
        answers = [[whole], [whole], inside]
        e.things._among = lambda *a, **k: answers.pop(0)
        f = pictures(1)[0]
        for i, want in enumerate((10, 10, 5)):
            e._named([], f, f, np.eye(3), i * DT)
            self.assertEqual(e.target, ('track', want))


    def test_what_was_learned_while_it_was_covered_is_not_its_look(self):
        e, f = self.engine(), pictures(1)[0]
        car, tree = f[100:115, 60:75, 0].copy(), f[200:215, 60:75, 0].copy()
        e.held, e.where, e.at, e.sure, e.moved, e.stamp = (2.0, 0.0, 0.0, 12.0), (67.0, 107.0), 2.0, 2.0, 2.0, 2.1
        e.face, e.faces = tree, [(1.0, car), (1.9, tree)]
        e._by_its_look(f, 2.1)
        self.assertIs(e.face, car)
        self.assertEqual(e.faces, [])


class Pieces(unittest.TestCase):
    def test_a_large_net_kept_in_pieces_is_put_together_again(self):
        with tempfile.TemporaryDirectory() as d:
            package = Path(d) / 'net.mlpackage'
            whole = package / 'Data' / 'com.apple.CoreML' / 'weights' / 'weight.bin'
            (Path(d) / 'net.pieces').mkdir()
            data = np.random.default_rng(0).bytes(1000)
            for n, a in enumerate((0, 600)):
                (Path(d) / 'net.pieces' / ('weight.bin.%d' % n)).write_bytes(data[a:a + 600])
            run.joined(package)
            self.assertEqual(whole.read_bytes(), data)
            whole.write_bytes(data[:500])               # stopped half way, by an older version
            run.joined(package)
            self.assertEqual(whole.read_bytes(), data)
            self.assertEqual([p.name for p in whole.parent.iterdir()], ['weight.bin'])


class Parts(unittest.TestCase):
    def test_a_car_that_comes_back_for_a_moment_and_is_missed_again(self):
        for gap in (1.6, 1.9, 2.15, 2.4):
            for seen in (1, 2, 3, 5):                   # pictures in which it shows between the trees
                h = hidden.HiddenCar()
                h.follow(1)
                for i in range(int((3.0 + gap) / DT) + seen + 10):
                    t = i * DT
                    back = i - int((3.0 + gap) / DT)
                    car = [Seen(1, 200.0 + 40 * t, 300.0, 40.0, 0.0, 20.0, 9.0, False, t + 0.1, ())] if t < 3.0 or 0 <= back < seen else []
                    g = h.update(t, car, np.eye(3), (720, 1280))
                self.assertNotEqual(g.state, 'seen')

    def test_a_recording_that_begins_at_nought_counts_its_time(self):
        rates = []
        for start in (0.0, 5.0):
            h = hidden.HiddenCar()
            h.update(start, [], np.eye(3), (720, 1280))
            h.born = h.came = 3
            rates.append(h._rates(start + 100.0))
        self.assertEqual(rates[0], rates[1])
        self.assertAlmostEqual(rates[0][0], 4 / 108)

    def test_what_was_on_the_ground_is_forgotten_when_the_camera_is_lost(self):
        h = hidden.HiddenCar()
        h.follow(1)
        for i in range(60):
            h.update(i * DT, [Seen(1, 200.0 + 2 * i, 300.0, 60.0, 0.0, 20.0, 9.0, False, i * DT + 0.1, ())] if i < 40 else [], np.eye(3), (720, 1280))
        self.assertIsNotNone(h.lost)
        self.assertEqual(h.update(60 * DT, [], None, (720, 1280)).state, 'unknown')
        self.assertEqual((len(h.drive), h.last), (0, {}))

    def test_a_faint_guess_of_the_finder_does_not_end_a_resting_mark(self):
        from test_one_vision_rest import Judge, RestingTests
        from one_vision_rest import Resting
        rest, judge = Resting(), Judge()
        x, at = RestingTests.fly(self, rest, judge)
        from test_one_vision_rest import picture
        for i in range(1, 20):
            shown = rest.add(picture([(x, 200.0)]), np.eye(3), at + i * DT, [mark(-3, x, 200.0, 20.0, 0.0)], judge)
            self.assertIn(7, [s.id for s in shown])

    def test_a_followed_mark_inside_a_whole_thing_without_a_naming_net(self):
        t = things.Things(Eyes([(300.0, 150.0, 90.0, 50.0, 0.9, VEHICLE, 0)]), beside=False)
        number = iter(range(100, 200)).__next__
        frame = np.full((720, 1280, 3), 120, np.uint8)
        out = []
        for i in range(40):
            tracks = [mark(1, 290.0 + 2 * i, 150.0), mark(2, 310.0 + 2 * i, 150.0)]
            t.eyes.rows = [(300.0 + 2 * i, 150.0, 90.0, 50.0, 0.9, VEHICLE, 0)]
            out = t.update(frame, np.eye(3), i * DT, tracks, number, None, 1)
        self.assertEqual([s.holds for s in out if getattr(s, 'holds', ())], [(1, 2)])

    def test_the_search_goes_with_the_camera(self):
        s = names.Scout()
        s.best, s.more, s.found, s.left, s.again = (0.7, 100.0, 200.0, 150.0), [(120.0, 200.0, 150.0)], [(50.0, 60.0, 90.0)], 1, False
        by = np.array([[1.0, 0, -30.0], [0, 1.0, 10.0], [0, 0, 1.0]])
        s.carry(by, 1920, 1080)
        self.assertEqual((s.best, s.more, s.found), ((0.7, 70.0, 210.0, 150.0), [(90.0, 210.0, 150.0)], [(20.0, 70.0, 90.0)]))
        for _ in range(3):
            s.carry(by, 1920, 1080)
        self.assertEqual((s.best, s.more), (None, []))  # out of the picture
        s.carry(None, 1920, 1080)
        self.assertEqual(s.found, [])

    def test_a_look_of_the_search_is_told_where_the_place_is_by_now(self):
        j = names.Judge(Words(), beside=False)
        at = []
        j.scout.told = lambda *a: at.append(a)
        frame, by = np.full((720, 1280, 3), 120, np.uint8), np.array([[1.0, 0, 8.0], [0, 1.0, 0], [0, 0, 1.0]])
        j.update(frame, 0.0, [])
        (x, y, side), _ = j.asked[0][0][0]
        j.update(frame, DT, [], motion=by)
        self.assertEqual(at[0][:3], (x + 8.0, y, side))

    def test_a_damaged_file_of_the_decision_is_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(trust.ready(d))
            for content in (b'', b'PK\x03\x04 cut off'):
                (Path(d) / trust.FILE).write_bytes(content)
                self.assertIsNone(trust.ready(d))


if __name__ == '__main__':
    unittest.main()
