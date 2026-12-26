"""One Vision: what must hold whatever the nets have learned.

The nets here have random weights.  Every promise that the operator relies on
(no invented brightness, no feedback into detection, honest failures) has to
come from the arithmetic around them.
"""
import io
import math
import sys
import shutil
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fable_view_gpu as G                                      # noqa: E402
import one_vision_air as air                                    # noqa: E402
import one_vision_app as app                                    # noqa: E402
import one_vision_coreml as coreml                              # noqa: E402
import one_vision_run as run                                    # noqa: E402
import one_vision_watch as watch                                # noqa: E402
import one_vision_zoom as zoom                                  # noqa: E402
from clear_air_ops import best_ops                              # noqa: E402
from one_vision_align import Camera, Fitter, History, scaled            # noqa: E402
from one_vision_ops import Plain                                # noqa: E402
import one_vision_ops as kernels                                # noqa: E402
import one_vision_engine                                        # noqa: E402
from one_vision_engine import OneVision                         # noqa: E402
from one_vision_night import NightMemory                        # noqa: E402
from one_vision_run import Net                                  # noqa: E402
from one_vision_tracks import Marks, Seen, Tracker, peaks               # noqa: E402

CPU = torch.device('cpu')


def texture(h, w, seed=1):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    for cells, k in ((6, 30), (20, 22), (70, 14)):
        out += k * cv2.resize(rng.normal(0, 1, (cells, cells * w // h + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(out + 120, 5, 250)


def picture(h=384, w=640, seed=1):
    base = texture(h, w, seed)
    return np.clip(np.dstack([base * 0.9, base, base * 1.05]), 0, 255).astype(np.uint8)


class Folder:
    """Random weights on disk, made once."""
    path = None

    @classmethod
    def get(cls):
        if cls.path is None:
            cls.keep = tempfile.TemporaryDirectory()
            cls.path = Path(cls.keep.name)
            torch.manual_seed(0)
            eyes = air.AirNet()
            for layer in (eyes.maps, eyes.globals):                     # they start at nothing
                torch.nn.init.normal_(layer.weight, 0, 0.02)
            for name, net in (('air', eyes), ('watch', watch.WatchNet()), ('zoom', zoom.ZoomNet())):
                torch.save({'net': net.state_dict()}, cls.path / f'{name}.pt')
        return cls.path


class SmallExamples(unittest.TestCase):
    """The engine times every net once at its real size; that is slow without a GPU."""

    def setUp(self):
        for name, value in (('FRAME', (64, 96)), ('SMALLER', (32, 64)), ('WINDOW', 32), ('NARROW', 32)):
            p = mock.patch.object(coreml, name, value)
            p.start()
            self.addCleanup(p.stop)

    def engine(self, **options):
        e = OneVision('cpu', folder=Folder.get(), **options)
        self.addCleanup(e.close)
        return e


class Arithmetic(unittest.TestCase):
    def test_the_average_stays_between_the_frames(self):
        torch.manual_seed(1)
        luma, share = torch.rand(2, 5, 64, 96), 6 * torch.randn(2, 20, 16, 24)
        out = watch.blend(luma, share)
        self.assertTrue((out <= luma.amax(1, keepdim=True) + 1e-5).all() and (out >= luma.amin(1, keepdim=True) - 1e-5).all())
        flat = torch.full((1, 5, 64, 96), 0.37)
        self.assertLess(float((watch.blend(flat, share[:1]) - 0.37).abs().max()), 1e-5)

    def test_the_zoom_invents_no_brightness(self):
        torch.manual_seed(2)
        stack, share, taps = torch.rand(1, 8, 64, 64), 5 * torch.randn(1, 32, 32, 32), 3 * torch.randn(1, 8 * zoom.TAPS, 32, 32)
        flat = zoom.merge(stack, share)
        self.assertTrue((flat <= stack.amax(1, keepdim=True) + 1e-5).all() and (flat >= stack.amin(1, keepdim=True) - 1e-5).all())
        out = zoom.filtered(flat, taps, stack[:, :1])
        around = torch.nn.functional.unfold(torch.nn.functional.pad(flat, (2,) * 4, mode='replicate'), 5).view(1, 25, 64, 64)
        low, high = around.amin(1, keepdim=True), around.amax(1, keepdim=True)
        room = zoom.ROOM * (high - low) + 1e-5
        self.assertTrue((out <= high + room).all() and (out >= low - room).all())
        # Even ground stays exactly as it is, whatever the net answers.
        even = zoom.make(torch.full((1, 8, 64, 64), 0.6), share, taps)
        self.assertLess(float((even - 0.6).abs().max()), 1e-5)

    def test_an_untrained_zoom_filter_changes_nothing(self):
        net = zoom.ZoomNet().eval()
        stack = torch.rand(1, 8, 32, 32)
        with torch.no_grad():
            share, taps = net(stack, torch.zeros(1, 32, 16, 16))
            self.assertLess(float((zoom.make(stack, share, taps) - zoom.merge(stack, share)).abs().max()), 1e-6)

    def test_packed_outside_or_inside_is_the_same(self):
        """Core ML gets the packed input; PyTorch gets the frames."""
        for name, x in (('watch', (torch.rand(1, 5, 64, 96), torch.rand(1, 6, 32, 48))), ('zoom', (torch.rand(1, 8, 64, 64), torch.rand(1, 32, 32, 32)))):
            module = coreml.parts(None, (name,))[name][0]
            with torch.no_grad():
                for a, b in zip(module(*x), module.decide(*coreml.packed(module, x))):
                    self.assertTrue(torch.equal(a, b))

    def test_sizes_of_the_answers(self):
        for name, (net, x, _, results) in coreml.parts().items():
            if name.startswith(('watch', 'dark')):      # the movement net, and the one for the dark
                x = torch.rand(1, 5, 64, 96), torch.rand(1, 6, 32, 48)
            if name.startswith('zoom2'):                # in tests/test_one_vision_sheet.py
                continue
            if name.startswith('zoom'):
                x = torch.rand(1, 8, 64, 64), torch.rand(1, 32, 32, 32)
            with torch.no_grad():
                out = net(*x)
            self.assertEqual(len(out), len(results))
            want = {'air': [(1, 2, 68, 120), (1, 5, 1, 1)], 'watch': [(1, 6, 16, 24), (1, 20, 16, 24)],
                    'zoom': [(1, 32, 32, 32), (1, 200, 32, 32)]}[name.split('_')[0].replace('dark', 'watch')]
            self.assertEqual([tuple(o.shape) for o in out], want)


class Alignment(unittest.TestCase):
    def shifted(self, E, h=360, w=640):
        now = torch.from_numpy(texture(h, w)).float()[None, None]
        grid, _ = G.GridCache(CPU).grid(np.linalg.inv(E), (h, w), (h, w))
        return now, G.sample(now, grid, 'bicubic')          # shows at E x what the present one shows at x

    @staticmethod
    def error(A, B, h=360, w=640):
        p = np.stack(np.meshgrid(np.linspace(30, w - 30, 5), np.linspace(30, h - 30, 4)), -1).reshape(-1, 2)
        q = np.c_[p, np.ones(len(p))].T
        a, b = A @ q, B @ q
        return float(np.sqrt((((a[:2] / a[2]) - (b[:2] / b[2])) ** 2).sum(0).mean()))

    def test_a_known_move_is_found(self):
        for E in (np.array([[1, 0, 1.3], [0, 1, -0.8], [0, 0, 1.0]]), np.array([[1.002, .001, .6], [-.001, .999, -.5], [2e-6, -1e-6, 1]])):
            now, old = self.shifted(E)
            pool = lambda v, _: kernels.coarse(v)
            (back,), _ = Fitter(Plain(CPU)).fit(pool(now, 4), [pool(old, 4)], [np.eye(3)])
            self.assertGreater(self.error(np.eye(3), E), 0.4)
            self.assertLess(self.error(scaled(back, 0.25), E), 0.12)

    def test_grain_alone_is_no_camera_motion(self):
        rng, camera = np.random.default_rng(3), Camera()
        for i in range(12):
            r = camera.update(np.clip(rng.normal(90, 1.5, (540, 960)), 0, 255).astype(np.uint8))
            self.assertFalse(r.ok and r.shift_px > 12.0, (i, r.model, r.shift_px))

    def test_faint_ground_moving_fast_stays_followed(self):
        rng, camera = np.random.default_rng(4), Camera()
        ground = 90.0 + 0.012 * (cv2.GaussianBlur(rng.normal(0, 1, (560, 1300)), (0, 0), 3.0) * 600.0)
        right = 0
        for i in range(12):
            r = camera.update(np.clip(ground[:540, 20 * i:960 + 20 * i] + rng.normal(0, 0.4, (540, 960)), 0, 255).astype(np.uint8))
            right += r.ok and abs(abs(r.H[0, 2]) - 20.0) < 4.0
        self.assertGreaterEqual(right, 9)

    def test_an_exposure_change_is_told_from_a_move(self):
        # Exactly on a whole pixel, and off it.
        for E in (np.eye(3), np.array([[1, 0, 0.7], [0, 1, 0.4], [0, 0, 1.0]])):
            self.exposure(E)

    def exposure(self, E):
        now, old = self.shifted(E)
        pool = lambda v, _: kernels.coarse(v)
        (back,), ((gain, more),) = Fitter(Plain(CPU)).fit(pool(now, 4), [pool(old * 0.9 + 6.0, 4)], [np.eye(3)])
        self.assertLess(self.error(scaled(back, 0.25), E), 0.12)
        self.assertAlmostEqual(gain, 0.9, delta=0.01)
        self.assertAlmostEqual(more, 6.0, delta=1.5)

    def test_a_fit_never_ends_worse_than_it_began(self):
        ops = Plain(CPU)
        cost = lambda a, b, back, light: float(ops.fit_round(ops.fit_start(a), b, [back], [light], None)[0][0, 11])
        now = kernels.coarse(torch.from_numpy(texture(360, 640)).float()[None, None])
        for seed in range(3, 9):                    # pictures of somewhere else: nothing to be found
            other = kernels.coarse(torch.from_numpy(texture(360, 640, seed=seed)).float()[None, None])
            (back,), (light,) = Fitter(ops).fit(now, [other], [np.eye(3)])
            self.assertLessEqual(cost(now, other, back, light), cost(now, other, np.eye(3), (1.0, 0.0)) + 1e-6)

    def test_the_past_is_dropped_when_the_camera_is_lost(self):
        h = History(Plain(CPU))
        y, c = torch.zeros(1, 1, 64, 96), torch.zeros(1, 2, 32, 48)
        for i in range(30):
            h.add(None, y, c, i / 30.0, np.eye(3) if i else None)
        self.assertEqual([round(30 * (h.past[0].stamp - p.stamp)) for p in h.pick(watch.LAGS)], list(watch.LAGS))
        self.assertLessEqual(len(h.past), 19)
        h.add(None, y, c, 1.0, None)
        self.assertEqual(len(h.past), 1)

    def test_three_neighbours_are_averaged_once_where_the_ground_lies(self):
        """The camera slides, the exposure changes, every picture has grain of its own: what is laid down is the ground, with less grain."""
        torch.manual_seed(3)
        h, ground, step = History(Plain(CPU)), 0.3 + 0.2 * torch.rand(1, 1, 24, 40), np.array([[1, 0, 2.0], [0, 1, 0.0], [0, 0, 1]])
        ground = torch.nn.functional.interpolate(ground, scale_factor=8, mode='bicubic', align_corners=False)
        clean = lambda i, bright: bright * ground[..., 64:128, 64 - 2 * i:192 - 2 * i]
        for i, bright in enumerate((1.0, 1.0, 1.2, 1.1, 1.0)):
            h.add(None, clean(i, bright) + 0.02 * torch.randn(1, 1, 64, 128), torch.zeros(1, 2, 32, 64), i / 30.0, step if i else None)
            for p, light in zip(h.past, (1.0, 1.0, 1.2, 1.1, 1.0)[i::-1]):
                p.light = light / bright, 0.0
            h.three()
        self.assertIsNone(h.past[0].three)                              # nobody has seen what comes after it
        p = h.past[2]                                                   # the bright one, with its neighbours
        off = lambda v: float((v.float() - clean(2, 1.2))[..., 8:-8, 8:-8].std())
        self.assertLess(off(p.three[0]), 0.75 * off(p.y))
        self.assertLess(abs(float((p.three[0].float() - clean(2, 1.2))[..., 8:-8, 8:-8].mean())), 0.002)
        chosen = h.pick((0, 1, 2))
        ys, _ = h.lay(chosen, 2)
        now = lambda k: float((ys[k:k + 1] - clean(4, 1.0))[..., 8:-8, 16:-16].std())
        self.assertLess(now(2), 0.8 * now(1))

    def test_moves_add_up(self):
        h = History(Plain(CPU))
        y, c = torch.zeros(1, 1, 64, 96), torch.zeros(1, 2, 32, 48)
        step = np.array([[1, 0, 2.0], [0, 1, 1.0], [0, 0, 1]])
        for i in range(5):
            h.add(None, y, c, i / 30.0, step if i else None)
        np.testing.assert_allclose(h.past[4].back @ [10, 10, 1], [2, 6, 1], atol=1e-9)


def cues(things, h=270, w=480):
    out = np.zeros((6, h // 4 * 1, w // 4 * 1), np.float32)
    for x, y, vx, vy, s, p in things:
        cx, cy = (x + 0.5) / 4 - 0.5, (y + 0.5) / 4 - 0.5
        ix, iy = int(round(cx)), int(round(cy))
        if 0 <= ix < out.shape[2] and 0 <= iy < out.shape[1]:
            out[:, iy, ix] = p, cx - ix, cy - iy, vx, vy, math.log(s / 8)
    return out


class Tracking(unittest.TestCase):
    SHAPE = 270, 480

    def test_a_mover_is_confirmed_once_and_kept(self):
        t, rng = Tracker(), np.random.default_rng(0)
        seen = []
        for i in range(40):
            thing = (60 + 2.0 * i + rng.normal(0, .3), 80 + 0.5 * i + rng.normal(0, .3), 2.0, 0.5, 10, 0.8)
            seen.append(t.update(cues([thing]), np.eye(3), i / 30.0, self.SHAPE))
        first = next(i for i, s in enumerate(seen) if s)
        self.assertLessEqual(first, 8)
        self.assertEqual({s.id for r in seen for s in r}, {1})
        last = seen[-1][0]
        self.assertLess(math.hypot(last.x - 138, last.y - 99.5), 1.5)
        self.assertAlmostEqual(last.vx, 60, delta=12)

    def test_something_that_trembles_on_the_spot_is_not_reported(self):
        for seed in range(20):
            t, rng = Tracker(), np.random.default_rng(seed)
            for i in range(90):
                way = rng.uniform(0, 6.3)
                thing = (100 + rng.normal(0, 1), 90 + rng.normal(0, 1), 1.5 * math.cos(way), 1.5 * math.sin(way), 10, 0.6)
                self.assertEqual(t.update(cues([thing]), np.eye(3), i / 30.0, self.SHAPE), [])

    def test_a_late_frame_does_not_slow_a_coasting_track(self):
        t = Tracker()
        for i in range(30):
            t.update(cues([(60 + 2 * i, 80, 2, 0, 10, 0.8)]), np.eye(3), i / 30.0, self.SHAPE)
        r = t.update(cues([]), np.eye(3), 33 / 30.0, self.SHAPE)
        self.assertAlmostEqual(r[0].vx, 60, delta=6)

    def test_a_picture_without_cues_only_moves_things_on(self):
        t = Tracker()
        for i in range(60):
            r = t.update(cues([(60 + 2 * i, 80, 2, 0, 10, 0.8)]) if i % 2 == 0 else None, np.eye(3), i / 30.0, self.SHAPE)
            if i > 30:
                self.assertEqual([q.id for q in r], [1])
                self.assertFalse(r[0].coasting)
                self.assertAlmostEqual(r[0].x, 60 + 2 * i, delta=1.0)
                self.assertAlmostEqual(r[0].vx, 60, delta=6)
        r = t.update(cues([]), np.eye(3), 2.0, self.SHAPE)
        self.assertTrue(r[0].coasting)
        self.assertTrue(t.update(None, np.eye(3), 2.0 + 1 / 30, self.SHAPE)[0].coasting)

    def test_single_flashes_are_not_reported(self):
        t, rng = Tracker(), np.random.default_rng(2)
        for i in range(90):
            things = [(rng.uniform(20, 460), rng.uniform(20, 250), 2, 0, 8, 0.7) for _ in range(3)]
            self.assertEqual(t.update(cues(things), np.eye(3), i / 30.0, self.SHAPE), [])

    def test_the_camera_may_move(self):
        t, M = Tracker(), np.array([[1, 0, -5.0], [0, 1, 2.0], [0, 0, 1]])
        x, y = np.array([400.0, 60.0]), None
        for i in range(30):
            y = t.update(cues([(x[0], x[1], 1.0, 0.0, 10, 0.8)]), M, i / 30.0, self.SHAPE)
            x = x + [1.0 - 5.0, 2.0]
        self.assertEqual(len(y), 1)
        self.assertAlmostEqual(y[0].vx, 30, delta=8)        # over the ground, not over the screen

    def test_what_is_not_seen_now_loses_its_mark_but_not_its_number(self):
        t, marked = Tracker(), Marks()
        at = lambda i: cues([(60 + 2 * i, 80, 2, 0, 10, 0.9)])
        for i in range(30):
            r = t.update(at(i), np.eye(3), i / 30.0, self.SHAPE)
        self.assertEqual([q.id for q in marked(r)], [1])
        for i in range(30, 45):                     # half a second without a cue
            r = t.update(cues([]), np.eye(3), i / 30.0, self.SHAPE)
            self.assertEqual([q.id for q in r], [1])
            self.assertEqual([q.id for q in marked(r)], [1] if i < 36 else [])
            self.assertEqual([q.id for q in Marks()(r, 1)], [1])    # followed: its mark stays
        r = t.update(at(45), np.eye(3), 1.5, self.SHAPE)
        self.assertEqual([q.id for q in marked(r)], [1])
        self.assertEqual(len(marked(t.update(None, np.eye(3), 1.9, self.SHAPE))), 1)       # a picture nobody looked at is no miss

    def test_the_parts_of_one_body_are_one_mark(self):
        see = lambda number, x, y, size: Seen(number, x, y, size, 0.0, 0.0, 9.0, False, 1.0)
        head, body, shoe, other = see(1, 100, 100, 20), see(2, 102, 120, 30), see(3, 106, 150, 14), see(4, 140, 118, 24)
        marks, ids = Marks(), lambda r: [t.id for t in r]
        self.assertEqual(ids(marks([head, body, shoe, other])), [2, 4])     # the shoe belongs to the largest too, the one beside does not
        self.assertEqual(ids(marks([head, body, shoe, other], 1)), [1, 3, 4])   # what is followed leads; the shoe is too far from a head to be told
        marks.reset()
        # Who led goes on leading while the sizes tremble, and who was hidden stays so until it is clearly apart.
        self.assertEqual(ids(marks([see(1, 100, 100, 24), see(2, 100, 120, 25)])), [2])
        self.assertEqual(ids(marks([see(1, 100, 100, 26), see(2, 100, 120, 25)])), [2])
        self.assertEqual(ids(marks([see(1, 100, 100, 26), see(2, 100, 140, 25)])), [2])
        self.assertEqual(ids(marks([see(1, 100, 100, 26), see(2, 100, 150, 25)])), [1, 2])
        self.assertEqual(ids(marks([see(1, 100, 100, 26), see(2, 100, 140, 25)])), [1, 2])
        self.assertEqual(ids(Marks()([see(1, 100, 100, 5), see(2, 100, 104, 5)])), [1, 2])     # of small things nothing is said

    def test_a_lost_mover_coasts_and_goes(self):
        t = Tracker()
        for i in range(20):
            r = t.update(cues([(60 + 2 * i, 80, 2, 0, 10, 0.9)]), np.eye(3), i / 30.0, self.SHAPE)
        self.assertFalse(r[0].coasting)
        r = t.update(cues([]), np.eye(3), 20 / 30.0, self.SHAPE)
        self.assertTrue(r[0].coasting)
        for i in range(21, 60):
            r = t.update(cues([]), np.eye(3), i / 30.0, self.SHAPE)
        self.assertEqual(r, [])

    def test_an_unknown_camera_motion_drops_everything(self):
        t = Tracker()
        for i in range(20):
            r = t.update(cues([(60 + 2 * i, 80, 2, 0, 10, 0.9)]), np.eye(3), i / 30.0, self.SHAPE)
        self.assertTrue(r)
        self.assertEqual(t.update(cues([]), None, 0.7, self.SHAPE), [])

    def test_one_thing_gives_one_cue(self):
        c = np.zeros((6, 40, 40), np.float32)
        c[0, 20, 20], c[0, 20, 23], c[5, 20] = 0.9, 0.6, math.log(40 / 8)
        self.assertEqual(len(peaks(c, 0.1)), 1)


class Engine(SmallExamples):
    def test_natural_is_the_decoded_picture_in_every_size(self):
        for h, w in ((384, 640), (361, 643)):
            e = self.engine(look='natural')
            for i in range(3):
                f = picture(h, w)
                r = e.process(f, i / 30.0)
                self.assertIs(r.image, f)
                self.assertTrue(np.array_equal(f, picture(h, w)), 'the decoded frame was written to')

    def test_every_look_returns_a_picture_of_the_same_size(self):
        e = self.engine()
        for i, look in enumerate(('clear', 'night', 'clear', 'natural', 'night')):
            e.look = look
            r = e.process(np.roll(picture(361, 643), i, 1), i / 30.0)
            self.assertEqual((r.image.shape, r.image.dtype), ((361, 643, 3), np.dtype('uint8')))

    def test_the_haze_can_be_measured_as_in_clear_air(self):
        from clear_air_engine import ClearAir
        frame = picture(seed=3)
        frame = np.clip(frame * 0.5 + 95, 0, 255).astype(np.uint8)
        e, c = self.engine(look='clear', detect=False, air='measured'), ClearAir('cpu', steady=False)
        self.addCleanup(c.close)
        self.assertNotIn('air', e.nets)
        for i in range(4):
            mine, theirs = e.process(frame, i / 30), c.process(frame, i / 30)
        self.assertNotIn('air', mine.settings['nets'])
        self.assertLess(np.abs(mine.air.veil - theirs.air.veil).max(), 0.02)
        self.assertLess(np.abs(mine.image.astype(int) - theirs.image).mean(), 3.0)
        with self.assertRaises(ValueError):
            self.engine(air='guessed')
        with tempfile.TemporaryDirectory() as d:            # nobody asks the haze net, so nobody needs it
            for name in ('watch.pt', 'zoom.pt'):
                (Path(d) / name).write_bytes((Folder.get() / name).read_bytes())
            OneVision('cpu', folder=d, air='measured', detect=False).close()
            with self.assertRaises(FileNotFoundError):
                OneVision('cpu', folder=d, air='net', detect=False)

    def test_the_large_nets_can_take_turns(self):
        for look in ('natural', 'night', 'clear'):
            e = self.engine(look=look)
            e.turns, e.width, asked = True, 160, {'watch': [], 'zoom': []}
            for n, kept in asked.items():
                ask = e.nets[n]
                e.nets[n] = mock.Mock(side_effect=lambda *x, k=kept, n=ask: (k.append(e.frames), n(*x))[1], used=ask.used, quick=lambda shape: False, beside=ask.beside)
            wide, at = picture(384, 900, seed=4), []
            for i in range(8):
                r = e.process(np.ascontiguousarray(wide[:, 4 * i:4 * i + 640]), i / 30.0)
                if i == 0:
                    e.look_at(300, 200)
                else:
                    at.append(r.zoom.x)
            for i, x in enumerate(at):                      # the close view's place goes with the ground in every picture
                self.assertAlmostEqual(x, 300 - 4 * (i + 1), delta=0.8)
            self.assertEqual(asked['watch'], [0, 2, 4, 6] if look == 'natural' else list(range(8)))
            self.assertEqual(asked['zoom'], [1, 3, 5, 7])

    def test_what_is_shown_does_not_reach_the_movement_net(self):
        got = {}
        for look in ('natural', 'night'):
            e, got[look] = self.engine(look=look), []
            ask = e.nets['watch']
            listen = mock.Mock(side_effect=lambda *x, k=got[look], n=ask: (k.append([v.clone() for v in x]), n(*x))[1], quick=lambda shape: False, beside=ask.beside)
            listen.used = ask.used
            e.nets['watch'] = listen
            for i in range(4):
                e.process(np.roll(picture(), 2 * i, 1), i / 30.0)
        for a, b in zip(got['natural'], got['night']):
            for x, y in zip(a, b):
                self.assertTrue(torch.equal(x, y))

    def test_a_new_scene_forgets_and_a_pan_does_not(self):
        e = self.engine(look='natural')
        wide = picture(384, 2000, seed=4)
        for i in range(6):
            e.process(wide[:, 30 * i:30 * i + 640], i / 30.0)
        self.assertEqual(len(e.history.past), 6)
        e.process(255 - picture(seed=8), 6 / 30.0)
        self.assertEqual(len(e.history.past), 6)            # it might be a damaged picture
        e.process(255 - picture(seed=8), 7 / 30.0)
        self.assertTrue(e.cut)
        self.assertEqual(len(e.history.past), 1)

    def test_a_gap_in_the_feed_starts_over(self):
        e = self.engine(look='natural')
        for t in (0.0, 0.03, 0.07, 3.0):
            e.process(picture(), t)
        self.assertEqual(len(e.history.past), 1)

    def test_the_zoom_window_rides_the_ground(self):
        e, wide = self.engine(look='natural'), picture(500, 1200, seed=4)
        e.process(wide[50:434, 100:740], 0.0)
        e.look_at(300, 200)
        for i in range(1, 6):
            r = e.process(wide[50:434, 100 + 6 * i:740 + 6 * i], i / 30.0)
        self.assertAlmostEqual(e.where[0], 300 - 30, delta=1.0)
        self.assertAlmostEqual(r.zoom.x, 300 - 30, delta=1.5)
        self.assertEqual(r.zoom.image.shape, (640, 640, 3))

    def test_the_window_shows_the_chosen_place(self):
        """The untouched half of the close view is the frame, twice enlarged."""
        e, f = self.engine(look='natural'), picture()
        e.look_at(400, 180)
        z = e.process(f, 0.0).zoom
        x0, y0 = round(z.x + 0.5 - 160), round(z.y + 0.5 - 160)
        want = cv2.resize(f[y0:y0 + 320, x0:x0 + 320], (640, 640), interpolation=cv2.INTER_CUBIC)
        self.assertLess(float(np.abs(want.astype(int) - z.raw.astype(int))[20:-20, 20:-20].mean()), 1.0)

    def test_the_close_view_uses_the_full_feed_when_the_picture_is_smaller(self):
        e, f = self.engine(look='clear'), picture(768, 1280)
        e.clear.max_width = 640
        e.look_at(400, 200)
        for i in range(3):
            r = e.process(f, i / 30.0)
        z = r.zoom
        self.assertEqual((r.raw.shape[1], z.width), (640, 160))
        x0, y0 = round(2 * (z.x + 0.5) - 160), round(2 * (z.y + 0.5) - 160)
        want = cv2.resize(f[y0:y0 + 320, x0:x0 + 320], (640, 640), interpolation=cv2.INTER_CUBIC)
        self.assertLess(float(np.abs(want.astype(int) - z.raw.astype(int))[20:-20, 20:-20].mean()), 1.0)
        self.assertAlmostEqual(z.x, 400, delta=1.0)

    def test_no_dark_line_at_the_border(self):
        e, f = self.engine(look='natural'), np.full((384, 640, 3), 120, np.uint8)
        for corner in ((0, 0), (639, 383)):
            e.reset()
            e.look_at(*corner)
            for i in range(3):
                z = e.process(f, i / 30.0).zoom
            for picture in (z.image, z.raw):
                self.assertGreaterEqual(int(picture.min()), 118)

    def test_a_lost_target_is_said(self):
        e = self.engine(look='natural')
        seen = [Seen(4, 300.0, 200.0, 12.0, 30.0, 0.0, 9.0, False, 1.0)]
        with mock.patch.object(e.tracker, 'update', side_effect=lambda *a: seen):
            e.follow(4)
            self.assertFalse(e.process(picture(), 0.0).zoom.lost)
            seen = []
            r = e.process(np.roll(picture(), 1, 1), 0.034)
        self.assertTrue(r.zoom.lost)
        self.assertEqual(r.zoom.note, 'TARGET LOST')
        self.assertAlmostEqual(r.zoom.x, 300, delta=1.5)

    def test_the_haze_net_cannot_take_out_more_than_the_dark_ground_shows(self):
        from one_vision_engine import SeeingAir
        frame = picture()
        frame[np.arange(len(frame)) % 8 < 3] //= 20         # something nearly black everywhere

        def liar(seen, told):                       # "thick air everywhere", whatever it is shown
            return torch.full((1, 2, *air.GRID), 9.0) * torch.tensor([1.0, -1.0]).view(1, 2, 1, 1), torch.zeros(1, 5, 1, 1)
        eyes = SeeingAir(liar, 'cpu', steady=False)
        self.addCleanup(eyes.close)
        for i in range(2):
            veil = eyes.process(frame, i / 30.0).air.veil
        self.assertLess(float(np.percentile(veil, 95)), 0.1)

    def test_averaging_off_shows_this_frame_alone(self):
        e = self.engine(look='night')
        e.calm = False
        for i in range(4):
            f = np.clip(picture() + np.random.default_rng(i).normal(0, 6, (384, 640, 3)), 0, 255).astype(np.uint8)
            r = e.process(f, i / 30.0)
        self.assertEqual(r.looks, 1.0)
        self.assertTrue(torch.equal(e.calmed[0], e.history.past[0].y))

    def test_night_lifts_a_dark_picture_and_leaves_a_bright_one(self):
        e = self.engine(look='night')
        for f, low, high in ((picture() // 10, 1.8, 9.0), (picture(), 0.9, 1.35)):
            e.reset()
            for i in range(3):
                r = e.process(f, i / 30.0)
            self.assertGreater(r.image.mean() / f.mean(), low)
            self.assertLess(r.image.mean() / f.mean(), high)

    def test_in_the_dark_the_movement_net_for_the_dark_looks(self):
        with tempfile.TemporaryDirectory() as d:
            for f in Folder.get().glob('*.pt'):
                shutil.copy(f, d)
            shutil.copy(Path(d) / 'watch.pt', Path(d) / 'dark.pt')
            e = OneVision('cpu', folder=d, look='natural')
            asked = {n: mock.Mock(side_effect=e.nets[n], used='', quick=lambda shape: False, beside=e.nets[n].beside) for n in ('watch', 'dark')}
            e.nets.update(asked)
            e.closer = False
            f = picture().astype(np.float32)
            f, eyes = f / f.mean(), []
            for i, level in enumerate((70, 60, 55, 54, 46, 45, 55, 56, 65, 70)):         # between the two bounds it stays as it was
                e.process(np.clip(f * level, 0, 255).astype(np.uint8), i / 30.0)
                eyes.append(e.eye)
            self.assertEqual(eyes, ['watch'] * 4 + ['dark'] * 4 + ['watch'] * 2)
            self.assertEqual([asked[n].call_count for n in ('watch', 'dark')], [6, 4])
            self.assertEqual(tuple(asked['dark'].call_args[0][0].shape[:2]), (1, len(watch.LAGS)))
            e.close()
        e = self.engine(look='natural')                                 # without that net the usual one goes on
        e.process(picture() // 8, 0.0)
        self.assertEqual(e.eye, 'watch')

    def test_the_nets_are_given_what_they_were_trained_on(self):
        """``make_clips`` and ``make_zoom`` keep video-range planes of 0..255; the training divides by 255."""
        e, got = self.engine(look='natural'), {}
        for name in ('watch', 'zoom'):
            ask = e.nets[name]
            e.nets[name] = mock.Mock(side_effect=lambda *x, n=name, a=ask: (got.__setitem__(n, [v.clone() for v in x]), a(*x))[1], used='', quick=lambda shape: False, beside=ask.beside)
        f = picture()
        f[100:200, 100:200] = (40, 60, 220)
        e.look_at(150, 150)
        e.process(f, 0.0)
        yuv = cv2.cvtColor(f, cv2.COLOR_BGR2YUV_I420).astype(np.float32) / 255.0
        h, w = f.shape[:2]
        colour = yuv[h:].reshape(2, h // 2, w // 2) - 0.5
        luma, chroma = (v.numpy()[0] for v in got['watch'])
        grey = np.ones((h, w), bool)
        grey[96:204, 96:204] = False            # the app weighs strong colours a little differently
        self.assertLess(float(np.abs(luma[0] - yuv[:h])[grey].max()), 2.5 / 255)
        self.assertLess(float(np.abs(chroma[:2] - colour).mean()), 1.5 / 255)
        b, _, r = (v / 255 for v in (40, 60, 220))                      # where it is strong: BT.709, video range
        grey709 = 0.0722 * b + 0.7152 * 60 / 255 + 0.2126 * r
        for k, want in enumerate(((b - grey709) / 1.8556, (r - grey709) / 1.5748)):
            self.assertAlmostEqual(float(chroma[k, 60:90, 60:90].mean()), want * 224 / 255, delta=2.0 / 255)
        self.assertLess(float(np.abs(chroma[2:]).max()), 1e-3)          # nothing has changed yet
        stack = got['zoom'][0].numpy()[0, 0]
        x0, y0 = (int(math.floor(v - 160)) for v in (np.clip(150, 160, w - 161), np.clip(150, 160, h - 161)))
        small = cv2.resize(stack, (320, 320), interpolation=cv2.INTER_AREA)
        d = np.abs(small - yuv[y0:y0 + 320, x0:x0 + 320])[grey[y0:y0 + 320, x0:x0 + 320]]
        self.assertLess(float(d.mean()), 2.0 / 255)

    def test_the_movement_net_is_told_how_the_colour_changed(self):
        e, got = self.engine(look='natural'), []
        ask = e.nets['watch']
        e.nets['watch'] = mock.Mock(side_effect=lambda *x: (got.append(x[1].clone()), ask(*x))[1], used='', quick=lambda shape: False, beside=ask.beside)
        for i in range(18):                                             # redder from frame to frame, no brighter
            e.process(np.clip(picture() + np.array([0, -0.51, 1.0]) * 2 * i, 0, 255).astype(np.uint8), i / 30.0)
        early, late = (float(got[-1][0, k].mean()) * 255 for k in (3, 5))
        self.assertAlmostEqual(late / early, 16 / 3, delta=0.8)
        self.assertLess(late, -10)

    def test_a_followed_mover_stays_sharp_in_the_close_view(self):
        e = self.engine(look='natural', detect=True)
        ground = picture(seed=5) // 4 + 40
        at = lambda i: (250.0 + 3 * i, 200.0 - 2 * i)
        now = [0]
        seen = lambda *a: [Seen(1, *at(now[0]), 9.0, 90.0, -60.0, 9.0, False, 1.0)]
        with mock.patch.object(e.tracker, 'update', side_effect=seen):
            for i in range(18):
                now[0] = i
                if i == 17:             # the zoom net is slow here: only for the last picture
                    e.follow(1)
                f = ground.copy()
                x, y = map(int, at(i))
                f[y - 4:y + 5, x - 4:x + 5] = 240
                z = e.process(f, i / 30.0).zoom
        x, y = (int(round(2 * (a - b) + 320)) for a, b in zip(at(17), (z.x, z.y)))
        self.assertGreater(float(z.image[y - 4:y + 5, x - 4:x + 5].mean()), 225)

    def test_the_close_view_shows_the_place_even_in_a_corner(self):
        for x, y in ((30, 30), (610, 30), (30, 354), (610, 354)):
            f = picture() // 4
            f[y - 3:y + 4, x - 3:x + 4] = 255
            for width in app.CLOSE:
                e = self.engine(look='natural')
                e.width = width
                e.look_at(x, y)
                z = e.process(f, 0.0).zoom
                self.assertEqual(z.raw.shape[:2], (2 * min(width, 320),) * 2)
                self.assertGreater(int(z.raw.max()), 200, (x, y, width))
                self.assertLess(abs(x - z.x), z.width / 2)

    def test_the_close_view_knows_how_far_it_is_from_the_place(self):
        """It lies on half pixels of the feed; the window moves it the rest of the way."""
        f = picture() // 4
        for x, y in ((300.0, 200.0), (300.3, 200.45), (300.74, 199.1), (30.2, 200.6)):
            for width in (81, 160):
                e = self.engine(look='natural')
                e.width = width
                e.look_at(x, y)
                z = e.process(f, 0.0).zoom
                self.assertLessEqual(max(map(abs, z.rest)), 0.25 + 1e-6)
                if x > 100:
                    self.assertAlmostEqual(z.x + z.rest[0], x, 5)
                self.assertAlmostEqual(z.y + z.rest[1], y, 5)

    def test_the_night_close_view_is_as_bright_as_the_picture(self):
        """With a feed of the size of the picture and with a larger one."""
        rng = np.random.default_rng(8)
        dark = 14.0 + 0.10 * cv2.GaussianBlur(picture(seed=8), (0, 0), 4.0)
        for limit in (640, 320):
            e = self.engine(look='night')
            e.clear.max_width = limit
            e.look_at(0.45 * limit, 0.5 * limit * 0.6)
            for i in range(6):
                r = e.process(np.clip(dark + rng.normal(0, 3, dark.shape), 0, 255).astype(np.uint8), i / 30.0)
            z, k = r.zoom, 640 / r.image.shape[1]
            half = z.width / 2
            x0, y0 = z.x + 0.5 - half, z.y + 0.5 - half
            m = np.array([[1 / (2 * k), 0, x0 + 0.5 / (2 * k) - 0.5], [0, 1 / (2 * k), y0 + 0.5 / (2 * k) - 0.5]])
            same = cv2.warpAffine(r.image, m, z.image.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            a, b = (cv2.GaussianBlur(v.astype(np.float32), (0, 0), 8.0)[40:-40, 40:-40] for v in (z.image, same))
            self.assertGreater(float(b.mean()), 1.5 * float(dark.mean()))
            self.assertLess(float(np.sqrt(((a - b) ** 2).mean())), 4.0, limit)

    def test_the_night_picture_stays_as_bright_when_the_camera_opens_up(self):
        rng = np.random.default_rng(9)
        light = lambda i, ramp: 2.0 ** (0.7 * float(np.clip((i - 12) / (20.0 if ramp else 1.0), 0.0, 1.0)))
        scene = (0.02 + 0.10 * (picture(seed=9) / 255.0) ** 2.2)            # in light, not in code values
        for ramp in (False, True):
            e, shown = self.engine(look='night'), []
            for i in range(36):
                f = 255.0 * np.clip(scene * light(i, ramp), 0, 1) ** (1 / 2.2)
                r = e.process(np.clip(f + rng.normal(0, 1.5, f.shape), 0, 255).astype(np.uint8), i / 30.0)
                shown.append(float(np.median(r.image)))
            off = np.abs(np.log2(np.array(shown[11:]) / shown[11]) * 2.2)
            self.assertLess(float(off.max()), 0.25, ramp)

    def test_what_was_there_for_one_picture_leaves_no_ghost(self):
        """Whatever the net wants: a thing the newest picture does not show is not mixed in, and grain still is."""
        rng, h, w = np.random.default_rng(4), 192, 320
        ground = cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 6.0) * 60 + 120
        ys = np.stack([ground + cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 0.8) * 3 for _ in range(5)])[:, None].astype(np.float32)
        ring = np.zeros((h, w), np.float32)
        cv2.circle(ring, (160, 90), 40, 1.0, 2, cv2.LINE_AA)
        flash = ys.copy()
        flash[2, 0] += 60 * ring
        cs, ops = torch.zeros(5, 2, h // 2, w // 2), Plain('cpu')
        for share in (torch.zeros(1, 20, h // 4, w // 4), torch.from_numpy(rng.normal(0, 1.5, (1, 20, h // 4, w // 4))).float()):
            made = lambda v, rule: ops.blend(torch.from_numpy(v), cs, rule(torch.from_numpy(v), share))[0][0, 0].numpy()
            calm, net = made(ys, one_vision_engine.no_ghosts), made(ys, lambda v, k: k)
            left = np.abs(made(flash, one_vision_engine.no_ghosts) - calm)[ring > 0.5]
            self.assertGreater(np.abs(made(flash, lambda v, k: k) - net)[ring > 0.5].max(), 9.0)
            self.assertLess(left.max(), 4.0)
            self.assertLess((calm - ground).std(), 1.05 * (net - ground).std())

    def test_the_long_memory_is_moved_over_to_the_same_place(self):
        dark = NightMemory(best_ops(torch.device('cpu'))[0])
        y, x = np.mgrid[0:270, 0:480].astype(np.float32)
        image = 120 + 60 * np.sin(x / 9) * np.cos(y / 11)
        dark.y, dark.c, dark.count = torch.from_numpy(image)[None, None], torch.zeros(1, 2, 135, 240), torch.ones(1, 1, 135, 240)
        a = math.radians(2)
        dark.pose = np.array([[math.cos(a), -math.sin(a), 90.0], [math.sin(a), math.cos(a), -30.0], [0, 0, 1.0]])
        shown = lambda: cv2.warpPerspective(dark.y[0, 0].numpy(), dark.pose, (480, 270))[60:210, 160:380]
        before = shown()
        self.assertEqual(dark.plan(np.eye(3), 270, 480)[0], 'move')
        self.assertLess(float(np.abs(shown() - before).max()), 0.5)

    def test_somebody_dim_who_walks_stays_in_the_night_picture(self):
        """The long memory averages a dim walker away; the last five frames still hold them."""
        rng, h, w = np.random.default_rng(3), 192, 320
        ground = cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 6.0) * 60 + 40
        plane = lambda v: torch.from_numpy(np.ascontiguousarray(v)).float()[None, None]
        man = np.zeros((h, w))
        man[90:102, 150:155] = 6.0
        grain = lambda v: cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 0.8) * v / 0.35
        few = plane(ground + man + grain(1.2)), plane(np.zeros((h // 2, w // 2))), torch.full((1, 1, h // 2, w // 2), 4.0)
        many = plane(ground + 0.1 * man + grain(0.3)), plane(np.ones((h // 2, w // 2))), torch.full((1, 1, h // 2, w // 2), 20.0)
        (y, c, looks), usual = one_vision_engine.kept_apart(few, many, 0.4)
        (y, c, looks), _ = one_vision_engine.kept_apart(few, many, float(usual))
        kept = lambda x: float(((x[0, 0].numpy() - ground) * man).sum() / (man * man).sum())
        self.assertLess(kept(many[0]), 0.25)
        self.assertGreater(kept(y), 0.8)
        away = np.ones((h, w), bool)
        away[80:112, 140:165] = False
        noise = lambda x: float((x[0, 0].numpy() - ground)[away].std())
        self.assertLess(noise(y), 0.45 * noise(few[0]))                 # and elsewhere the long memory calms as before
        low, high = torch.minimum(few[0], many[0]), torch.maximum(few[0], many[0])
        self.assertTrue(bool(((y >= low - 1e-3) & (y <= high + 1e-3)).all()))       # nothing that was not decoded

    def test_night_may_follow_natural_at_any_frame(self):
        e = self.engine(look='natural')
        e.process(picture(), 0.0)
        e.look = 'night'
        self.assertEqual(e.process(np.roll(picture(), 2, 1), 0.033).image.shape, (384, 640, 3))

    def test_a_click_on_an_older_picture_finds_its_ground(self):
        """While the next picture is made the pilot still clicks on the last one."""
        e, wide = self.engine(look='natural'), picture(500, 1200, seed=4)
        for i in range(4):
            r = e.process(wide[50:434, 100 + 6 * i:740 + 6 * i], i / 30.0)
            seen = r.stamp if i == 2 else seen if i else None
        e.look_at(300, 200, seen)
        e.process(wide[50:434, 124:764], 4 / 30.0)
        self.assertAlmostEqual(e.where[0], 300 - 12, delta=1.0)

    def look_hold(self, scale=1, gone=99, ground_only=False, marked=12, frames=24, stall=1):
        """A thing on its way, marked for a while, then not any more: what is
        said of it, where it is said to be and where it really was."""
        e = self.engine(look='natural')
        e.clear.max_width = 640
        rng = np.random.default_rng(3)
        ground, thing = picture(seed=5) // 3 + 50, picture(seed=9)[40:57, 60:77]
        at = lambda i: (150.0 + 6 * (i - i % stall), 200.0 - 2 * (i - i % stall))
        now, out = [0], []
        seen = lambda *a: [Seen(1, *at(now[0]), 17.0, 180.0, -60.0, 9.0, False, 1.0)] if now[0] < marked else []
        with mock.patch.object(e.tracker, 'update', side_effect=seen):
            e.follow(1)
            for i in range(frames):
                now[0], f = i, ground.copy()
                x, y = (int(v) for v in at(i))
                if i < gone and not ground_only:
                    f[y - 8:y + 9, x - 8:x + 9] = thing
                f = np.clip(f + rng.normal(0, 1.5, f.shape), 0, 255).astype(np.uint8)
                f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                z = e.process(f, i / 30.0).zoom
                out.append((z.lost, z.note, math.hypot(e.where[0] - x, e.where[1] - y)))
        return out

    def test_a_followed_thing_is_held_by_its_look_while_nothing_marks_it(self):
        for case in (dict(), dict(scale=2), dict(stall=4)):         # as it comes, larger than it is worked on, and a feed that stalls
            for lost, note, off in self.look_hold(**case)[12:]:
                self.assertEqual((lost, note), (False, 'Mover 1, by its look'))
                self.assertLess(off, 1.5)

    def test_what_is_hidden_or_was_never_more_than_ground_is_not_held(self):
        for case in (dict(gone=14), dict(ground_only=True)):
            lost, note = self.look_hold(**case)[-1][:2]          # lost; where it may be is shown as a guess and called one
            self.assertTrue(lost)
            self.assertRegex(note, r'^TARGET LOST$|^HIDDEN \d+ s, A GUESS$')

    def test_two_that_look_alike_are_not_told_apart(self):
        e = self.engine(look='natural')
        ground, thing = picture(seed=5) // 3 + 50, picture(seed=9)[40:57, 60:77]
        for places in ([(300, 200)], [(300, 200), (319, 206)], []):
            f = ground.copy()
            for x, y in places:
                f[y - 8:y + 9, x - 8:x + 9] = thing
            e.face = cv2.cvtColor(np.ascontiguousarray(thing), cv2.COLOR_BGR2GRAY)
            e.held, e.at, e.sure, e.moved, e.where = (1.0, 60.0, 0.0, 17.0), 1.5, 1.5, 1.5, (270.0, 200.0)
            e.stamp = 2.0
            self.assertEqual(e._by_its_look(f, 2.0), len(places) == 1)
            if len(places) == 1:
                self.assertLess(math.hypot(e.where[0] - 300, e.where[1] - 200), 0.6)

    def test_a_stall_does_not_change_how_fast_a_followed_thing_is(self):
        """While a feed stalls a mover seems to stand and then to leap.  It
        was then looked for far from where the fresh mark on it was."""
        e = self.engine(look='natural')
        ground, now, out = picture(seed=5), [0], []
        shown = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 19, 19, 19, 19, 22, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46]
        def seen(*a):
            i, x = now[0], 100.0 + 5.0 * shown[now[0]]
            pace = 0.0 if 20 <= i < 24 else 300.0 if i == 24 else 150.0     # what it seems to do this moment, a second
            return ([Seen(1, x, 200.0, 12.0, pace, 0.0, 9.0, False, 0.1 + i / 30.0)] if i <= 23 else []) + (
                [Seen(2, x, 200.0, 12.0, 150.0, 0.0, 9.0, False, (i - 25) / 30.0)] if i > 25 else [])
        with mock.patch.object(e.tracker, 'update', side_effect=seen):
            e.follow(1)
            for i in range(len(shown)):
                now[0] = i
                z = e.process(np.roll(ground, i % 2, 1), i / 30.0).zoom
                out.append((z.lost, e.target))
        self.assertEqual(out[-1], (False, ('track', 2)))

    def test_the_look_of_the_ground_is_not_held_for_long(self):
        """The patch of a slow mover can hold more ground than mover.  Then it
        fits where it was taken, for as long as one looks."""
        e = self.engine(look='natural')
        ground, said = picture(seed=5), []
        e.face = cv2.cvtColor(np.ascontiguousarray(ground[190:211, 290:311]), cv2.COLOR_BGR2GRAY)
        e.held, e.at, e.sure, e.moved, e.where, e.pace = (1.0, 60.0, 0.0, 17.0), 1.0, 1.0, 1.0, (300.0, 200.0), 60.0
        for i in range(1, 46):
            e.stamp = 1.0 + i / 30.0
            said.append(e._by_its_look(ground, e.stamp))
        self.assertTrue(all(said[:14]))                 # as long as a feed may stall
        self.assertFalse(any(said[27:]))
        self.assertEqual((e.face, e.at, e.sure), (None, 1.0, 1.0))

    def test_a_look_that_still_fits_is_kept(self):
        """On a real recording one short mark put a poorer patch in the place
        of a good one, and the boat was lost in plain sight."""
        e = self.engine(look='natural')
        ground, thing = picture(seed=5) // 3 + 50, picture(seed=9)[40:57, 60:77]
        e.face = kept = cv2.cvtColor(np.ascontiguousarray(thing), cv2.COLOR_BGR2GRAY)
        f = ground.copy()
        f[192:209, 292:309] = thing
        with mock.patch.object(e.history, 'past', []):
            self.assertIs(e._face(f, 302.0, 201.0, 17.0), kept)
            self.assertIsNone(e._face(ground, 302.0, 201.0, 17.0))

    def test_a_lost_mover_is_taken_up_again_only_when_it_is_that_one(self):
        e = self.engine(look='natural')
        e.size, e.where, e.held = (1080, 1920, 3), (500.0, 400.0), (1.0, 150.0, 0.0, 20.0)
        def seen(n, x, vx, size=20.0, age=0.5):
            return Seen(n, x, 400.0, size, vx, 0.0, 9.0, False, age)
        self.assertEqual(e._again([seen(5, 650, 150)], 2.0).id, 5)
        for others in ([seen(5, 650, -150)], [seen(5, 650, 150, 60.0)], [seen(5, 650, 150, age=0.2)], [seen(5, 650, 150, age=1.5)],
                       [seen(5, 800, 150)], [seen(5, 660, 150), seen(6, 630, 150)]):
            self.assertIsNone(e._again(others, 2.0))

    def test_wrong_input_is_refused(self):
        with self.assertRaises(ValueError):
            self.engine().process(np.zeros((100, 100), np.uint8))


class Running(SmallExamples):
    def test_missing_weights_stop_visibly(self):
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(FileNotFoundError):
            Net('air', 'cpu', empty)

    def test_the_inputs_live_until_core_ml_lets_go(self):
        gone, theirs = [], []

        class Model:
            def predict(self, feed):
                theirs.append(list(feed.values()))
                return {'maps': np.zeros((1, 2, 68, 120), np.float32), 'numbers': np.zeros((1, 5, 1, 1), np.float32)}
        net = Net('air', 'cpu', Folder.get(), try_coreml=False)
        x = [torch.rand(s, dtype=torch.float64) for s in net.shapes]
        for i in range(3):
            net._coreml(Model(), x)
            weakref.finalize(theirs[-1][0], lambda i=i: gone.append((i, threading.current_thread() is threading.main_thread())))
        t = threading.Thread(target=theirs.clear)       # as Core ML does it, some time later
        t.start()
        t.join()
        self.assertEqual(gone, [])
        net._coreml(Model(), x)
        self.assertEqual(sorted(gone), [(0, True), (1, True), (2, True)])
        self.assertEqual(len(net.held.feeds), 1)

    def test_a_processor_with_another_answer_is_refused(self):
        class Model:
            def __init__(self, path, compute_units):
                self.wrong = compute_units == 'CPU_AND_NE'

            def predict(self, feed):
                with torch.no_grad():
                    maps, numbers = truth(torch.from_numpy(feed['picture']), torch.from_numpy(feed['guess']))
                return {'maps': maps.numpy() + 0.5 * self.wrong, 'numbers': numbers.numpy()}
        truth = coreml.parts(Folder.get(), ('air',))['air'][0]
        (Folder.get() / 'one_vision_air.mlpackage').mkdir(exist_ok=True)
        self.addCleanup((Folder.get() / 'one_vision_air.mlpackage').rmdir)
        fake = SimpleNamespace(models=SimpleNamespace(CompiledMLModel=Model, utils=SimpleNamespace(compile_model=lambda a, b: Path(b).mkdir())),
                               ComputeUnit=SimpleNamespace(CPU_AND_NE='CPU_AND_NE', CPU_AND_GPU='CPU_AND_GPU'))
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(sys.modules, coremltools=fake), \
                mock.patch.object(run, 'CACHE', Path(home) / 'kept'):
            net = Net('air', 'cpu', Folder.get())
            self.assertEqual(len(list((Path(home) / 'kept').glob('*/one_vision_air.mlmodelc'))), 1)
        self.assertEqual(net.report['neural engine']['not used'], 'its answer differs')
        self.assertNotEqual(net.kind, 'neural engine')
        self.assertNotIn('not used', net.report['gpu (Core ML)'])

    def test_the_zoom_net_is_judged_by_the_picture_it_makes(self):
        torch.manual_seed(2)
        stack = torch.rand(1, 8, 32, 32) * 0.02 + 0.5
        share, taps = 5 * torch.randn(1, 32, 16, 16), torch.zeros(1, 200, 16, 16)
        # The same on every share is nothing after the softmax ...
        off, limit = run.apart('zoom', [share + 0.4, taps], [share, taps], (stack,))
        self.assertLess(off, 1e-5)
        # ... and a filter that is off is seen in the picture.
        stack[..., ::2] = 0.9
        bent = taps.clone()
        bent[:, 40:80] = 0.6
        off, limit = run.apart('zoom_224', [share, bent], [share, taps], (stack,))
        self.assertGreater(off, limit)

    def test_a_wrong_answer_in_a_small_channel_is_refused(self):
        maps, numbers = torch.zeros(1, 2, 8, 8), torch.zeros(1, 5, 1, 1)
        maps[:, 1] = 13.8                                       # the sky, far larger than the veil beside it
        self.assertEqual(run.apart('air', [maps, numbers], [maps, numbers], ())[0], 0.0)
        for spoil in (lambda m, n: m[:, 0].add_(0.4), lambda m, n: n[:, 1].add_(0.05), lambda m, n: n[:, 2].fill_(float('nan'))):
            m, n = maps.clone(), numbers.clone()
            spoil(m, n)
            off, limit = run.apart('air', [m, n], [maps, numbers], ())
            self.assertFalse(off <= limit)
        cues, shares = torch.ones(1, 6, 8, 8), torch.ones(1, 5, 8, 8)
        cues[:, 3] = 90.0
        bent = cues.clone()
        bent[:, 0] += 0.05
        off, limit = run.apart('watch', [bent, shares], [cues, shares], ())
        self.assertFalse(off <= limit)

    def test_the_neural_engine_is_named_only_when_it_is_used(self):
        truth = coreml.parts(Folder.get(), ('air',))['air'][0]
        for where, wanted in (('CPU', False), ('NeuralEngine', True)):
            model = SimpleNamespace(predict=lambda feed: dict(zip(('maps', 'numbers'), (
                v.detach().numpy() for v in truth(*map(torch.from_numpy, feed.values()))))))
            (Folder.get() / 'one_vision_air.mlpackage').mkdir(exist_ok=True)
            with mock.patch.dict(sys.modules, coremltools=SimpleNamespace()), mock.patch.object(run, 'NEARLY', 1e6), \
                    mock.patch.object(run, 'load', lambda ct, package, unit: (model, package)), \
                    mock.patch.object(run, 'planned', lambda ct, compiled, unit: {where: 1.0}):
                net = Net('air', 'cpu', Folder.get())
            (Folder.get() / 'one_vision_air.mlpackage').rmdir()
            self.assertEqual(net.kind == 'neural engine', wanted)
            self.assertEqual('not used' in net.report['neural engine'], not wanted)

    def test_shared_memory_is_used_only_when_it_answers_the_same_and_faster(self):
        truth = coreml.parts(Folder.get(), ('air',))['air'][0]

        class Slow:
            def predict(self, feed):
                time.sleep(0.05)
                return dict(zip(('maps', 'numbers'), (v.detach().numpy() for v in truth(*map(torch.from_numpy, feed.values())))))

        class Shared:
            def __init__(self, *_):
                pass

            def run(self, x, device, more=0.0):
                return [v + self.more for v in truth(*x)]
        (Folder.get() / 'one_vision_air.mlpackage').mkdir(exist_ok=True)
        for more, wanted in ((0.0, True), (0.3, False)):
            Shared.more = more
            with mock.patch.dict(sys.modules, coremltools=SimpleNamespace()), mock.patch.object(run, 'NEARLY', 1e6), \
                    mock.patch.object(run, 'SHARE', True), mock.patch.object(run, 'Direct', Shared), mock.patch.object(run, 'planned', lambda *_: {}), \
                    mock.patch.object(run, 'load', lambda ct, package, unit: (Slow(), package)):
                net = Net('air', 'cpu', Folder.get())
            self.assertEqual(isinstance(net.model, Shared), wanted, net.report)
        (Folder.get() / 'one_vision_air.mlpackage').rmdir()


class GpuSteps(unittest.TestCase):
    """The Metal kernels, compiled for this machine's processor."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'tests'))
        from metal_on_host import HostLibrary
        try:
            cls.library = HostLibrary(kernels.METAL)
        except RuntimeError as exc:
            if 'no C++ compiler' in str(exc):
                raise unittest.SkipTest(str(exc))
            raise

    def test_every_step_agrees_with_the_reference(self):
        self.assertGreaterEqual(len(kernels.verify(kernels.Fused(CPU, self.library))), 14)

    def test_the_reference_agrees_with_itself(self):
        self.assertEqual(max(kernels.verify(Plain(CPU)).values()), 0.0)

    def test_a_wrong_kernel_is_caught(self):
        for name in ('fit_sums', 'lay_luma', 'blend_luma', 'window_filter'):
            class Broken:
                def __getattr__(self, k, real=self.library):
                    run = getattr(real, k)
                    fewer = lambda t: t * 3 // 4 if isinstance(t, int) else (*t[:-1], t[-1] * 3 // 4)
                    return lambda *a, threads: run(*a, threads=fewer(threads) if k == name else threads)
            with self.assertRaises(RuntimeError, msg=name):
                kernels.verify(kernels.Fused(CPU, Broken()))


@unittest.skipUnless(sys.platform == 'darwin' and torch.backends.mps.is_available(), 'needs an Apple GPU')
class Shortcut(unittest.TestCase):
    def test_the_movement_net_answers_the_same_through_the_shortcut(self):
        from one_vision_run import Net
        ops, net = kernels.Fused('mps'), Net('watch', 'mps')
        if not net.quick((1, 5, 1088, 1920)):
            self.skipTest('no Core ML with shared memory here')
        rng = torch.Generator().manual_seed(3)
        ys = (torch.rand(5, 1, 1088, 1920, generator=rng) * 200 + 20).to('mps')
        cs = (torch.rand(5, 2, 544, 960, generator=rng) * 40 - 20).to('mps')
        (cue, share), (quick, shares) = net(*ops.asked(ys, cs)), net.given(ops.seen(ys, cs))
        self.assertIsInstance(quick, np.ndarray)
        self.assertLess(np.abs(cue.cpu().numpy() - quick).max(), 0.02)
        self.assertLess(float((share - shares).abs().max()), 0.02)
        self.assertFalse(net.quick((1, 5, 544, 960)))


class Air(unittest.TestCase):
    """The haze net corrects Clear Air, on Clear Air's own terms."""

    def hazy(self):
        from clear_air_selftest import behind_air, depth, ground
        return behind_air(ground(270, 480, margin=0), depth(270, 480, 0.3, 1.6))

    def test_training_and_app_use_the_same_curve(self):
        from clear_air_atmosphere import decode_transfer
        from clear_air_ops import encode
        x = torch.linspace(0, 1, 256)
        self.assertLess(float(np.abs(air.decode(x).numpy() - decode_transfer(x.numpy())).max()), 1e-5)
        self.assertLess(float((air.encode(x) - encode(x)).abs().max()), 1e-5)

    def test_an_untrained_net_is_clear_air(self):
        from clear_air_atmosphere import _Cells, solve
        from one_vision_engine import AirReader
        frame, _ = self.hazy()
        with mock.patch('one_vision_engine.DEEPER', 1.0):
            veil, sky, value = AirReader(air.AirNet().eval()).read(_Cells(frame))
        there = solve(frame)
        self.assertLess(float(np.abs(veil - cv2.resize(there.veil, veil.shape[::-1], interpolation=cv2.INTER_AREA)).max()), 0.011)
        self.assertAlmostEqual(math.exp(value[0]), float(there.airlight[1]), delta=1e-4)
        self.assertAlmostEqual(value[3], there.alpha, delta=1e-4)

    def test_the_true_answer_gives_the_clear_picture(self):
        from clear_air_selftest import AIR, ALPHA, ground
        frame, t = self.hazy()
        seen = torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255
        veil = torch.from_numpy(1 - t[..., 1])[None, None]
        value = torch.tensor([math.log(AIR[1]), math.log(AIR[0] / AIR[1]), math.log(AIR[2] / AIR[1]), ALPHA, 0.0]).view(1, 5, 1, 1).float()
        got = air.cleared(seen, F.adaptive_avg_pool2d(veil, air.GRID), value)
        want = air.cells(torch.from_numpy(ground(270, 480, margin=0)).permute(2, 0, 1)[None])
        self.assertLess(float((air.encode(got) - air.encode(want)).abs().mean()), 0.012)


class Launching(unittest.TestCase):
    def test_the_launcher_asks_for_the_gpu(self):
        from m5_field_launch import ONE_VISION, mission_arguments
        self.assertEqual(mission_arguments(ONE_VISION), ['--device', 'mps', '--require-mps'])
        app.build_parser().parse_args(mission_arguments(ONE_VISION))
        source = (ROOT / 'app_Launcher_v2.py').read_text()
        self.assertEqual(source.count('"_OneVision.py"'), 2)        # a name and a card


class Window(SmallExamples):
    def session(self):
        with tempfile.TemporaryDirectory() as d:
            s = app.Session(engine=self.engine(look='natural'), captures=Path(d) / 'c', look='natural')
        s.governed = False
        self.addCleanup(s.saver.close)
        self.addCleanup(s.memory.close)
        return s, app.View()

    SOURCE = SimpleNamespace(live=False, name='x', status='', ended=False)

    def test_a_slow_chip_lets_the_nets_take_turns_and_a_fast_one_does_not(self):
        s, _ = self.session()
        s.governed, s.shown = True, SimpleNamespace(frame=picture())
        def run(camera, watch, count=200):
            for i in range(count):
                rest = s.engine.turns and i % 2
                s.times.append(camera + watch * (not rest))
                s.stages.setdefault('camera', []).append(camera)
                if not rest:
                    s.stages.setdefault('watch', []).append(watch)
                s.frames += 1
                s._govern()
        run(8, 12)
        self.assertFalse(s.engine.turns)
        run(10, 30)
        self.assertTrue(s.engine.turns)
        self.assertIsNone(s.widest)                 # that was enough: still at full size
        run(8, 12)
        self.assertFalse(s.engine.turns)

    def test_time_to_spare_goes_to_the_tiny_movers_and_they_give_way_first(self):
        s, _ = self.session()
        e = s.engine
        s.governed, s.shown = True, SimpleNamespace(frame=picture())
        def run(camera, watch, count=200, look='natural', off=''):
            s.look = look
            for i in range(count):
                rest = e.turns and i % 2 and look == 'natural'
                e.finer.why = off or (app.wide.NO_TIME if e.parts == 0 else '')
                s.times.append(camera + watch * (not rest) * (1 + (0 if off else e.parts)))
                for name, ms in (('camera', camera), ('watch', watch), ('finer', watch * e.parts)):
                    if name == 'camera' or not rest and not (name == 'finer' and (off or not e.parts)):
                        s.stages.setdefault(name, []).append(ms)
                s.frames += 1
                s._govern()
        run(5, 3)
        self.assertEqual((e.parts, e.turns), (app.PARTS, False))
        run(5, 12)                                      # 41 ms with two: fewer parts, everything else as it was
        self.assertEqual((e.parts, e.turns, s.widest), (1, False, None))
        run(5, 15)                                      # none is kept: a net that rests loses more than they find
        self.assertEqual((e.parts, e.turns, s.widest), (0, False, None))
        run(5, 30, 60)
        self.assertEqual((e.parts, e.turns, s.widest), (0, True, None))
        run(5, 15, 120, 'clear')
        self.assertEqual((e.parts, s.widest), (0, None))
        run(5, 3, 100)
        self.assertLess(e.parts, app.PARTS)                     # what was too much a moment ago is not tried again at once
        run(5, 3, 1200)
        self.assertEqual((e.parts, e.turns), (app.PARTS, False))
        run(5, 3, 60, off=app.TRAVELS)
        run(5, 9, 40, off=app.TRAVELS)
        self.assertEqual(e.parts, app.PARTS)                    # nothing is learned about parts that are not looked at
        s.tiny = e.closer = False
        run(5, 3, 60)
        self.assertEqual(e.parts, app.PARTS)

    def test_every_control_works_on_a_drawn_window(self):
        s, v = self.session()
        c = app.Controls(s, v)
        self.assertEqual(v.render(s, (1600, 960), self.SOURCE).shape, (960, 1600, 3))
        s.process(picture(), 0.0)
        for name in ('look', 'compare', 'raw', 'raw', 'marks', 'marks', 'more', 'closer', 'large', 'next', 'calm', 'tiny', 'release', 'reset',
                     'then', 'remember', 'then', 'raw', 'raw', 'then', 'forget'):
            c.act(name)
            s.process(picture(), s.pts + 1 / 30)
            self.assertEqual(v.render(s, (1280, 768), self.SOURCE).shape, (768, 1280, 3))
        with self.assertRaises(ValueError):
            c.act('no such thing')

    def test_a_click_on_a_mover_follows_it_and_elsewhere_looks_there(self):
        s, v = self.session()
        s.process(picture(), 0.0)
        r = s.shown.result
        r.tracks = [Seen(7, 200.0, 150.0, 10.0, 30.0, 0.0, 9.0, False, 1.0, ((190, 150),) * 5)]
        v.render(s, (1600, 960), self.SOURCE)
        c, (x, y, w, h) = app.Controls(s, v), v.video
        c.mouse(cv2.EVENT_LBUTTONDOWN, x + 203 * w / 640, y + 152 * h / 384)
        self.assertEqual(s.wish[-1], ('follow', 7))
        c.mouse(cv2.EVENT_LBUTTONDOWN, x + 400 * w / 640, y + 250 * h / 384)
        self.assertEqual(s.wish[-1][0], 'look_at')
        self.assertAlmostEqual(s.wish[-1][1], 400, delta=1)

    def test_the_saved_raw_picture_is_the_decoded_frame(self):
        s, _ = self.session()
        s.engine.clear.max_width = 320              # made smaller to stay live
        f = picture()
        s.process(f, 0.0)
        with mock.patch.object(s.saver, 'request', return_value=True) as asked:
            s.save()
        self.assertTrue(np.array_equal(asked.call_args[0][0]['raw'], f))

    def test_nothing_chosen_the_zoom_button_opens_the_middle_and_then_goes_round(self):
        s, v = self.session()
        c = app.Controls(s, v)
        s.process(picture(), 0.0)
        start = s.close_width
        c.act('zoom')
        s.process(picture(), 0.033)
        self.assertEqual((s.engine.target[0], s.close_width), ('point', start))
        self.assertAlmostEqual(s.shown.result.zoom.x, 319.5, delta=1.0)
        seen = [start]
        for _ in app.CLOSE:
            c.act('zoom')
            seen.append(s.close_width)
        self.assertEqual((set(seen), seen[-1]), (set(app.CLOSE), start))
        for name, end in (('closer', min(app.CLOSE)), ('wider', max(app.CLOSE))):       # the keys stop at the ends
            for _ in range(9):
                c.act(name)
            self.assertEqual(s.close_width, end)

    def test_a_gap_or_a_failure_leaves_a_followed_thing_marked_lost(self):
        for trouble in ('gap', 'failure'):
            s, v = self.session()
            s.process(picture(), 0.0)
            s.engine.target, s.engine.where = ('track', 7), (300.0, 200.0)
            if trouble == 'failure':
                with mock.patch.object(s.engine, 'process', side_effect=RuntimeError('out of memory')), mock.patch('sys.stderr'):
                    s.process(picture(), 0.03)
            s.process(picture(), 1.6)
            z = s.shown.result.zoom
            self.assertEqual((z.lost, z.note), (True, 'TARGET LOST'))
            self.assertLess(math.hypot(z.x - 300, z.y - 200), 2.0)
            v.render(s, (1600, 960), self.SOURCE)

    def test_a_failure_shows_the_untouched_picture_and_says_so(self):
        s, v = self.session()
        s.process(picture(), 0.0)
        with mock.patch.object(s.engine, 'process', side_effect=RuntimeError('out of memory')), mock.patch('sys.stderr'):
            f = picture(seed=3)
            s.process(f, 0.03)
        self.assertEqual((s.failures, s.last_failure), (1, 'out of memory'))
        self.assertTrue(np.array_equal(s.shown.result.image, f))
        self.assertEqual(s.shown.failed, 'out of memory')
        v.render(s, (1600, 960), self.SOURCE)
        s.process(picture(), 0.07)
        self.assertEqual(s.shown.failed, '')

    def test_a_first_failure_stops_the_program(self):
        s, _ = self.session()
        with mock.patch.object(s.engine, 'process', side_effect=RuntimeError('broken')), self.assertRaises(RuntimeError):
            s.process(picture(), 0.0)

    def test_a_repeated_picture_is_not_counted_as_new(self):
        s, _ = self.session()
        s.process(picture(), 0.0)
        s.process(picture(), 0.0)
        self.assertEqual(s.frames, 1)

    def test_a_frozen_feed_is_not_called_live(self):
        s, _ = self.session()
        live = SimpleNamespace(live=True, name='x', status='live', ended=False)
        s.process(picture(), 0.0)
        at = s.shown.at
        for i in range(1, 50):
            s.process(picture(), i / 30)
        self.assertEqual((s.shown.at, len(s.engine.history.past)), (at, 1))
        with mock.patch('clear_air_app.time.monotonic', return_value=at + 3.0), mock.patch.object(app.time, 'monotonic', return_value=at + 3.0):
            self.assertIn('FROZEN', app.feed_state(s, live)[0])
        s.process(np.roll(picture(), 1, 1), 50 / 30)
        self.assertEqual(app.feed_state(s, live)[0], 'LIVE')

    def test_the_engine_gets_the_stream_clock_only_while_it_runs(self):
        came = [0.1 * (i // 3) + 0.004 * (i % 3) for i in range(90)]                # three at a time
        for clock, even in ((lambda i: i / 30, True), (lambda i: 0.0, False), (lambda i: i // 2 / 15, False)):
            s = SimpleNamespace(clock=None, source=SimpleNamespace(inner=SimpleNamespace(times=[])))
            got = []
            for i, a in enumerate(came):
                s.source.inner.times.append((a, clock(i), 1))
                got.append(app.Session._taken(s, a))
            steps = np.diff(got)
            self.assertGreater(float(steps.min()), 0.0)
            self.assertAlmostEqual(got[-1], came[-1], delta=0.1)
            if even:
                self.assertLess(float(np.abs(steps - 1 / 30).max()), 1e-6)

    def test_marks_end_where_the_picture_ends(self):
        canvas = np.zeros((200, 300, 3), np.uint8)
        t = SimpleNamespace(id=77, x=2.0, y=3.0, size=30.0, coasting=False, trail=[(-40.0 + 9 * i, 3.0) for i in range(6)])
        view = app.View()
        for small in (False, True):
            canvas[:] = 0
            view._mark(canvas[60:160, 100:250], 150, 1.0, t, False, small)
            outside = canvas.copy()
            outside[60:160, 100:250] = 0
            self.assertEqual(outside.max(), 0, small)
            self.assertGreater(canvas.max(), 0)
        numbered, plain = np.zeros((100, 150, 3), np.uint8), np.zeros((100, 150, 3), np.uint8)
        t.x, t.y, t.trail = 60.0, 50.0, []
        view._mark(numbered, 150, 1.0, t, False, False)
        view._mark(plain, 150, 0.6, t, False, True)
        self.assertGreater((numbered[:, 90:] > 0).sum(), 0)                 # the number stands beside the mark
        self.assertEqual((plain[:, 90:] > 0).sum(), 0)


class Remembering(SmallExamples):
    """What the window makes of a comparison; how it is found is tested in tests/test_one_vision_changes.py."""
    def memory(self, compare):
        m = app.Memory()
        self.addCleanup(m.close)
        m.places = SimpleNamespace(remember=lambda *a: 1, compare=compare, forget=lambda: None)
        return m

    def found(self, **other):
        return SimpleNamespace(**{'place': 1, 'ago_seconds': 600.0, 'then': np.full((90, 160, 3), 200, np.uint8), 'seen': np.ones((12, 20), bool),
                                  'marks': [{'x': 80.0, 'y': 45.0, 'size': 10.0, 'strength': 5.0}], 'to_present': np.eye(3), 'reason': '', 'move': None} | other)

    def finish(self, m):
        m.asked[0].exception(timeout=10)

    def test_a_mark_moves_with_the_camera_from_the_picture_it_was_found_in(self):
        m = self.memory(lambda *a: self.found())
        frame = np.zeros((90, 160, 3), np.uint8)
        m.remember(frame, 0.0)
        m.step(frame, np.eye(3), 1.0)                   # just kept: not yet
        self.assertIsNone(m.asked)
        m.step(frame, np.eye(3), 6.0)
        self.finish(m)
        right = np.array([[1, 0, 3.0], [0, 1, 0], [0, 0, 1]])
        for k in range(4):
            m.step(frame, right, 6.1 + k / 30)
        self.assertIsNotNone(m.found)
        self.assertAlmostEqual((m.result[1] @ (80, 45, 1))[0], 92.0)
        m.step(frame, None, 6.3)                        # the camera could not be followed: nobody knows where the mark belongs
        self.assertIsNone(m.found)

    def test_nothing_is_compared_before_a_place_is_remembered_or_after_it_is_forgotten(self):
        asked = []
        m = self.memory(lambda *a: asked.append(a) or self.found())
        frame = np.zeros((90, 160, 3), np.uint8)
        m.step(frame, np.eye(3), 0.0)
        self.assertIsNone(m.asked)
        m.remember(frame, 0.0)
        m.step(frame, np.eye(3), 1.0)                   # just kept: not yet
        self.assertIsNone(m.asked)
        m.step(frame, np.eye(3), 6.0)
        self.finish(m)
        m.forget()
        m.step(frame, np.eye(3), 9.0)
        self.assertEqual((len(asked), m.found), (1, None))

    def test_what_was_asked_about_another_place_is_not_shown(self):
        for between in ('remember', 'forget'):
            go = threading.Event()
            m = self.memory(lambda *a: go.wait(10) and self.found(reason='not the same place'))
            frame = np.zeros((90, 160, 3), np.uint8)
            m.remember(frame, 0.0)
            m.step(frame, np.eye(3), 6.0)
            running = m.asked[0]
            if between == 'forget':
                m.forget()
                m.step(frame, np.eye(3), 6.1)
            m.remember(frame, 6.2)
            go.set()
            running.exception(timeout=10)
            for k in range(3):
                m.step(frame, np.eye(3), 6.3 + k / 30)
                self.assertIsNone(m.found)
            self.assertEqual(app.View._words(SimpleNamespace(memory=m), None, None), 'Place remembered')

    def test_rings_go_when_a_picture_cannot_be_worked_on(self):
        s, _ = Window.session(self)
        s.process(picture(), 0.0)
        s.memory.kept, s.memory.result = 1, (self.found(), np.eye(3))
        with mock.patch.object(s.engine, 'process', side_effect=RuntimeError('broken')), mock.patch('sys.stderr', io.StringIO()):
            s.process(picture(seed=2), 0.1)
        self.assertIsNone(s.memory.result)

    def test_then_is_off_after_forget_whatever_was_pressed(self):
        s, v = Window.session(self)
        s.process(picture(), 0.0)
        s.memory.kept = 1
        c = app.Controls(s, v, Window.SOURCE)
        for key in ('then', 'raw', 'forget', 'raw'):
            c.act(key)
        self.assertEqual(s.mode, 'done')

    def test_a_failure_is_said_in_the_window(self):
        def broken(*_):
            raise ValueError('no such size')
        m = self.memory(broken)
        frame = np.zeros((90, 160, 3), np.uint8)
        m.remember(frame, 0.0)
        with mock.patch('sys.stderr', io.StringIO()) as said:
            for k in range(3):
                m.began = -1e9
                m.step(frame, np.eye(3), 6.0 + k)
                self.finish(m)
            m.step(frame, np.eye(3), 9.0)
        self.assertEqual(said.getvalue().count('no such size'), 1)
        self.assertIn('no such size', app.View._words(SimpleNamespace(memory=m), None, None))

    def test_what_the_window_says(self):
        words = lambda **k: app.View._words(SimpleNamespace(memory=SimpleNamespace(failed='', advice='', fresh=False)), self.found(**k), None)
        self.assertEqual(words(), '1 looks different from 10 min ago')
        self.assertEqual(words(marks=[]), 'Nothing looks different from 10 min ago')
        self.assertEqual(words(reason='not the same place'), 'Cannot compare: not the same place')
        half = np.zeros((12, 20), bool)
        half[:6] = True
        self.assertIn('50% of the picture compared', words(seen=half, marks=[]))

    def test_the_way_to_fly_is_said_when_two_comparisons_agree(self):
        ways = iter([(-9.0, 0.0), None, (-9.0, 0.0), (0.0, 9.0), (1.0, 9.0), None])
        m = self.memory(lambda *a: self.found(move=next(ways)))
        frame, got = np.zeros((90, 160, 3), np.uint8), []
        m.remember(frame, 0.0)
        for k in range(7):
            m.began = -1e9
            m.step(frame, np.eye(3), 6.0 + k)
            if k < 6:
                self.finish(m)
            got.append(app.View._words(SimpleNamespace(memory=m), m.found, None) if m.found else '')
        self.assertEqual([x.rpartition('; ')[2] if ';' in x else '' for x in got], ['', '', '', '', '', 'move back', ''])

    def test_then_is_dark_where_nothing_can_be_said(self):
        s, v = Window.session(self)
        s.process(picture(), 0.0)
        half = np.zeros((48, 80), bool)
        half[:, :40] = True
        s.memory.kept, s.mode = 1, 'then'
        s.memory.result = self.found(then=np.full((384, 640, 3), 200, np.uint8), seen=half, marks=[]), np.eye(3)
        shown = v.render(s, (1280, 800), Window.SOURCE)
        x, y, w, h = v.video
        level = lambda k: float(np.median(shown[y + h // 3:y + h // 2, x + int(k * w)]))
        self.assertGreater(level(0.25), 190)
        self.assertLess(level(0.75), 80)


if __name__ == '__main__':
    unittest.main()
