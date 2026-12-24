"""One Vision: what must hold whatever the nets have learned.

The nets here have random weights.  Every promise that the operator relies on
(no invented brightness, no feedback into detection, honest failures) has to
come from the arithmetic around them.
"""
import math
import sys
import tempfile
import unittest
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
from one_vision_align import Fitter, History, scaled            # noqa: E402
from one_vision_ops import Plain                                # noqa: E402
import one_vision_ops as kernels                                # noqa: E402
from one_vision_engine import OneVision                         # noqa: E402
from one_vision_run import Net                                  # noqa: E402
from one_vision_tracks import Seen, Tracker, peaks              # noqa: E402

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
        for name, value in (('FRAME', (64, 96)), ('SMALLER', (32, 64)), ('WINDOW', 32)):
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
        stack, share, taps = torch.rand(1, 8, 64, 64), 5 * torch.randn(1, 32, 32, 32), 3 * torch.randn(1, 4 * zoom.TAPS, 32, 32)
        flat = zoom.merge(stack, share)
        self.assertTrue((flat <= stack.amax(1, keepdim=True) + 1e-5).all() and (flat >= stack.amin(1, keepdim=True) - 1e-5).all())
        out = zoom.filtered(flat, taps)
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
            share, taps = net(stack, torch.zeros(1, 16, 16, 16))
            self.assertLess(float((zoom.make(stack, share, taps) - zoom.merge(stack, share)).abs().max()), 1e-6)

    def test_sizes_of_the_answers(self):
        for name, (net, x, _, results) in coreml.parts().items():
            if name.startswith('watch'):
                x = torch.rand(1, 5, 64, 96), torch.rand(1, 6, 32, 48)
            if name == 'zoom':
                x = torch.rand(1, 8, 64, 64), torch.rand(1, 16, 32, 32)
            with torch.no_grad():
                out = net(*x)
            self.assertEqual(len(out), len(results))
            want = {'air': [(1, 2, 68, 120), (1, 5, 1, 1)], 'watch': [(1, 6, 16, 24), (1, 20, 16, 24)],
                    'zoom': [(1, 32, 32, 32), (1, 100, 32, 32)]}[name.split('_')[0]]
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
            pool = torch.nn.functional.avg_pool2d
            (back,), _ = Fitter(Plain(CPU)).fit(pool(now, 4), [pool(old, 4)], [np.eye(3)])
            self.assertGreater(self.error(np.eye(3), E), 0.4)
            self.assertLess(self.error(scaled(back, 0.25), E), 0.12)

    def test_an_exposure_change_is_told_from_a_move(self):
        # Exactly on a whole pixel, and off it.
        for E in (np.eye(3), np.array([[1, 0, 0.7], [0, 1, 0.4], [0, 0, 1.0]])):
            self.exposure(E)

    def exposure(self, E):
        now, old = self.shifted(E)
        pool = torch.nn.functional.avg_pool2d
        (back,), ((gain, more),) = Fitter(Plain(CPU)).fit(pool(now, 4), [pool(old * 0.9 + 6.0, 4)], [np.eye(3)])
        self.assertLess(self.error(scaled(back, 0.25), E), 0.12)
        self.assertAlmostEqual(gain, 0.9, delta=0.01)
        self.assertAlmostEqual(more, 6.0, delta=1.5)

    def test_a_worse_fit_is_not_taken(self):
        now, _ = self.shifted(np.eye(3))
        other = torch.from_numpy(texture(360, 640, seed=9)).float()[None, None]
        pool = torch.nn.functional.avg_pool2d
        (back,), _ = Fitter(Plain(CPU)).fit(pool(now, 4), [pool(other, 4)], [np.eye(3)])
        self.assertLess(self.error(scaled(back, 0.25), np.eye(3)), 6.0)

    def test_the_past_is_dropped_when_the_camera_is_lost(self):
        h = History(Plain(CPU))
        y, c = torch.zeros(1, 1, 64, 96), torch.zeros(1, 2, 32, 48)
        for i in range(30):
            h.add(None, y, c, i / 30.0, np.eye(3) if i else None)
        self.assertEqual([round(30 * (h.past[0].stamp - p.stamp)) for p in h.pick(watch.LAGS)], list(watch.LAGS))
        self.assertLessEqual(len(h.past), 19)
        h.add(None, y, c, 1.0, None)
        self.assertEqual(len(h.past), 1)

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
        t, rng = Tracker(), np.random.default_rng(1)
        for i in range(90):
            way = rng.uniform(0, 6.3)
            thing = (100 + rng.normal(0, 1), 90 + rng.normal(0, 1), 1.5 * math.cos(way), 1.5 * math.sin(way), 10, 0.6)
            self.assertEqual(t.update(cues([thing]), np.eye(3), i / 30.0, self.SHAPE), [])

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

    def test_what_is_shown_does_not_reach_the_movement_net(self):
        got = {}
        for look in ('natural', 'night'):
            e, got[look] = self.engine(look=look), []
            ask = e.nets['watch']
            listen = mock.Mock(side_effect=lambda *x, k=got[look], n=ask: (k.append([v.clone() for v in x]), n(*x))[1])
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
        self.assertAlmostEqual(e.where[0], 300 - 24, delta=1.0)
        self.assertAlmostEqual(r.zoom.x, 300 - 24, delta=1.5)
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
            r = e.process(picture(), 0.034)
        self.assertTrue(r.zoom.lost)
        self.assertEqual(r.zoom.note, 'TARGET LOST')
        self.assertAlmostEqual(r.zoom.x, 300, delta=1.5)

    def test_wrong_input_is_refused(self):
        with self.assertRaises(ValueError):
            self.engine().process(np.zeros((100, 100), np.uint8))


class Running(SmallExamples):
    def test_missing_weights_stop_visibly(self):
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(FileNotFoundError):
            Net('air', 'cpu', empty)

    def test_a_processor_with_another_answer_is_refused(self):
        class Model:
            def __init__(self, path, compute_units):
                self.wrong = compute_units == 'CPU_AND_NE'

            def get_compiled_model_path(self):
                made = Path(home) / 'made.mlmodelc'
                made.mkdir(exist_ok=True)
                return str(made)

            def predict(self, feed):
                with torch.no_grad():
                    maps, numbers = truth(torch.from_numpy(feed['picture']), torch.from_numpy(feed['guess']))
                return {'maps': maps.numpy() + 0.5 * self.wrong, 'numbers': numbers.numpy()}
        truth = coreml.parts(Folder.get(), ('air',))['air'][0]
        (Folder.get() / 'one_vision_air.mlpackage').mkdir(exist_ok=True)
        self.addCleanup((Folder.get() / 'one_vision_air.mlpackage').rmdir)
        fake = SimpleNamespace(models=SimpleNamespace(MLModel=Model, CompiledMLModel=Model),
                               ComputeUnit=SimpleNamespace(CPU_AND_NE='CPU_AND_NE', CPU_AND_GPU='CPU_AND_GPU'))
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(sys.modules, coremltools=fake), \
                mock.patch.object(run, 'CACHE', Path(home) / 'kept'):
            net = Net('air', 'cpu', Folder.get())
            self.assertEqual(len(list((Path(home) / 'kept').glob('*/one_vision_air.mlmodelc'))), 1)
        self.assertEqual(net.report['neural engine']['not used'], 'its answer differs')
        self.assertNotEqual(net.kind, 'neural engine')
        self.assertNotIn('not used', net.report['gpu (Core ML)'])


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
                    return lambda *a, threads: run(*a, threads=threads * 3 // 4 if k == name else threads)
            with self.assertRaises(RuntimeError, msg=name):
                kernels.verify(kernels.Fused(CPU, Broken()))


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
        return s, app.View()

    SOURCE = SimpleNamespace(live=False, name='x', status='', ended=False)

    def test_every_control_works_on_a_drawn_window(self):
        s, v = self.session()
        c = app.Controls(s, v)
        self.assertEqual(v.render(s, (1600, 960), self.SOURCE).shape, (960, 1600, 3))
        s.process(picture(), 0.0)
        for name in ('look', 'compare', 'raw', 'raw', 'marks', 'marks', 'more', 'closer', 'large', 'next', 'calm', 'release', 'reset'):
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


if __name__ == '__main__':
    unittest.main()
