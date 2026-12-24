"""Contracts of Clear Air: the solver, the renderer, the memory and the operator app."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import clear_air_app as app
import clear_air_atmosphere as air_model
import clear_air_selftest as scene
from clear_air_engine import ClearAir, encode, linear
from clear_air_memory import SceneMemory
from m5_field_launch import CLEAR_AIR, mission_arguments

SIZE = dict(h=216, w=384, margin=24)


def hazy_frame(near=0.35, far=1.9, seed=3, noise=0.5):
    J = scene.ground(seed=seed, **SIZE)[24:-24, 24:-24]
    tau = scene.depth(*J.shape[:2], near, far)
    frame, t = scene.behind_air(J, tau, noise=noise)
    return frame, t, J


class Solver(unittest.TestCase):
    def test_recovers_known_air_without_sky(self):
        J = scene.ground(margin=0)
        tau = scene.depth(*J.shape[:2], 0.1, 0.8)
        frame, t = scene.behind_air(J, tau)
        got = air_model.solve(frame)
        veil = cv2.resize(1 - t[..., 1], got.veil.shape[::-1], interpolation=cv2.INTER_AREA)
        self.assertLess(float(np.sqrt(np.mean((got.veil - veil) ** 2))), 0.03)
        self.assertLess(float(np.max(np.abs(got.airlight / scene.AIR - 1))), 0.08)

    def test_envelope_is_the_largest_bounded_slope_minorant(self):
        rng = np.random.default_rng(1)
        level = rng.random((9, 13)).astype(np.float32)
        got = air_model.envelope(level, np.zeros_like(level), 0.05, 0.05, 0.0)
        y, x = np.mgrid[0:9, 0:13]
        # Steps are king moves with cost |dx| + |dy|, so the exact answer is a min over the 1-norm cone.
        exact = np.min(level.ravel()[None] + 0.05 * (np.abs(y.ravel()[:, None] - y.ravel()) +
                                                     np.abs(x.ravel()[:, None] - x.ravel())), axis=1).reshape(9, 13)
        self.assertTrue(np.all(got <= level + 1e-6))
        self.assertTrue(np.all(got >= exact - 1e-6))
        self.assertLess(float((got - exact).max()), 0.02)

    def test_sky_and_ground(self):
        frame, _, _ = hazy_frame()
        self.assertLess(air_model.solve(frame).sky_fraction, 0.01)
        frame[:70] = np.clip(np.random.default_rng(0).normal(214, 0.6, (70, 384, 3)), 0, 255).astype(np.uint8)
        self.assertAlmostEqual(air_model.solve(frame).sky_fraction, 70 / 216, delta=0.06)

    def test_odd_inputs_stay_finite(self):
        for frame in (np.zeros((120, 160, 3), np.uint8), np.full((121, 163, 3), 255, np.uint8),
                      np.random.default_rng(0).integers(0, 256, (90, 200, 3), dtype=np.uint8)):
            got = air_model.solve(frame)
            for value in (got.airlight, got.veil, got.plane, got.tint):
                self.assertTrue(np.isfinite(value).all())
            self.assertLessEqual(float(got.veil.max()), air_model.MAX_VEIL + 1e-6)

    def test_one_odd_frame_does_not_move_the_state(self):
        frame, _, _ = hazy_frame()
        model = air_model.Atmosphere(every=1)
        for i in range(5):
            before = model.update(frame, i / 30).airlight.copy()
        after = model.update(np.full_like(frame, 250), 5 / 30).airlight
        self.assertLess(float(np.max(np.abs(np.log(after / before)))), 0.05)


class Renderer(unittest.TestCase):
    def test_transfer_curves_are_inverse(self):
        x = torch.linspace(0, 1, 501)
        self.assertLess(float((encode(linear(x)) - x).abs().max()), 1e-3)

    def test_strength_zero_is_the_decoded_picture(self):
        frame, _, _ = hazy_frame()
        out = ClearAir('cpu', strength=0.0).process(frame, 0.0).image
        self.assertTrue(np.array_equal(out, frame))
        self.assertIsNot(out, frame)

    def test_input_is_never_modified(self):
        frame, _, _ = hazy_frame()
        keep = frame.copy()
        engine = ClearAir('cpu')
        engine.process(frame, 0.0)
        engine.process(frame, 0.03)
        self.assertTrue(np.array_equal(frame, keep))

    def test_far_contrast_returns_and_follows_truth(self):
        J = scene.ground(margin=0)
        tau = scene.depth(*J.shape[:2], 0.35, 1.9)
        frame, _ = scene.behind_air(J, tau)
        out, far = ClearAir('cpu').process(frame, 0.0).image, tau > 1.0
        self.assertGreater(scene.spread(out, far), 2.0 * scene.spread(frame, far))
        self.assertGreater(scene.correlation(out, (scene.encode(J) * 255).astype(np.uint8), far), 0.8)

    def test_odd_sizes_and_size_change(self):
        engine = ClearAir('cpu')
        for h, w in ((217, 385), (180, 321), (64, 96)):
            frame = cv2.resize(hazy_frame()[0], (w, h), interpolation=cv2.INTER_AREA)
            for i in range(2):
                self.assertEqual(engine.process(frame, i / 30).image.shape, (h, w, 3))

    def test_rejects_what_it_cannot_handle(self):
        for bad in (None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32)):
            with self.assertRaises(ValueError):
                ClearAir('cpu').process(bad)

    def test_unavailable_gpu_stops_instead_of_running_on_cpu(self):
        with patch('torch.backends.mps.is_available', return_value=False):
            with self.assertRaises(app.G.BackendError):
                ClearAir('mps', require_mps=True)


class Memory(unittest.TestCase):
    def test_a_faint_mover_is_not_averaged_away(self):
        """Six code units over 6x6 pixels crossing a still scene stay visible."""
        memory, base = SceneMemory(torch.device('cpu')), torch.full((1, 3, 80, 120), 0.5)
        rng = torch.Generator().manual_seed(0)
        for i in range(24):
            x = base + torch.randn(base.shape, generator=rng) * 0.6 / 255
            x[..., 40:46, 10 + 4 * i:16 + 4 * i] += 6 / 255
            out, _ = memory.update(x, np.eye(3))
        at = 10 + 4 * 23
        contrast = float((out[..., 41:45, at + 1:at + 5].mean() - 0.5) * 255)
        self.assertGreater(contrast, 5.0)
        wake = float((out[..., 41:45, 20:at - 14].mean() - 0.5) * 255)
        self.assertLess(abs(wake), 0.5)

    def test_lost_registration_shows_the_new_frame(self):
        memory = SceneMemory(torch.device('cpu'))
        memory.update(torch.rand(1, 3, 40, 60), None)
        new = torch.rand(1, 3, 40, 60)
        out, looks = memory.update(new, None)
        self.assertTrue(torch.equal(out, new))
        self.assertEqual(float(looks.max()), 1.0)

    def test_a_long_pan_rekeys_and_stays_registered(self):
        J = cv2.resize(scene.ground(seed=5, **SIZE), None, fx=2, fy=2)
        truth = (np.clip(scene.encode(J), 0, 1)).astype(np.float32)
        memory, out = SceneMemory(torch.device('cpu')), None
        for i in range(30):
            view = truth[40:240, 20 + 3 * i:340 + 3 * i]
            x = torch.from_numpy(view.copy()).permute(2, 0, 1)[None]
            step = np.array([[1, 0, -3.0], [0, 1, 0], [0, 0, 1]])
            out, looks = memory.update(x, step if i else None)
        self.assertGreaterEqual(memory.rekeys, 3)
        self.assertLess(float((out - x)[..., 8:-8, 8:-8].abs().mean() * 255), 0.6)
        self.assertGreater(float(looks[..., 8:-8, 8:200].median()), 6.0)


class OperatorApp(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.session = app.Session('cpu', captures=Path(self.folder.name) / 'captures')
        self.addCleanup(self.session.close)
        self.view = app.View()
        self.controls = app.Controls(self.session, self.view)
        self.frame = hazy_frame()[0]

    def show(self, size=(960, 576)):
        self.controls.canvas = self.view.render(self.session, size, None)
        return self.controls.canvas

    def test_launcher_policy_requires_the_gpu(self):
        self.assertEqual(mission_arguments(CLEAR_AIR), ['--device', 'mps', '--require-mps'])
        self.assertTrue((Path(app.__file__).parent / CLEAR_AIR).is_file())

    def test_every_key_and_button_works_before_and_after_video(self):
        for _ in range(2):
            self.show()
            for code in list(self.controls.KEYS):
                self.controls.key(code)
            for name, (x, y, w, h) in list(self.view.buttons):
                self.controls.mouse(cv2.EVENT_LBUTTONDOWN, x + w // 2, y + h // 2)
            self.show()
            self.session.process(self.frame, self.session.frames / 30)
        self.assertTrue(self.controls.quit)

    def test_space_shows_the_untouched_frame(self):
        self.session.process(self.frame, 0.0)
        self.controls.key(ord(' '))
        size = (self.frame.shape[1], self.frame.shape[0] + 36)
        with patch.object(app, 'chip', lambda *a, **k: 0):
            canvas = self.show((640, 396))
        x, y, w, h = self.view.video
        want = cv2.resize(self.frame, (w, h), interpolation=cv2.INTER_LINEAR if w > size[0] else cv2.INTER_AREA)
        self.assertTrue(np.array_equal(canvas[y:y + h, x:x + w], want))
        self.controls.key(ord(' '))
        self.assertEqual(self.session.mode, 'clear')

    def test_click_zooms_to_that_point_and_back(self):
        self.session.process(self.frame, 0.0)
        self.show()
        x, y, w, h = self.view.video
        for event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
            self.controls.mouse(event, x + 3 * w // 4, y + h // 4)
        fx, fy, fw, fh = self.session.region()
        self.assertAlmostEqual((fx + fw / 2) / self.frame.shape[1], 0.75, delta=0.02)
        self.assertAlmostEqual((fy + fh / 2) / self.frame.shape[0], 0.25, delta=0.02)
        for event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
            self.controls.mouse(event, x + w // 2, y + h // 2)
        self.assertEqual(self.session.zoom, 1.0)

    def test_save_keeps_the_raw_frame_exactly(self):
        self.session.process(self.frame, 0.0)
        self.show()
        self.controls.act('save')
        self.session.saver.close()
        folder = Path(self.session.saver.saved[0])
        self.assertTrue(np.array_equal(cv2.imread(str(folder / 'raw.png')), self.frame))
        details = json.loads((folder / 'frame.json').read_text())
        self.assertEqual(set(details['sha256']), {'raw.png', 'clear.png', 'air_map.png', 'view.png'})

    def test_replay_of_a_recording_writes_a_receipt(self):
        clip = Path(self.folder.name) / 'clip.avi'
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'MJPG'), 30, self.frame.shape[1::-1])
        for _ in range(6):
            writer.write(self.frame)
        writer.release()
        out = Path(self.folder.name) / 'run'
        args = app.build_parser().parse_args(['--source', str(clip), '--headless', '--device', 'cpu',
                                              '--output-dir', str(out)])
        with patch('builtins.print'):
            app.run(args)
        receipt = json.loads((out / 'receipt.json').read_text())
        self.assertEqual(receipt['frames_processed'], 6)
        self.assertTrue(receipt['source_closed'])


if __name__ == '__main__':
    unittest.main()
