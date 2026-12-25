"""Contracts of Clear Air: the solver, the renderer, the memory and the operator app."""
import json
import math
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import clear_air_app as app
import clear_air_atmosphere as air_model
import clear_air_ops as ops
import clear_air_selftest as scene
import clear_air_validation as scoring
from clear_air_engine import ClearAir, Tone
from clear_air_memory import SceneMemory
from clear_air_ops import encode, linear, shoulder
from m5_field_launch import CLEAR_AIR, mission_arguments

SIZE = dict(h=216, w=384, margin=24)


def encode_transfer(x):
    return encode(torch.from_numpy(np.asarray(x, np.float32))).numpy()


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

    def test_ground_fading_into_thick_haze_is_not_sky(self):
        """It gets brighter and smoother all the way up, but nowhere is there a skyline."""
        up = np.linspace(1, 0, 216)[:, None]
        for dark in (1.0, 0.4):
            for near, far, bend in ((0.3, 3.0, 2), (0.3, 4.0, 3), (0.5, 2.6, 3)):
                J = dark * scene.ground(seed=3, **SIZE)[24:-24, 24:-24]
                tau = np.repeat(near + (far - near) * up ** bend, 384, axis=1).astype(np.float32)
                frame, _ = scene.behind_air(J, tau)
                self.assertLess(air_model.solve(frame).sky_fraction, 0.01, (dark, near, far))

    def test_smoke_without_a_skyline_shows_its_own_colour(self):
        """The ground is lost in the air at the top, so the air is seen there and not guessed;
        a pale field brighter than it is no haze, and traces of compression in it stay small."""
        up = np.linspace(1, 0, 216)[:, None]
        J = scene.ground(seed=3, **SIZE)[24:-24, 24:-24].copy()
        J[130:180, 250:350] = (0.55, 0.62, 0.60)
        y, x = np.mgrid[0:216, 0:384]
        for air, bend, far in (((0.24, 0.30, 0.36), 2, 3.0), ((0.31, 0.30, 0.29), 2, 4.0), ((0.35, 0.45, 0.55), 3, 5.0)):
            air = np.array(air, np.float32)
            frame, _ = scene.behind_air(J, np.repeat(0.3 + far * up ** bend, 384, axis=1).astype(np.float32), air=air)
            cells = air_model._Cells(frame)
            self.assertGreater(float(air_model.haziest(cells, np.ones(cells.shape, bool))[1]), 1.02 * air[1])
            self.assertLess(float(np.max(np.abs(air_model.solve(frame).airlight / air - 1))), 0.06, air)
            top = np.median(frame[:16], (0, 1)).round() + ((x // 16 + y // 16) % 2)[:16, :, None]
            frame[:16] = top.astype(np.uint8)
            engine = ClearAir('cpu')
            engine.process(frame)
            out = engine.process(frame).image[3:12, 8:-8].astype(np.float32)
            self.assertLess(float(out.std((0, 1)).max()), 3.0, air)

    def test_smoke_in_a_dark_picture_keeps_its_colour(self):
        """The camera is closed down, no sky, and ground can be seen everywhere: the air must not be
        taken for daylight-bright, which makes the smoke a thin blue veil and turns the ground ochre."""
        smoke = np.array((0.35, 0.45, 0.55), np.float32)
        up = np.linspace(1, 0, 216)[:, None]
        tau = np.repeat(0.5 + 0.8 * up ** 2, 384, axis=1).astype(np.float32)
        for exposure in (0.2, 0.35):
            J = exposure * scene.ground(seed=3, **SIZE)[24:-24, 24:-24]
            frame, _ = scene.behind_air(J, tau, air=exposure * smoke)
            air = air_model.solve(frame).airlight
            self.assertLess(air[1] / (exposure * smoke[1]), 2.5, exposure)
            self.assertLess(air[0] / air[2], 0.85, exposure)          # the smoke is 0.64; daylight haze 1.17

    def test_the_veil_colour_is_found_whatever_the_ground_leaks_into_it(self):
        """The darkest level of a window holds some of the ground's own colour, and how much is not known."""
        rng = np.random.default_rng(5)
        air = np.array((0.64, 1.0, 1.22))
        for leak in (0.0, 0.15, 0.3, 0.45):
            veil = rng.uniform(0.10, 0.30, 400)[:, None] * air
            ground = rng.uniform(0.03, 0.15, 400)[:, None] * np.exp(rng.normal((-0.6, 0.0, 0.3), 0.25, (400, 3)))
            seen, error, _ = air_model.veil_colour(veil + leak * ground, veil + ground)
            self.assertLess(float(np.abs(seen - np.log(air[[0, 2]])).max()), 0.05, leak)
            self.assertLess(error, 0.12, leak)

    @staticmethod
    def _colour_taken(frame, air, t):
        """Colour of the light the solver takes out against that of the light the air added, log."""
        got = air_model.solve(frame)
        taken = (got.airlight * (1 - (1 - got.veil[..., None]) ** got.gamma)).mean((0, 1))
        added = (air * (1 - t)).mean((0, 1))
        return float(np.abs(np.log(taken / taken[1]) - np.log(added / added[1])).max())

    def test_smoke_over_dry_grass_does_not_turn_ochre(self):
        """Warm ground of many shades in thin smoke: the light taken out has the smoke's colour, not that
        of blue haze."""
        smoke = np.array((0.35, 0.45, 0.55), np.float32)
        warm = scene.ground(seed=3, **SIZE)[24:-24, 24:-24] * np.array((0.8, 1.0, 1.25), np.float32)
        tau = scene.depth(*warm.shape[:2], 0.25, 0.7)
        for exposure in (1.0, 0.3):
            frame, t = scene.behind_air(exposure * warm, tau, air=exposure * smoke)
            self.assertLess(self._colour_taken(frame, exposure * smoke, t), 0.12, exposure)

    def test_ground_of_one_colour_does_not_colour_the_air(self):
        """A lawn or red soil with nothing dark on it: all windows agree, on the ground's colour.  Air is
        never green, and what looks like the ground is no proof of smoke.  A share of what was seen,
        ``AS_SEEN``, is let through on purpose; following it all the way gives 0.26 to 0.38."""
        plain = 0.15 + 0.2 * scene.ground(seed=3, **SIZE)[24:-24, 24:-24].mean(2, keepdims=True)
        for name, colour in (('lawn', (0.40, 1.0, 0.70)), ('red soil', (0.60, 1.0, 1.9))):
            for near, far in ((0.15, 0.4), (0.4, 0.9)):
                frame, t = scene.behind_air(plain * np.array(colour, np.float32), scene.depth(*plain.shape[:2], near, far))
                self.assertLess(self._colour_taken(frame, scene.AIR, t), 0.20, (name, near))

    def test_colour_behind_thick_air_is_not_made_up(self):
        """Where little of the ground's light gets through, a small error in the air's colour must not
        come out as a coloured field."""
        frame, _, _ = hazy_frame(near=0.5, far=3.0)
        cells = air_model._Cells(frame)
        got = air_model.solve(frame)
        wrong = got.airlight * np.array((1.06, 1.0, 0.96))
        air = air_model.measure_veil(cells, wrong, got.alpha, got.plane, got.sky)
        far = air.veil > np.quantile(air.veil, 0.9)
        share = 1 - (1 - air.veil[..., None]) ** air.gamma
        plain = ((cells.mean - air.airlight * share) / (1 - share))[far].mean(0)
        shown = ((cells.mean - air.airlight * (share + air.tint)) / (1 - share))[far].mean(0)
        cast = lambda c: float(np.abs(c - c[1]).max())
        self.assertGreater(cast(plain), 0.05)                         # it would be a yellow field
        self.assertLess(cast(shown), 0.6 * cast(plain))      # without the rule the two are equal

    def test_smooth_ground_at_the_top_is_not_taken_for_air(self):
        """A lake or a pale lot seen from above has an edge; ground lost in air has none."""
        for far in (0.5, 1.0, 2.0):
            clean, _, _ = hazy_frame(near=0.3, far=far)
            for level in (None, 60, 90, 120, 150, 180, 200):
                frame = clean.copy()
                if level is not None:
                    frame[:40] = level
                self.assertLess(air_model.lost_in_air(air_model._Cells(frame))[1], 0.05, (far, level))

    def test_a_sliver_of_blue_sky_does_not_colour_the_air(self):
        """A roof or a tree close by meets the sky, not the air at the horizon."""
        frame, _, _ = hazy_frame(near=0.35, far=1.4)
        plain = air_model.solve(frame).airlight
        frame[:11] = np.clip(np.random.default_rng(0).normal([232, 205, 188], 0.6, (11, 384, 3)), 0, 255).astype(np.uint8)
        got = air_model.solve(frame)
        self.assertGreater(got.sky_fraction, 0.02)          # still kept as sky
        self.assertLess(float(np.abs(got.airlight / plain - 1).max()), 0.12)

    def test_odd_inputs_stay_finite(self):
        for frame in (np.zeros((120, 160, 3), np.uint8), np.full((121, 163, 3), 255, np.uint8),
                      np.random.default_rng(0).integers(0, 256, (90, 200, 3), dtype=np.uint8)):
            got = air_model.solve(frame)
            for value in (got.airlight, got.veil, got.plane, got.tint):
                self.assertTrue(np.isfinite(value).all())
            self.assertLessEqual(float(got.veil.max()), air_model.MAX_VEIL + 1e-6)

    def test_one_dark_point_is_felt_across_the_picture(self):
        level = np.full((104, 240), 0.9, np.float32)
        level[50, 3] = 0.0
        got = air_model.envelope(level, np.zeros_like(level), 0.003, 0.003, 0.0)
        self.assertLess(float(np.abs(np.diff(got, axis=1)).max()), 0.0031)
        self.assertAlmostEqual(float(got[50, 233]), 0.69, delta=0.01)

    def test_sky_does_not_flicker(self):
        """Findings that flip around the detection limit leave the sky alone."""
        frame, _, _ = hazy_frame()
        frame[:70] = np.clip(np.random.default_rng(0).normal(214, 0.6, (70, 384, 3)), 0, 255).astype(np.uint8)
        real, model, seen = air_model.find_sky, air_model.Atmosphere(every=1), []
        for i in range(30):
            weak = lambda small, noise: (real(small, noise)[0], 0.30 if i % 2 else 0.40)
            with patch.object(air_model, 'find_sky', weak):
                seen.append(model.update(frame, i / 30).sky_fraction)
        self.assertGreater(min(seen), 0.25)
        self.assertLess(max(seen) - min(seen), 0.03)

    def test_the_veil_follows_the_camera(self):
        frame, _, _ = hazy_frame()
        model = air_model.Atmosphere()
        first = model.update(frame, 0.0).veil.copy()
        shift = np.array([[1, 0, 16.0], [0, 1, 0], [0, 0, 1]])
        got = model.update(np.roll(frame, 16, 1), 1 / 30, motion=lambda: shift).veil
        self.assertLess(float(np.abs(got[:, 8:] - first[:, :-8]).mean()), 0.02)     # 2 pixels a cell

    def test_the_ramp_moves_with_the_camera(self):
        """Magnified about the middle, the same ground has a ramp half as steep."""
        double = np.array([[2.0, 0, -(384 - 1) / 2], [0, 2.0, -(216 - 1) / 2], [0, 0, 1]])
        got = air_model.move_plane(np.array([3.0, 0.4, 2.0]), double, (216, 384, 3))
        self.assertTrue(np.allclose(got, [3.0, 0.2, 1.0], atol=1e-6))

    @staticmethod
    def _against_the_sky(depth, cloud=0.0, things=True):
        """Hazy ground under a pale sky.  A tree and a mast on the ground reach
        above the skyline at row 90; a dark cloud stands beside them."""
        J = scene.ground(seed=3, **SIZE)[24:-24, 24:-24]
        h, w = J.shape[:2]
        tau = np.full((h, w), 40.0, np.float32)
        tau[90:] = scene.depth(h - 90, w, 0.5, 2.6)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        tree = ((x - 110) / 42) ** 2 + ((y - 62) / 34) ** 2 < 1.0
        mast = (np.abs(x - 210) < 3) & (y > 20) & (y < 95)
        there = (tree | mast) & things
        J, tau = np.where(there[..., None], 0.01, J), np.where(there, np.float32(depth), tau)
        soft = cloud * np.exp(-((x - 0.8 * w) / 40) ** 2 - ((y - 78) / 20) ** 2) * (y < 90)
        # The cloud is far behind the air, so it is light that arrives and not a surface.
        frame, t = scene.behind_air(J.astype(np.float32), tau)
        light = air_model.decode_transfer(frame / 255.0) * (1.0 - np.where(there, 0.0, soft))[..., None]
        return np.clip(scene.encode(light) * 255 + 0.5, 0, 255).astype(np.uint8), there & (y < 86)

    def test_things_standing_against_the_sky_are_cleared(self):
        for depth in (0.5, 1.1, 1.8):
            frame, things = self._against_the_sky(depth, cloud=0.12)
            got = air_model.solve(frame)
            cover = cv2.resize(things.astype(np.float32), got.sky.shape[::-1], interpolation=cv2.INTER_AREA)
            open_sky = cv2.dilate(cover, np.ones((3, 3), np.uint8)) < 0.01
            open_sky[int(got.sky.shape[0] * 80 / frame.shape[0]):] = False
            self.assertGreater(float(np.mean(got.sky[cover > 0.99] < 0.5)), 0.97, depth)
            self.assertGreater(float(np.mean(got.sky[open_sky] > 0.5)), 0.97, depth)
            self.assertAlmostEqual(float(np.median(got.veil[cover > 0.99])), 1 - np.exp(-depth), delta=0.12)

    def test_a_dark_cloud_is_not_a_thing_on_the_ground(self):
        for cloud in (0.1, 0.25, 0.4):
            frame, _ = self._against_the_sky(1.0, cloud=cloud, things=False)
            small = air_model._Cells(frame).small
            sky, confidence = air_model.find_sky(small)
            self.assertGreater(confidence, 0.35)
            self.assertLess(float(np.mean(sky - air_model.outline(small, sky))), 0.002, cloud)

    def test_the_air_is_never_darker_than_the_haziest_ground(self):
        """Ground that a zoom brings into view must not come out brighter than white."""
        near, far = hazy_frame(near=0.2, far=0.5)[0], hazy_frame(near=1.0, far=2.6)[0]
        model = air_model.Atmosphere()
        for i in range(8):
            model.update(near, i / 30, motion=lambda: np.eye(3))
        model.state['airlight'] = model.state['airlight'] * 0.6
        model.goal = dict(model.state)
        for i in (8, 9):
            got = model.update(far, i / 30, motion=lambda: np.eye(3))
        seen = air_model.haziest(air_model._Cells(far), np.ones(got.veil.shape, bool))
        self.assertTrue(np.all(got.airlight >= seen - 1e-6))

    def test_automatic_exposure_does_not_change_the_air(self):
        frame, _, _ = hazy_frame()
        model, still = air_model.Atmosphere(), lambda: np.eye(3)
        for i in range(8):
            first = model.update(frame, i / 30, motion=still)
        brighter = encode_transfer(np.clip(air_model.decode_transfer(frame / 255.0) * 1.25, 0, 1))
        brighter = np.clip(255 * brighter + 0.5, 0, 255).astype(np.uint8)
        second = model.update(brighter, 8 / 30, motion=still)
        self.assertAlmostEqual(second.airlight[1] / first.airlight[1], 1.25, delta=0.03)
        self.assertLess(float(np.abs(second.veil - first.veil).max()), 0.03)

    def test_the_ground_ramp_never_thickens_towards_the_camera(self):
        """A bright lake in front of dark trees is not thick air close by."""
        for lake in (0.2, 0.35, 0.5):
            J = scene.ground(seed=3, **SIZE)[24:-24, 24:-24]
            J[100:] = lake * np.linspace(0.9, 1.1, 116, dtype=np.float32)[:, None, None]
            frame, _ = scene.behind_air(J, np.full((216, 384), 0.45, np.float32))
            got = air_model.solve(frame)
            self.assertGreaterEqual(got.plane[2], 0.0)
            self.assertLess(float(got.veil[-10:].mean() - got.veil[55:65].mean()), 0.03, lake)

    def test_flying_nearer_is_not_taken_for_an_exposure_change(self):
        rng = np.random.default_rng(2)
        J, airlight = 0.02 + 0.3 * rng.random(4000), 0.68
        t0 = 0.25 + 0.5 * rng.random(4000)
        for air_step, exposure in ((0.004, 1.0), (-0.01, 1.0), (0.0, 1.01), (0.0, 0.97), (0.0, 1.3)):
            old = J * t0 + airlight * (1 - t0)
            t1 = t0 * np.exp(air_step)
            new = exposure * (J * t1 + airlight * (1 - t1)) * np.exp(rng.normal(0, 0.004, 4000))
            new[:400] *= 1.5                            # something moved there
            self.assertAlmostEqual(air_model.exposure_change(old, new), exposure, delta=0.002)

    def test_start_over_forgets_the_flight(self):
        frame, _, _ = hazy_frame()
        engine = ClearAir('cpu')
        engine.atmosphere.usual = 0.1
        engine.reset()
        self.assertIsNone(engine.atmosphere.usual)
        engine.process(frame, 0.0)

    def test_a_bird_does_not_thin_the_air_behind_it(self):
        frame, _, _ = hazy_frame()
        clean = air_model.solve(frame)
        marked = frame.copy()
        marked[24:32, 200:210] = 4
        got = air_model.solve(marked)
        self.assertLess(float(np.abs(got.veil - clean.veil).max()), 0.08)

    def test_one_odd_frame_does_not_move_the_state(self):
        frame, _, _ = hazy_frame()
        model = air_model.Atmosphere(every=1)
        for i in range(5):
            before = model.update(frame, i / 30).airlight.copy()
        after = model.update(np.full_like(frame, 250), 5 / 30).airlight
        self.assertLess(float(np.max(np.abs(np.log(after / before)))), 0.05)


class Scoring(unittest.TestCase):
    def test_the_recordings_own_times_are_used(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fifty.mp4'
            frames = [np.full((64, 96, 3), 40 + i, np.uint8) for i in range(30)]
            back, _ = scoring.through_link(frames, path, 50)
        self.assertAlmostEqual(back.rate, 50.0, delta=0.5)
        self.assertAlmostEqual(back.times[25], 0.5, delta=0.01)
        self.assertEqual(back.mended, 0)

    def test_times_rounded_to_a_millisecond_do_not_change_the_rate(self):
        for rate in (15.0, 25.0, 30.0, 50.0, 60.0):
            stamps = [round(i / rate, 3) for i in range(90)]
            self.assertEqual(scoring.Clip([None] * 90, stamps).rate, rate)
        gap = [0.0, 0.033, 0.067, 0.1, 1.1, 1.133, 1.167, 1.2]
        self.assertEqual(scoring.Clip([None] * 8, gap).rate, 30.0)

    def test_times_that_do_not_go_forward_are_mended_and_counted(self):
        clip = scoring.Clip([None] * 5, [2.0, 2.04, 2.04, 2.02, 2.06])
        self.assertEqual(clip.mended, 2)
        self.assertTrue(all(b > a for a, b in zip(clip.times, clip.times[1:])))
        self.assertAlmostEqual(clip.times[1], 0.04)

    def test_every_case_gets_a_file_name_of_its_own(self):
        called = scoring.tags(['a/flight.mp4', 'a/flight.mp4@30', 'a/flight.mp4@30.5', 'b/flight.mp4'])
        self.assertEqual(len(set(called.values())), 4)
        self.assertEqual(called['a/flight.mp4'], 'flight')
        with self.assertRaises(SystemExit):
            scoring.tags(['a/flight.mp4@3', 'a/flight.mp4@3'])
        with self.assertRaises(SystemExit):
            scoring.tags(['b/flight.mp4', 'a/flight.mp4', 'a/flight.mp4@0'])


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

    def test_a_damaged_frame_does_not_disturb_the_rest(self):
        engine, frame = ClearAir('cpu'), hazy_frame()[0]
        for i in range(8):
            shot = np.clip(frame + np.random.default_rng(i).normal(0, 0.6, frame.shape) + 0.5, 0, 255).astype(np.uint8)
            if i == 6:
                shot[100:] = 0
            out = engine.process(shot, i / 30)
            if i == 5:
                before = out.image[:80].astype(int)
            elif i > 5:
                self.assertLess(float(np.abs(out.image[:80] - before).mean()), 3.0)
        self.assertGreater(out.stacked, 4.0)

    def test_the_first_frame_after_a_jump_is_not_black(self):
        """One frame cannot tell damage from a new view, so it is shown with the old air; that air
        must not take more light than the frame has."""
        old = hazy_frame(near=0.3, far=2.6)[0]
        new = hazy_frame(near=0.5, far=0.9, seed=9)[0][::-1].copy()
        engine = ClearAir('cpu')
        for i in range(6):
            engine.process(old, i / 30)
        with patch.object(engine.atmosphere, 'contradicted', return_value=0.0), \
                patch('clear_air_engine.SCENE_CHANGE', 1.0):
            learned = engine.atmosphere.last
            out = engine.process(new, 0.2).image
            self.assertIs(engine.atmosphere.last, learned)
        black = lambda x: float((x.max(-1) < 12).mean())
        self.assertLess(black(out), black(new) + 0.02)
        self.assertGreater(float(out[:60].mean()), 0.6 * float(new[:60].mean()))

    def test_light_the_camera_held_back_is_given_back(self):
        """An automatic exposure darkens a hazy picture; clearing a pale scene must not leave it dark."""
        J = np.minimum(4.0 * scene.ground(seed=3, **SIZE)[24:-24, 24:-24] + 0.10, 0.95)
        for far in (0.8, 1.4):
            t = np.exp(-scene.depth(*J.shape[:2], 0.4, far)[..., None])
            seen = J * t + scene.AIR * (1.0 - t)
            seen *= J[..., 1].mean() / seen[..., 1].mean()
            code = encode(torch.from_numpy(np.stack([seen, J]).astype(np.float32))).numpy() * 255.0
            frame = np.clip(code[0] + np.random.default_rng(0).normal(0, 0.5, J.shape) + 0.5, 0, 255).astype(np.uint8)
            engine = ClearAir('cpu')
            engine.process(frame)
            out = engine.process(frame).image.astype(np.float32)
            rms = lambda a: float(np.sqrt(np.mean((a - code[1]) ** 2)))
            self.assertLess(abs(float(out.mean() - code[1].mean())), 24.0, far)       # 40 without it
            self.assertLess(rms(out), 0.85 * rms(frame.astype(np.float32)), far)      # 1.08 and more without it

    def test_dark_ground_is_not_shown_brighter_than_it_came(self):
        """Clearing the air takes light away and gives it back; it does not turn dusk into day."""
        for exposure in (1.0, 0.3, 0.1):
            J = exposure * scene.ground(seed=3, **SIZE)[24:-24, 24:-24]
            frame, _ = scene.behind_air(J, scene.depth(*J.shape[:2], 0.3, 1.0), air=exposure * scene.AIR)
            shown = ClearAir('cpu').process(frame, 0.0).image
            light = [float(air_model.decode_transfer(x[..., 1] / 255.0).mean()) for x in (frame, shown)]
            self.assertLess(light[1] / light[0], 1.1, exposure)
            self.assertGreater(light[1] / light[0], 0.45, exposure)

    def test_a_bright_wall_keeps_its_detail_when_the_exposure_is_given_back(self):
        """Seen on a real barn: with more than a stop given back its wall was one white patch."""
        light = torch.full((1, 1, 120, 160), 0.12)
        light[..., 30:90, 40:120] = 0.62
        light[..., 30:90, 60:120:12] = 0.55         # faint boards
        clear = ClearAir('cpu')
        tone = Tone(math.log2(0.12), math.log2(0.12) + 1.2)
        def shown(keep):
            clear.keep_lights = keep
            gain = clear._tone_gain(light, tone)
            return 255.0 * encode(shoulder(light * torch.exp2(gain)))[0, 0].numpy(), gain[0, 0].numpy()
        (white, g0), (kept, g1) = shown(False), shown(True)
        boards = lambda x: float(x[60, 66] - x[60, 72])
        self.assertLess(boards(white), 5.0)
        self.assertGreater(boards(kept), 1.8 * boards(white))
        self.assertGreater(kept[60, 66], 200.0)     # it stays the brightest thing in the picture
        np.testing.assert_allclose(g1[110:, 140:], g0[110:, 140:], atol=1e-3)      # far from it nothing changes
        tone = Tone(math.log2(0.12), math.log2(0.12))       # nothing given back: snow stays as white as it was
        np.testing.assert_allclose(shown(True)[1], shown(False)[1], atol=1e-6)

    def test_brightness_holds_through_an_exposure_change(self):
        """The camera brightens by a third of a stop in one frame."""
        engine, frame = ClearAir('cpu'), hazy_frame()[0]
        light = air_model.decode_transfer(frame / 255.0)
        levels = []
        for i in range(16):
            shot = np.clip(255 * encode_transfer(np.clip(light * (1.25 if i >= 8 else 1.0), 0, 1)) + 0.5 +
                           np.random.default_rng(i).normal(0, 0.5, frame.shape), 0, 255).astype(np.uint8)
            levels.append(float(engine.process(shot, i / 30).image.mean()))
        self.assertLess(abs(levels[8] - levels[7]), 3.0)
        self.assertLess(max(np.abs(np.diff(levels[2:]))), 3.0)

    def test_a_slow_exposure_ramp_does_not_leave_the_memory_behind(self):
        """Half a percent a frame is below the coding noise, but it adds up."""
        frame, _, _ = hazy_frame()
        light, rng = linear(torch.from_numpy(frame / 255.0)).numpy(), np.random.default_rng(0)
        steady, plain, off = ClearAir('cpu'), ClearAir('cpu', steady=False), []
        for i in range(36):
            level = 1.005 ** max(0, min(i, 30) - 10)
            noisy = 255 * encode_transfer(np.clip(light * level, 0, 1)) + cv2.GaussianBlur(
                rng.normal(0, 1.2, frame.shape), (0, 0), 0.8)
            now = np.clip(noisy + 0.5, 0, 255).astype(np.uint8)
            a, b = (e.process(now, i / 15).image.astype(np.float32).mean(2) for e in (steady, plain))
            off.append(float(np.abs(cv2.GaussianBlur(a - b, (0, 0), 6)).max()))
        self.assertLess(max(off), 6.0)

    def test_changing_the_strength_does_not_flash(self):
        frame, _, _ = hazy_frame()
        for start, end in ((1.0, 0.5), (0.5, 1.0), (1.0, 0.9)):
            engine, seen = ClearAir('cpu', strength=start), []
            for i in range(90):
                if i == 10:
                    engine.strength = end
                seen.append(float(engine.process(np.minimum(frame, 254) + np.uint8(i % 2), i / 30).image.mean()))
            low, high = sorted((seen[9], seen[-1]))
            self.assertGreater(min(seen), low - 7.0, (start, end))
            self.assertLess(max(seen), high + 7.0, (start, end))

    def test_ground_far_too_bright_is_put_right_quickly(self):
        frame, _, _ = hazy_frame()
        engine = ClearAir('cpu', steady=False)
        right = [engine.process(frame, i / 30).image.mean() for i in range(4)][-1]
        engine.tone.pivot_in -= 1.5
        seen = [engine.process(np.minimum(frame, 254) + np.uint8(1 - i % 2), (4 + i) / 30).image.mean() for i in range(12)]
        self.assertGreater(seen[0], right + 15)
        self.assertLess(seen[-1] - right, 0.4 * (seen[0] - right))

    def test_a_new_scene_starts_clean(self):
        engine, frame = ClearAir('cpu'), hazy_frame()[0]
        other = cv2.flip(255 - frame, 1)
        for i in range(6):
            engine.process(np.roll(frame, i, 1), i / 30)
        engine.process(other, 6 / 30)
        got = engine.process(np.roll(other, 1, 1), 7 / 30)
        fresh = ClearAir('cpu')
        fresh.process(other, 6 / 30)
        want = fresh.process(np.roll(other, 1, 1), 7 / 30)
        self.assertLessEqual(got.stacked, 2.01)
        self.assertLess(float(np.abs(got.image.astype(int) - want.image).mean()), 1.0)

    def test_a_frozen_feed_is_not_evidence(self):
        engine, frame = ClearAir('cpu'), hazy_frame()[0]
        first = engine.process(frame, 0.0)
        for i in range(1, 6):
            self.assertIs(engine.process(frame, i / 30), first)

    def test_less_clearing_changes_less(self):
        frame = hazy_frame(near=0.02, far=0.05)[0]
        change = [float(np.abs(ClearAir('cpu', strength=s).process(frame, 0.0).image.astype(int) - frame).mean())
                  for s in (0.01, 0.5, 1.0)]
        # The generated frame has colour noise in single pixels, which no video
        # link sends and the renderer averages: that alone is worth 1.6.
        self.assertLess(change[0], 2.0)
        self.assertLess(change[0], 0.5 * change[1])
        self.assertLess(change[1], change[2])

    def test_tiny_and_extreme_frames(self):
        for size in ((17, 17), (300, 60), (60, 300)):
            frame = cv2.resize(hazy_frame()[0], size)
            self.assertEqual(ClearAir('cpu').process(frame, 0.0).image.shape, (size[1], size[0], 3))

    def test_unavailable_gpu_stops_instead_of_running_on_cpu(self):
        with patch('torch.backends.mps.is_available', return_value=False):
            with self.assertRaises(app.G.BackendError):
                ClearAir('mps', require_mps=True)


class Memory(unittest.TestCase):
    def setUp(self):
        self.memory = SceneMemory(ops.TorchOps(torch.device('cpu')))

    def test_a_faint_mover_is_not_averaged_away(self):
        """Six code units over 6x6 pixels crossing a still scene stay visible."""
        base, tint = torch.full((1, 1, 80, 128), 128.0), torch.zeros((1, 2, 40, 64))
        rng = torch.Generator().manual_seed(0)
        for i in range(24):
            x = base + torch.randn(base.shape, generator=rng) * 0.6
            x[..., 40:46, 10 + 4 * i:16 + 4 * i] += 6
            out, _, _ = scene.remember(self.memory, x, tint, np.eye(3))
        at = 10 + 4 * 23
        self.assertGreater(float(out[..., 41:45, at + 1:at + 5].mean() - 128), 5.0)
        self.assertLess(abs(float(out[..., 41:45, 20:at - 14].mean() - 128)), 0.5)

    def test_colour_alone_counts_as_a_change(self):
        y, c = torch.full((1, 1, 64, 96), 90.0), torch.zeros((1, 2, 32, 48))
        for _ in range(10):
            scene.remember(self.memory, y, c, np.eye(3))
        red = c.clone()
        red[:, 1, 10:14, 20:24] = 25.0
        _, out, _ = scene.remember(self.memory, y, red, np.eye(3))
        self.assertGreater(float(out[0, 1, 10:14, 20:24].min()), 24.0)
        _, out, _ = scene.remember(self.memory, y, c, np.eye(3))
        self.assertLess(float(out[0, 1].abs().max()), 1.0)

    def test_lost_registration_shows_the_new_frame(self):
        c = torch.rand(1, 2, 24, 32)
        scene.remember(self.memory, torch.rand(1, 1, 48, 64), c, None)
        new = torch.rand(1, 1, 48, 64)
        out, _, looks = scene.remember(self.memory, new, c, None)
        self.assertTrue(torch.equal(out, new))
        self.assertEqual(float(looks.max()), 1.0)

    def test_a_long_pan_rekeys_and_stays_registered(self):
        J = cv2.resize(scene.ground(seed=5, **SIZE), None, fx=2, fy=2)
        truth = (np.clip(scene.encode(J), 0, 1)).astype(np.float32)
        step = np.array([[1, 0, -3.0], [0, 1, 0], [0, 0, 1]])
        for i in range(30):
            view = truth[40:232, 20 + 3 * i:340 + 3 * i]
            x = torch.from_numpy(view.copy()).permute(2, 0, 1)[None]
            ycc = self.memory.ops.ycc(x)
            y, c = ycc[:, :1], torch.nn.functional.avg_pool2d(ycc[:, 1:], 2)
            out, _, looks = scene.remember(self.memory, y, c, step if i else None)
        self.assertGreaterEqual(self.memory.rekeys, 3)
        self.assertLess(float((out - y)[..., 8:-8, 8:-8].abs().mean()), 0.6)
        self.assertGreater(float(looks[..., 4:-4, 4:100].median()), 6.0)

    def test_zooming_leaves_no_frame_of_old_picture(self):
        """Every pixel is refreshed after each step of a zoom, the border too."""
        c = torch.zeros((1, 2, 48, 80))
        zoom = np.array([[1.04, 0, -0.02 * 159], [0, 1.04, -0.02 * 95], [0, 0, 1]])
        for i in range(8):
            y = torch.full((1, 1, 96, 160), 100.0 + 0.8 * i)
            out, _, _ = scene.remember(self.memory, y, c, zoom if i else None)
        middle, border = float(out[..., 30:60, 40:120].mean()), out[..., :3, :]
        self.assertGreater(self.memory.rekeys, 4)
        self.assertLess(float((border - middle).abs().max()), 0.2)


class GpuSteps(unittest.TestCase):
    """The Metal kernels, compiled for this machine's processor."""

    @classmethod
    def setUpClass(cls):
        from metal_on_host import HostLibrary
        try:
            cls.library = HostLibrary(ops.METAL)
        except RuntimeError as exc:
            if 'no C++ compiler' in str(exc):
                raise unittest.SkipTest(str(exc))
            raise

    def test_every_step_agrees_with_the_reference(self):
        found = ops.verify(ops.ShaderOps(torch.device('cpu'), self.library))
        self.assertGreaterEqual(len(found), 13)

    def test_whole_pictures_agree(self):
        frame = hazy_frame()[0]
        frame[:70] = np.clip(np.random.default_rng(0).normal(214, 0.6, (70, 384, 3)), 0, 255).astype(np.uint8)
        cpu = torch.device('cpu')
        plain, fused = ClearAir('cpu'), ClearAir('cpu', ops=ops.ShaderOps(cpu, self.library))
        for i in range(5):
            view = np.roll(frame, 2 * i, 1)
            a, b = plain.process(view, i / 30).image.astype(int), fused.process(view, i / 30).image.astype(int)
        self.assertLessEqual(float(np.percentile(np.abs(a - b), 99.9)), 2.0)

    def test_a_wrong_kernel_is_caught(self):
        class Broken:
            def __init__(self, real): self.real = real
            def __getattr__(self, name):
                run = getattr(self.real, name)
                def call(*args, threads):
                    run(*args, threads=threads - 40 if name == 'develop_picture' else threads)
                return call
        with self.assertRaises(RuntimeError):
            ops.verify(ops.ShaderOps(torch.device('cpu'), Broken(self.library)))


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

    def test_a_save_records_what_the_picture_was_made_with(self):
        self.session.process(self.frame, 0.0)
        self.show()
        for key in (ord('['), ord('[')):
            self.controls.key(key)
        self.controls.act('steady')
        self.controls.act('save')
        self.session.saver.close()
        details = json.loads((Path(self.session.saver.saved[0]) / 'frame.json').read_text())
        self.assertEqual(details['made_with']['strength'], 1.0)
        self.assertTrue(details['made_with']['steady'])
        self.session.process(np.roll(self.frame, 2, 1), 0.03)
        self.assertEqual(self.session.result.settings['strength'], 0.75)
        self.assertFalse(self.session.result.settings['steady'])

    def test_the_window_never_waits_for_the_engine(self):
        self.session.process(self.frame, 0.0)
        busy, done = threading.Event(), threading.Event()

        def hold():
            with self.session.lock:
                busy.set()
                done.wait(10)
        worker = threading.Thread(target=hold)
        worker.start()
        busy.wait(5)

        def use():
            self.show()
            for code in self.controls.KEYS:
                self.controls.key(code)
            self.show()
        user = threading.Thread(target=use)
        user.start()
        user.join(8)
        waited = user.is_alive()
        done.set()
        worker.join()
        user.join()
        self.assertFalse(waited)

    def test_an_old_picture_says_so(self):
        class Feed:
            live, status, ended = True, 'live', False
        self.session.process(self.frame, 0.0)
        self.assertEqual(app.feed_state(self.session, Feed)[0], 'LIVE')
        with patch('clear_air_app.time.monotonic', return_value=self.session.shown.at + 2.0):
            word, _, dim = app.feed_state(self.session, Feed)
        self.assertIn('2.0 s', word)
        self.assertTrue(dim)
        Feed.live, Feed.ended = False, True
        self.assertEqual(app.feed_state(self.session, Feed)[0], 'REPLAY ENDED')

    def test_a_frozen_feed_is_not_called_live(self):
        """The relay may go on sending the last picture after the link is gone."""
        class Feed:
            live, status, ended = True, 'live', False
        self.session.process(self.frame, 0.0)
        seen = self.session.shown.at
        for i in range(1, 5):
            self.session.process(self.frame.copy(), i / 30)
        self.assertEqual(self.session.shown.at, seen)
        with patch('clear_air_app.time.monotonic', return_value=seen + 3.0):
            word, _, dim = app.feed_state(self.session, Feed)
        self.assertIn('FROZEN FOR 3.0 s', word)
        self.assertTrue(dim)
        changed = self.frame.copy()
        changed[50:52, 50:52] ^= 40                     # the smallest real change is a new picture
        self.session.process(changed, 0.2)
        self.assertGreater(self.session.shown.at, seen)
        self.assertEqual(app.feed_state(self.session, Feed)[0], 'LIVE')

    def test_a_failure_in_flight_shows_the_untouched_picture(self):
        class Feed:
            live, status, ended = True, 'live', False
        self.session.process(self.frame, 0.0)
        other = np.roll(self.frame, 3, axis=1)
        with patch.object(self.session.engine, 'process', side_effect=RuntimeError('out of memory')):
            self.session.process(other, 1 / 30)
        self.assertTrue(np.array_equal(self.session.result.image, other))
        self.assertEqual(self.session.failures, 1)
        self.view.render(self.session, (1600, 960), Feed)
        self.assertEqual(self.session.shown.failed, 'out of memory')
        self.session.process(other, 2 / 30)             # and carries on by itself
        self.assertEqual(self.session.shown.failed, '')
        self.assertFalse(np.array_equal(self.session.result.image, other))

    def test_a_recording_shows_a_stall_as_long_as_it_was(self):
        """The window can stand still or be drawn often; the recording keeps the clock's pace."""
        path = Path(self.folder.name) / 'window.mp4'
        recorder = app.Recorder(path, (64, 48), 10.0)
        grey = lambda v: np.full((48, 64, 3), v, np.uint8)
        for k in range(50):
            recorder.write_at(grey(50), 100.0 + k * 0.02)       # one second, drawn 50 times
        recorder.write_at(grey(200), 104.0)                     # three seconds of nothing, then a new picture
        self.assertEqual(recorder.close(), 41)
        video, seen = cv2.VideoCapture(str(path)), []
        while True:
            ok, frame = video.read()
            if not ok:
                break
            seen.append(float(frame.mean()))
        video.release()
        self.assertEqual(len(seen), 41)
        self.assertLess(max(seen[:40]), 60)
        self.assertGreater(seen[40], 190)

    def test_an_engine_that_never_worked_stops_visibly(self):
        with patch.object(self.session.engine, 'process', side_effect=RuntimeError('no')):
            with self.assertRaises(RuntimeError):
                self.session.process(self.frame, 0.0)

    def test_slow_pictures_make_the_engine_work_smaller(self):
        big = cv2.resize(self.frame, (1920, 1080))
        self.session.process(big, 0.0)
        self.session.frames = 60
        self.session.slow_since = 30
        self.session.times.extend([90.0] * 20)
        self.session._govern()
        self.assertEqual(self.session.engine.max_width, 1600)
        self.session._govern()
        self.assertEqual(self.session.engine.max_width, 1600)       # gives the new size time to show
        self.session.process(np.roll(big, 4, 1), 0.03)
        self.assertEqual(self.session.result.image.shape[1], 1600)
        for mode in app.MODES:
            self.session.mode = mode
            self.show()

    def test_replay_of_a_recording_writes_a_receipt(self):
        clip = Path(self.folder.name) / 'clip.avi'
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'MJPG'), 30, self.frame.shape[1::-1])
        for i in range(6):
            writer.write(np.roll(self.frame, i, 1))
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
