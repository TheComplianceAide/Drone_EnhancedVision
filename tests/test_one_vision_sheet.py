"""The second zoom net and the sheet its answers are laid on: what must hold whatever the net has learned.

The nets here have random weights, some of them wild.  What is shown may never go further beyond the decoded
pixels around a place than the arithmetic allows, however often an answer comes back as an input.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

from test_one_vision import CPU, Folder, SmallExamples, picture, texture        # noqa: E402
import one_vision_coreml as coreml                              # noqa: E402
import one_vision_ops as kernels                                # noqa: E402
import one_vision_zoom as zoom                                  # noqa: E402
from one_vision_align import FIRST, RECENT, History, Past       # noqa: E402
from one_vision_engine import OneVision                         # noqa: E402
from one_vision_ops import Plain                                # noqa: E402

N, KINDS = len(zoom.LAGS2) + 1, sum(zoom.KINDS)


class Second:
    """The folder of random weights with the second net in it."""
    path = None

    @classmethod
    def get(cls):
        if cls.path is None:
            cls.keep = tempfile.TemporaryDirectory()
            cls.path = Path(cls.keep.name)
            for name in ('air', 'watch', 'zoom'):
                (cls.path / f'{name}.pt').write_bytes((Folder.get() / f'{name}.pt').read_bytes())
            torch.manual_seed(3)
            net = zoom.Zoom2Net()
            torch.nn.init.normal_(net.taps.weight, 0, 0.3)
            torch.save({'net': net.state_dict()}, cls.path / 'zoom2.pt')
        return cls.path


def answer(seed, side, size=5.0):
    r = torch.Generator().manual_seed(seed)
    return size * torch.randn(1, 4 * N, side, side, generator=r), size * torch.randn(1, 4 * KINDS, side, side, generator=r), 0.2 * torch.randn(KINDS, 1, zoom.SIZE, zoom.SIZE, generator=r)


class Arithmetic(unittest.TestCase):
    def ops(self):
        return [Plain(CPU)] + ([kernels.Fused('mps')] if torch.backends.mps.is_available() else [])

    def test_no_brightness_is_invented_however_often_an_answer_comes_back(self):
        frames = torch.from_numpy(np.stack([texture(128, 128, 4) + np.random.default_rng(k).normal(0, 3, (128, 128)) for k in range(N - 1)])).float()[None].clamp(0, 255) / 365
        frames[:, 3, 40:80, 40:80] = 0.9                       # one frame shows something else here: it has no say
        real = frames.clone()
        real[:, 3, 38:82, 38:82] = real[:, 0, 38:82, 38:82]
        low, high = zoom.around(real)
        room = zoom.ROOM * (high - low) + 2e-4
        for ops in self.ops():
            to = lambda v: v.to(ops.device)
            sheet, colours, eye = torch.zeros(1, 4, 192, 192, device=ops.device), torch.zeros(N - 1, 2, 128, 128, device=ops.device), np.eye(3)
            m = np.array([[1, 0, 30.0], [0, 1, 34.0], [0, 0, 1.0]])
            for i in range(20):
                old, many, gain = ops.recall(sheet, m, to(frames[:, :1].contiguous()), colours[:1])
                stack = torch.cat([to(frames), old[:, :1]], 1)
                share, taps, filters = (to(v) for v in answer(i, 64))
                share[:, -4:] += 6.0                            # it trusts its own answers most
                made, shown, colour, _ = ops.zoomed2(stack, torch.cat([colours, old[:, 1:]]), share, taps, filters, many)
                for v in (made, shown):
                    v = v.cpu()
                    self.assertTrue(((v <= high + room) & (v >= low - room))[..., 8:-8, 8:-8].all(), (ops.name, i))
                sheet = ops.lay_down(sheet, m, gain, made, colour, 0.5)
            self.assertGreater(float(many.max()), 5.0)

    def test_even_ground_stays_even(self):
        share, taps, filters = answer(1, 32)
        even = torch.full((1, N, 64, 64), 0.6)
        for ops in self.ops():
            to = lambda v: v.to(ops.device)
            made, shown, colour, _ = ops.zoomed2(to(even), torch.full((N, 2, 64, 64), 3.0, device=ops.device), to(share), to(taps), to(filters), torch.full((1, 1, 64, 64), 5.0, device=ops.device))
            for v, want in ((made, 0.6), (shown, 0.6), (colour, 3.0)):
                self.assertLess(float((v - want).abs().max()), 1e-4)

    def test_the_weights_of_a_pixel_add_up_to_one(self):
        """A picture and the same one brighter by a tenth: the answer is brighter by a tenth."""
        torch.manual_seed(2)
        stack, (share, taps, filters) = 0.3 + 0.3 * torch.rand(1, N, 64, 64), answer(4, 32, 0.5)
        many = torch.full((1, 1, 64, 64), 4.0)
        a, b = (zoom.make2(v, share, taps, filters, many)[0] for v in (stack, stack + 0.1))
        self.assertLess(float((b - a - 0.1).abs().max()), 1e-4)

    def test_where_the_pixels_lie_is_told_as_the_net_was_taught(self):
        """In the middle of every cell: how far a frame's pixel lies from the present one's."""
        dense = np.array([[0.5, 0, 99.75], [0, 0.5, 199.75], [0, 0, 1.0]])
        moved = np.array([[1, 0, 0.3], [0, 1, -0.2], [0, 0, 1.0]]) @ dense
        got = zoom.where([dense, moved], 32)
        self.assertEqual(tuple(got.shape), (1, 8, 8, 8))
        for k, turn in enumerate((-0.25, -0.25, 0.05, -0.45)):
            i = (k // 2) * 4 + k % 2
            self.assertLess(float((got[0, i] - np.sin(2 * np.pi * turn)).abs().max()), 1e-5)
            self.assertLess(float((got[0, i + 2] - np.cos(2 * np.pi * turn)).abs().max()), 1e-5)

    def test_packed_outside_or_inside_is_the_same(self):
        side = 32
        module = coreml.parts(None, ('zoom2',))['zoom2'][0]
        x = torch.rand(1, N, 2 * side, 2 * side), 10 * torch.rand(1, 1, 2 * side, 2 * side), torch.rand(1, 4 * (N - 1), side // 4, side // 4)
        with torch.no_grad():
            a, b = module(*x), module.decide(*coreml.packed(module, x))
        self.assertEqual([tuple(v.shape) for v in a], [(1, 4 * N, side, side), (1, 4 * KINDS, side, side)])
        for p, q in zip(a, b):
            self.assertTrue(torch.equal(p, q))


class OnTheGround(unittest.TestCase):
    """The sheet alone, with places that are known."""

    def walk(self, way, ops=None, turn=lambda i: np.eye(2), light=lambda i: 1.0):
        """Lays what a camera sees at every place of ``way`` on one sheet.  Yields the sheet, the truth and what it shows."""
        ops, S = ops or Plain(CPU), 64
        ground = torch.from_numpy(texture(700, 700, 6)).float()[None, None] / 255
        sheet, past = zoom.Sheet(ops, S // 2), []
        colour = torch.zeros(1, 2, S, S)
        for i, at in enumerate(way):
            A = np.eye(3)                                       # pixel of the window -> pixel of the ground
            A[:2, :2], A[:2, 2] = turn(i), at
            grid, _ = ops.grids.grid(A, (S, S), (700, 700))
            now = F.grid_sample(ground, grid, mode='bicubic', align_corners=False)
            now = light(i) * now
            p = Past(i / 30, None, None, None, None)
            p.A = A
            past.insert(0, p)
            chosen = [past[min(g, len(past) - 1)] for g in (0, 1, 3, 7)]
            maps = [np.linalg.inv(q.A) @ A for q in chosen]
            lies = sheet.lie(chosen, maps, past)
            self.assertTrue(lies, i)
            old, many = sheet.recall(now, colour)
            yield sheet, now, old, many
            sheet.add(chosen, maps, now, colour)

    def test_it_stays_on_the_ground_and_moving_it_changes_nothing(self):
        """The window wanders 300 pixels: the sheet moves along by whole pixels, and shows the ground all the while."""
        corners, before = set(), None
        for i, (sheet, now, old, many) in enumerate(self.walk([(60 + 5.3 * i, 80 + 3.7 * i) for i in range(60)])):
            corners.add(tuple(sheet.corner))
            if i > 4:
                there = many[0, 0] > 0.3
                self.assertGreater(float(there.float().mean()), 0.6)
                self.assertLess(float((old[0, 0] - now[0, 0])[there].abs().mean()), 0.004, i)
        self.assertGreater(len(corners), 4)
        self.assertTrue(all(float(v).is_integer() for c in corners for v in c))

    def test_a_shift_by_whole_pixels_is_exact(self):
        x = torch.rand(1, 4, 40, 40)
        for a, b in ((0, 0), (7, -3), (-11, 5), (50, 0)):
            y = zoom.shifted(x, a, b)
            for v, u in ((20, 20), (3, 35)):
                want = x[..., v + b, u + a] if 0 <= v + b < 40 and 0 <= u + a < 40 else torch.zeros(1, 4)
                self.assertTrue(torch.equal(y[..., v, u], want))

    def test_a_circle_and_a_descent(self):
        """The camera turns by a third of a circle, and comes nearer until the ground is twice as large."""
        turning = lambda i: np.array([[np.cos(0.03 * i), -np.sin(0.03 * i)], [np.sin(0.03 * i), np.cos(0.03 * i)]])
        for turn in (turning, lambda i: np.eye(2) * 0.985 ** i):
            for i, (sheet, now, old, many) in enumerate(self.walk([(300, 300)] * 50, turn=turn)):
                if i > 4:
                    there = many[0, 0] > 0.5
                    self.assertGreater(float(there.float().mean()), 0.7)
                    self.assertLess(float((old[0, 0] - now[0, 0])[there].abs().mean()), 0.006, i)

    def test_a_change_of_exposure_goes_along(self):
        for i, (sheet, now, old, many) in enumerate(self.walk([(300 + i, 300) for i in range(20)], light=lambda i: 1.0 - 0.02 * i)):
            if i > 2:
                there = many[0, 0] > 0.3
                self.assertLess(float((old[0, 0] - now[0, 0])[there].abs().mean()), 0.004, i)

    def test_what_changed_is_forgotten(self):
        ops, m = Plain(CPU), np.eye(3)
        ground, colour = torch.from_numpy(texture(64, 64, 2)).float()[None, None] / 255, torch.zeros(1, 2, 64, 64)
        sheet = torch.zeros(1, 4, 64, 64)
        for _ in range(12):
            sheet = ops.lay_down(sheet, m, torch.ones(1), ground, colour, 1.0)
        other = ground.clone()
        other[..., 20:40, 20:40] = 0.95
        sheet = ops.lay_down(sheet, m, torch.ones(1), other, colour, 1.0)
        self.assertLess(float((sheet[0, 0, 24:36, 24:36] - 0.95).abs().max()), 0.02)
        self.assertGreater(float(sheet[0, 3, 50:, 50:].min()), 10.0)


class Keeping(unittest.TestCase):
    def test_old_pictures_take_little_room_and_young_ones_stay_whole(self):
        h = History(Plain(CPU), 45)
        h.real = (120, 160)
        for i in range(80):
            y, c = torch.rand(1, 1, 128, 160), torch.rand(1, 2, 64, 80)
            h.add(np.zeros((120, 160, 3), np.uint8), y, c, i * FIRST, np.eye(3) if i else None)
        now = h.past[0].stamp
        self.assertGreaterEqual(now - h.past[-1].stamp, 45 * FIRST)
        self.assertLessEqual(len(h.past), 48)
        for p in h.past:
            if now - p.stamp <= RECENT * FIRST:
                self.assertTrue(not p.old and p.y.dtype == torch.float32 and p.frame is not None)
            elif now - p.stamp > (RECENT + 1.1) * FIRST:
                self.assertTrue(p.old and p.y.dtype == torch.float16 and p.frame is None)

    def test_the_movement_net_never_gets_a_reduced_picture(self):
        """Also when the feed stumbles: the nearest one to its longest lag may be older than that."""
        from one_vision_watch import LAGS
        rng, h, t = np.random.default_rng(1), History(Plain(CPU), 45), 0.0
        for i in range(300):
            t += FIRST * float(rng.choice([1, 1, 1, 2, 5, 14]))
            h.add(np.zeros((64, 96, 3), np.uint8), torch.zeros(1, 1, 64, 96), torch.zeros(1, 2, 32, 48), t, np.eye(3) if i else None)
            self.assertFalse(any(p.old for p in h.pick(LAGS)))

    def test_of_a_larger_feed_only_the_watched_part_is_kept(self):
        h = History(Plain(CPU), 45)
        h.real = (120, 160)
        for i in range(60):
            h.spot = 200.0, 150.0, 60.0
            frame = np.full((240, 320, 3), i, np.uint8)
            h.add(frame, torch.zeros(1, 1, 128, 160), torch.zeros(1, 2, 64, 80), i * FIRST, np.eye(3) if i else None)
        p = h.past[-2]
        self.assertTrue(p.old and p.y.dtype == torch.float16)
        self.assertEqual((p.part, p.frame.shape), ((140, 90), (120, 120, 3)))


def standing(i, h=384, w=640, far=5):
    """A camera that moves by five pixels a picture, and in the middle a roof that moves by six and a half."""
    ground, roof = picture(h, w + far * 80, seed=4), picture(200, 240, seed=9)
    f = np.ascontiguousarray(ground[:, far * i:far * i + w])
    x = 420 - 6.5 * i
    m = np.array([[1, 0, x], [0, 1, 90.0]])
    there = cv2.warpAffine(np.full((200, 240), 255, np.uint8), m, (w, h), flags=cv2.INTER_LINEAR)
    f[there > 250] = cv2.warpAffine(roof, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[there > 250]
    return f, x


class WhatStandsUp(unittest.TestCase):
    def test_it_is_found_by_itself_in_every_earlier_picture(self):
        h, ops = History(Plain(CPU), 45), Plain(CPU)
        h.real = (384, 640)
        move = np.array([[1, 0, -5.0], [0, 1, 0], [0, 0, 1.0]])
        for i in range(30):
            f, x = standing(i)
            y = torch.from_numpy(f[..., 1].copy()).float()[None, None]
            h.add(f, y, torch.zeros(1, 2, 192, 320), i / 30.0, move if i else None)
        at = np.array([x + 120, 190.0, 1.0])
        chosen = h.pick(zoom.LAGS2)
        near = h.near(chosen, at[:2], 160)
        for p in chosen[1:]:
            n = round(30 * (h.past[0].stamp - p.stamp))
            q = near[id(p)] @ at
            self.assertAlmostEqual(q[0] / q[2], at[0] + 6.5 * n, delta=0.25)        # the ground would be at 5 n
            self.assertAlmostEqual(q[1] / q[2], at[1], delta=0.25)
        # From the places on a sheet it starts right there, and finds the same.
        sheet = object()
        for p in chosen[2:]:
            p.ground = sheet, np.linalg.inv(near[id(p)])
        again = h.near(chosen, at[:2], 160, sheet)
        for p in chosen[1:]:
            a, b = again[id(p)] @ at, near[id(p)] @ at
            self.assertLess(float(np.abs(a / a[2] - b / b[2]).max()), 0.2)


class InTheEngine(SmallExamples):
    def engine(self, folder=None, **options):
        e = OneVision('cpu', folder=folder or Second.get(), detect=False, **options)
        self.addCleanup(e.close)
        return e

    def test_without_the_new_files_it_is_todays_zoom(self):
        e = self.engine(Folder.get(), look='natural')
        self.assertEqual((e.nets['zoom'].name, e.history.reach, e.sheets), ('zoom', 16, False))
        e.look_at(300, 200)
        for i in range(3):
            z = e.process(picture(), i / 30.0).zoom
        self.assertIsNone(e.sheet)
        self.assertEqual(z.image.shape, (640, 640, 3))
        self.assertEqual(self.engine(look='natural').nets['zoom'].name, 'zoom2')

    def test_random_weights_paint_nothing_on_even_ground(self):
        e = self.engine(look='natural')
        e.width, f = 160, np.full((384, 640, 3), 120, np.uint8)
        e.look_at(300, 200)
        for i in range(12):
            z = e.process(f, i / 30.0).zoom
            self.assertLessEqual(int(np.abs(z.image.astype(int) - z.raw).max()), 1)

    def test_random_weights_stay_near_what_was_decoded(self):
        e, rng = self.engine(look='natural'), np.random.default_rng(0)
        e.width, wide, seen = 160, picture(384, 900, seed=4).astype(np.float32), []
        for i in range(14):
            f = np.clip(wide[:, 3 * i:3 * i + 640] + rng.normal(0, 2, (384, 640, 1)), 0, 255).astype(np.uint8)
            if i == 0:
                e.look_at(300, 200)
            z = e.process(f, i / 30.0).zoom
            u, v = round(2 * (z.x + 0.5)) - 160 + 6 * i, round(2 * (z.y + 0.5)) - 160      # the same ground in every picture
            seen.append((z.raw.astype(int), u, v))
            low, high = [], []
            for raw, a, b in seen[-9:]:
                part = np.full((320, 320, 3), -1)
                x0, y0 = u - a, v - b
                xs, ys = slice(max(0, x0), min(320, 320 + x0)), slice(max(0, y0), min(320, 320 + y0))
                part[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = raw[ys, xs]
                low.append(np.where(part < 0, 999, part))
                high.append(part)
            k = np.ones((9, 9), np.uint8)                       # a shift is known to a pixel or two here, not better
            low, high = cv2.erode(np.min(low, 0).astype(np.float32), k), cv2.dilate(np.max(high, 0).astype(np.float32), k)
            room, inner = zoom.ROOM * (high - low) + 4, np.s_[20:-20, 20:-20]
            self.assertTrue(((z.image <= high + room) & (z.image >= low - room))[inner].all(), i)

    def test_the_sheet_starts_anew_when_it_should_and_only_then(self):
        e, wide = self.engine(look='natural'), picture(384, 1400, seed=4)
        e.width = 160
        n = [0]

        def show(k=1, frame=None):
            for _ in range(k):
                i = n[0]
                n[0] += 1
                r = e.process(np.ascontiguousarray(wide[:, 5 * i:5 * i + 640]) if frame is None else frame, i / 30.0)
            return r
        show()
        e.look_at(400, 200)
        show()
        first = e.sheet
        show(8)                                                 # a pan is no reason
        self.assertIs(e.sheet, first)
        self.assertGreater(float(first.data[0, 3].max()), 1.0)
        for change in (lambda: e.look_at(300, 180), lambda: setattr(e, 'width', 120), lambda: setattr(e, 'width', 80)):
            change()
            show()
            self.assertIsNot(e.sheet, first)
            first = e.sheet
            show(2)
            self.assertIs(e.sheet, first)
        show(2, np.ascontiguousarray(255 - picture(seed=8)))    # another scene
        self.assertTrue(e.cut)
        self.assertIsNot(e.sheet, first)
        self.assertLess(float(e.sheet.data[0, 3].max()), 0.3)
        e.release()
        self.assertIsNone(e.sheet)

    def test_it_lies_where_the_ground_is(self):
        """The window follows the place through a pan of 160 pixels: on the sheet it stays where it was, to
        the whole live pixel its corner sits on."""
        e, wide = self.engine(look='natural'), picture(384, 1400, seed=4)
        e.width = 160
        for i in range(24):
            if i == 1:
                e.look_at(400, 200)
            e.process(np.ascontiguousarray(wide[:, 7 * i:7 * i + 640]), i / 30.0)
        s = e.sheet
        self.assertAlmostEqual(e.where[0], 400 - 7 * 23, delta=1.0)
        self.assertLess(float(np.abs(s.m[:2, 2]).max()), 2.1)
        self.assertAlmostEqual(float(s.m[0, 0]), 1.0, delta=0.01)

    def test_the_view_stays_on_what_stands_up(self):
        """Carried by the camera's motion alone it would be 45 pixels away from the roof by the end."""
        for turns in (False, True):
            e = self.engine(look='natural')
            e.width, e.turns = 160, turns
            for i in range(32):
                f, x = standing(i)
                if i == 2:
                    e.look_at(420 - 6.5 + 120, 190)
                r = e.process(f, i / 30.0)
                if i > 6:
                    self.assertAlmostEqual(r.zoom.x, x + 120, delta=1.5)
            self.assertGreater(float(e.sheet.data[0, 3].max()), 1.5)

    def test_the_large_nets_still_take_turns(self):
        e = self.engine(look='natural')
        e.turns, e.width, asked = True, 160, []
        ask = e.nets['zoom']
        e.nets['zoom'] = mock.Mock(side_effect=lambda *x: (asked.append(e.frames), ask(*x))[1], used=ask.used, module=ask.module, quick=lambda shape: False)
        wide, at = picture(384, 900, seed=4), []
        for i in range(10):
            r = e.process(np.ascontiguousarray(wide[:, 4 * i:4 * i + 640]), i / 30.0)
            if i == 0:
                e.look_at(300, 200)
            else:
                at.append(r.zoom.x)
        self.assertEqual(asked, [1, 3, 5, 7, 9])
        for i, x in enumerate(at):
            self.assertAlmostEqual(x, 300 - 4 * (i + 1), delta=0.8)
        # Every answer after the first stands for two frames.
        self.assertAlmostEqual(float(e.sheet.data[0, 3].max()), (1 + 4 * 2) / zoom.BACK, delta=0.02)


if __name__ == '__main__':
    unittest.main()
