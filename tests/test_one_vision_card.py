"""One Vision after landing: the second look at the card.  The net is replaced by
a rule here: what is tested is the arithmetic around it."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools' / 'one_vision')]

import one_vision_card as card                                  # noqa: E402
import second_pass                                              # noqa: E402
from clear_air_ops import best_ops                              # noqa: E402
from one_vision_ops import Plain                                # noqa: E402
from one_vision_tracks import CELL, Tracker, peaks              # noqa: E402

CPU = torch.device('cpu')


def texture(h, w, seed=1):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    for cells, k in ((6, 30), (20, 22), (70, 14)):
        out += k * cv2.resize(rng.normal(0, 1, (cells, cells * w // h + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.repeat(np.clip(out + 110, 5, 250)[..., None], 3, 2)


class Rule:
    """In place of the net: a cue where the brightest thing stands, if it was not
    there sixteen pictures ago; its step from where it was three ago."""
    used = 'processor'

    def __init__(self):
        self.sizes = []

    def beside(self, luma, chroma):
        """Nothing large here."""
        return [torch.zeros(1, 6, luma.shape[-2] // CELL, luma.shape[-1] // CELL), None]

    def __call__(self, luma, chroma):
        self.sizes.append(tuple(luma.shape[-2:]))
        y = luma[0].numpy()
        h, w = y.shape[1:]
        cue = np.zeros((6, h // CELL, w // CELL), np.float32)
        cue[0] = 0.01
        where = lambda p: np.argwhere(p > 0.9).mean(0)[::-1]
        if y[0].max() > 0.9 and y[4][tuple(where(y[0])[::-1].astype(int))] < 0.85:
            at = where(y[0])
            then = where(y[2]) if y[2].max() > 0.9 else at
            cx, cy = (at // CELL).astype(int)
            cue[:, cy, cx] = [0.95, (at[0] + 0.5) / CELL - cx - 0.5, (at[1] + 0.5) / CELL - cy - 0.5, *((at - then) / 3.0), 0.0]
        return [torch.from_numpy(cue)[None], None]


def film(count=60, h=192, w=320, at=lambda i: (40 + 3.0 * i, 90.0), drift=0.7):
    scene = texture(h + 80, w + 160)
    for i in range(count):
        M = np.array([[1, 0, 20 + drift * i], [0, 1, 20]], np.float32)
        f = cv2.warpAffine(scene, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP) * 0.7
        x, y = at(i)
        yy, xx = np.mgrid[:h, :w]
        a = np.clip(3.0 - np.hypot(xx - x, yy - y), 0, 1)[..., None]
        yield np.clip(f + a * (255 - f), 0, 255).astype(np.uint8)


def look(frames, **options):
    net = Rule()
    second = card.SecondLook(net, best_ops(CPU)[0].split, Plain(CPU), **options)
    looks = [k for i, f in enumerate(frames) for k in second.add(f, i / 30.0)] + second.end()
    return looks, net, second


class Tiles(unittest.TestCase):
    def test_they_cover_everything_and_every_cell_has_one_owner(self):
        for length, size in ((3840, 1920), (2160, 1088), (2176, 1088), (5120, 1920), (1920, 1920), (720, 1088)):
            starts = card.tiles(length, min(size, length))
            self.assertEqual((starts[0], starts[-1] + min(size, length)), (0, length))
            self.assertTrue(all(b - a <= size - card.SEAM for a, b in zip(starts, starts[1:])), (length, starts))
            own = card.owners(length, min(size, length), starts)
            at = np.arange(length // CELL) * CELL
            for k, a in enumerate(starts):
                self.assertTrue(((at[own == k] >= a) & (at[own == k] < a + size)).all())
        self.assertEqual(len(card.tiles(3840, 1920)) * len(card.tiles(2160, 1088)), 6)

    def test_a_thing_on_a_border_of_two_tiles_is_found_once(self):
        with mock.patch.object(card, 'TILE', (128, 160)):
            looks, net, second = look(film(), every=2)
        self.assertEqual(set(net.sizes), {(128, 160)})
        movers = card.List()
        for k in looks:
            movers.add(k)
        self.assertEqual(len(movers.found), 1)
        f, = movers.surest()
        x, y, _ = f.at(1.0)
        self.assertLess(math.hypot(x - 130, y - 90), 2.0)
        self.assertGreater(f.ended, 1.8)                        # it crossed 160, where two tiles meet


class BothWays(unittest.TestCase):
    def test_steps_seen_backwards_are_turned_round(self):
        a, b = np.zeros((6, 2, 2), np.float32), np.zeros((6, 2, 2), np.float32)
        a[0], a[1], a[3], b[0], b[1], b[3] = 0.9, 0.2, 2.0, 0.9, 0.2, -2.0
        out = card.both_ways(a, b, np.ones((2, 2)), np.ones((2, 2)))
        np.testing.assert_allclose(out[0], 0.9, atol=1e-5)
        np.testing.assert_allclose(out[1], 0.2, atol=1e-5)
        np.testing.assert_allclose(out[3], 2.0, atol=1e-5)

    def test_where_one_side_shows_nothing_the_other_is_believed(self):
        a, b = np.full((6, 1, 1), 0.02, np.float32), np.full((6, 1, 1), 0.9, np.float32)
        self.assertGreater(card.both_ways(a, b, np.zeros((1, 1)), np.ones((1, 1)))[0, 0, 0], 0.85)
        self.assertLess(card.both_ways(a, b, np.ones((1, 1)), np.zeros((1, 1)))[0, 0, 0], 0.05)

    def test_the_first_pictures_are_judged_by_what_comes(self):
        past, _, _ = look(film(), every=2, ahead=False)
        both, _, _ = look(film(), every=2, ahead=True)
        self.assertEqual([k.stamp for k in past], [k.stamp for k in both])
        self.assertLess(past[0].cues[0].max(), 0.5)
        self.assertGreater(both[0].cues[0].max(), 0.9)
        y, x = np.unravel_index(both[0].cues[0].argmax(), both[0].cues[0].shape)
        self.assertGreater(both[0].cues[3, y, x], 1.5)          # to the right, although it was seen backwards


class Reading(unittest.TestCase):
    def test_no_picture_is_kept_longer_than_it_can_be_asked_for(self):
        second = card.SecondLook(Rule(), best_ops(CPU)[0].split, Plain(CPU), every=2)
        most = 0
        for i, f in enumerate(film(70)):
            second.add(f, i / 30.0)
            most = max(most, len(second.kept))
        self.assertLessEqual(most, 36)
        self.assertEqual(sum(k.asked for k in second.kept), sum(k.asked for k in list(second.kept)[-17:]))

    def test_a_gap_ends_a_stretch_and_loses_no_picture(self):
        second = card.SecondLook(Rule(), best_ops(CPU)[0].split, Plain(CPU), every=2)
        frames = list(film(40))
        stamps = [i / 30.0 + (5.0 if i >= 20 else 0.0) for i in range(40)]
        looks = [k for f, t in zip(frames, stamps) for k in second.add(f, t)] + second.end()
        self.assertEqual([k.stamp for k in looks], stamps[::2])
        self.assertEqual([k.motion is None for k in looks].index(True, 1), 10)
        self.assertEqual(second.unfollowed, 1)

    def test_the_motion_between_two_looks_is_the_camera_s(self):
        looks, _, _ = look(film(50, drift=0.7), every=2)
        moved = np.array([k.motion[:2, 2] for k in looks[2:]])
        self.assertLess(np.abs(moved - [-1.4, 0.0]).max(), 0.15)

    def test_a_larger_picture_may_hold_more_cues(self):
        cues = np.zeros((6, 200, 200), np.float32)
        cues[0, 5::10, 5::10] = 0.5
        self.assertEqual(len(peaks(cues, 0.1)), 80)
        self.assertEqual(Tracker.CUES, 80)                      # the live one has not changed
        self.assertEqual(len(peaks(cues, 0.1, card.Follower.CUES)), 320)


class Large(unittest.TestCase):
    def test_a_large_thing_is_asked_about_in_the_small_picture_and_listed_once(self):
        class Sees(Rule):
            """A thing of 200 pixels that goes to the right; the usual look sees a corner of it."""
            def beside(self, luma, chroma):
                h, w = luma.shape[-2:]
                cue = np.zeros((6, h // CELL, w // CELL), np.float32)
                if w == 192:                # a quarter of 768
                    cue[:, 6, 20] = [0.9, 0, 0, 0.75, 0, math.log(50 / 8)]
                return [torch.from_numpy(cue)[None], None]
        net = Sees()
        second = card.SecondLook(net, best_ops(CPU)[0].split, Plain(CPU), every=2, ahead=False)
        looks = [k for i, f in enumerate(film(30, 384, 768)) for k in second.add(f, i / 30.0)] + second.end()
        self.assertEqual(looks[-1].large.shape, (1, 6))
        np.testing.assert_allclose(looks[-1].large[0, [0, 1, 2, 4]], [(20.5 * 4) * 4 - 0.5, (6.5 * 4) * 4 - 0.5, 3.0, 200], atol=1e-3)
        both = card.SecondLook(net, best_ops(CPU)[0].split, Plain(CPU), every=2)
        first = [k for i, f in enumerate(film(30, 384, 768)) for k in both.add(f, i / 30.0)][0]
        self.assertAlmostEqual(first.large[0, 2], -3.0, places=3)       # nothing before it: seen backwards and turned round


class SecondPass(unittest.TestCase):
    def test_a_time_that_runs_back_is_said_and_loses_nothing(self):
        frames = [(np.zeros((8, 8, 3), np.uint8), t, True) for t in (0.0, 0.01, 0.04, 0.08, 0.02, 0.06)] + [(None, None, False)]
        source = mock.Mock(poll=mock.Mock(side_effect=frames), ended=True)
        warnings = []
        with mock.patch.object(second_pass, 'FileSource', return_value=source):
            got = [t for _, t in second_pass.pictures('x', None, None, warnings)]
        self.assertEqual(got, [0.0, 0.04, 0.08, 0.02, 0.06])
        self.assertEqual(len(warnings), 1)

    def test_the_reader_waits_as_long_as_the_window_does_and_says_why_it_stops(self):
        """A jump into a large recording took longer than the 15 seconds it once had, and the error was "Empty"."""
        import astra_oct26_decode as decode
        self.assertGreaterEqual(decode.PATIENCE, 120.0)
        with tempfile.TemporaryDirectory() as d:
            slow = Path(d) / 'ffmpeg'
            slow.write_text('#!/bin/sh\nexec sleep 5\n')
            slow.chmod(0o755)
            (Path(d) / 'a.mp4').write_bytes(b'x')
            code = ("import sys, astra_oct26_decode as d; d.PATIENCE = 0.3; sys.argv = ['x', '--source', %r]; sys.exit(d.main())" % str(Path(d) / 'a.mp4'))
            ran = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=dict(os.environ, PATH=d + os.pathsep + os.environ['PATH']), capture_output=True, text=True, timeout=30)
        self.assertEqual(ran.returncode, 2)
        self.assertIn('gave no picture for', json.loads(ran.stdout)['error'])

    def test_a_recording_is_only_read_and_its_mover_is_listed_and_shown(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'card').mkdir()
            video, out = d / 'card' / 'a.mp4', d / 'out'
            put = subprocess.Popen(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '320x192', '-r', '30', '-i', '-', '-c:v', 'libx264',
                                    '-crf', '12', '-pix_fmt', 'yuv420p', str(video)], stdin=subprocess.PIPE)
            for f in film(60):
                put.stdin.write(f.tobytes())
            put.stdin.close()
            self.assertEqual(put.wait(), 0)
            before = second_pass.sha(video)
            with mock.patch.object(second_pass, 'Net', lambda *a, **k: mock.Mock(side_effect=Rule(), beside=Rule().beside, used='processor', report={})):
                told = second_pass.main(['--video', str(video), '--out', str(out), '--device', 'cpu'])
                self.assertEqual(second_pass.sha(video), before)
                self.assertEqual(told['movers'], 1)
                self.assertGreater(told['review_pictures'], 30)
                self.assertIn('ffmpeg', told['ffmpeg'])
                self.assertIn('tools/one_vision/second_pass.py', told['code'])
                listed = json.loads((out / 'movers.json').read_text())
                self.assertEqual(listed[0]['number'], 1)
                self.assertTrue((out / 'review.mp4').stat().st_size > 1000)
                # The recording cannot be read again for the review: the list stays, and it is said.
                real = second_pass.pictures

                def once(path, start, seconds, warnings=None):
                    if warnings is None:
                        raise RuntimeError('the drive is gone')
                    return real(path, start, seconds, warnings)
                with mock.patch.object(second_pass, 'pictures', once):
                    told = second_pass.main(['--video', str(video), '--out', str(d / 'gone'), '--device', 'cpu'])
                self.assertEqual((told['movers'], told['review_pictures']), (1, 0))
                self.assertIn('the drive is gone', ' '.join(told['warnings']))
                self.assertEqual(len(json.loads((d / 'gone' / 'movers.json').read_text())), 1)
                for bad in (out, video.parent / 'x', ROOT / 'x'):       # used, on the card, in the public repository
                    with self.assertRaises(SystemExit):
                        second_pass.main(['--video', str(video), '--out', str(bad), '--device', 'cpu'])


if __name__ == '__main__':
    unittest.main()
