"""What changed since last time: made-up places from above, seen twice."""
import functools
import sys
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one_vision_changes as changes            # noqa: E402

W, H = 1920, 1080
HALF_AN_HOUR, HOURS = 1800.0, 14000.0


def trees(seed):
    rng = np.random.default_rng(seed + 50)
    return [(*rng.uniform((0, 0), (W, H)), rng.uniform(14, 30), rng.uniform(0.6, 1.4)) for _ in range(70)]


@functools.lru_cache(12)
def village(seed=1, lean=(0.0, 0.0), extra=(), noise=1):
    """Grass, a road, cars and tall trees.  ``lean``: how far a tree of height 1 leans, pixels; ``extra``: cars x, y, tone."""
    rng = np.random.default_rng(seed)
    a = sum(cv2.resize(rng.normal(0, s, (H // k + 2, W // k + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for s, k in ((9, 3), (9, 9), (12, 60)))
    p = np.clip(a[..., None] * (0.8, 1.0, 0.9) + (55, 105, 85), 0, 255).astype(np.uint8)
    cv2.line(p, (-20, int(rng.uniform(100, 900))), (W + 20, int(rng.uniform(100, 900))), (105, 105, 105), 50, cv2.LINE_AA)
    cars = [(*rng.uniform((60, 60), (W - 60, H - 60)), rng.choice([20, 70, 200])) for _ in range(25)]
    for n, (x, y, tone) in enumerate(cars + list(extra)):
        t = rng.uniform(0, 180) if n < len(cars) else 30
        cv2.fillPoly(p, [np.int32(cv2.boxPoints(((x, y), (28, 13), t)))], (float(tone),) * 3, cv2.LINE_AA)
        cv2.fillPoly(p, [np.int32(cv2.boxPoints(((x, y), (12, 11), t)))], (25, 20, 20), cv2.LINE_AA)
    spots = np.random.default_rng(seed + 9).normal(0, 14, (64, 64)).astype(np.float32)
    for x, y, r, tall in trees(seed):
        c = np.round((x + lean[0] * tall, y + lean[1] * tall)).astype(int)
        part = np.s_[max(0, c[1] - 32):min(H, c[1] + 32), max(0, c[0] - 32):min(W, c[0] + 32)]
        yy, xx = np.mgrid[part] - c[::-1, None, None]
        crown = np.clip(45 + np.roll(spots, int(x), 0)[yy + 32, xx + 32, None] * (0.7, 1, 0.8) + np.stack([0 * xx, 20 - yy, 0 * xx], -1), 0, 255)
        p[part] = np.where((xx * xx + yy * yy < r * r)[..., None], crown, p[part])
    return np.clip(p + np.random.default_rng(noise).normal(0, 2, p.shape), 0, 255).astype(np.uint8)


def moved(p, turn=1.0, zoom=1.01, by=(20, -12)):
    M = cv2.getRotationMatrix2D((W / 2, H / 2), turn, zoom)
    M[:, 2] += by
    return cv2.warpAffine(p, M, (W, H), borderMode=cv2.BORDER_REFLECT), M


def grain(p, s, seed):
    return np.clip(p + np.random.default_rng(seed).normal(0, s, p.shape[:2] + (1,)), 0, 255).astype(np.uint8)


def sea(p, seed, top=700):
    """Waves and glints from ``top`` down; every seed has other waves."""
    r, (y, x) = np.random.default_rng(seed), np.mgrid[top:H, :W].astype(np.float32)
    z = np.zeros_like(x)
    for _ in range(30):
        a, l = 0.6 + r.normal(0, 0.5), r.uniform(9, 90)
        z += np.sin((x * np.cos(a) + y * np.sin(a)) * 6.283 / l + r.uniform(0, 6.28)) * l ** 0.6
    z = (z / z.std())[..., None]
    p = p.copy()
    p[top:] = np.clip((95, 80, 55) + z * (9, 9, 7) + np.clip(z - 1.9, 0, 1) * 120, 0, 255)
    return p


def clouds(p, seed, low=560):
    """Clouds over the upper part, some places white without any detail; every seed has others."""
    r = np.random.default_rng(seed)
    z = sum(cv2.resize(r.normal(0, s, (n, 2 * n)).astype(np.float32), (W, low), interpolation=cv2.INTER_CUBIC) for n, s in ((3, 1.0), (6, 0.6), (12, 0.4), (30, 0.25), (70, 0.15)))
    p = p.copy()
    p[:low] = np.clip((200, 160, 120) + z[..., None] * (40, 60, 80), 0, 255)
    return p


def rows(field, seed):
    """Plants in rows 23 pixels apart, seen from above; another field has the same rows and other bare spots."""
    r, (y, x) = np.random.default_rng(field), np.mgrid[:H, :W].astype(np.float32)
    spots = sum(cv2.resize(r.normal(0, s, (H // k, W // k)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for s, k in ((0.18, 4), (0.08, 130)))
    z = 0.5 + 0.5 * np.cos((x * 0.955 + y * 0.296) * 6.283 / 23) + spots
    return grain((60, 85, 105) + np.clip(z, 0, 1.4)[..., None] * (-10, 45, -35), 2, seed)


def lettered(p):
    """What some feeds draw over the picture, always on the same pixels."""
    p = p.copy()
    for text, at in (("H 118.4 m", (40, 60)), ("ISO 200 1/800", (900, 60)), ("GPS 17 4K", (1400, 60)), ("12.4 m/s", (40, 1040)), ("BAT 63 %", (900, 1040)), ("N 41.0231", (1500, 1040))):
        cv2.putText(p, text, at, 0, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(p, text, at, 0, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return p


def off(marks, p):
    """From the nearest mark to p, pixels."""
    return min((float(np.hypot(m["x"] - p[0], m["y"] - p[1])) for m in marks), default=9999.0)


class ChangesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.before, cls.places = village(), changes.Places()
        cls.number = cls.places.remember(cls.before, 100.0, "12:00")

    def look(self, now, ago=HALF_AN_HOUR):
        return self.places.compare(now, 100.0 + ago)

    def refused(self, c, reason):
        self.assertEqual((c.reason, c.marks, bool(c.seen.any()), int(c.then.max()), c.to_present, c.move), (reason, [], False, 0, None, None))

    def test_nothing_remembered(self):
        places = changes.Places()
        self.assertIsNone(places.compare(self.before, 0.0))
        self.assertEqual((places.remember(self.before, 0.0, ""), places.remember(self.before, 1.0, "")), (1, 2))
        places.forget()
        self.assertIsNone(places.compare(self.before, 0.0))

    def test_what_came_is_ringed(self):
        now, M = moved(village(extra=((700, 250, 230), (1300, 900, 15)), noise=2))
        c = self.look(now)
        self.assertEqual((c.place, c.ago_seconds, c.reason, c.clock_text, c.move), (self.number, HALF_AN_HOUR, "", "12:00", None))
        self.assertEqual(len(c.marks), 2, c.marks)
        for p in ((700, 250, 1), (1300, 900, 1)):
            self.assertLess(off(c.marks, M @ p), 16)
        self.assertTrue(all(12 <= m["size"] <= 60 and m["strength"] >= 1 for m in c.marks), c.marks)
        self.assertEqual(sorted(-m["strength"] for m in c.marks), [-m["strength"] for m in c.marks])
        self.assertEqual((c.then.shape, c.then.dtype, c.seen.shape, c.seen.dtype), (now.shape, np.uint8, (H // 8, W // 8), bool))
        at = c.to_present @ (960, 540, 1)
        self.assertLess(np.hypot(*(at[:2] / at[2] - M @ (960, 540, 1))), 1.0)

    def test_what_left_and_what_moved_is_ringed(self):
        places = changes.Places()
        places.remember(village(extra=((700, 250, 230), (1300, 900, 230))), 0.0)
        now, M = moved(village(extra=((1360, 930, 230),), noise=2))
        c = places.compare(now, 60.0)
        self.assertLess(off(c.marks, M @ (700, 250, 1)), 16)
        self.assertLess(min(off(c.marks, M @ (1300, 900, 1)), off(c.marks, M @ (1360, 930, 1))), 16)
        self.assertLessEqual(len(c.marks), 3)

    def test_nothing_changed(self):
        for ago in (HALF_AN_HOUR, HOURS):
            c = self.look(moved(village(noise=2))[0], ago)
            self.assertEqual((c.marks, c.reason, c.move), ([], "", None))
            self.assertGreater(c.seen.mean(), 0.85)

    def test_another_light_alone_is_no_change(self):
        still, slow = moved(village(noise=2))[0].astype(np.float32), np.linspace(0.8, 1.15, W, dtype=np.float32)[None, :, None]
        for light in (0.6, 1.4, np.float32([0.75, 0.85, 1.0]) * slow):
            now = np.clip(still * light, 0, 255).astype(np.uint8)
            c = self.look(now)
            self.assertEqual((c.marks, c.reason), ([], ""))
            shown = c.then.max(2) > 0
            self.assertLess(abs(float(c.then[shown].mean()) - float(now[shown].mean())), 4.0)

    def test_another_place(self):
        self.refused(self.look(village(seed=9)), "not the same place")
        self.refused(self.look(self.before[:, ::-1].copy()), "not the same place")
        self.refused(self.look(np.full_like(self.before, 120)), "too few points")

    def test_from_the_side(self):
        """Tall trees slide 14 pixels to the left: they are greyed, not ringed; a new car on open ground still is."""
        c = self.look(village(lean=(-14, 0), extra=((700, 250, 230),), noise=2))
        self.assertEqual((c.reason, len(c.marks)), ("", 1), c.marks)
        self.assertLess(off(c.marks, (700, 250)), 16)
        self.assertLess(c.move[0], -8)
        self.assertLess(abs(c.move[1]), 4)
        self.assertEqual([changes.heading(way) for way in (c.move, (5, -5), (0, 9))], ["move left", "move forward and right", "move back"])
        seen = [bool(c.seen[int(y) // 8, int(x) // 8]) for x, y, r, tall in ((x - 7 * t, y, r, t) for x, y, r, t in trees(1)) if 60 < x < W - 60 and 60 < y < H - 60]
        self.assertLess(np.mean(seen), 0.3)                 # trees that can still be compared
        self.assertGreater(c.seen.mean(), 0.5)

    def test_turned_and_zoomed(self):
        now, M = moved(village(extra=((900, 500, 230),), noise=2), 35, 1.25)
        c = self.look(now)
        self.assertEqual((c.reason, len(c.marks)), ("", 1), c.marks)
        self.assertLess(off(c.marks, M @ (900, 500, 1)), 16)

    def test_the_best_visit_and_another_size(self):
        places = changes.Places()
        for seed in (5, 1, 6):
            places.remember(village(seed=seed), float(seed))
        small = cv2.resize(village(extra=((700, 250, 230),), noise=2), (1280, 720), interpolation=cv2.INTER_AREA)
        c = places.compare(small, 61.0)
        self.assertEqual((c.place, c.ago_seconds, c.then.shape, len(c.marks)), (2, 60.0, small.shape, 1))
        self.assertLess(off(c.marks, (700 / 1.5, 250 / 1.5)), 12)

    def test_hardly_in_view(self):
        """A strip of the place, 150 pixels wide, beside another one: too little to compare."""
        now = village(seed=9).copy()
        now[:, :150] = village(noise=2)[:, -150:]
        c = self.look(now)
        self.assertIn(c.reason, ("not the same place", "hardly any of the place is in view: move left"))
        self.assertEqual((c.marks, bool(c.seen.any())), ([], c.reason[0] == "h"))

    def both(self, then, now, ago=HALF_AN_HOUR):
        places = changes.Places()
        places.net = self.places.net
        places.remember(then, 100.0)
        return places.compare(now, 100.0 + ago)

    def test_a_car_park_that_filled(self):
        """Seventy-two new cars: they must not become the usual thing, and the place must not be called the same."""
        new = tuple((110.0 + 189 * i + 17 * j, 90.0 + 112 * j, 230 if (i + j) % 2 else 15) for i in range(9) for j in range(8))
        c = self.look(village(extra=new, noise=2))
        self.assertEqual((c.reason, len(c.marks)), ("", 5))
        self.assertLess(max(off([dict(x=x, y=y) for x, y, tone in new], (m["x"], m["y"])) for m in c.marks), 20)

    def test_water_is_greyed_and_does_not_hide_a_change(self):
        now, M = moved(sea(village(extra=((700, 250, 60),), noise=2), 2))
        c = self.both(sea(self.before, 1), now)
        self.assertEqual((c.reason, len(c.marks)), ("", 1), c.marks)
        self.assertLess(off(c.marks, M @ (700, 250, 1)), 16)
        self.assertLess(c.seen[760 // 8:].mean(), 0.1)
        self.assertGreater(c.seen[10:560 // 8].mean(), 0.9)
        c = self.both(sea(self.before, 1), moved(sea(village(noise=2), 2))[0])
        self.assertEqual((c.reason, c.marks, c.move), ("", [], None))

    def test_clouds_that_went_on(self):
        c = self.both(clouds(self.before, 1), moved(clouds(village(noise=2), 2), turn=0.3)[0])
        self.assertEqual((c.reason, c.marks), ("", []))
        self.assertLess(c.seen[:480 // 8].mean(), 0.3)
        self.assertGreater(c.seen[640 // 8:1000 // 8].mean(), 0.9)

    def test_a_dark_picture(self):
        dark = lambda p, seed: grain((p * 0.05).astype(np.uint8), 2, seed)
        now, M = moved(village(extra=((700, 250, 200), (1300, 900, 200)), noise=2))
        c = self.both(dark(self.before, 1), dark(now, 2))
        self.assertEqual((c.reason, len(c.marks)), ("", 2), c.marks)
        self.assertLess(max(off(c.marks, M @ (700, 250, 1)), off(c.marks, M @ (1300, 900, 1))), 16)
        c = self.both(dark(self.before, 1), dark(moved(village(noise=2))[0], 2))
        self.assertEqual((c.reason, c.marks), ("", []))

    def test_much_grain(self):
        c = self.both(grain(self.before, 20, 1), grain(moved(village(noise=2))[0], 20, 2))
        self.assertEqual((c.reason, c.marks), ("", []))
        self.assertGreater(c.seen.mean(), 0.8)

    def test_letters_over_the_feed_are_no_change(self):
        now, M = moved(village(extra=((700, 250, 230),), noise=2))
        c = self.both(lettered(self.before), lettered(now))
        self.assertEqual((c.reason, len(c.marks)), ("", 1), c.marks)
        self.assertLess(off(c.marks, M @ (700, 250, 1)), 16)
        self.refused(self.both(lettered(self.before), lettered(village(seed=9))), "not the same place")

    def test_rows_of_a_field(self):
        now, M = moved(rows(3, 2))
        c = self.both(rows(3, 1), now)
        self.assertEqual((c.reason, c.marks), ("", []))
        at = c.to_present @ (960, 540, 1)       # not one row beside
        self.assertLess(np.hypot(*(at[:2] / at[2] - M @ (960, 540, 1))), 3.0)
        self.refused(self.both(rows(3, 1), rows(9, 2)), "not the same place")

    def test_nothing_but_sky(self):
        sky = np.float32([230, 190, 150]) * np.linspace(1, 0.7, H, dtype=np.float32)[:, None, None] * np.ones((H, W, 1), np.float32)
        for s in (1.5, 8):
            c = self.both(grain(sky, s, 1), grain(sky, s, 2))
            self.assertIn(c.reason, ("too few points", "not the same place"))
            self.assertEqual((c.marks, bool(c.seen.any())), ([], False))

    def test_sizes(self):
        now = village(extra=((700, 250, 230),), noise=2)
        for w, h in ((1280, 720), (960, 540), (1279, 719), (1439, 811), (3840, 2160)):
            a, b = (cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA if w < W else cv2.INTER_LINEAR) for p in (self.before, now))
            c = self.both(a, b)
            self.assertEqual((c.reason, len(c.marks), c.then.shape, c.seen.shape), ("", 1, b.shape, (h // 8, w // 8)), (w, h, c.marks))
            self.assertLess(off(c.marks, (700 * w / W, 250 * h / H)), 16 * w / W)
        for w, h in ((1080, 1920), (1439, 811), (2704, 1520), (3840, 2160), (1280, 720)):      # a larger one takes too long
            k, small = changes.shrink(np.zeros((h, w, 3), np.uint8))
            self.assertLessEqual(max(small.shape), 1290)
        a, b = (cv2.rotate(p, cv2.ROTATE_90_CLOCKWISE) for p in (self.before, now))
        self.assertLess(off(self.both(a, b).marks, (H - 250, 700)), 16)

    def test_the_twentieth_visit(self):
        places = changes.Places()
        self.assertEqual([places.remember(self.before if n == 9 else village(seed=9), float(n), str(n)) for n in range(20)], list(range(1, 21)))
        self.assertEqual([v.number for v in places.visits], list(range(9, 21)))
        c = places.compare(moved(village(noise=2))[0], 60.0)
        self.assertEqual((c.place, c.clock_text, c.reason, c.marks), (10, "9", "", []))

    def test_wrong_inputs_are_refused_in_plain_words(self):
        places, small = changes.Places(), self.before[::4, ::4]
        for wrong in (None, small.tolist(), small[..., 0], np.dstack([small, small[..., :1]]), small / 255.0, small[:0], small[:2, :2]):
            for ask in (lambda: places.remember(wrong, 0.0), lambda: self.places.compare(wrong, 0.0)):
                with self.assertRaisesRegex(ValueError, "a picture must be"):
                    ask()
        with self.assertRaisesRegex(ValueError, "the time of a picture"):
            places.remember(small, float("nan"))
        self.assertEqual((places.visits, places.remember(small, 0.0)), ([], 1))
        kept = small.copy()
        kept.flags.writeable = False
        places.remember(kept, 5.0)                          # a picture nobody may write to, and a clock that ran back
        self.assertEqual((places.compare(kept, 2.0).reason, places.compare(kept, 2.0).ago_seconds), ("", -3.0))

    def test_beside_a_second_thread(self):
        places, trouble, now = changes.Places(), [], moved(village(noise=2))[0]
        places.remember(self.before, 0.0)

        def work():
            try:
                for _ in range(3):
                    c = places.compare(now, 60.0)
                    assert c is None or (c.reason == "" and c.marks == [])
            except Exception as error:
                trouble.append(error)
        t = threading.Thread(target=work)
        t.start()
        for k in range(4):
            places.remember(self.before, float(k))
            places.forget()
        t.join()
        self.assertEqual(trouble, [])

    def test_a_missing_net_stops_visibly(self):
        with self.assertRaises(FileNotFoundError):
            changes.Places("no such folder")


if __name__ == "__main__":
    unittest.main()
