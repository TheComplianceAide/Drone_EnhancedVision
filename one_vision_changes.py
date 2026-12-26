"""What changed since last time.

The pilot remembers a place and comes back minutes or hours later.  The old picture is laid
under the present one: corners that look alike, one flat ground, then a small smooth shift
where the ground is not flat.  Every place that looks different is looked for again nearby, the
old piece in the present picture and the present piece in the old one; what is not found either
way has changed.  Where that is not plain, the movement net is asked if a thing came or left.

Coming back beside the place, tall things slide over the ground, all the same way.  Where they
did nothing can be told: it is greyed out, and the way they slid is the way to fly.
Greyed out too: water, smoke and leaves, which never look the same twice, and lines that some
feeds draw over the picture.

The pilot sees decoded pixels only, moved and evened in brightness, and marks over them.
"""
from __future__ import annotations

import threading
from collections import namedtuple
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

import one_vision_watch as watch
from one_vision_run import WEIGHTS

WIDE, WIDEST = 960, 1290        # the comparison is made on a picture about this long, never longer than that; "small pixels" are its pixels
MOST = 12                       # visits kept, 8 MB each at 1920 x 1080; the oldest goes first
POINTS, ENOUGH = 1400, 25       # corners per picture; how many must agree on one way to lay the pictures
SUSPECTS, ASKED = 70, 16        # places looked at closely; the net is asked about as many of the strongest,
UNSURE = 0.5, 3.0               # if they stand out neither too little nor so much that there is nothing to ask
PIECE, FAR = 6, 12              # half the side of a piece that is looked for again, and how far, small pixels
LARGE, VOICES = 12, 40          # the same for a tall thing, and how many places are asked for them
SLID = 6.0                      # picture pixels a tall thing may slide and still be compared
SURE, LIT = 5.0, 3.5            # a change stands out this many times over the usual suspect of its picture; the second after the light changed
PLAINER = 2.5                   # where half the picture is restless a change must stand out so many times further
FAINT = 3.0                     # grey levels; the usual suspect counts as at least this much
SAYS, DOUBT = 0.30, 0.10        # how much the net's certainty weighs, and what it must outweigh
MANY, FEWER, LESS = 3.0, 25, 2.0        # when most suspects differ MANY times more than places do here, they have changed: then so many places that differ LESS are the usual suspects
LONG = 2400                     # seconds; later the shadows have slid too and say nothing about where the drone is
SPECK, MARKS = 10, 5            # picture pixels: a smaller thing must stand out 1.4 times as far; marks at most
SIDES = (5, 0), (-5, 0), (0, 5), (0, -5)        # a piece may also be found with its neighbour on one side
LOGS = np.log(np.arange(256, dtype=np.float32) + 6)
SUNLESS = np.float32([[0.88, -0.42, -0.25], [0.0, 0.754, -0.657]])  # at right angles to what a shadow takes: blue .82, green 1.02, red 1.17
YCC = np.float32([[0.114, 0.587, 0.299], [0.5, -0.3313, -0.1687], [-0.0813, -0.4187, 0.5]]) / 255

Visit = namedtuple("Visit", "number when clock picture k small points words")   # k: picture pixels per small pixel; words: what the corners look like


@dataclass
class Comparison:
    place: int
    ago_seconds: float
    then: np.ndarray            # the remembered picture under the present one, evened; black where it did not show
    seen: np.ndarray            # 1/8 size: here the two can be compared
    marks: list = field(default_factory=list)       # what changed: x, y, size, strength (1 is just enough), strongest first
    to_present: np.ndarray | None = None            # remembered pixel -> present pixel; None when the place was not found
    reason: str = ""            # why nothing can be compared
    move: tuple | None = None   # the way tall things slid, pixels: fly that way until they stand as they stood
    clock_text: str = ""


def seconds(when):
    if not np.isfinite(float(when)):
        raise ValueError("the time of a picture must be a number of seconds; this is %s" % when)
    return float(when)


def shrink(picture):
    if getattr(picture, "dtype", None) != np.uint8 or picture.ndim != 3 or picture.shape[2] != 3 or min(picture.shape[:2]) < 8:
        raise ValueError("a picture must be height x width x 3, blue green red, whole numbers up to 255; this is %s %s"
                         % (getattr(picture, "dtype", type(picture).__name__), getattr(picture, "shape", "")))
    k = max(1, round(max(picture.shape[:2]) / WIDE), int(np.ceil(max(picture.shape[:2]) / WIDEST)))
    return k, picture if k == 1 else cv2.resize(picture, (picture.shape[1] // k, picture.shape[0] // k), interpolation=cv2.INTER_AREA)


def grey(small, limit, tiles):
    return cv2.createCLAHE(limit, tiles).apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))


def corners(small):
    k, d = cv2.ORB_create(POINTS, 1.2, 6, fastThreshold=12).detectAndCompute(grey(small, 4.0, (8, 6)), None)
    return np.float32([q.pt for q in k]).reshape(-1, 2), d if d is not None else np.zeros((0, 32), np.uint8)


def pairs(visit, points, words):
    """Corners of the old picture and where they are now."""
    two = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(words, visit.words, 2) if min(len(words), len(visit.words)) > 7 else []
    m = [q[0] for q in two if q[0].distance < 0.78 * q[1].distance]
    return visit.points[[q.trainIdx for q in m]].reshape(-1, 2), points[[q.queryIdx for q in m]].reshape(-1, 2)


def lay(p, q):
    """The homography most pairs agree on, and how many do.  One that folds or squeezes the picture is none."""
    M, ok = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 2.0, maxIters=3000, confidence=0.999) if len(p) > 7 else (None, None)
    if M is None or not ok.any():
        return None, 0
    grown = np.linalg.det(M) / (np.c_[p, np.ones(len(p))][ok.ravel() > 0] @ M[2]) ** 3
    return (M, int(ok.sum())) if grown.min() > 0.05 and grown.max() < 20 else (None, 0)


def through(M, p):
    return cv2.perspectiveTransform(np.float32(p).reshape(-1, 1, 2), M).reshape(np.shape(p))


def finer(M, old, now):
    """Corners lay it within a few pixels; the ground itself does it better.  The better M, and what it leaves over, smooth."""
    size, s, d = now.shape[1::-1], None, cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    d.setFinestScale(2)
    d.setVariationalRefinementIterations(0)
    y, x = np.mgrid[3:size[1]:6, 3:size[0]:6]
    p, b = np.stack([x, y], -1).astype(np.float32), grey(now, 3.0, (12, 8))
    for _ in range(3):
        a = grey(cv2.warpPerspective(old, M, size), 3.0, (12, 8))
        f, back = d.calc(a, b, None)[y, x], d.calc(b, a, None)
        at = np.clip(np.rint(p + f).astype(int), 0, np.array(size) - 1)
        edge = cv2.blur(cv2.absdiff(a, cv2.blur(a, (9, 9))), (9, 9))[y, x]      # sure is what comes back, and has something to hold on to
        ok = (np.linalg.norm(f + back[at[..., 1], at[..., 0]], axis=2) < 0.7) & (edge > max(2, np.quantile(edge, 0.3)))
        better = cv2.findHomography(p[ok], (p + f)[ok], cv2.RANSAC, 0.7)[0] if ok.sum() > 200 else None
        off = 99 if better is None else np.abs(through(better, p[::16, ::16]) - p[::16, ::16]).max()
        if off > 20:
            break
        M, r = better @ M, p + f - through(better, p)
        w = (ok & (np.linalg.norm(r, axis=2) < 4)).astype(np.float32)[..., None]
        s = cv2.GaussianBlur(r * w, (0, 0), 7) / (cv2.GaussianBlur(w, (0, 0), 7)[..., None] + 0.1)
        if off < 3:
            break
    return M, s if s is not None and np.quantile(np.linalg.norm(s, axis=2), 0.9) > 0.5 else None


def under(picture, M, s, size, k, border=cv2.BORDER_CONSTANT):
    """``picture`` moved by M, then by the smooth shift ``s``, which was measured k times smaller."""
    if s is None:
        return cv2.warpPerspective(picture, M, size, borderMode=border)
    x, y = np.meshgrid(*(np.arange(0, n + 8 * k, 8 * k, np.float32) for n in size))
    d = cv2.remap(s, (x / k - 3) / 6, (y / k - 3) / 6, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * k
    at = cv2.warpAffine(through(np.linalg.inv(M), np.stack([x, y], -1) - d), np.float32([[8 * k, 0, 0], [0, 8 * k, 0]]), size)
    return cv2.remap(picture, at, None, cv2.INTER_LINEAR, borderMode=border)


def evened(then, old, now, shown):
    """The old picture with middle and spread of every colour as in the present one."""
    at, table = shown[::7, ::7] > 0, np.zeros((256, 1, 3), np.uint8)
    for c in range(3 if at.sum() > 50 else 0):
        (l, m, u), (p, q, r) = (np.percentile(z[::7, ::7, c][at], (15, 50, 85)) for z in (old, now))
        table[1:, 0, c] = np.clip((np.arange(1, 256) - m) * np.clip((r - p + 2) / (u - l + 2), 0.4, 2.5) + q, 1, 255)
    return cv2.LUT(then, table)


def slides(small, large):
    """From beside the place all tall things slide the same way over the ground.  The slide of each small piece, which are sure
    and go one way, and that way: of the large pieces, which see a roof or a whole tree, else of the small ones.  None if they do not agree."""
    top = lambda z: np.stack(np.unravel_index(z.reshape(len(z), 2, -1).argmax(2), z.shape[2:])[::-1], -1) - FAR
    size = lambda z: np.linalg.norm(z, axis=-1)
    at, way = top(small), None
    step = at.mean(1)
    sure = (small.max((2, 3)).min(1) > 0.75) & (size(at[:, 0] - at[:, 1]) <= 2) & (size(step) >= 2)
    unit = step / np.maximum(size(step), 1e-3)[:, None]
    same = (unit @ unit.T > 0.8) & sure & sure[:, None]
    sure = same[same.sum(1).argmax()] if same.sum(1).max() >= max(2, 0.6 * sure.sum()) else sure & False
    if len(large):                              # every large piece found better elsewhere is a voice
        at = top(large)
        at = at[(large.max((2, 3)) > np.maximum(0.7, large[:, :, FAR, FAR] + 0.15)) & (size(at) >= 2)]
        if len(at) >= 5:
            unit = at / size(at)[:, None]
            same = max(unit @ unit.T > 0.9, key=np.sum)
            if same.sum() < 0.6 * len(at):      # a busy place is found again anywhere; then ten must agree on the length as well
                same = max(size(at[:, None] - at) < 3, key=np.sum)
            way = np.median(at[same], 0)
            way = way if same.sum() >= max(5, min(10, 0.6 * len(at))) and size(way) >= 2 else None
    beside = way is not None or (sure.sum() >= 4 and np.median(size(step[sure])) > 2.4)
    return step, sure, step[sure].mean(0) if way is None and sure.any() else way, beside


def hidden(a, b, way, k):
    """Where something stands elsewhere now, further along ``way``, and the ground it hid or uncovered; half the size of a and b."""
    a, b = (cv2.resize(z, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for z in (a, b))
    long, here, best, out = np.hypot(*way), cv2.blur((a - b) ** 2, (5, 5)), np.zeros(a.shape, np.float32), np.zeros(a.shape, np.uint8)
    least = np.minimum(0.5 * here - 0.02, 0.1 + 4 * float(np.median(here)))
    shift = lambda z, s: cv2.warpAffine(z, np.float32([[1, 0, way[0] / long * s], [0, 1, way[1] / long * s]]), a.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    for s in np.arange(1.0, min(12, long + 3)):
        e = cv2.blur((a - shift(b, s)) ** 2, (5, 5))
        e = np.maximum(e, shift(e, -s))         # from both pictures: what only came or left is found from one of them
        best[e < least], least = s, np.minimum(e, least)
    best = cv2.medianBlur(best, 5)
    for s in np.unique(best[2 * k * best >= SLID]):
        out |= cv2.dilate((best == s).astype(np.uint8), np.ones((9 + int(s),) * 2, np.uint8))
    return out


def restless(a, b, shown):
    """Where both patterns are full of detail and over some 100 pixels around nothing of it is the same: water, smoke, leaves."""
    a, b, s = (cv2.resize(z, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) for z in (a, b, shown.astype(np.float32)))
    near = [cv2.warpAffine(b, np.float32([[1, 0, x], [0, 1, y]]), a.shape[::-1], borderMode=cv2.BORDER_REPLICATE) for x in (0, 1, -1) for y in (0, 1, -1)]

    def other(n, near, alike, much):            # laid a little wrong is not other
        aa, bb = (cv2.blur(z * z, (n, n)) for z in (a, b))
        return (np.max([cv2.blur(a * z, (n, n)) for z in near], 0) < alike * cv2.sqrt(aa * bb)) & (np.minimum(aa, bb) > much) & (s > 0.5)
    on = cv2.morphologyEx(other(15, near, 0.4, 0.08).astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)) > 0
    at = cv2.connectedComponents((on | other(7, near[:1], 0.5, 0.05)).astype(np.uint8))[1]        # up to its rim
    on = cv2.copyMakeBorder(np.isin(at, np.setdiff1d(at[on], 0)).astype(np.uint8), 9, 9, 9, 9, cv2.BORDER_REPLICATE)
    on = cv2.dilate(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), np.ones((9, 9), np.uint8))[9:-9, 9:-9].copy()
    if on.any():                                # and small calm places in it
        n, at, sizes, _ = cv2.connectedComponentsWithStats(1 - on, connectivity=4)
        on[np.isin(at, np.nonzero(sizes[:, 4] < 600)[0])] = 1
    return cv2.resize(on, shown.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0


def written(before, now, M, p, h=8):
    """Is it a line or letter drawn over the feed: at p, or where p was, both pictures show the same on the same pixels, though the camera has moved?"""
    back = np.rint(through(np.linalg.inv(M), [[p]])[0, 0]).astype(int)
    for x, y in (p, back) if np.hypot(*(p - back)) > 3 else ():
        a, b = (z[max(0, y - h):max(0, y + h + 1), max(0, x - h):max(0, x + h + 1)].astype(np.float32) for z in (before, now))
        if a.size:
            a, b = (z - cv2.blur(z, (7, 7)) for z in (a, b))
            if min(a.std(), b.std()) > 7 and cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] > 0.6:
                return True
    return False


def pattern(small):
    """Brightness, and light and colour of every pixel against the 15 x 15 around it, as a share of the contrast there."""
    z = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb), (3, 3), 0)
    y, m = z[..., 0], cv2.boxFilter(z, cv2.CV_32F, (15, 15))
    much = cv2.sqrt(np.maximum(cv2.sqrBoxFilter(y, cv2.CV_32F, (15, 15)) - m[..., 0] ** 2, 0)) + 3
    return y.astype(np.float32), cv2.divide(cv2.subtract(z, m, dtype=cv2.CV_32F), cv2.merge([much] * 3))


def tint(small):
    """Colour that neither sun nor shadow changes, at half the size, against what lies around it."""
    z = cv2.LUT(cv2.resize(small, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), LOGS)
    z = cv2.boxFilter(cv2.transform(z, SUNLESS), -1, (3, 3))
    return z - cv2.boxFilter(z, -1, (31, 31))


def apart(ta, tb, p, q):
    """Difference in colour between small patches of one picture, at p, and of the other, at q."""
    y, x = np.mgrid[-1:2, -1:2].reshape(2, 1, 9)
    (u, v), (m, n) = (np.clip(z // 2, 1, np.array(ta.shape[1::-1]) - 2).T[..., None] for z in (p, q))
    return np.linalg.norm(ta[v + y, u + x] - tb[n + y, m + x], axis=2).max(1)


def likeness(a, b, p, reach, ok, sides=((0, 0),), h=PIECE):
    """How alike the piece at p is to the pieces up to ``reach`` pixels from it in the other picture:
    what was there looked for now, what is there looked for then.  Best of all ``sides``."""
    m, out = h + reach, np.full((2,) + ok.shape, -1, np.float32)
    for u, v in p + np.array(sides):
        piece, wide = np.s_[v - h:v + h + 1, u - h:u + h + 1], np.s_[v - m:v + m + 1, u - m:u + m + 1]
        out[0] = np.maximum(out[0], cv2.matchTemplate(b[wide], a[piece], cv2.TM_CCOEFF_NORMED))
        out[1] = np.maximum(out[1], cv2.matchTemplate(a[wide], b[piece], cv2.TM_CCOEFF_NORMED)[::-1, ::-1])
    return np.where(ok, out, -1)


def judge(old, now, shown, soon, k):
    """The places whose pattern differs most, how far each stands out (1 is enough), where in the old picture each lies best,
    where the two can be compared (what is restless is taken out of ``shown`` too), the way tall things slid, and whether that is because the drone is beside the place."""
    old, now = (cv2.convertScaleAbs(z, alpha=min(4, max(1, 110 / max(1, np.percentile(z[::7, ::7], 97))))) for z in (old, now))    # a dark one is made brighter
    (a, pa), (b, pb), ta, tb, m = pattern(old), pattern(now), tint(old), tint(now), PIECE + FAR + 10
    all_of_it = shown.sum()
    shown[restless(pa[..., 0], pb[..., 0], shown)] = 0
    clear, still = shown.copy(), shown.sum() / max(all_of_it, 1)
    u = cv2.sqrt(cv2.boxFilter(cv2.transform((pa - pb) ** 2, np.ones((1, 3), np.float32)), -1, (3, 3)))
    u = cv2.boxFilter(u, -1, (5, 5)) * shown
    at = np.argwhere((u == cv2.dilate(u, np.ones((15, 15), np.uint8))) & (u > 0))[:, ::-1]
    much = u[at[:, 1], at[:, 0]]
    at, much = at[np.argsort(-much)], np.sort(much / np.median(much))[::-1] if len(at) else much
    less = int((much > LESS).sum())
    many = (much > MANY).sum() > SUSPECTS // 2 and less < len(at) - FEWER
    at = np.r_[at[:SUSPECTS], at[less:less + FEWER if many else less]]
    if not len(at):
        return at, np.zeros(0), at, clear, None, False
    fa, fb = (cv2.copyMakeBorder(z, m, m, m, m, cv2.BORDER_REFLECT_101) for z in (a, b))
    y, x = np.mgrid[-FAR:FAR + 1, -FAR:FAR + 1]
    first = np.array([likeness(fa, fb, p + m, FAR, x == x) for p in at])
    step, sure, way, beside = slides(first, np.array([likeness(fa, fb, p + m, FAR, x == x, h=LARGE) for p in at[:VOICES if soon else 0]]))
    beside = beside and soon
    if beside:
        clear[cv2.resize(hidden(pb[..., 0], pa[..., 0], way, k), shown.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0] = 0
    for i in np.nonzero(sure & (k * np.linalg.norm(step, axis=1) > SLID))[0]:
        cv2.circle(clear, tuple(map(int, at[i])), int(np.hypot(*step[i])) + 11, 0, -1)
    ok, reach = np.hypot(x, y) <= 2.9, 3        # what is laid a little wrong is no change, nor is what slid with the others
    if way is not None:
        long, (i, j) = np.hypot(*way), way / np.hypot(*way)
        reach = int(min(FAR, np.ceil(max(1.6 * long, 1.4 * np.linalg.norm(step[sure], axis=1).max(initial=0)) + 1)))
        ok |= (x * i + y * j > 0) & (np.hypot(x, y) <= reach) & (abs(y * i - x * j) <= 1.6)
    cut, top = np.s_[FAR - reach:FAR + reach + 1, FAR - reach:FAR + reach + 1], lambda z: np.array(np.unravel_index(z.argmax(), z.shape))[::-1] - FAR
    (new, left), laid, went = np.zeros((2, len(at))), at.copy(), np.zeros_like(at)
    for i, p in enumerate(at):
        near, both = (f(np.where(ok, first[i], -1), 0) for f in (np.max, np.min))
        best = near.max() if near.max() > 0.97 else max(near.max(), likeness(fa, fb, p + m, reach, ok[cut], SIDES).max())
        h = np.s_[p[1] + m - PIECE:p[1] + m + PIECE + 1, p[0] + m - PIECE:p[0] + m + PIECE + 1]
        went[i] = top(near)
        new[i] = np.sqrt(max(1 - best * best, 0))
        left[i] = new[i] * max(fa[h].std(), fb[h].std())
        if both.max() > max(0.6, both[FAR, FAR] + 0.05):        # found from both sides: it only slid, or is laid a little wrong
            laid[i] = np.clip(p - top(both), 0, np.array(a.shape[::-1]) - 1)
    colour = np.minimum(apart(ta, tb, at, at), np.maximum(apart(ta, tb, at - went, at), apart(ta, tb, at, at + went)))
    many = many and np.median(new[:SUSPECTS]) > 0.6       # what only slid, or stands beside a smooth sky, is found again
    every = np.s_[SUSPECTS:] if many else np.s_[:SUSPECTS]
    odd, usual = u[at[:, 1], at[:, 0]] * new, np.median(colour[every]) + 1e-4
    strength = odd / max(np.median(odd[every]), 1e-3) * np.sqrt(left / max(np.median(left[every]), FAINT) * (colour + usual) / (2 * usual))
    strength /= np.interp(np.median(new[every]), (0.35, 0.5), (SURE, LIT)) * np.interp(still, (0.5, 0.95), (PLAINER, 1))         # where every suspect is strong none stands out as far
    return at, np.where(clear[at[:, 1], at[:, 0]] > 0, strength, 0), laid, clear, way, beside


def ask(net, old, now, at, laid, r=36, k=24):
    """The net's certainty that a thing stands in one picture and not in the other: it is shown both, once in each order of time."""
    (a, b), two = (cv2.copyMakeBorder(z, r, r, r, r, cv2.BORDER_REFLECT_101) for z in (now, old)), []
    for p, q in zip(at, laid):
        u, v = (z[y:y + 2 * r, x:x + 2 * r].astype(np.float32) for z, (x, y) in ((a, p), (b, q)))
        (m, s), (n, t) = ((z.mean((0, 1)), z.std((0, 1)).mean() + 4) for z in (u, v))
        two.append([u, np.clip((v - n) * np.clip(s / t, 0.5, 2) + m, 0, 255)])     # the old piece in the light of the new
    p = torch.from_numpy(np.stack(two, 1)[:, :, r - k:r + k, r - k:r + k] @ YCC.T)
    light = (p[..., 0] * 219 + 16) / 255
    colour = torch.nn.functional.avg_pool2d(p[..., 1:].flatten(0, 1).permute(0, 3, 1, 2), 2).view(2, len(at), 2, k, k) * (224 / 255)
    L = torch.cat([torch.stack([light[i]] + [light[1 - i]] * (len(watch.LAGS) - 1), 1) for i in (0, 1)])
    C = torch.cat([torch.cat([colour[i]] + [colour[1 - i] - colour[i]] * 2, 1) for i in (0, 1)])
    with torch.inference_mode():
        cue = net(watch.pack(L.contiguous(), C.contiguous()))[0][:, 0].view(2, len(at), k // 2, k // 2)
    return cue[:, :, k // 4 - 2:k // 4 + 2, k // 4 - 2:k // 4 + 2].amax((0, 2, 3)).numpy()


def extent(a, b, p, r=32):
    """Middle and size of the thing at p, from where the two pictures differ in brightness."""
    o = np.maximum(p - r, 0)
    d = np.abs(cv2.GaussianBlur((a - b)[o[1]:p[1] + r + 1, o[0]:p[0] + r + 1], (0, 0), 1.0))
    d, (x, y), usual, near = np.maximum(d - np.median(d), 0), p - o, np.median(d), np.zeros_like(d)
    near[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = 1
    for share in (0.3, 0.45, 0.6):              # more, if it runs into what lies around
        on = (d > max(share * (d * near).max(), 2 * usual)).astype(np.uint8)
        at = cv2.connectedComponents(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))[1]
        v, u = np.nonzero(at == at[np.unravel_index((d * near).argmax(), d.shape)])
        if max(np.ptp(u), np.ptp(v)) < 1.5 * r:
            break
    return o + ((u.min() + u.max()) / 2, (v.min() + v.max()) / 2), float(max(np.ptp(u), np.ptp(v)) + 1)


def heading(way):
    """The direction to fly in words; up in the picture is forward."""
    x, y = (float(v) / max(float(np.hypot(*way)), 1e-6) for v in way)
    return "move " + " and ".join(["forward"] * (y < -0.38) + ["back"] * (y > 0.38) + ["left"] * (x < -0.38) + ["right"] * (x > 0.38))


class Places:
    """Remembered visits.  ``compare`` may run in a second thread: the list is replaced, never changed."""

    def __init__(self, weights=WEIGHTS):
        self.lock, self.visits, self.count, self.net, self.last = threading.Lock(), [], 0, None, {}
        own = Path(weights) / "changes.pt"              # the movement net the limits here were set with
        net = watch.of(torch.load(own if own.exists() else Path(weights) / "watch.pt", map_location="cpu", weights_only=True)["net"])
        self.net = getattr(net, 'one', net)

    def remember(self, picture, when_seconds, clock_text=""):
        k, small = shrink(picture)
        kept = seconds(when_seconds), clock_text, picture.copy(), k, small, *corners(small)
        with self.lock:
            self.count += 1
            self.visits = (self.visits + [Visit(self.count, *kept)])[-MOST:]
            return self.count

    def forget(self):
        with self.lock:
            self.visits = []

    def compare(self, picture, when_seconds):
        visits, when = self.visits, seconds(when_seconds)
        if not visits:
            return None
        k, now = shrink(picture)
        (H, W), (h, w) = picture.shape[:2], now.shape[:2]
        points, words = corners(now)
        if len(visits) > 1:                     # a quick look with every fourth corner; of equal visits the last
            n = [len(pairs(v, points[::4], words[::4])[0]) for v in visits]
            visits = [v for v, c in zip(visits, n) if c >= 0.6 * max(n)][-2:]
        tried = [(v, *lay(*pairs(v, points, words))) for v in visits]
        v, M, n = [t for t in tried if t[2] >= 0.7 * max(c for *_, c in tried)][-1]
        out = Comparison(v.number, when - v.when, np.zeros_like(picture), np.zeros((H // 8, W // 8), bool), clock_text=v.clock)
        few = min(len(words), len(v.words)) < 3 * ENOUGH
        if few or n < ENOUGH:
            out.reason = "too few points" if few else "not the same place"
            return out
        M, s = finer(M, v.small, now)
        size = lambda k: np.array([[k, 0, 0.5 * k - 0.5], [0, k, 0.5 * k - 0.5], [0, 0, 1.0]])
        out.to_present = T = size(k) @ M @ np.linalg.inv(size(v.k))
        old, shown = under(v.small, M, s, (w, h), 1, cv2.BORDER_REPLICATE), under(np.ones(v.small.shape[:2], np.uint8), M, s, (w, h), 1)
        for z in (old, now):                    # the empty rim of a turned picture shows nothing
            shown[cv2.morphologyEx(cv2.inRange(z, (0, 0, 0), (3, 3, 3)), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)) > 0] = 0
        out.then = evened(under(v.picture, T, s, (W, H), k), old, now, shown)
        shown = cv2.erode(shown, np.ones((2 * PIECE + 3,) * 2, np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        a, b = (cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.float32) for z in (shrink(out.then)[1], now))
        view = shown.mean()
        at, strength, laid, clear, way, beside = judge(old, now, shown, out.ago_seconds < LONG, k)
        out.seen, little = cv2.resize(clear, (W // 8, H // 8), interpolation=cv2.INTER_NEAREST) > 0, clear.sum() < 0.4 * shown.sum()
        if way is not None and (beside or little):
            out.move = tuple(float(c) * k for c in way)
        if view < 0.1:
            out.move = tuple(float(c) for c in through(T, [[v.picture.shape[1] / 2, v.picture.shape[0] / 2]])[0] - (W / 2, H / 2))
            out.reason = "hardly any of the place is in view: " + heading(out.move)
        elif little and out.move:
            out.reason = "too far to the side: " + heading(out.move)
        elif shown.mean() < 0.1 * view:
            out.reason = "nearly all of it moves by itself, as water does"
        self.last = dict(at=k * at + (k - 1) / 2, plain=strength.copy(), cue=np.zeros(len(at)), agree=n)       # for the tests
        i = [i for i in np.argsort(-strength)[:ASKED] if UNSURE[0] < strength[i] < UNSURE[1]]
        if i:
            self.last["cue"][i] = cue = ask(self.net, old, now, at[i], laid[i])
            strength[i] *= np.exp(SAYS * cue - DOUBT)
        for i in np.argsort(-strength):
            if out.reason or strength[i] < 1 or len(out.marks) == MARKS:
                break
            if v.small.shape == now.shape and written(v.small, now, M, at[i]):
                continue
            if all(np.hypot(*(k * at[i] - (m["x"], m["y"]))) > 0.6 * m["size"] + 8 * k for m in out.marks):
                (x, y), r = extent(a, b, at[i])
                if k * r >= SPECK or strength[i] >= 1.4:
                    out.marks.append(dict(x=float(k * x + (k - 1) / 2), y=float(k * y + (k - 1) / 2), size=k * r, strength=float(strength[i])))
        return out
