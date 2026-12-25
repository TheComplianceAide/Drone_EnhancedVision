"""Pairs of 1920x1080 pictures of one place, then and now, with known changes: the test for "what changed since last time".

    python tools/one_vision/change_pairs.py FOLDER PICTURES [FIRST]     44 pairs into FOLDER; PICTURES lists held-out photos,
                                                                        FIRST is the first seed (880000: the test in the receipt)
    python tools/one_vision/change_score.py FOLDER                      scores one_vision_changes.py on them

Country with fields, roads, fences, houses, halls, trees and parked cars, all with a height, so that the sun casts
every shadow and things that stand up lean away from the point under the camera.  The ground itself rolls a little.
Both visits go through H.264 at about 8 Mbit/s.  Four pairs are cut from held-out photographs taken from above, with
the cut-outs of make_clips.py pasted in.  Pictures are kept as JPEG, the truth in truth.json.
"""
import json, subprocess, sys, time, zlib
from pathlib import Path
import cv2
import numpy as np
cv2.setNumThreads(1)
if len(sys.argv) < 3:
    raise SystemExit(__doc__)
HERE, PICTURES, FIRST = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 880000
W, H = 1920, 1080
FAR = 1700.0                    # height of the camera over the ground, in pixels of ground
SUNNY = .78                     # share of the light that comes straight from the sun; .1 when clouds cover it
TALL = 36.0                     # what counts as a tall thing when the slide is given in pixels

# group: how many, sun in degrees, minutes in between, changes
GROUPS = dict(same=6, minutes=8, hours=8, hours_same=4, sideways=6, turned=4, photo=4, other=4)
SLIDE = (6, 9, 12, 16, 20, 25)
TURN = ((25, 1.15), (50, 1.3), (75, 1.45), (90, 1.6))


def noise(rng, h, w, s):
    k = max(1, int(s))
    a = rng.normal(0, 1, (h // k + 4, w // k + 4)).astype(np.float32)
    if k == 1:
        return cv2.GaussianBlur(a, (0, 0), s)[:h, :w] * (2 * np.sqrt(np.pi) * s)
    return cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)[k:k + h, k:k + w]


def corners(c, l, w, a):
    q = np.array([[-l, -w], [l, -w], [l, w], [-l, w]], float) / 2
    return q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + c


class Land:
    """height, colour and number of every changed thing, for one visit"""
    def __init__(s, h, alb, ids): s.h, s.alb, s.ids = h, alb, ids
    def copy(s): return Land(s.h.copy(), s.alb.copy(), s.ids.copy())

    def put(s, c, a, l, w, form, col, k=0, on=None):
        """form(u, v) gives height (below 0: nothing there) and shade for u, v in [-1, 1]"""
        r = np.hypot(l, w) / 2 + 1; h, W_ = s.h.shape
        x0, x1, y0, y1 = max(0, int(c[0] - r)), min(W_, int(c[0] + r + 2)), max(0, int(c[1] - r)), min(h, int(c[1] + r + 2))
        if x1 <= x0 or y1 <= y0: return
        y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32); x -= c[0]; y -= c[1]; cut = (slice(y0, y1), slice(x0, x1))
        u, v = (x * np.cos(a) + y * np.sin(a)) * 2 / l, (-x * np.sin(a) + y * np.cos(a)) * 2 / w
        z, q = form(u, v); m = (abs(u) <= 1) & (abs(v) <= 1) & (z >= 0)
        base = on if on is not None else .3 * float(np.median(s.h[cut][m])) if m.any() else 0
        s.h[cut] = np.where(m, base + z, s.h[cut]); s.alb[cut] = np.where(m[..., None], np.asarray(col, np.float32) * q[..., None], s.alb[cut])
        if k: s.ids[cut] = np.where(m, k, s.ids[cut])


def car(u, v):
    cab = (abs(u + .1) < .5) & (abs(v) < .85); win = cab & ((abs(u + .1) > .33) | (abs(v) > .68))
    return np.where(cab, 7.5, 4.2) * np.clip(3 * (1.02 - abs(v)), .6, 1), np.where(win, .12, 1.)


def person(u, v):
    d = u * u + v * v
    return np.where(d <= 1, 8.5 * np.sqrt(np.clip(1.05 - d, 0, 1)), -1), np.where(abs(u) < .28, .35, np.where(u > 0, 1., .7))


def crate(z): return lambda u, v: (np.full_like(u, z), 1 - .3 * (np.sin(u * 9) > .6))
def bar(u, v): return np.full_like(u, 4.), 1 - .3 * (abs(u) > .9)
def hatch(u, v): return np.zeros_like(u), .5 + .8 * (v > .45)


def tarpaulin(rng):
    p, q, f = rng.uniform(4, 9), rng.uniform(4, 9), rng.uniform(0, 6)
    return lambda u, v: (.8 + .5 * np.sin(p * u + q * v + f), 1 + .16 * np.sin(p * u + q * v + f) + .1 * np.sin(q * u - p * v))


def country(rng, SH, SW, want, inside, kinds):
    """the same land at two visits, and what was changed between them"""
    N = lambda s: noise(rng, SH, SW, s); C = lambda *x: np.float32(x)
    g = N(90) + .4 * N(30); a, b = (np.clip((g - t) * 4 + .5, 0, 1)[..., None] for t in (-.5, .7))
    alb = C(.03, .085, .05) * (1 - b) * a + C(.09, .15, .14) * b + C(.08, .13, .17) * (1 - a)
    y, x = np.mgrid[:SH, :SW].astype(np.float32)
    for i in range(4):                                       # fields, some in rows
        m = np.zeros((SH, SW), np.uint8); t = rng.uniform(0, 3.1); c = rng.uniform(0, [SW, SH])
        cv2.fillPoly(m, [corners(c, *rng.uniform(300, 750, 2), t).astype(int)], 1)
        rows = 1 + (.22 * np.sin((x * np.cos(t) + y * np.sin(t)) * 6.28 / rng.uniform(6, 13)) if i % 2 else 0)
        alb = np.where(m[..., None] > 0, alb * .4 + .6 * rows_of(rows) * C(*(rng.choice([.035, .07, .13]) * rng.uniform(.7, 1.4, 3) * C(.7, 1.1, 1.1))), alb)
    alb = alb * np.exp(.16 * N(1.3) + .16 * N(4) + .16 * N(14) + .12 * N(50))[..., None]
    h = np.clip(1.2 + .8 * N(1.4) + .8 * N(5), 0, None) * (.5 + .5 * a[..., 0]); road = np.zeros((SH, SW), np.uint8)
    for i in range(3):
        p = np.array([[rng.uniform(0, SW), -20], [rng.uniform(0, SW), SH + 20]] if i % 2 else [[-20, rng.uniform(0, SH)], [SW + 20, rng.uniform(0, SH)]]).astype(int)
        cv2.line(road, tuple(map(int, p[0])), tuple(map(int, p[1])), 255, int(rng.choice([16, 26, 38])), cv2.LINE_AA)
    for _ in range(2): cv2.fillPoly(road, [corners(rng.uniform([300, 250], [SW - 300, SH - 250]), rng.uniform(200, 320), rng.uniform(140, 200), rng.uniform(0, 3)).astype(int)], 255)
    r = cv2.GaussianBlur(road, (0, 0), .8).astype(np.float32)[..., None] / 255
    alb = alb * (1 - r) + r * C(.1, .1, .1) * np.exp(.08 * N(1.3) + .1 * N(20))[..., None]; h *= 1 - r[..., 0]
    land = Land(h, alb, np.zeros((SH, SW), np.uint8)); far = cv2.distanceTransform(255 - road, cv2.DIST_L2, 3); busy = road.copy()
    halls, gates = [], []
    for i in range(18):                                      # houses with a ridge, halls with a flat roof
        c = rng.uniform(60, [SW - 60, SH - 60]); flat = i % 3 == 0; l, w = (rng.uniform(80, 130), rng.uniform(45, 65)) if flat else (rng.uniform(50, 90), rng.uniform(38, 60))
        if far[int(c[1]), int(c[0])] < l * .55 or busy[int(c[1]), int(c[0])]: continue
        z, s, t = rng.uniform(16, 26), 0 if flat else rng.uniform(.3, .7) * w / 2, rng.uniform(0, 3.1); col = rng.choice([.05, .12, .3]) * rng.uniform(.8, 1.2, 3)
        land.put(c, t, l, w, lambda u, v: (z + s * (1 - abs(v)), (1 - .15 * (np.sin(v * 40) > 0)) if not flat else 1 - .1 * (np.sin(u * 30) > .8)), col)
        cv2.circle(busy, tuple(map(int, c)), int(l * .75), 128, -1)
        if flat: halls.append((c, t, l, w, float(np.mean(col))))
    for _ in range(12):                                      # fences with a gate
        c = rng.uniform(120, [SW - 120, SH - 120]); t = rng.uniform(0, 3.1); d = np.array([np.cos(t), np.sin(t)]); n = rng.uniform(70, 130); G = rng.uniform(18, 26)
        ends = [c + d * q for q in (-n, -G / 2, G / 2, n)]
        if len(gates) == 5 or any(busy[int(e[1]), int(e[0])] for e in [c, *ends] if 0 <= e[0] < SW and 0 <= e[1] < SH) or min(*c) < 135: continue
        tone = float(rng.choice([.3, .45, .02])); px = lambda e: tuple(int(v) for v in e)
        for p, q in ((0, 1), (2, 3)): cv2.line(land.h, px(ends[p]), px(ends[q]), 4., 2); cv2.line(land.alb, px(ends[p]), px(ends[q]), (tone,) * 3, 2); cv2.line(busy, px(ends[p]), px(ends[q]), 128, 14)
        cv2.circle(busy, px(c), 26, 128, -1); gates.append((c, t, G, tone, ends[1]))
    crown, wood = N(2.2), N(110); trees = np.zeros((SH, SW), np.float32)
    for _ in range(int(420 * SH * SW / 2.7e6)):
        c = rng.uniform(0, [SW, SH]); R = rng.uniform(6, 24); i, j = int(c[1]), int(c[0])
        if far[i, j] < R + 4 or busy[i, j] or wood[i, j] < rng.normal(.5, .5): continue
        x0, x1, y0, y1 = max(0, int(c[0] - 30)), min(SW, int(c[0] + 31)), max(0, int(c[1] - 30)), min(SH, int(c[1] + 31)); s = (slice(y0, y1), slice(x0, x1))
        q = np.hypot(x[s] - c[0], y[s] - c[1]) / R * (1 + .12 * crown[s]); z = R * rng.uniform(1.2, 1.8) * (.35 + .65 * np.sqrt(np.clip(1 - q * q, 0, 1))) + 2.2 * crown[s]
        up = (q < 1) & (z > h[s]) & (busy[s] == 0); h[s] = np.where(up, z, h[s]); trees[s] = np.where(up, 1, trees[s])
        alb[s] = np.where(up[..., None], C(.02, .06, .035) * np.float32(rng.uniform(.6, 1.6, 3) ** .5) * np.exp(.2 * crown[s])[..., None], alb[s])
    land.alb = alb; two, taken, made = [land, None], [], []

    paved = np.argwhere(road[::3, ::3] > 200) * 3
    def spot(room=56, view=True, near=None):
        on_road = rng.choice([0, 0, 5])
        for t in range(300):
            c = near + rng.uniform(-90, 90, 2) if near is not None else paved[rng.integers(len(paved))][::-1] + rng.uniform(0, 1, 2) if t % 5 < on_road else rng.uniform(60, [SW - 60, SH - 60]); i, j = int(c[1]), int(c[0])
            if not (40 < i < SH - 40 and 40 < j < SW - 40) or (view and not inside(c)): continue
            if land.h[i - 14:i + 15, j - 14:j + 15].max() < 5 and all(np.hypot(*(c - q)) > room for q in taken): taken.append(c); return c
    def colour(c, least=.6):
        """a colour that stands off from the ground there, more or less"""
        g = float(land.alb[int(c[1]) - 8:int(c[1]) + 9, int(c[0]) - 8:int(c[0]) + 9].mean())
        while True:
            q = rng.choice([.02, .05, .1, .2, .35, .55, .75]) * (np.ones(3) * rng.uniform(.9, 1.1, 3) if rng.random() < .6 else rng.uniform(.25, 1.6, 3))
            if abs(np.log(q.mean() / g)) > least: return np.clip(q, .01, .85)
    for _ in range(30):                                      # parked cars and other small things that stay, some beside each other
        c = spot(34, False)
        if c is not None: land.put(c, rng.uniform(0, 3.1), rng.uniform(21, 27), rng.uniform(9, 12), car, colour(c, .3))
        c = spot(34, False)
        if c is not None and rng.random() < .6: land.put(c, rng.uniform(0, 3.1), *rng.uniform(7, 18, 2), crate(rng.uniform(2, 9)), colour(c, .3))
    two = [land, land.copy()]
    def gate(s, q, o, k=0):
        e = q[4] + np.array([np.cos(o), np.sin(o)]) * q[2] / 2; two[s].put(e, o, q[2], 3.4, bar, np.ones(3) * q[3], k, on=0.)
    for n in range(want):
        kind = kinds[n % len(kinds)]; k = n + 1; who = int(rng.integers(2)); a = rng.uniform(0, 3.1)
        if kind == 'gate':
            G = [q for q in gates if inside(q[0]) and all(np.hypot(*(q[0] - t)) > 50 for t in taken)]
            if not G: kind = 'crate'
            else:
                q = G[0]; taken.append(q[0]); o = q[1] + rng.choice([-1, 1]) * rng.uniform(1.2, 1.8); gates[:] = [t for t in gates if t is not q]
                for s in (0, 1): gate(s, q, q[1] if s == who else o, k)
        if kind == 'hatch':
            G = [q for q in halls if inside(q[0])]
            if not G: kind = 'tarpaulin'
            else:
                c, t, l, w, tone = G[0]; halls[:] = [q for q in halls if q is not G[0]]; c = c + np.array([np.cos(t), np.sin(t)]) * l * rng.uniform(-.3, .3); z = float(land.h[int(c[1]), int(c[0])]) - .5
                two[who].put(c, t, rng.uniform(12, 20), rng.uniform(9, 14), hatch, np.ones(3) * (.008 if tone > .08 else .3), k, on=z)
        if kind in ('gate', 'hatch'): made.append((kind, who)); continue
        c = spot()
        if c is None: continue
        col = colour(c, .7 if kind == 'person' else rng.uniform(.3, .8)); l, w = rng.uniform(21, 27), rng.uniform(9, 12)
        form = car
        if kind == 'person': l = rng.uniform(6.5, 12); w, form = max(4.2, l * rng.uniform(.45, .7)), person
        if kind == 'crate': l, w = rng.uniform(8, 19, 2); form = crate(rng.uniform(4, 11))
        if kind == 'tarpaulin': l, w = rng.uniform(14, 36), rng.uniform(12, 24); form = tarpaulin(rng); col = np.float32([(.45, .16, .05), (.1, .22, .06), (.05, .25, .6), (.6, .6, .58)][rng.integers(4)])
        two[who].put(c, a, l, w, form, col, k)
        if kind == 'moved':
            c = spot(40, near=c)
            if c is not None: two[1 - who].put(c, a + rng.uniform(.3, 2.5), l, w, form, col, k)
        made.append((kind, who))
    for q in gates:
        o = q[1] + rng.choice([0, 0, 1.4, -1.6])
        for s in (0, 1): gate(s, q, o)
    return two, [(str(k), w) for k, w in made], trees


def rows_of(r): return r[..., None] if np.ndim(r) else r


def shade(h, az, el):
    d = np.array([np.cos(az), np.sin(az)]); t = np.tan(el); far = float(h.max()) / t; top = np.full_like(h, -99); q = 1.2
    while q < far:
        np.maximum(top, cv2.warpAffine(h, np.float32([[1, 0, q * d[0]], [0, 1, q * d[1]]]), h.shape[::-1], borderMode=cv2.BORDER_REPLICATE) - q * t, out=top); q += 1.8
    return np.clip(top - h - .3, 0, 1)


def develop(pic, li):
    p = np.clip(pic * (.22 / max(float(pic.mean()), 1e-3)) ** .7 * li['gain'], 0, None)      # automatic exposure, roughly
    p = p * (1 - li['haze']) + li['haze'] * np.float32([.75, .7, .66]); p = p / (1 + .15 * p)
    return np.clip(np.clip(p, 0, 1) ** (li['gamma'] / 2.2), 0, 1) * 255


def view(land, sun, li, lean, trees, roll, sway):
    """the land in this light from a camera beside its middle: whatever has a height z is moved by z * (lean + place / FAR)"""
    h, alb, ids = land.h, land.alb, land.ids; az, el, direct = sun; SH, SW = h.shape; size = (SW, SH)
    sh = shade(h, az, el); s = cv2.GaussianBlur(h, (0, 0), .6); hx, hy = cv2.Sobel(s, -1, 1, 0, scale=1 / 8), cv2.Sobel(s, -1, 0, 1, scale=1 / 8)
    n = np.clip(((hx * np.cos(az) + hy * np.sin(az)) / np.tan(el) + 1) / np.sqrt(1 + hx * hx + hy * hy), 0, 2.5)
    open_ = np.clip(1 - (cv2.GaussianBlur(h, (0, 0), 9) - h) / 30, .45, 1.1)
    pic = alb * ((1 - direct) * open_[..., None] * np.float32([1.25, 1.05, .9]) + (direct * (1 - sh) * n)[..., None] * np.float32([.85, 1, 1.08])) * li['wb']
    top = np.zeros((SH, SW), np.float32); mid = np.float32([SW / 2, SH / 2])
    for z in np.arange(float(h.max()), 0, -1.5):
        f = 1 + z / FAR; M = np.float32([[f, 0, z * (lean[0] - mid[0] / FAR)], [0, f, z * (lean[1] - mid[1] / FAR)]])
        top[(top == 0) & (cv2.warpAffine(h, M, size) >= z)] = z
    y, x = np.mgrid[:SH, :SW].astype(np.float32); lx, ly = lean[0] + (x - mid[0]) / FAR, lean[1] + (y - mid[1]) / FAR
    f = 1 / (1 + top / FAR); mx, my = (x - top * lean[0] + top * mid[0] / FAR) * f, (y - top * lean[1] + top * mid[1] / FAR) * f
    ax, ay = x - roll * lx - sway[0] * trees, y - roll * ly - sway[1] * trees
    mx, my, ax, ay = (q.astype(np.float32) for q in (mx, my, ax, ay))
    two = lambda q, how: cv2.remap(cv2.remap(q, mx, my, how, borderMode=cv2.BORDER_REPLICATE), ax, ay, how, borderMode=cv2.BORDER_REPLICATE)
    return develop(two(pic, cv2.INTER_LINEAR), li), two(ids, cv2.INTER_NEAREST)


def film(rng, pic, M, n=14):
    """a slow drift that ends on the view M, through the encoder; the last picture"""
    v = rng.uniform(-1.5, 1.5, 2); nz = rng.normal(0, rng.uniform(.8, 2), (H + 64, W + 64, 3)).astype(np.float32); out = HERE / 'tmp' / 'film.h264'
    e = subprocess.Popen(f'ffmpeg -v error -f rawvideo -s {W}x{H} -pix_fmt bgr24 -r 30 -i - -c:v libx264 -threads 1 -preset veryfast -bf 0 -g 30 -b:v 8M -maxrate 8M -bufsize 8M -pix_fmt yuv420p -f h264 -y'.split() + [str(out)], stdin=subprocess.PIPE)
    for i in range(n):
        D = np.array([[1, 0, v[0] * (n - 1 - i)], [0, 1, v[1] * (n - 1 - i)], [0, 0, 1.]]); y, x = rng.integers(64, size=2)
        e.stdin.write(np.clip(cv2.warpPerspective(pic, D @ M, (W, H), flags=cv2.INTER_LINEAR) + nz[y:y + H, x:x + W] + .5, 0, 255).astype(np.uint8).tobytes())
    e.stdin.close(); e.wait()
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(out), '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'], stdout=subprocess.PIPE).stdout
    k = W * H * 3 // 2; assert len(raw) == n * k; out.unlink()
    return cv2.cvtColor(np.frombuffer(raw[-k:], np.uint8).reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_I420)


def camera(rng, SH, SW, turn, zoom, shift):
    """from the land to the picture: a turn, a zoom, a small tilt, a shift"""
    t = np.radians(turn); c, s = zoom * np.cos(t), zoom * np.sin(t); p = rng.uniform(-shift, shift, 2)
    A = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ np.array([[1, 0, -SW / 2 - p[0]], [0, 1, -SH / 2 - p[1]], [0, 0, 1.]])
    return np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.]]) @ np.array([[1, 0, 0], [0, 1, 0], [*rng.normal(0, 1.2e-5, 2), 1.]]) @ A


def to(M, p): return cv2.perspectiveTransform(np.float64(p).reshape(-1, 1, 2), M)[:, 0]


def clear(a, b, true, spots, blind):
    """how much a change stands out: the difference inside it against that around it, after evening the two visits out there"""
    a = cv2.warpPerspective(a, true, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32); b = b.astype(np.float32); out = []
    for x, y, size, m in spots:
        r = int(size) + 26; y0, y1, x0, x1 = max(0, int(y) - r), min(H, int(y) + r), max(0, int(x) - r), min(W, int(x) + r); cut = (slice(y0, y1), slice(x0, x1))
        A, B, M = a[cut], b[cut], m[cut] > 0; ring = (cv2.dilate(m[cut], np.ones((9, 9))) == 0) & (blind[cut] == 0)
        if M.sum() < 8 or ring.sum() < 50: out.append((0., 9.)); continue
        d = np.abs(B - np.median(B[ring], 0) - (A - np.median(A[ring], 0)) * (B[ring].std(0).mean() + 3) / (A[ring].std(0).mean() + 3)).mean(-1)
        out.append((float(d[M].mean()), float(np.median(d[ring]))))
    return out


def minutes_text(t): return f'{int(t // 3600):02d}:{int(t % 3600 // 60):02d}'


def make(name, group, n):
    for again in range(6):
        rng = np.random.default_rng([FIRST + 1000 * list(GROUPS).index(group) + n, again])
        got = (photo if group == 'photo' else land_pair)(rng, name, group, n)
        if got: return got
    raise SystemExit(f'{name}: no usable pair')


def light(rng): return dict(gain=rng.uniform(.65, 1.4), gamma=rng.uniform(.85, 1.2), haze=rng.uniform(.08, .35) if rng.random() < .5 else 0., wb=rng.uniform(.88, 1.12, 3).astype(np.float32))


def finish(rng, name, group, a, b, MA, MB, changes, blind, more):
    """drop what nobody could see, keep the pictures and the truth"""
    true = MB @ np.linalg.inv(MA); kept, faint = [], []
    for c in changes:
        c['clear'] = [[round(v, 1) for v in q] for q in clear(a, b, true, c.pop('masks'), blind)]
        good = [s for s, (q, r) in zip(c['spots'], c['clear']) if q > 11 and q > 1.7 * r]
        (kept if good else faint).append(c)
        if good: c['spots'] = [[round(v, 1) for v in s] for s in c['spots']]
        else:
            for x, y, size in c['spots']: cv2.circle(blind, (int(x), int(y)), int(size / 2 + 12), 255, -1)
    if more.pop('want') and not kept: return None
    for k, q in (('then', a), ('now', b)): cv2.imwrite(str(HERE / f'pairs/{name}_{k}.jpg'), q, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(HERE / f'pairs/{name}_blind.png'), cv2.resize(blind, (W // 4, H // 4), interpolation=cv2.INTER_AREA))
    cover = cv2.warpPerspective(np.full((H // 8, W // 8), 255, np.uint8), np.diag([1 / 8, 1 / 8, 1]) @ true @ np.diag([8., 8., 1]), (W // 8, H // 8))
    return dict(name=name, group=group, then=f'{name}_then.jpg', now=f'{name}_now.jpg', changes=kept, left_out=[c['kind'] for c in faint], to_present=true.tolist(), covered=round(float((cover > 127).mean()), 3), **more)


def land_pair(rng, name, group, n):
    turned, side = group == 'turned', group == 'sideways'; SH, SW = (1800, 2200) if turned else (H + 300, W + 300); swap = turned and n % 2
    MA = camera(rng, SH, SW, rng.uniform(-1, 1), 1., 15)
    turn, zoom = TURN[n] if turned else (rng.uniform(-3, 3), rng.uniform(.99, 1.03)); MB = camera(rng, SH, SW, turn * (rng.choice([-1, 1]) if turned else 1), zoom, 50 if not turned else 60)
    if swap: MA, MB = MB, MA
    inside = lambda c: all(90 < q[0] < W - 90 and 90 < q[1] < H - 90 for q in (to(MA, c)[0], to(MB, c)[0]))
    want = 0 if group in ('same', 'hours_same') or (side and n % 2) else [1, 2, 3, 4][n % 4] if not side else [2, 3, 4][n // 2]
    kinds = list(rng.permutation(['car', 'person', 'crate', 'tarpaulin', 'gate', 'moved'] + ([] if side else ['hatch'])))
    if n % 2 == 0: kinds.remove('person'); kinds.insert(0, 'person')
    two, made, trees = country(rng, SH, SW, want, inside, kinds)
    if len(made) < want: return None
    az, el = rng.uniform(0, 6.28), np.radians(rng.uniform(32, 58)); la = light(rng); D = E = SUNNY
    if group == 'same': da, de, gap = rng.uniform(.1, .6), .1, rng.uniform(1, 4) * 60
    elif group in ('hours', 'hours_same'):
        da, de = rng.uniform(30, 75), rng.uniform(5, 16); gap = da * 260; E = .1 if n % 4 == 3 else SUNNY
    else: da = rng.uniform(3, 8); de, gap = da * .4, da * 250
    az2 = az + np.radians(da); el2 = np.clip(el + np.radians(de) * rng.choice([-1, 1]), np.radians(22), np.radians(65))
    lb = light(rng) if group.startswith('hours') else dict(la, gain=la['gain'] * rng.uniform(.85, 1.18), wb=la['wb'] * rng.uniform(.98, 1.02, 3).astype(np.float32))
    base = rng.uniform(-.12, .12, 2); t = rng.uniform(0, 6.28)
    d = np.array([np.cos(t), np.sin(t)]) * (SLIDE[n] / TALL if side else rng.uniform(.0, .045)); leans = base - d / 2, base + d / 2
    roll = noise(rng, SH, SW, 260) * 5; still = lambda: [noise(rng, SH, SW, 5) * .35 for _ in 'xy']
    (a, ia), (b, ib) = (view(L, s, li, q, trees, roll, still()) for L, s, li, q in zip(two, ((az, el, D), (az2, el2, E)), (la, lb), leans))
    changes = []
    for k, (kind, who) in enumerate(made, 1):
        parts = [np.argwhere(q == k)[:, ::-1] for q in (ia, ib)]
        if kind == 'gate': parts = [np.concatenate(parts)]
        parts = [p for p in parts if len(p) >= 12]
        if not parts: return None
        c = dict(kind=kind, what={0: 'left', 1: 'arrived'}[who] if kind not in ('moved', 'gate', 'hatch') else dict(moved='moved', gate='turned', hatch='opened' if who else 'closed')[kind], spots=[], masks=[])
        for p in parts:
            q = to(MB, p); (_, _), wh, _ = cv2.minAreaRect(np.float32(q)); x, y = q.mean(0); m = np.zeros((H, W), np.uint8)
            i = np.round(q).astype(int); i = i[(i >= 0).all(1) & (i[:, 0] < W) & (i[:, 1] < H)]; m[i[:, 1], i[:, 0]] = 1; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3)))
            c['spots'].append([float(x), float(y), float(max(wh) + 1)]); c['masks'].append((x, y, max(wh) + 1, m))
        changes.append(c)
    blind = np.zeros((SH, SW), np.uint8)                     # shadows of what came or went: a mark there is neither right nor wrong
    for L, i, q in ((two[0], ia, (az, el)), (two[1], ib, (az2, el2))):
        h = np.where(L.ids > 0, L.h, 0).astype(np.float32); blind |= ((shade(h, *q) > .1) | (i > 0)).astype(np.uint8) * 255 if h.any() else 0
    blind = cv2.warpPerspective(cv2.dilate(blind, np.ones((13, 13))), MB, (W, H), flags=cv2.INTER_NEAREST)
    a, b = film(rng, a, MA), film(rng, b, MB); R = MB[:2, :2] / np.sqrt(abs(np.linalg.det(MB[:2, :2]))); slide = R @ d * TALL
    return finish(rng, name, group, a, b, MA, MB, changes, blind, dict(want=want, sun_degrees=round(float(da), 1), ago=round(float(gap)), slide=[round(float(v), 1) for v in slide], turn=round(float(turn)) if turned else 0, zoom=round(float(1 / zoom if swap else zoom), 2)))


def photo(rng, name, group, n):
    import make_clips as mc
    L = open(PICTURES).read().split(); p = cv2.imread(L[(199, 181, 192, 60)[n]]).astype(np.float32); other = cv2.imread(L[(59, 17, 109, 93)[n]])
    SH, SW = H + 100, W + 100; mc.W, mc.H = SW, SH; f = max(SW / p.shape[1], SH / p.shape[0]); p = cv2.resize(p, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    y = int((p.shape[0] - SH) * (.5, .5, .8, .8)[n]); p = np.clip(p[y:y + SH, :SW], 0, 255); two = [p.copy(), p.copy()]; want = (3, 2, 4, 0)[n]; changes = []; taken = []
    MA, MB = camera(rng, SH, SW, rng.uniform(-.5, .5), 1.03, 8), camera(rng, SH, SW, rng.uniform(-1.2, 1.2), 1.05, 15)
    while len(changes) < want:
        c = rng.uniform(150, [SW - 150, SH - 150]); size = float(rng.uniform(9, 26)); t = mc.sprite(rng, size, other); r = int(size); i, j = int(c[1]), int(c[0])
        g = p[i - r:i + r, j - r:j + r]; look = t[0][t[1] > .5].mean(0)
        if np.abs(look - g.mean((0, 1))).mean() < 1.2 * g.std((0, 1)).mean() + 15 or any(np.hypot(*(c - q)) < 70 for q in taken): continue
        who = int(rng.integers(2)); mc.paste(two[who], t, *c)
        cv2.circle(q := np.zeros((SH, SW), np.uint8), (j, i), max(2, int(size * .3)), 1, -1); taken.append(c); x, y = to(MB, c)[0]
        changes.append(dict(kind='cut-out', what='arrived' if who else 'left', spots=[[float(x), float(y), size * 1.05]], masks=[(x, y, size, cv2.warpPerspective(q, MB, (W, H), flags=cv2.INTER_NEAREST))]))
    for s in (0, 1):                                         # another light: brightness, colour, haze, a cloud
        li = light(rng); q = (two[s] / 255) ** 2.2 * li['wb'] * (1 if not s else np.exp(.18 * noise(rng, SH, SW, 300))[..., None]); q = q * rng.uniform(.75, 1.3)
        two[s] = np.clip(q * (1 - .7 * li['haze']) + .7 * li['haze'] * np.float32([.75, .7, .66]), 0, 1) ** (li['gamma'] / 2.2) * 255
    a, b = film(rng, two[0], MA), film(rng, two[1], MB)
    return finish(rng, name, group, a, b, MA, MB, changes, np.zeros((H, W), np.uint8), dict(want=want, sun_degrees=0, ago=round(rng.uniform(600, 9000)), slide=[0, 0], turn=0, zoom=1.02))


if __name__ == '__main__':
    start, T = time.time(), []
    (HERE / 'pairs').mkdir(parents=True, exist_ok=True); (HERE / 'tmp').mkdir(exist_ok=True)
    for group, count in GROUPS.items():
        for n in range(count):
            name = f'{group}{n}'
            if group == 'other':                             # what was remembered elsewhere, against a picture from here
                a, b = (('minutes0', 'hours1'), ('hours2', 'same3'), ('sideways4', 'minutes5'), ('photo0', 'photo1'))[n]
                T.append(dict(name=name, group=group, then=f'{a}_then.jpg', now=f'{b}_now.jpg', changes=[], to_present=None, covered=0, ago=1800))
            else:
                T.append(make(name, group, n))
                print(name, [(q['kind'], q['what'], q['clear']) for q in T[-1]['changes']], 'left out', T[-1]['left_out'], f'{time.time() - start:.0f} s so far', flush=True)
            (HERE / 'pairs/truth.json').write_text(json.dumps(T, indent=1))
    print(len(T), 'pairs in', HERE)
