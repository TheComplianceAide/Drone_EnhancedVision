"""Short clips for the part of One Vision that watches for movement.

Every clip is a photograph seen by a moving camera, with what makes the task
hard in the field: parallax of things that stand up, water and leaves that
move on the spot, still objects that look like the moving ones, haze, darkness,
sensor noise and the compression of the live link.  Whatever moves across the
ground was put there, so the truth is known to a fraction of a pixel.

Only the frames the net is shown are kept: two moments per clip, each with the
frames ``LAGS`` before it.
"""
import argparse
import math
import multiprocessing as mp
import subprocess
from pathlib import Path

import cv2
import numpy as np

W, H, T = 640, 360, 24
LAGS = (0, 1, 3, 8, 16)
MOMENTS = (17, 23)
KEEP = [m - g for m in MOMENTS for g in LAGS]
MOST = 6                        # movers per clip


def running(rng, count):
    """Which frames to code so that the last ``count`` come out of a running
    stream.  An encoder starts badly: the first frames of a stream carry up to
    twice the error of later ones, and the app hardly ever sees them.  So the
    same frames go in front, played backwards and forwards, for one to three
    seconds; that also puts the key frames anywhere."""
    lead = int(rng.integers(count - 1, count + 60))
    return [abs((i + count - 1) % (2 * count - 2) - (count - 1)) for i in range(-lead, count)]


def encode(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0.0031308) ** (1 / 2.4) - 0.055)


LUT = np.where(np.arange(256) / 255 <= 0.04045, np.arange(256) / 255 / 12.92,
               ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4).astype(np.float32)


def smooth(rng, h, w, cells):
    out = np.zeros((h, w), np.float32)
    for c, k in zip(cells, (1.0, 0.6, 0.35)):
        out += k * cv2.resize(rng.normal(0, 1, (c + 1, round(c * w / h) + 2)).astype(np.float32), (w, h),
                              interpolation=cv2.INTER_CUBIC)
    return out / max(float(out.std()), 1e-3)


def camera(rng):
    """Frame-to-scene matrices of a drone camera, one per frame."""
    kind = rng.random()
    speed = rng.uniform(0, 0.4) if kind < 0.4 else math.exp(rng.uniform(math.log(0.5), math.log(11)))
    way = rng.uniform(0, 2 * math.pi)
    v = speed * np.array([math.cos(way), 0.7 * math.sin(way)])
    a = rng.normal(0, 0.03, 2) * (kind >= 0.4)
    turn = rng.normal(0, 0.0012) if rng.random() < 0.5 else 0.0
    zoom = rng.normal(0, 0.004) if rng.random() < 0.35 else 0.0
    tilt = rng.normal(0, 2e-6, 2) if rng.random() < 0.5 else np.zeros(2)
    shake = rng.uniform(0, 0.5)
    mats, path = [], []
    middle = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.0]])
    for i in range(T):
        k = i - T / 2
        p = v * k + 0.5 * a * k * k + rng.normal(0, shake, 2)
        c, s, z = math.cos(turn * k), math.sin(turn * k), math.exp(zoom * k)
        M = np.array([[z * c, -z * s, p[0]], [z * s, z * c, p[1]], [tilt[0] * k, tilt[1] * k, 1.0]])
        mats.append(middle @ M @ np.linalg.inv(middle))
        path.append(v * k)
    return mats, np.array(path), speed


def sprite(rng, size, other):
    """A small thing: colour and texture on a soft outline, twice as fine as the picture."""
    long, wide = size, size * rng.uniform(0.35, 1.0)
    r = int(math.ceil(size * 0.75)) + 2
    n = 2 * (2 * r + 1)
    yy, xx = (np.mgrid[:n, :n] - (n - 1) / 2) / 2.0
    way = rng.uniform(0, math.pi)
    u, v = xx * math.cos(way) + yy * math.sin(way), -xx * math.sin(way) + yy * math.cos(way)
    p = rng.choice([2.0, 2.0, 5.0])
    d = (np.abs(2 * u / long) ** p + np.abs(2 * v / wide) ** p) ** (1 / p)
    alpha = np.clip((1 - d) * min(long, wide) / 2 + 0.5, 0, 1).astype(np.float32)
    h, w = other.shape[:2]
    m = int(max(8, n))
    y, x = rng.integers(0, h - m), rng.integers(0, w - m)
    look = cv2.resize(other[y:y + m, x:x + m], (n, n)).astype(np.float32)
    if rng.random() < 0.6:
        look = look.mean((0, 1)) + (look - look.mean((0, 1))) * rng.uniform(0, 0.6)
    look = look + rng.normal(0, 25, 3) + rng.normal(0, 25)
    return np.clip(look, 0, 255), alpha, r


def paste(image, thing, x, y):
    look, alpha, r = thing
    n = 2 * r + 1
    xi, yi = int(math.floor(x)), int(math.floor(y))
    if xi - r < 0 or yi - r < 0 or xi + r + 1 > W or yi + r + 1 > H:
        xa, ya, xb, yb = max(0, xi - r), max(0, yi - r), min(W, xi + r + 1), min(H, yi + r + 1)
        if xb <= xa or yb <= ya:
            return
    else:
        xa, ya, xb, yb = xi - r, yi - r, xi + r + 1, yi + r + 1
    # Pixel centres of the picture, in the fine grid of the thing.
    M = np.array([[2.0, 0, 1.0 - 2 * (x - xi)], [0, 2.0, 1.0 - 2 * (y - yi)]], np.float32)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    a = cv2.warpAffine(cv2.blur(alpha, (2, 2)), M, (n, n), flags=flags)[..., None]
    c = cv2.warpAffine(cv2.blur(look, (2, 2)), M, (n, n), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    cut = (slice(ya - yi + r, yb - yi + r), slice(xa - xi + r, xb - xi + r))
    part = image[ya:yb, xa:xb]
    part += a[cut] * (c[cut] - part)


def glow(linear, lamp, at):
    """Add the light of a lamp to a picture in linear light."""
    colour, r = lamp
    n = int(4 * r + 2)
    xi, yi = int(math.floor(at[0])), int(math.floor(at[1]))
    xa, ya, xb, yb = max(0, xi - n), max(0, yi - n), min(W, xi + n + 1), min(H, yi + n + 1)
    if xb > xa and yb > ya:
        y, x = np.mgrid[ya:yb, xa:xb]
        linear[ya:yb, xa:xb] += np.exp(-((x - at[0]) ** 2 + (y - at[1]) ** 2) / (2 * r * r)).astype(np.float32)[..., None] * colour


def one(job, weigh=False, dark=False):
    """``job``: seed, picture files, and for scoring whether things move and the
    camera's path; then every frame is returned and no noise-free one.
    ``weigh``: only how much every mover changes the picture.  ``dark``: taken at night."""
    seed, files, *scoring = job
    moving, path_of = scoring or (True, camera)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    pick = lambda: cv2.imread(files[int(rng.integers(len(files)))])
    ground, other = pick(), pick()
    scale = max((W + 40) / ground.shape[1], (H + 40) / ground.shape[0], rng.uniform(0.6, 1.1))
    if scale < 1 or scale > 1.02:
        ground = cv2.resize(ground, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    gh, gw = ground.shape[:2]
    if rng.random() < 0.5:
        ground = ground[:, ::-1].copy()
    home = np.array([(gw - W) * rng.random(), (gh - H) * rng.random()])
    mats, path, speed = path_of(rng)
    # What stands up slides when the camera travels.
    raised = np.zeros((H, W), np.float32)
    if speed > 0.5 and rng.random() < 0.7:
        raised = 0.5 * smooth(rng, H, W, (2, 4, 7))
        if rng.random() < 0.6:
            raised = raised + 0.8 * (smooth(rng, H, W, (4, 9, 15)) > 0.8)
        raised = raised * rng.uniform(0.02, 0.22)
    # What moves on the spot.
    wave = np.zeros((H, W), np.float32)
    if rng.random() < 0.55:
        wave = np.clip(smooth(rng, H, W, (2, 4, 6)) * 1.5 + rng.uniform(-1, 1), 0, 1) * rng.uniform(0.2, 1.8)
    ripple = [(rng.uniform(0.05, 0.6) * np.array([math.cos(q), math.sin(q)]), rng.uniform(0.05, 0.9), rng.uniform(0, 6.3),
               rng.uniform(-1, 1, 2)) for q in rng.uniform(0, 6.3, 5)]
    glint = rng.uniform(0, 14) if rng.random() < 0.5 else 0.0
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    movers, still = [], []
    for _ in range(int(rng.integers(0, MOST + 1)) if rng.random() < 0.85 else 0):
        size = math.exp(rng.uniform(math.log(2.0), math.log(38)))
        v = math.exp(rng.uniform(math.log(0.12), math.log(7.0)))
        way = rng.uniform(0, 6.3)
        movers.append(dict(thing=sprite(rng, size, other), size=size, v=v * np.array([math.cos(way), math.sin(way)]),
                           bend=rng.normal(0, 0.012), at=np.array([rng.uniform(0, W), rng.uniform(0, H)]),
                           when=int(rng.integers(T))))
    for _ in range(int(rng.integers(0, 5))):
        size = math.exp(rng.uniform(math.log(2.0), math.log(38)))
        still.append((sprite(rng, size, other), np.array([rng.uniform(-60, W + 60), rng.uniform(-60, H + 60)])))
    movers = movers if moving else []
    # Air and light.
    A = np.exp(rng.uniform(math.log(0.3), 0)) * np.exp(rng.normal(0, 0.08, 3))
    tau = np.zeros((H, W, 1), np.float32)
    if rng.random() < 0.45:
        top = math.exp(rng.uniform(math.log(0.2), math.log(2.6)))
        low = top * rng.uniform(0.15, 1.0)
        tau = (1 / (1 / top + (1 / low - 1 / top) * Y / H))[..., None]
    light = 1.0 if rng.random() < 0.65 else math.exp(rng.uniform(math.log(0.03), math.log(0.6)))
    noise = rng.uniform(0, 1.5) if light == 1.0 else rng.uniform(1.0, 9.0)
    lamps = []
    if dark:
        # A picture taken at night: few photons, the noise of the sensor before the
        # curve, turned up by the camera; and lights, some of them on things that move.
        light = math.exp(rng.uniform(math.log(0.012), math.log(0.2)))
        photons, read = math.exp(rng.uniform(math.log(80), math.log(1500))), math.exp(rng.uniform(math.log(0.001), math.log(0.008)))
        gain = math.exp(rng.uniform(0.0, math.log(3.0)))
        shine = lambda: (math.exp(rng.uniform(math.log(0.02), math.log(3.0))) * rng.uniform(0.5, 1.0, 3).astype(np.float32), rng.uniform(0.5, 2.6))
        for m in movers:
            if rng.random() < 0.35:
                m['lamp'] = shine()
        if rng.random() < 0.6:
            lamps = [(shine(), np.array([rng.uniform(-60, W + 60), rng.uniform(-60, H + 60)])) for _ in range(int(rng.integers(1, 9)))]
    meter = None
    seen, clean, truth = [], [], np.full((T, MOST, 5), np.nan, np.float32)
    strength = np.zeros((len(MOMENTS), MOST), np.float32)
    for i, M in enumerate(mats):
        if weigh and i and i not in MOMENTS:
            continue
        den = M[2, 0] * X + M[2, 1] * Y + M[2, 2]
        sx = ((M[0, 0] * X + M[0, 1] * Y + M[0, 2]) / den).astype(np.float32)
        sy = ((M[1, 0] * X + M[1, 1] * Y + M[1, 2]) / den).astype(np.float32)
        if raised.any() or wave.any():
            lift = cv2.remap(np.dstack([raised, wave]), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dx = lift[..., 0] * path[i, 0]
            dy = lift[..., 0] * path[i, 1]
            if wave.any():
                for k, om, ph, d in ripple:
                    q = np.sin(k[0] * sx + k[1] * sy + om * i + ph) * lift[..., 1] / 2.2
                    dx, dy = dx + d[0] * q, dy + d[1] * q
            sx2, sy2 = sx + dx, sy + dy
        else:
            sx2, sy2 = sx, sy
        image = cv2.remap(ground, (sx2 + home[0]).astype(np.float32), (sy2 + home[1]).astype(np.float32), cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        if glint and wave.any():
            k, om, ph, _ = ripple[0]
            image += (glint * np.maximum(np.sin(2.3 * (k[0] * sx + k[1] * sy) + 1.7 * om * i + ph), 0) ** 4 * lift[..., 1])[..., None]
        back = np.linalg.inv(M)
        see = lambda q: (lambda h: h[:2] / h[2])(back @ np.array([q[0], q[1], 1.0]))
        for thing, at in still:
            paste(image, thing, *see(at))
        bare, marks, lit = image.copy() if i in MOMENTS else None, {}, []
        for j, m in enumerate(movers):
            k = i - m['when']
            c, s = math.cos(m['bend'] * k), math.sin(m['bend'] * k)
            at = m['at'] + k * np.array([[c, -s], [s, c]]) @ m['v']
            x, y = see(at)
            before = None if bare is None else image.copy()
            paste(image, m['thing'], x, y)
            if bare is not None:
                marks[j] = np.abs(image - before).max(2) > 0
            # Its own movement over the ground, seen in this frame.
            nx, ny = see(at + np.array([[c, -s], [s, c]]) @ m['v'])
            truth[i, j] = x, y, nx - x, ny - y, m['size']
            if 'lamp' in m:
                lit.append((m['lamp'], (x, y)))
                truth[i, j, 4] = max(m['size'], 4 * m['lamp'][1])
                if bare is not None:
                    marks[j] |= np.hypot(X - x, Y - y) < 3 * m['lamp'][1]
        t = np.exp(-tau)
        linear = LUT[np.clip(image, 0, 255).astype(np.uint8)] * t + A.astype(np.float32) * (1 - t)
        if meter is None:
            meter = min(1.0, 0.45 * float(LUT[ground][..., 1].mean() + 0.1) / float(linear[..., 1].mean() * 0.45 + 0.02)) if tau.any() else 1.0
        linear = linear * (meter * light)
        for lamp, at in lamps:
            glow(linear, lamp, see(at))
        base = linear.copy() if lit and marks else linear
        for lamp, at in lit:
            glow(linear, lamp, at)
        if dark:
            linear, base = linear * gain, base * gain
        shown = encode(np.minimum(linear, 1.0)) * 255
        if marks:
            plain = (LUT[np.clip(bare, 0, 255).astype(np.uint8)] * t + A.astype(np.float32) * (1 - t)) * (meter * light)
            for lamp, at in lamps:
                glow(plain, lamp, see(at))
            plain = plain * (gain if dark else 1.0)
            step = (shown - encode(np.minimum(plain, 1.0)) * 255) @ np.array([0.098, 0.504, 0.257], np.float32)
            for j, on in marks.items():
                strength[MOMENTS.index(i), j] = math.sqrt(float((step[on] ** 2).sum()))
        if weigh:
            continue
        clean.append(shown)
        if dark:
            few = linear * (photons / gain)
            caught = (few + np.sqrt(few) * rng.normal(0, 1, few.shape) if few.min() > 25 else rng.poisson(few)) / photons
            shot = encode(np.clip((caught + rng.normal(0, read, few.shape)) * gain, 0.0, 1.0)) * 255
        else:
            shot = shown + rng.normal(0, noise, shown.shape).astype(np.float32)
        seen.append(np.clip(shot + 0.5, 0, 255).astype(np.uint8))
    if weigh:
        return strength
    rate = math.exp(rng.uniform(math.log(2.5), math.log(14))) * 1000 * W * H / (1920 * 1080)
    gop = str(int(rng.choice([15, 30, 60])))
    order = list(range(T)) if scoring else running(rng, T)      # a scored stream is scored from its start
    size = ['-f', 'rawvideo', '-s', f'{W}x{H}']
    out = subprocess.run(['ffmpeg', '-v', 'error', *size, '-pix_fmt', 'bgr24', '-r', '30', '-i', '-', '-c:v', 'libx264',
                          '-threads', '1', '-preset', 'veryfast', '-tune', 'zerolatency', '-profile:v', 'main', '-g',
                          gop, '-b:v', f'{rate:.0f}k', '-maxrate', f'{1.2 * rate:.0f}k',
                          '-bufsize', f'{rate:.0f}k', '-pix_fmt', 'yuv420p', '-f', 'h264', '-'],
                         input=b''.join(seen[k].tobytes() for k in order), capture_output=True, check=True).stdout
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'h264', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                         input=out, capture_output=True, check=True).stdout
    yuv = np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)[-T:]
    if scoring:
        return yuv, truth, speed
    true = np.stack([cv2.cvtColor(np.clip(clean[m] + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YUV_I420) for m in MOMENTS])
    return yuv[KEEP], true, truth[KEEP], np.stack([mats[k] for k in KEEP]).astype(np.float64), speed, strength


def weigh(job):
    return one(job, True)


def night(job):
    return one(job, dark=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pictures', required=True, help='text file, one picture per line')
    p.add_argument('--out', required=True)
    p.add_argument('--count', type=int, default=3000)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--dark', action='store_true', help='pictures taken at night, for the second movement net')
    p.add_argument('--weigh', action='store_true', help='add strength.npy to clips made before, with the same --pictures, --count and --first')
    a = p.parse_args()
    files = Path(a.pictures).read_text().split()
    out = Path(a.out)
    if a.weigh:
        with mp.get_context('spawn').Pool(a.jobs) as pool:
            np.save(out / 'strength.npy', np.stack(list(pool.imap(weigh, ((a.first + k, files) for k in range(a.count)), 8))))
        return
    out.mkdir(parents=True, exist_ok=False)
    n = len(KEEP)
    make = lambda name, shape, kind: np.lib.format.open_memmap(out / f'{name}.npy', 'w+', kind, (a.count, *shape))
    seen, true = make('seen', (n, H * 3 // 2, W), np.uint8), make('true', (len(MOMENTS), H * 3 // 2, W), np.uint8)
    truth, mats = make('movers', (n, MOST, 5), np.float32), make('mats', (n, 3, 3), np.float64)
    speed, strength = make('speed', (), np.float32), make('strength', (len(MOMENTS), MOST), np.float32)
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap(night if a.dark else one, ((a.first + k, files) for k in range(a.count)), 4)):
            seen[i], true[i], truth[i], mats[i], speed[i], strength[i] = r
            if i % 200 == 0:
                print(i, flush=True)
    print('done', a.count, flush=True)


if __name__ == '__main__':
    main()
