"""One made-up world, seen through different feeds: what the live stream leaves of
small movers, and what the card still has.

The world has the density of the aircraft's 4K picture; a scene is a piece of it
(768 x 576, 1/18.75 of the whole), with a drifting camera, things that stand up
from the ground, ripples, and ten movers whose places are known.  Every feed is
made from the same frames: a soft lens and grain, the size of the feed, then a
real encoder at that feed's bits for this share of the picture.
"""
import math
import subprocess
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_clips as C                                          # noqa: E402

WIDE, HIGH, LEAD = 768, 576, 12         # the piece; pictures for the encoder to settle
WHOLE = {1: (3840, 2160), 2: (1920, 1080), 3: (1280, 720)}
FEEDS = {'live 720p 3': (3, 3, True), 'live 1080p 3': (2, 3, True), 'live 1080p 5.5': (2, 5.5, True), 'live 1080p 16': (2, 16, True),
         'card 4K 100': (1, 100, False)}        # one in so many pixels, Mbit/s, encoded without delay


def scene(seed, files, count=61, wide=WIDE, high=HIGH, things=10, speed=None, stir=1.0):
    """Frames, matrices (frame -> ground), places of the movers (count x things x 2), the movers.
    ``stir``: how much more than usual water and leaves sway and things stand up from the ground."""
    rng, W, H, T = np.random.default_rng(seed), wide, high, count
    C.W, C.H, C.T = W, H, T
    pic = cv2.imread(files[int(rng.integers(len(files)))])
    other = cv2.imread(files[int(rng.integers(len(files)))])
    k = max((W + 60) / pic.shape[1], (H + 60) / pic.shape[0], 1.0)
    ground = cv2.resize(pic, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    if rng.random() < .5:
        ground = ground[:, ::-1].copy()
    gh, gw = ground.shape[:2]
    home = np.array([(gw - W) * rng.random(), (gh - H) * rng.random()])
    v = [0.4, 2.0, 5.0, 9.0][seed % 4] if speed is None else speed
    way = rng.uniform(0, 6.3)
    vel, turn = v * np.array([math.cos(way), .7 * math.sin(way)]), rng.normal(0, .0006)
    shake = rng.normal(0, .25, (T, 2))
    raised = 0.5 * C.smooth(rng, H, W, (2, 4, 7)) * rng.uniform(.02, .12) * stir if v > 1 else np.zeros((H, W), np.float32)
    wave = np.clip(C.smooth(rng, H, W, (2, 4, 6)) * 1.5 + rng.uniform(-1, .6), 0, 1) * rng.uniform(.2, 1.4) * 2 * stir
    ripples = [(rng.uniform(.03, .3) * np.array([math.cos(q), math.sin(q)]), rng.uniform(.05, .7), rng.uniform(0, 6.3), rng.uniform(-1, 1, 2))
               for q in rng.uniform(0, 6.3, 4)]
    movers = []
    for _ in range(things):
        size, u = math.exp(rng.uniform(math.log(2.5), math.log(28))), math.exp(rng.uniform(math.log(.35), math.log(7)))
        a, c = rng.uniform(0, 6.3), rng.choice([-1, 1]) * math.exp(rng.uniform(math.log(10), math.log(80)))
        at = np.array([rng.uniform(40, W - 40), rng.uniform(40, H - 40)])
        look, alpha, r = C.sprite(rng, size, other)
        gx, gy = np.clip((at + home).astype(int), 0, [gw - 1, gh - 1])
        base = ground[max(0, gy - 6):gy + 7, max(0, gx - 6):gx + 7].reshape(-1, 3).mean(0)
        if not 0 < base.mean() + c < 255:
            c = -c
        look = np.clip(base + c + rng.normal(0, 6, 3) + 0.3 * (look - look.mean((0, 1))), 0, 255).astype(np.float32)
        movers.append(dict(sprite=(look, alpha, r), size=size, speed=u, contrast=abs(c), at=at, step=u * np.array([math.cos(a), math.sin(a)]),
                           when=int(rng.choice(np.arange(20, T, 4)))))
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mid = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.]])
    frames, mats, truth = [], [], np.zeros((T, len(movers), 2))
    for i in range(T):
        t = i - T / 2
        cs, sn, p = math.cos(turn * t), math.sin(turn * t), vel * t + shake[i]
        M = mid @ np.array([[cs, -sn, p[0]], [sn, cs, p[1]], [0, 0, 1.]]) @ np.linalg.inv(mid)
        sx, sy = ((M[k, 0] * X + M[k, 1] * Y + M[k, 2]).astype(np.float32) for k in (0, 1))
        lift = cv2.remap(np.dstack([raised, wave]).astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dx, dy = lift[..., 0] * vel[0] * t, lift[..., 0] * vel[1] * t
        for kk, om, ph, d in ripples:
            w = np.sin(kk[0] * sx + kk[1] * sy + om * (t + T / 2) + ph) * lift[..., 1] / 2
            dx, dy = dx + d[0] * w, dy + d[1] * w
        im = cv2.remap(ground, (sx + dx + home[0]).astype(np.float32), (sy + dy + home[1]).astype(np.float32), cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        back = np.linalg.inv(M)
        for j, m in enumerate(movers):
            q = back @ np.append(m['at'] + (t + T / 2 - m['when']) * m['step'], 1.0)
            C.paste(im, m['sprite'], q[0], q[1])
            truth[i, j] = q[:2]
        frames.append(im.astype(np.float16))             # 61 of them are kept
        mats.append(M)
    return frames, mats, truth, movers


def as_seen(frames, small, rng, noise=1.2):
    """The frames as the camera hands them on at one in ``small`` pixels."""
    out = []
    for x in frames:
        y = cv2.GaussianBlur(x.astype(np.float32), (0, 0), .6)
        y = y + rng.standard_normal(y.shape[:2]).astype(np.float32)[..., None] * noise
        y = cv2.resize(y, (y.shape[1] // small, y.shape[0] // small), interpolation=cv2.INTER_AREA) if small > 1 else y
        out.append(np.clip(y + .5, 0, 255).astype(np.uint8))
    return out


def encoder(rate, live, gop=30):
    return ['-c:v', 'libx264', '-preset', 'veryfast', '-profile:v', 'main', *(['-tune', 'zerolatency'] if live else []), '-threads', '1',
            '-g', str(gop), '-sc_threshold', '0', '-b:v', f'{rate:.0f}k', '-maxrate', f'{1.2 * rate:.0f}k', '-bufsize', f'{rate:.0f}k', '-pix_fmt', 'yuv420p']


def coded(frames, mbit, whole, live=True):
    """Encoded and decoded again; ``mbit`` is the rate of the whole picture of size ``whole``."""
    h, w = frames[0].shape[:2]
    order = [LEAD - i for i in range(LEAD)] + list(range(len(frames)))
    raw = ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', '30']
    there = subprocess.run(['ffmpeg', '-v', 'error', *raw, '-i', '-', *encoder(mbit * 1000 * w * h / (whole[0] * whole[1]), live), '-f', 'h264', '-'],
                           input=b''.join(frames[k].tobytes() for k in order), capture_output=True, check=True).stdout
    back = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'h264', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                          input=there, capture_output=True, check=True).stdout
    return [np.ascontiguousarray(cv2.cvtColor(f, cv2.COLOR_YUV2BGR_I420)) for f in np.frombuffer(back, np.uint8).reshape(-1, h * 3 // 2, w)[-len(frames):]]


def feed(frames, name, seed):
    small, mbit, live = FEEDS[name]
    return coded(as_seen(frames, small, np.random.default_rng(10 ** 6 + seed)), mbit, WHOLE[small], live), small
