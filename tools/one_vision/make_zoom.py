"""Clips for the super zoom: a sharp picture, and what a camera and the live
link leave of it at half the resolution, over a second of drifting frames."""
import argparse
import math
import multiprocessing as mp
import subprocess
from pathlib import Path

import cv2
import numpy as np

import make_clips as C

W, H, T = 640, 360, 24              # of the sharp picture; the camera delivers half
LAGS = (0, 1, 2, 4, 6, 9, 12, 16)
MOMENTS = (17, 23)
KEEP = [m - g for m in MOMENTS for g in LAGS]


def one(job):
    """``job``: seed, picture files, and True for softer lenses too: for the
    training only, the scenes that are scored stay as they were.  Untouched
    pictures of the recorded feed show edges as soft as a sigma of 4 gives."""
    seed, files, *softer = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    pick = lambda: cv2.imread(files[int(rng.integers(len(files)))])
    ground, other = pick(), pick()
    least = max((W + 60) / ground.shape[1], (H + 60) / ground.shape[0])
    scale = max(least, min(1.0, least * rng.uniform(1.0, 1.35)))
    ground = cv2.resize(ground, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if rng.random() < 0.5:
        ground = ground[:, ::-1].copy()
    if rng.random() < 0.3:                      # things have edges and writing more often than photos show
        n = int(rng.integers(1, 6))
        for _ in range(n):
            at = (int(rng.integers(0, ground.shape[1])), int(rng.integers(20, ground.shape[0])))
            cv2.putText(ground, ''.join(rng.choice(list('ABCDEFGHKLMNPRSTUVXYZ0123456789'), int(rng.integers(2, 8)))), at,
                        int(rng.choice([0, 2, 3])), rng.uniform(0.35, 1.4), tuple(int(v) for v in rng.integers(0, 256, 3)),
                        int(rng.integers(1, 3)), cv2.LINE_AA)
    home = np.array([(ground.shape[1] - W) * rng.random(), (ground.shape[0] - H) * rng.random()])
    # A window is watched from a hover or a slow drift, seldom from a fast pass.
    slow = rng.random() < 0.8
    for _ in range(50):
        mats, _, speed = C.camera(rng)
        if (speed < 2.0) == slow:
            break
    movers = []
    for _ in range(int(rng.integers(0, 4))):
        size, v, way = math.exp(rng.uniform(math.log(4), math.log(60))), math.exp(rng.uniform(math.log(0.3), math.log(8))), rng.uniform(0, 6.3)
        movers.append((C.sprite(rng, size, other), np.array([rng.uniform(0, W), rng.uniform(0, H)]), v * np.array([math.cos(way), math.sin(way)])))
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    blur = rng.uniform(0.45, 1.25)              # lens, motion and scaler, sigma in sharp pixels
    if softer and rng.random() < 0.4:
        blur = math.exp(rng.uniform(math.log(1.25), math.log(4.0)))
    noise = rng.uniform(0, 2.0) if rng.random() < 0.75 else rng.uniform(2.0, 9.0)
    light = 1.0 if rng.random() < 0.8 else rng.uniform(0.25, 0.8)
    sharp, seen = [], []
    for i, M in enumerate(mats):
        den = M[2, 0] * X + M[2, 1] * Y + M[2, 2]
        image = cv2.remap(ground, ((M[0, 0] * X + M[0, 1] * Y + M[0, 2]) / den + home[0]).astype(np.float32),
                          ((M[1, 0] * X + M[1, 1] * Y + M[1, 2]) / den + home[1]).astype(np.float32), cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        back = np.linalg.inv(M)
        for thing, at, v in movers:
            q = back @ np.append(at + v * (i - T / 2), 1.0)
            C.paste(image, thing, q[0] / q[2], q[1] / q[2])
        image = np.clip(image * light, 0, 255)
        sharp.append(image)
        soft = cv2.GaussianBlur(image, (0, 0), blur)
        half = cv2.resize(soft, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        seen.append(np.clip(half + rng.normal(0, noise, half.shape) + 0.5, 0, 255).astype(np.uint8))
    rate = math.exp(rng.uniform(math.log(3), math.log(18))) * 1000 * (W // 2) * (H // 2) / (1920 * 1080)
    gop = str(int(rng.choice([15, 30, 60])))
    # The scoring keeps every frame, and scores a stream from its start.
    order = C.running(rng, T) if len(KEEP) < T else list(range(T))
    out = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-s', f'{W // 2}x{H // 2}', '-pix_fmt', 'bgr24', '-r', '30',
                          '-i', '-', '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast', '-tune', 'zerolatency',
                          '-profile:v', 'main', '-g', gop, '-b:v', f'{rate:.0f}k', '-maxrate',
                          f'{1.2 * rate:.0f}k', '-bufsize', f'{rate:.0f}k', '-pix_fmt', 'yuv420p', '-f', 'h264', '-'],
                         input=b''.join(seen[k].tobytes() for k in order), capture_output=True, check=True).stdout
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'h264', '-i', '-', '-f', 'rawvideo', '-pix_fmt',
                          'yuv420p', '-'], input=out, capture_output=True, check=True).stdout
    yuv = np.frombuffer(raw, np.uint8).reshape(-1, H // 2 * 3 // 2, W // 2)[-T:]
    true = np.stack([cv2.cvtColor(np.clip(sharp[m] + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YUV_I420)[:H] for m in MOMENTS])
    return yuv[KEEP][:, :H // 2], true, np.stack([mats[k] for k in KEEP]).astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pictures', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--count', type=int, default=2400)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--sharp', action='store_true', help='sharp lenses only, as in the scenes that are scored')
    a = p.parse_args()
    files = Path(a.pictures).read_text().split()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    make = lambda name, shape, kind: np.lib.format.open_memmap(out / f'{name}.npy', 'w+', kind, (a.count, *shape))
    seen, true = make('seen', (len(KEEP), H // 2, W // 2), np.uint8), make('true', (len(MOMENTS), H, W), np.uint8)
    mats = make('mats', (len(KEEP), 3, 3), np.float64)
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap(one, ((a.first + k, files, *(() if a.sharp else (True,))) for k in range(a.count)), 4)):
            seen[i], true[i], mats[i] = r
            if i % 200 == 0:
                print(i, flush=True)
    print('done', a.count, flush=True)


if __name__ == '__main__':
    main()
