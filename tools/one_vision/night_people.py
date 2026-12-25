"""Does a night picture still show dim people, and how close does it come to the truth?

Made-up night scenes of 72 pictures, 640 x 352: a held-out photo as the ground,
lamps, a few cars, four dim people who stand and four who walk, light counted in
photons, the camera's own sharpening, then H.264 at the rate of the link.  The
camera hovers, drifts, flies forward or pans, and some of the ground stands up and slides.

    python tools/one_vision/night_people.py --pictures held.txt --count 12 --first 45000 --out people.json

``seen`` means that a person stands out more than four times as far as the same
measurement does over plain ground.  It is a measure, not a pilot's eye."""
import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import one_vision_run                                               # noqa: E402
from fable_view_engine import FableConfig, FableEngine              # noqa: E402
from fable_view_registration import EgoMotion                       # noqa: E402
from one_vision_align import Fitter, scaled                         # noqa: E402
from one_vision_engine import OneVision                             # noqa: E402
from one_vision_ops import Plain, coarse                            # noqa: E402

W, H, N, REACH = 640, 352, 72, 55
KINDS = 'hover', 'drift', 'forward', 'pan'
PHOTONS = 8000.0, 2500.0, 1000.0, 400.0         # at full white; less is darker or a smaller lens
CODER = '-g', '60', '-x264-params', 'scenecut=0:aq-mode=0:no-psy=1:no-dct-decimate=1:weightp=0:mbtree=0'
METHODS = 'one frame', 'five frames', 'One Vision', 'Fable View', 'Fable View, strongest'
X, Y = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))

code = lambda x: np.clip(x, 0, 1) ** (1 / 2.2) * 255
light = lambda x, level: (np.clip(x, 0, 255) / 255) ** 2.2 * level
psnr = lambda e: 10 * math.log10(255 ** 2 / max(float(np.mean(np.square(e, dtype=np.float64))), 1e-9)) if e.size else math.nan


def camera(x):
    """What a camera does to its picture before it is coded: calmed, then sharpened."""
    x = cv2.GaussianBlur(x, (0, 0), 0.55)
    return x + 0.7 * (x - cv2.GaussianBlur(x, (0, 0), 1.3))


def grab(rng, lin, photons):
    return np.round(code(rng.poisson(lin * photons) / photons + rng.normal(0, 1.2 / 255 * math.sqrt(260 / photons), lin.shape)))


def usual(photons):
    """Mean code value of endless looks at every clean one: grain near black lifts the mean."""
    rng, level = np.random.default_rng(1), np.linspace(0, 80, 161)
    lin = np.repeat(((level / 255) ** 2.2)[:, None], 40000, 1)
    return np.append(level, 255.0), np.append(grab(rng, lin, photons).mean(1), 255.0)       # further up it does not


def cut(rng, files, w=W + 200, h=H + 200):
    while True:
        p = cv2.imread(files[int(rng.integers(len(files)))], 0)
        if p is None:
            continue
        s = max(1.0, w / p.shape[1], h / p.shape[0])
        if s > 1.3:
            continue
        if s > 1:
            p = cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        y, x = int(rng.integers(p.shape[0] - h + 1)), int(rng.integers(p.shape[1] - w + 1))
        p = p[y:y + h, x:x + w].astype(np.float32)
        if p.std() > 25:
            return cv2.GaussianBlur(p, (0, 0), 0.7)


def flight(rng, kind):
    """Pixels of every picture -> pixels of the ground, and how far the camera has come."""
    sway = lambda size: np.convolve(rng.normal(0, 1, N + 12), np.exp(-np.arange(12) / 4.0), 'valid')[:N] * size / 1.6
    way, t = rng.uniform(0, 6.283), np.arange(N) - N * 0.6
    pace = dict(hover=0.0, drift=0.37, forward=0.6, pan=1.5)[kind]
    x, y = pace * np.cos(way) * t + sway(0.35), pace * np.sin(way) * t + sway(0.35)
    turn = sway(0.0006) + (kind in ('drift', 'pan')) * rng.choice([-1, 1]) * 4e-4 * t
    near = np.exp(-(9e-4 * t if kind == 'forward' else 0 * t) + sway(0.0004))
    tilt = sway(1.5e-6), sway(1.5e-6)
    out = []
    for i in range(N):
        c, s = np.cos(turn[i]) * near[i], np.sin(turn[i]) * near[i]
        out.append(np.array([[c, -s, x[i] + W / 2 + 100], [s, c, y[i] + H / 2 + 100], [0, 0, 1.0]])
                   @ np.array([[1, 0, 0], [0, 1, 0], [tilt[0][i], tilt[1][i], 1.0]]) @ np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1.0]]))
    return np.stack(out), np.stack([x, y], 1)


def link(pictures, mbit=8.0):
    rate = mbit * 1000 * W * H / (1920 * 1080)
    r = subprocess.run(['ffmpeg', '-v', 'info', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-r', '30', '-i', '-', '-c:v', 'libx264',
                        '-threads', '1', '-preset', 'veryfast', '-tune', 'zerolatency', '-profile:v', 'main', '-g', '30', '-sc_threshold', '0',
                        '-b:v', f'{rate:.0f}k', '-maxrate', f'{1.2 * rate:.0f}k', '-bufsize', f'{rate:.0f}k', *CODER, '-pix_fmt', 'yuv420p', '-f', 'h264', '-'],
                       input=b''.join(q.tobytes() + bytes([128]) * (H * W // 2) for q in pictures), capture_output=True, check=True)
    step = dict(re.findall(r'frame ([IP]):\s*\d+\s*Avg QP:\s*([\d.]+)', r.stderr.decode()))
    out = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'h264', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                         input=r.stdout, capture_output=True, check=True).stdout
    out = np.frombuffer(out, np.uint8).reshape(-1, H * 3 // 2, W)[:, :H]
    if len(out) != len(pictures):
        raise RuntimeError('%d of %d pictures decoded' % (len(out), len(pictures)))
    return out, float(step['P'])


def scene(seed, files, kind, photons, level=None):
    """Decoded pictures up to the one judged, the truth for that one with and without people, the people, what may be judged."""
    rng = np.random.default_rng(seed)
    level = level or float(np.exp(rng.uniform(math.log(0.025), math.log(0.12))))
    ground, last = cut(rng, files), int(rng.integers(56, N))
    T, come = flight(rng, kind)
    dim = level ** (1 / 2.2)
    for _ in range(int(rng.integers(2, 6))):                                    # lamps with a glow
        x, y, r = rng.uniform(120, W + 80), rng.uniform(120, H + 80), rng.uniform(1.2, 3.5)
        d = np.hypot(np.arange(ground.shape[1])[None] - x, np.arange(ground.shape[0])[:, None] - y).astype(np.float32)
        ground = ground + 900 * np.clip(r + 0.5 - d, 0, 1) / dim * 0.3 + 60 * np.exp(-d / (3 * r)) / dim * 0.3
    tall = np.zeros(ground.shape, np.float32)                                   # what stands up slides against the rest
    for _ in range(5):
        x, y = int(rng.integers(60, ground.shape[1] - 160)), int(rng.integers(60, ground.shape[0] - 160))
        tall[y:y + int(rng.integers(30, 100)), x:x + int(rng.integers(30, 120))] = rng.uniform(0.3, 1)
    tall, things = cv2.GaussianBlur(tall, (0, 0), 1.5), []

    def place():
        u = T[last] @ np.array([rng.uniform(50, W - 50), rng.uniform(50, H - 50), 1.0])
        return u[:2] / u[2]
    for _ in range(int(rng.integers(1, 4))):
        w, h = (int(k) for k in np.exp(rng.uniform(math.log(10), math.log(45), 2)))
        q = cut(rng, files, 80, 80)[:h, :w]
        q = np.clip((q - q.mean()) * rng.uniform(0.5, 1.2) + rng.uniform(40, 200), 0, 255)
        way, pace = rng.uniform(0, 6.283), math.exp(rng.uniform(math.log(0.4), math.log(5)))
        things.append(('car', q, place(), pace * np.array([math.cos(way), math.sin(way)]), 1.0))
    yy, xx = np.mgrid[:15, :11]
    body = np.exp(-(((xx - 5) / 2.2) ** 2 + ((yy - 7) / 4.2) ** 2) ** 2).astype(np.float32)
    for j in range(8):
        way, pace = rng.uniform(0, 6.283), rng.uniform(0.3, 1.5) * (j % 2)
        things.append(('man', body, place(), pace * np.array([math.cos(way), math.sin(way)]), rng.choice([-1, 1]) * rng.uniform(4, 9) / dim))
    pictures, masks, people, (clean, mean) = [], [], [], usual(photons)
    for i in range(N):
        g = np.stack([X, Y, np.ones_like(X)], -1) @ T[i].T
        x, y = (g[..., 0] / g[..., 2]).astype(np.float32), (g[..., 1] / g[..., 2]).astype(np.float32)
        up = cv2.remap(tall, x, y, cv2.INTER_LINEAR) * 0.06
        f = cv2.remap(ground, x - up * np.float32(come[i, 0]), y - up * np.float32(come[i, 1]), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        mask, empty, back = np.zeros((H, W), np.float32), None, np.linalg.inv(T[i])
        for what, q, at, pace, much in things:
            h, w = q.shape
            c = back @ np.array([*(at + pace * (i - last)), 1.0])
            c = c[:2] / c[2]
            M = np.array([[1, 0, c[0] - w / 2 - 4], [0, 1, c[1] - h / 2 - 4]])
            put = lambda z, border: cv2.warpAffine(cv2.copyMakeBorder(z, 4, 4, 4, 4, border), M, (W, H), flags=cv2.INTER_LINEAR)
            if what == 'car':
                soft = cv2.GaussianBlur(cv2.copyMakeBorder(np.ones((h, w), np.float32), 4, 4, 4, 4, cv2.BORDER_CONSTANT), (0, 0), 0.8)
                a = cv2.warpAffine(soft, M, (W, H), flags=cv2.INTER_LINEAR)
                f = f * (1 - a) + put(q, cv2.BORDER_REPLICATE) * a
            else:
                empty = f if empty is None else empty
                a = put(q, cv2.BORDER_CONSTANT)
                f = f + a * much
                if i == last:
                    people.append((c, bool(pace.any())))
                if not pace.any():
                    continue
            mask = np.maximum(mask, a)
        masks.append(mask)
        pictures.append(np.round(np.clip(camera(grab(rng, light(f, level), photons).astype(np.float32)), 0, 255)).astype(np.uint8))
        if i == last:
            truth, bare = (camera(np.interp(code(light(z, level)), clean, mean).astype(np.float32)) for z in (f, empty))
    seen, step = link(pictures)
    # Where every earlier picture shows the ground, and where nothing came past:
    # the path is measured, and every picture fitted once more to the last one.
    ego, moves, back = EgoMotion(), {}, {last: np.eye(3)}
    for i in range(last - REACH, last + 1):
        r = ego.update(seen[i])
        moves[i] = r.H if r.ok else np.eye(3)
    for i in range(last - 1, last - REACH - 1, -1):
        back[i] = np.linalg.inv(moves[i + 1]) @ back[i + 1]
    old, small = [i for i in back if i != last], lambda z: coarse(torch.from_numpy(z.astype(np.float32))[None, None])
    fitted, _ = Fitter(Plain('cpu')).fit(small(seen[last]), [small(seen[i]) for i in old], [scaled(back[i], 4) for i in old])
    back.update({i: scaled(b, 0.25) for i, b in zip(old, fitted)})
    over = lambda z, M, how, **more: cv2.warpPerspective(z, M, (W, H), flags=how | cv2.WARP_INVERSE_MAP, **more)
    judged = np.min([over(np.ones((H, W), np.float32), M, cv2.INTER_LINEAR) for M in back.values()], 0) > 0.99
    judged[:24] = judged[-24:] = judged[:, :24] = judged[:, -24:] = False
    crossed = np.max([over(masks[i], M, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for i, M in back.items()], 0) > 0.05
    return seen[:last + 1], truth, bare, people, judged, crossed, step


def stands_out(x, truth, bare, people, judged, crossed):
    """For everybody who can be judged: walks or stands, share of their contrast that is left, and how far they stand out."""
    out = []
    for c, walks in people:
        u, v = int(round(c[0])), int(round(c[1]))
        k = np.s_[v - 9:v + 10, u - 7:u + 8]
        if not (12 < v < H - 12 and 12 < u < W - 12) or not judged[k].all():
            continue
        o = (truth - bare)[k]
        o = o - o.mean()
        if (o * o).sum() < 30:
            continue                                                            # hidden behind a car, or lost in the camera
        plain = cv2.matchTemplate((x - truth).astype(np.float32), o.astype(np.float32), cv2.TM_CCORR)[(judged & ~crossed)[9:-9, 7:-7]]
        mine = float(((x - bare)[k] * o).sum())
        out.append((walks, mine / float((o * o).sum()), mine / float(plain.std())))
    return out


def shown(pictures):
    """What every method makes of the last picture: grey, before any brightening."""
    colour = [cv2.cvtColor(q, cv2.COLOR_GRAY2BGR) for q in pictures]
    grey = lambda x: cv2.cvtColor(np.ascontiguousarray((x[0].permute(1, 2, 0).numpy() * 255).astype(np.float32)), cv2.COLOR_BGR2GRAY)[:H, :W]
    out, one, few = {'one frame': pictures[-1].astype(np.float32)}, OneVision('cpu', look='night', detect=False), {}
    watch = one._watch

    def listen(*a):
        few['last'] = watch(*a)
        return few['last']
    one._watch = listen
    for i, q in enumerate(colour):
        one.process(q, i / 30)
    whole = lambda y, c: grey(one.ops.bgr(torch.cat([y, F.interpolate(c, scale_factor=2, mode='bilinear', align_corners=False)], 1)))
    out['five frames'], out['One Vision'] = whole(*few['last'][:2]), whole(*one.calmed)
    one.close()
    for name, how in (('Fable View', 'auto'), ('Fable View, strongest', 'max')):
        f = FableEngine(FableConfig(device='cpu', night=how, detect=False))
        for i, q in enumerate(colour):
            f.process(q, i / 30)
        out[name] = grey(f.last_estimate)
    return out


def summary(rows):
    out = {}
    first = [p for r in rows for p in r['people']['one frame']]
    for m in METHODS:
        mine = [p for r in rows for p in r['people'][m]]
        walk = [(a[2] > 4, b[2] > 4, b[1]) for a, b in zip(first, mine) if a[0]]
        stand = [(a[2] > 4, b[2] > 4, b[1]) for a, b in zip(first, mine) if not a[0]]
        out[m] = {'db': round(float(np.mean([r['db'][m] for r in rows])), 2), 'db_where_nothing_passed': round(float(np.nanmean([r['plain_db'][m] for r in rows])), 2),
                  'walking': len(walk), 'walking_one_frame_shows': sum(a for a, _, _ in walk), 'of_these_lost': sum(a and not b for a, b, _ in walk),
                  'walking_only_here': sum(b and not a for a, b, _ in walk), 'contrast_of_walkers_left': round(float(np.median([k for *_, k in walk])), 2),
                  'standing': len(stand), 'standing_seen': sum(b for _, b, _ in stand)}
    return out


def tell(rows):
    print('%d scenes' % len(rows))
    for m, s in summary(rows).items():
        print('%-22s %s' % (m, json.dumps(s)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pictures', help='a list of photos that were kept out of the training')
    p.add_argument('--read', nargs='+', help='sum up what earlier runs wrote instead')
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--first', type=int, default=45000)
    p.add_argument('--out')
    a = p.parse_args()
    if a.read:
        return tell([r for f in a.read for r in json.loads(Path(f).read_text())['scenes']])
    if not a.pictures:
        p.error('--pictures or --read is needed')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    one_vision_run.Net._time = lambda self, run, example: (0.0, [])             # nothing is timed here
    files, rows = Path(a.pictures).read_text().split(), []
    for i in range(a.count):
        kind, photons = KINDS[(a.first + i) % 4], PHOTONS[(a.first + i) // 4 % 4]
        pictures, truth, bare, people, judged, crossed, step = scene(a.first + i, files, kind, photons)
        got = shown(pictures)
        rows.append({'seed': a.first + i, 'kind': kind, 'photons': photons, 'qp': step,
                     'db': {m: psnr((x - truth)[judged]) for m, x in got.items()}, 'plain_db': {m: psnr((x - truth)[judged & ~crossed]) for m, x in got.items()},
                     'people': {m: stands_out(x, truth, bare, people, judged, crossed) for m, x in got.items()}})
        print(json.dumps({'seed': a.first + i, 'kind': kind, 'photons': photons, 'db': {m: round(v, 2) for m, v in rows[-1]['db'].items()}}), flush=True)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps({'summary': summary(rows), 'scenes': rows}, indent=1))
    tell(rows)


if __name__ == '__main__':
    main()
