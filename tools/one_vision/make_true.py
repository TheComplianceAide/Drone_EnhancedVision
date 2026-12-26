"""Training scenes for the movement net out of real recordings: real people, vehicles and animals that really move.

In ``make_clips.py`` and ``make_wild.py`` everything that moves was laid in, and
nothing there has arms and legs.  Of real people the net marked few.  Here a
moment of a public clip (YouTube-UGC, CC BY 4.0) is taken as it is:

- ``outline.py`` outlines what is a person, a vehicle, an animal or a ball;
- it moves if the picture under it differs from those eight frames before and
  after, laid on it, by more than noise and misfit explain;
- its step over the ground is the flow of the picture inside the outline, the
  camera's motion taken off;
- whatever else moves (shadows, leaves, water, somebody the detector was not
  sure of) is written down as a thing without a step: ``train_watch.py`` neither
  asks for that nor holds it against the net.

A window of 640 x 360 of the net's picture then flies over the recording, at a
size of its own, by day or as at night, and goes through the live link.  The
camera's motion is measured by the app's own code in what comes out.  The arrays
are those of ``make_clips.py``, with room for more movers.

    python make_true.py --clips names.txt --model folder/saved_model --out set [--part 3 16]
"""
import argparse
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
from make_clips import LAGS, LUT, H, T, W, encode     # noqa: E402

HOME = 'https://storage.googleapis.com/ugc-dataset/original_videos_h264/%s_crf_10_ss_00_t_20.0.mp4'
ROOM = 40                       # things in a scene, with those in doubt
LEAD, STEP = 40, 8              # frames before a moment that go through the link; frames before and after that say what moves
WIDE = 1920                     # clips are used at most this wide
LARGE = 110                     # pixels of the window; larger ones are for the look at a quarter of the size
SURE, MOVING, RESTING = 0.35, 0.15, 0.05        # as in real_movers.py


def open_clip(path):
    """All frames, 24 to 30 a second, at most ``WIDE`` wide."""
    w, h, rate = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,avg_frame_rate', '-of', 'csv=p=0', str(path)],
                                capture_output=True, text=True, check=True).stdout.strip().split(',')[:3]
    a, b = map(int, rate.split('/'))
    skip, k = max(1, round(a / b / 30)), min(1.0, WIDE / int(w))
    w, h = int(int(w) * k) // 2 * 2, int(int(h) * k) // 2 * 2
    say = ['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f"select='not(mod(n\\,{skip}))',scale={w}:{h}:flags=area", '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    return say, w, h


def track(ga, gb, guess=None):
    """Homography from ``ga`` to ``gb`` (half-size grey pictures), or None if the ground cannot be followed."""
    p = cv2.goodFeaturesToTrack(ga, 700, .01, 10)
    if p is None or len(p) < 40:
        return None
    q, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, winSize=(21, 21), maxLevel=4)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, q, None, winSize=(21, 21), maxLevel=4)
    ok = (ok[:, 0] == 1) & (ok2[:, 0] == 1) & (np.abs(back - p)[:, 0].max(1) < 0.7)
    if ok.sum() < 40:
        return None
    M, on = cv2.findHomography(p[ok], q[ok], cv2.RANSAC, 0.7)
    if M is None or on.sum() < 40 or on.mean() < 0.5:
        return None
    # The points that hold it have to lie all over the picture, not on one player.
    x = p[ok][on[:, 0] == 1][:, 0]
    wide, tall = (0.25, 0.3) if on.mean() > 0.9 else (0.45, 0.3)       # nearly all agree: upright pictures have dark sides
    if np.ptp(np.percentile(x[:, 0], (5, 95))) < wide * ga.shape[1] or np.ptp(np.percentile(x[:, 1], (5, 95))) < tall * ga.shape[0]:
        return None
    S = np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1]])
    return S @ M @ np.linalg.inv(S)


def lay(b, M, size):
    return cv2.warpPerspective(b, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def what_moves(now, before, after, boxes):
    """Things of one moment: rows of x, y, step x, step y, size, change of the picture; step 0 for what is in doubt.  Or why there are none."""
    h, w = now.shape[:2]
    half = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for f in (now, before, after)]
    maps = [track(half[0], g) for g in half[1:]]
    if any(M is None for M in maps):
        return None, 'the camera cannot be followed'
    soft = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0)
    f, g = soft(now), soft(cv2.cvtColor(now, cv2.COLOR_BGR2GRAY))
    steep = cv2.dilate(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8), np.ones((3, 3)))
    least, inside, luma, laid = np.inf, True, np.inf, []
    for b, M in zip((before, after), maps):
        b = lay(b, M, (w, h))
        laid.append(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
        inside = inside & (lay(np.ones((h, w), np.float32), M, (w, h)) > 0.99)
        d = soft(b) - f
        least, luma = np.minimum(least, np.abs(d).max(2)), np.minimum(luma, np.abs(d @ np.array([0.098, 0.504, 0.257], np.float32)))
    if inside.mean() < 0.5:
        return None, 'too fast'
    sure = np.where(inside, least - 0.6 * steep - 4 * np.median(least[inside]), -99)
    m = cv2.morphologyEx((sure > 8).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if m[inside].mean() > 0.3:
        return None, 'everything moves'
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grey = cv2.cvtColor(now, cv2.COLOR_BGR2GRAY)
    flow = 0.5 / STEP * (dis.calc(grey, laid[1], None) - dis.calc(grey, laid[0], None))        # own step over the ground, per frame
    things, left, one = [], m.copy(), []
    for x0, y0, x1, y1, u, _ in boxes[np.argsort(-(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]:
        cut = np.s_[max(0, int(y0)):min(h, math.ceil(y1)), max(0, int(x0)):min(w, math.ceil(x1))]
        part, ok = m[cut] > 0, inside[cut] if inside[cut].size else np.zeros((1, 1), bool)
        share, much = float(part.mean()) if part.size else 0.0, float(np.sqrt((luma[cut][part] ** 2).sum())) if part.any() else 0.0
        step = np.median(flow[cut][part], 0) if part.sum() > 8 else np.zeros(2)
        asked = u >= SURE and share >= MOVING and ok.mean() > .9
        if share < RESTING and ok.mean() > .9:
            pass                        # stands: as good as the ground
        else:
            # Somebody on a bicycle is one thing: the larger outline comes first and stands for both.
            for a0, b0, a1, b1, was in one:
                both = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
                if asked and both > 0.6 * (x1 - x0) * (y1 - y0) and np.hypot(*(step - was)) < 0.3 * np.hypot(*was) + 0.3:
                    asked = False
            if asked:
                one.append((x0, y0, x1, y1, step))
            things.append([(x0 + x1) / 2 - .5, (y0 + y1) / 2 - .5, *(step if asked else (0, 0)), max(x1 - x0, y1 - y0), much])
        left[max(0, int(y0) - 6):math.ceil(y1) + 6, max(0, int(x0) - 6):math.ceil(x1) + 6] = 0
    # The rest that moves, in pieces: a long shadow is no disc.
    n, lab, st, _ = cv2.connectedComponentsWithStats(left)
    for k in np.argsort(-st[1:, 4])[:200] + 1:
        x, y, bw, bh, area = st[k]
        if area < 12:
            continue
        piece = max(12, min(bw, bh))
        for yy in np.arange(y, y + bh, piece):
            for xx in np.arange(x, x + bw, piece):
                if left[yy:yy + piece, xx:xx + piece].any():
                    things.append([xx + piece / 2, yy + piece / 2, 0, 0, 1.4 * piece, 0])
    return np.array(things, np.float64).reshape(-1, 6), ''


def flight(rng, count, scale):
    """Window-to-recording maps of a small camera flight over the recording that ends at the moment."""
    kind = rng.random()
    speed = 0.0 if kind < 0.45 else math.exp(rng.uniform(math.log(0.4), math.log(8.0)))      # pixels of the window per frame
    way = rng.uniform(0, 2 * math.pi)
    v = speed * np.array([math.cos(way), 0.6 * math.sin(way)])
    turn, zoom, shake = rng.normal(0, 0.001) * (rng.random() < .3), rng.normal(0, 0.003) * (rng.random() < .3), rng.uniform(0, 0.4) * (rng.random() < .5)
    out = []
    for i in range(count):
        k = i - (count - 1)
        c, s, z = math.cos(turn * k), math.sin(turn * k), math.exp(zoom * k) / scale
        p = v * k + rng.normal(0, shake, 2) * (k != 0)
        A = np.array([[z * c, -z * s, 0], [z * s, z * c, 0], [0, 0, 1.0]]) @ np.array([[1, 0, p[0] - (W - 1) / 2], [0, 1, p[1] - (H - 1) / 2], [0, 0, 1.0]])
        out.append(A)
    return out


def scene(rng, fr, things, night):
    """One window over ``fr`` (its last frame is the moment): five frames after the link, the clean last one, things, the camera's maps."""
    from one_vision_align import Camera
    h, w = fr[0].shape[:2]
    asked = things[np.hypot(things[:, 2], things[:, 3]) > 0]
    least = max(W / w, H / h)           # the window stays inside the recording
    if len(asked) and rng.random() < 0.9:
        t = asked[int(rng.integers(len(asked)))]
        scale = math.exp(rng.uniform(math.log(4.0), math.log(70.0))) / t[4]
        middle = t[:2]
    else:
        scale, middle = math.exp(rng.uniform(min(math.log(least), 0.0), 0.0)), np.array([rng.uniform(0, w), rng.uniform(0, h)])
    scale = float(np.clip(scale, 1.001 * least, max(1.25, 1.001 * least)))
    # The window's middle: somewhere around the thing, inside the recording as far as it goes.
    middle = middle + rng.uniform(-.4, .4, 2) * np.array([W, H]) / scale
    room = np.array([W, H]) / (2 * scale)
    middle = np.array([np.clip(middle[q], room[q], n - room[q]) for q, n in enumerate((w, h))])
    fly = flight(rng, len(fr), scale)
    corners = np.array([[0, 0, 1], [W - 1, 0, 1], [0, H - 1, 1], [W - 1, H - 1, 1.0]]).T
    at = np.concatenate([(A @ corners)[:2].T for A in fly]) + middle
    if at.min() < -1 or at[:, 0].max() > w or at[:, 1].max() > h:       # no room to fly in: the recording's own camera alone
        fly = [fly[-1]] * len(fly)
    maps = [np.array([[1, 0, middle[0]], [0, 1, middle[1]], [0, 0, 1.0]]) @ A for A in fly]
    light, noise = 1.0, rng.uniform(0, 1.5) * (rng.random() < .5)
    if night:
        light = math.exp(rng.uniform(math.log(0.015), math.log(0.2)))
        gain = math.exp(rng.uniform(0.0, math.log(3.0)))
        photons, read = math.exp(rng.uniform(math.log(80), math.log(1500))), math.exp(rng.uniform(math.log(0.001), math.log(0.008)))
    seen, clean = [], None
    for f, A in zip(fr, maps):
        # First smaller by area, then the window: no jagged edges.
        k = max(1, int(round(1 / scale + .15))) if scale < .75 else 1
        q = cv2.resize(f, (w // k, h // k), interpolation=cv2.INTER_AREA) if k > 1 else f
        S = np.array([[(w // k) / w, 0, .5 * (w // k) / w - .5], [0, (h // k) / h, .5 * (h // k) / h - .5], [0, 0, 1.0]])
        q = cv2.warpPerspective(q, S @ A, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        if night:
            linear = LUT[np.clip(q, 0, 255).astype(np.uint8)] * light
            few = linear * photons
            caught = (few + np.sqrt(few) * rng.normal(0, 1, few.shape) if few.min() > 25 else rng.poisson(few)) / photons
            q, shot = encode(np.minimum(linear * gain, 1.0)) * 255, encode(np.clip((caught + rng.normal(0, read, few.shape)) * gain, 0.0, 1.0)) * 255
        else:
            shot = q + rng.normal(0, noise, q.shape).astype(np.float32) if noise else q
        clean = q
        seen.append(np.clip(shot + .5, 0, 255).astype(np.uint8))
    rate = math.exp(rng.uniform(math.log(3.0), math.log(12.0))) * 1000 * W * H / (1920 * 1080)
    out = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-s', f'{W}x{H}', '-pix_fmt', 'bgr24', '-r', '30', '-i', '-', '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast',
                          '-tune', 'zerolatency', '-profile:v', 'main', '-g', str(int(rng.choice([15, 30, 60]))), '-b:v', f'{rate:.0f}k', '-maxrate', f'{1.2 * rate:.0f}k', '-bufsize', f'{rate:.0f}k',
                          '-pix_fmt', 'yuv420p', '-f', 'h264', '-'], input=b''.join(q.tobytes() for q in seen), capture_output=True, check=True).stdout
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'h264', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'], input=out, capture_output=True, check=True).stdout
    yuv = np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)
    if len(yuv) != len(fr):
        raise ValueError('the link lost frames: %d of %d' % (len(yuv), len(fr)))
    # The camera, as the app measures it: each frame's map to the one before.
    cam, chain, mats = Camera(), np.eye(3), {len(fr) - 1: np.eye(3)}
    told = [cam.update(np.ascontiguousarray(cv2.cvtColor(q, cv2.COLOR_YUV2BGR_I420))) for q in yuv]
    for i in range(len(fr) - 1, len(fr) - 1 - max(LAGS), -1):
        if not told[i].ok:
            return None
        chain = np.linalg.inv(np.asarray(told[i].H, np.float64)) @ chain       # from the moment's pixels to those of frame i - 1
        mats[i - 1] = np.linalg.inv(chain)              # "scene" is the moment's own picture
    A, rows = np.linalg.inv(maps[-1]), np.full((ROOM, 5), np.nan, np.float32)
    strength, z = np.zeros(ROOM, np.float32), np.linalg.norm(np.linalg.inv(maps[-1])[:2, :2], 2)
    at = things[:, :2] @ A[:2, :2].T + A[:2, 2]
    ok = np.flatnonzero((at[:, 0] > -30) & (at[:, 0] < W + 30) & (at[:, 1] > -30) & (at[:, 1] < H + 30))
    ok = ok[np.lexsort((-things[ok, 4], np.hypot(things[ok, 2], things[ok, 3]) == 0))]     # those that are asked for first, large before small
    if len(ok) > ROOM:
        return None                     # what is left out would be held against the net
    for j, k in enumerate(ok):
        step = A[:2, :2] @ things[k, 2:4]
        size = things[k, 4] * z
        rows[j] = *at[k], *(step if size <= LARGE else (0, 0)), max(size, 2)
        strength[j] = things[k, 5] * z
    keep = [len(fr) - 1 - g for g in LAGS]
    true = cv2.cvtColor(np.clip(clean + .5, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YUV_I420)
    return yuv[keep], true, rows, np.stack([mats[k] for k in keep]), strength


def flat(maps):
    """Largest move of the middle of the window over the ground per frame."""
    p = np.linalg.inv(maps[-1]) @ np.array([W / 2, H / 2, 1.0])
    return float(np.hypot(p[0] / p[2] - W / 2, p[1] / p[2] - H / 2)) / max(LAGS)


def one_clip(a, name, see, got, names_out):
    """Adds the scenes of one clip to ``got``; how many, and why others are not there."""
    from outline import alone
    rng, said, made = np.random.default_rng([a.seed, *name.encode()]), {}, 0
    note = lambda why: said.update({why: said.get(why, 0) + 1})
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'clip.mp4'
        urllib.request.urlretrieve(HOME % name, path)
        say, w, h = open_clip(path)
        if max(W / w, H / h) > 1.25:
            return 0, {'the recording is too small for the window: %d x %d' % (w, h): 1}
        raw = subprocess.Popen(say, stdout=subprocess.PIPE)
        try:
            fr, i, last, every = [], 0, -99, max(STEP, round(560 / a.moments))
            while True:
                data = raw.stdout.read(w * h * 3)
                if len(data) < w * h * 3:
                    break
                fr = (fr + [np.frombuffer(data, np.uint8).reshape(h, w, 3)])[-(LEAD + STEP):]
                i += 1
                if len(fr) < LEAD + STEP or i - last < every:
                    continue
                last, now = i, LEAD - 1
                # Cheap first: can the camera be followed, and does something move?
                things, why = what_moves(fr[now], fr[now - STEP], fr[now + STEP], np.zeros((0, 6)))
                if things is None or not len(things):
                    note(why or 'nothing moves')
                    continue
                things, why = what_moves(fr[now], fr[now - STEP], fr[now + STEP], alone(see.look(fr[now], 0, 0, 0.15)))
                if not (np.hypot(things[:, 2], things[:, 3]) > 0).any() and rng.random() < .7:
                    note('nobody moves')
                    continue
                for k in range(a.windows):
                    r = scene(rng, fr[:LEAD], things, rng.random() < a.dark)
                    if r is None:
                        note('windows left out')
                        continue
                    for n, v in zip(('seen', 'true', 'movers', 'mats', 'strength'), r):
                        got[n].append(v)
                    got['speed'].append(flat(r[3]))
                    names_out.append(name)
                    made += 1
                    if a.keep and k == 0:
                        picture(Path(a.keep) / f'{name}_{i}.jpg', r)
        finally:
            raw.kill()
            raw.wait()
    return made, said


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--clips', required=True, help='names of YouTube-UGC clips, one per line')
    p.add_argument('--model', required=True, help='saved_model folder of the detector')
    p.add_argument('--out', required=True)
    p.add_argument('--part', type=int, nargs=2, default=(0, 1), help='this part of so many')
    p.add_argument('--moments', type=int, default=14, help='at most, per clip')
    p.add_argument('--windows', type=int, default=4, help='scenes per moment')
    p.add_argument('--dark', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--hours', type=float, default=5.0)
    p.add_argument('--keep', help='folder for one picture per clip, to look at')
    a = p.parse_args()
    from outline import Outliner
    names = [q.split()[0] for q in Path(a.clips).read_text().splitlines() if q.strip() and not q.startswith('#')][a.part[0]::a.part[1]]
    out, see, begun, half = Path(a.out), Outliner(a.model, a.threads), time.time(), []
    out.mkdir(parents=True, exist_ok=False)
    names_out, got = [], {k: [] for k in ('seen', 'true', 'movers', 'mats', 'speed', 'strength')}
    failed = 0
    for name in names:
        if time.time() - begun > 3600 * a.hours:
            print('STOPPED: no time left at', name, flush=True)
            break
        try:
            made, said = one_clip(a, name, see, got, names_out)
        except Exception as exc:        # one broken clip may not cost the others, but it is told
            failed, made, said = failed + 1, 0, {'FAILED: %s: %s' % (type(exc).__name__, exc): 1}
        print(name, made, 'scenes;', ', '.join('%d %s' % (v, k) for k, v in said.items()) or '-', '%.0f s' % (time.time() - begun), flush=True)
    if failed > len(names) / 4:
        raise SystemExit('%d of %d clips failed' % (failed, len(names)))
    # Two scenes make a row, as in make_clips.py: two moments per clip.
    n = len(names_out) // 2
    order = np.random.default_rng(a.seed).permutation(len(names_out))[:2 * n].reshape(n, 2)
    pair = lambda k: np.stack([np.concatenate([got[k][i], got[k][j]]) for i, j in order])
    spread = lambda r: np.repeat(r[None], len(LAGS), 0)
    np.save(out / 'seen.npy', pair('seen'))
    np.save(out / 'true.npy', np.stack([np.stack([got['true'][i], got['true'][j]]) for i, j in order]))
    np.save(out / 'movers.npy', np.stack([np.concatenate([spread(got['movers'][i]), spread(got['movers'][j])]) for i, j in order]))
    np.save(out / 'mats.npy', pair('mats'))
    np.save(out / 'speed.npy', np.array([max(got['speed'][i], got['speed'][j]) for i, j in order], np.float32))
    np.save(out / 'strength.npy', np.stack([np.stack([got['strength'][i], got['strength'][j]]) for i, j in order]))
    (out / 'clips.txt').write_text('\n'.join(sorted(set(names_out))) + '\n')
    z = np.stack(got['movers'])
    print('done:', n, 'rows,', int((np.hypot(z[..., 2], z[..., 3]) >= .18).sum()), 'movers asked for, from', len(set(names_out)), 'clips', flush=True)


def picture(path, r):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = cv2.cvtColor(r[0][0], cv2.COLOR_YUV2BGR_I420)
    for x, y, vx, vy, s in r[2]:
        if np.isfinite(x):
            on = math.hypot(vx, vy) >= .18
            cv2.circle(im, (int(x), int(y)), max(3, int(s / 2)), (0, 0, 255) if on else (255, 160, 0), 1, cv2.LINE_AA)
            if on:
                cv2.line(im, (int(x), int(y)), (int(x + 8 * vx), int(y + 8 * vy)), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), im)


if __name__ == '__main__':
    main()
