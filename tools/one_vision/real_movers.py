"""How many real things that move get a mark, on public clips in which that can be measured.

In made scenes everything that moves is stiff.  Here people, animals, vehicles
and balls are outlined in the recording itself, before the live link, by a
public detector (``outline.py``), and one counts as moving if the picture under
it differs from the ones eight frames before and after, both laid on it, by
more than noise and half a pixel of misfit explain, in ``MOVING`` of its
outline.  Below ``RESTING`` it stands; between the two it is neither asked for
nor held against a net.  So are shadows and leaves.

    python outline.py --model folder/saved_model --out boxes.pkl football.mkv $(seq -s, 32 6 100) pitch.mkv ... (all four)
    python real_movers.py truth --clips folder --outlines boxes.pkl --out truth
    python real_movers.py run   --clips folder --out runs --net present=one_vision_weights/watch.pt [--net new=...]
    python real_movers.py score --truth truth --runs runs
    python real_movers.py card  --truth truth --only football --listed out/movers.json --start 7      (after second_pass.py)

``--clips`` holds football.mkv, pitch.mkv, palms.mkv and field.mkv as
``fetch_place.sh`` makes them.  ``run`` sends them through the live link
(H.264, 5.5 Mbit/s at 1080p) and through the app's camera motion, net, looks
and tracker.  These clips are never trained on.
"""
import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault('DRONE_VISION_NO_RELAUNCH', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PLACES = ('football', 'pitch', 'palms', 'field')
STEP, COUNT = 8, 110            # frames before and after; frames of a clip
SURE = 0.35                     # certainty of the detector from which a thing is asked for; below, it is no fault to mark it
MOVING, RESTING = 0.15, 0.05
SIZES = ((0, 24), (24, 48), (48, 96), (96, 192), (192, 9999))


def probe(path):
    w, h, rate = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,avg_frame_rate', '-of', 'csv=p=0', str(path)],
                                capture_output=True, text=True, check=True).stdout.strip().split(',')
    a, b = map(int, rate.split('/'))
    return int(w), int(h), a / b


def frames(path, link=False):
    w, h, fps = probe(path)
    say, data = ['ffmpeg', '-v', 'error', '-threads', '1'], None
    out = ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    if link:
        kb = int(5500 * w * h / (1920 * 1080))
        data = subprocess.run([*say, '-i', str(path), '-frames:v', str(COUNT), '-threads', '1', '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-g', '60',
                               '-b:v', f'{kb}k', '-maxrate', f'{int(1.2 * kb)}k', '-bufsize', f'{kb}k', '-pix_fmt', 'yuv420p', '-f', 'h264', '-'], capture_output=True, check=True).stdout
        raw = subprocess.run([*say, '-f', 'h264', '-i', '-', *out], input=data, capture_output=True, check=True).stdout
    else:
        raw = subprocess.run([*say, '-i', str(path), '-frames:v', str(COUNT), *out], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3), fps


def lay(a, b):
    """``b`` laid on ``a``: corners, a homography without outliers, then all pixels."""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    p = cv2.goodFeaturesToTrack(ga, 1500, .01, 12)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, winSize=(21, 21), maxLevel=4)
    M, _ = cv2.findHomography(p[ok[:, 0] == 1], q[ok[:, 0] == 1], cv2.RANSAC, 1.0)
    try:
        M = cv2.findTransformECC(ga, gb, M.astype(np.float32), cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-6), None, 5)[1]
    except cv2.error:
        pass                            # the corners' answer stays
    h, w = ga.shape
    return (cv2.warpPerspective(b, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP),
            cv2.warpPerspective(np.ones((h, w), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0)


def moving(fr, i):
    """Grey levels by which each pixel moves beyond what noise and misfit explain."""
    soft = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0)
    now, g = soft(fr[i]), soft(cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY))
    steep = cv2.dilate(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8), np.ones((3, 3)))
    least, inside = np.inf, True
    for j in (i - STEP, i + STEP):
        b, ok = lay(fr[i], fr[j])
        least, inside = np.minimum(least, np.abs(soft(b) - now).max(2)), inside & ok
    return np.where(inside, least - 0.6 * steep - 4 * np.median(least[inside]), -99)


def truth(a):
    said = {Path(k).stem: v for k, v in pickle.loads(Path(a.outlines).read_bytes()).items()}
    for name in a.only.split(',') if a.only else PLACES:
        if name not in said:
            print('NOTE no outlines for', name)
            continue
        fr, _ = frames(Path(a.clips) / f'{name}.mkv')
        every = {}
        for i, boxes in said[name].items():
            if not STEP <= i < len(fr) - STEP:
                continue
            sure, rows = moving(fr, i), []
            m = cv2.morphologyEx((sure > 8).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            for x0, y0, x1, y1, u, kind in boxes:
                part = m[max(0, int(y0)):int(np.ceil(y1)), max(0, int(x0)):int(np.ceil(x1))]
                share = float(part.mean()) if part.size else 0.0
                rows.append((x0, y0, x1, y1, u, int(kind), share))
            every[i] = dict(rows=np.array(rows).reshape(-1, 7), still=np.packbits(sure <= 3), shape=sure.shape)
        (Path(a.out) / f'{name}.pkl').write_bytes(pickle.dumps(every))
        i = sorted(every)[len(every) // 2]          # one to look at
        c = fr[i].copy()
        for x0, y0, x1, y1, u, kind, share in every[i]['rows']:
            colour = (0, 0, 255) if u >= SURE and share >= MOVING else (255, 160, 0) if share < RESTING else (0, 220, 255)
            cv2.rectangle(c, (int(x0), int(y0)), (int(x1), int(y1)), colour, 2)
        cv2.imwrite(str(Path(a.out) / f'{name}.jpg'), c)
        z = np.concatenate([v['rows'] for v in every.values()])
        print(name, fr.shape, len(every), 'pictures;', int(((z[:, 4] >= SURE) & (z[:, 6] >= MOVING)).sum()), 'moving,', int((z[:, 6] < RESTING).sum()), 'at rest,',
              int(((z[:, 6] >= RESTING) & ((z[:, 6] < MOVING) | (z[:, 4] < SURE))).sum()), 'in doubt', flush=True)


def run(a):
    """Tracks of every net, with the usual look and the one at a quarter of the size, as the app joins them, and with the closer look at two parts."""
    import torch
    import one_vision_looks as looks
    import one_vision_ops as kernels
    import one_vision_watch as watch
    from clear_air_engine import ClearAir
    from one_vision_align import Camera, History
    from one_vision_engine import VIDEO
    from one_vision_run import Net
    from one_vision_tracks import Marks, Tracker, peaks
    dev = torch.device('cpu')
    ops, fast, nets = ClearAir(dev, steady=False).ops, kernels.best(dev)[0], {}
    for n in a.net:
        name, path = n.split('=', 1)
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(path, Path(d) / 'watch.pt')
            nets[name] = Net('watch', dev, d, try_coreml=False)
    for clip in a.only.split(',') if a.only else PLACES:
        fr, fps = frames(Path(a.clips) / f'{clip}.mkv', link=True)
        cam, hist, turn = Camera(), History(fast), looks.Finer()
        tracker, marks, out = {n: Tracker() for n in nets}, {n: Marks() for n in nets}, {n: [] for n in nets}
        H, W = fr[0].shape[:2]
        h, w = (H + 31) // 32 * 32, (W + 31) // 32 * 32
        with torch.no_grad():
            for i, f in enumerate(fr):
                f = np.ascontiguousarray(f)
                whole = np.ascontiguousarray(cv2.copyMakeBorder(f, 0, h - H, 0, w - W, cv2.BORDER_REPLICATE))
                found = cam.update(whole)
                motion = found.H if found.ok else None
                y, c = ops.split(whole)
                hist.real = (H, W)
                hist.add(f, y, c, i / fps, motion)
                chosen = hist.pick(watch.LAGS)
                hist.settle(chosen)
                ys, cs = hist.lay(chosen)
                luma = (ys.view(1, len(watch.LAGS), *y.shape[-2:]) * VIDEO + 16.0) / 255.0
                cs = cs * (224.0 / 255.0 / 255.0)
                e, l = watch.LAGS.index(3), watch.LAGS.index(16)
                chroma = torch.cat([cs[:1], cs[e:e + 1] - cs[:1], cs[l:l + 1] - cs[:1]], 1)
                turn.travel(motion, i / fps, (H, W))
                parts = turn.plan((h, w), a.parts, None)
                for n, net in nets.items():
                    ask = lambda x: net(*x)[0][0].float().numpy()
                    usual = peaks(ask((luma, chroma))[:, :(H + 3) // 4, :(W + 3) // 4], Tracker.LOW)
                    usual = usual[(usual[:, 0] < W) & (usual[:, 1] < H)]
                    large = looks.grown(peaks(ask(looks.small(luma, chroma))[:, :(H + 15) // 16, :(W + 15) // 16], Tracker.LOW), (H, W))
                    fine = [looks.back(peaks(ask(looks.larger(luma, chroma, p)), Tracker.LOW, 200), p, (H, W)) for p in parts]
                    rows = looks.beside(looks.one_each(usual, large), fine, Tracker.USUAL)
                    out[n].append([(t.id, t.x, t.y, t.size, t.sure, t.coasting) for t in marks[n](tracker[n].update(rows, motion, i / fps, (H, W), parts))])
        for n, tracks in out.items():
            (Path(a.out) / f'{n}.{clip}.pkl').write_bytes(pickle.dumps(tracks))
        print(clip, len(fr), 'pictures', {n: len({t[0] for p in v for t in p}) for n, v in out.items()}, 'tracks', flush=True)


def told(tracks, real):
    """One clip: what was marked of what moves, further marks on the same thing, marks on what stands and on nothing."""
    r = dict(sizes=[], marks=0, more=0, resting=0, nothing=0, frames=0)
    for i, t in real.items():
        if i >= len(tracks):
            continue
        z, h, w = t['rows'], *t['shape']
        still = np.unpackbits(t['still'])[:h * w].reshape(h, w)
        ask = (z[:, 4] >= SURE) & (z[:, 6] >= MOVING)
        on = np.zeros(len(z), int)
        r['frames'] += 1
        for _, x, y, size, *_ in tracks[i]:
            r['marks'] += 1
            in_ = np.flatnonzero((x > z[:, 0] - 6) & (x < z[:, 2] + 6) & (y > z[:, 1] - 6) & (y < z[:, 3] + 6))
            if len(in_):                # of several the smallest that is asked for, or else the smallest
                in_ = in_[ask[in_]] if ask[in_].any() else in_
                k = in_[np.argmin(((z[in_, 2] - z[in_, 0]) * (z[in_, 3] - z[in_, 1])))]
                on[k] += 1
                r['resting'] += z[k, 6] < RESTING
                continue
            a = max(4, .35 * size)
            cut = still[max(0, int(y - a)):int(y + a) + 1, max(0, int(x - a)):int(x + a) + 1]
            r['nothing'] += cut.size > 0 and cut.mean() > .92
        r['more'] += int(np.maximum(on[ask] - 1, 0).sum())
        r['sizes'] += [(max(q[2] - q[0], q[3] - q[1]), n > 0) for q, n in zip(z[ask], on[ask])]
    return r


def score(a):
    rows = {}
    for p in sorted(Path(a.runs).glob('*.pkl')):
        net, clip = p.stem.rsplit('.', 1)
        if not (Path(a.truth) / f'{clip}.pkl').exists():
            print('NOTE no truth for', clip)
            continue
        rows.setdefault(net, {})[clip] = told(pickle.loads(p.read_bytes()), pickle.loads((Path(a.truth) / f'{clip}.pkl').read_bytes()))
    for net, by in rows.items():
        print(net)
        for clip, r in [*by.items(), ('all', {k: sum((v[k] for v in by.values()), [] if k == 'sizes' else 0) for k in next(iter(by.values()))})]:
            z, n = np.array(r['sizes'], float).reshape(-1, 2), r['frames']
            size = ' '.join('%d+: %.2f of %d' % (lo, z[on, 1].mean(), on.sum()) for lo, hi in SIZES for on in [(z[:, 0] >= lo) & (z[:, 0] < hi)] if on.any())
            print('  %-9s marked %.3f of %4d (%s); in a picture %.1f marks, %.1f more than one on a thing, %.1f on what stands, %.1f on nothing' %
                  (clip, z[:, 1].mean(), len(z), size, r['marks'] / n, r['more'] / n, r['resting'] / n, r['nothing'] / n))
    return rows


def card(a):
    """The same for the list ``second_pass.py`` made of a card recording: what its review shows at the time of each picture of the truth."""
    listed, name = json.loads(Path(a.listed).read_text()), a.only
    every = pickle.loads((Path(a.truth) / f'{name}.pkl').read_bytes())
    tracks = []
    for i in range(max(every) + 1):
        t, row = a.start + i / a.fps, []
        for m in listed:
            when, x, y = np.array(m['places']).T
            if when[0] - 0.02 <= t <= when[-1] + 0.02:
                row.append((m['number'], np.interp(t, when, x) * a.scale, np.interp(t, when, y) * a.scale, m['size'] * a.scale, 1.0, False))
        tracks.append(row)
    r = told(tracks, every)
    n = r['frames']
    print('%s: %d listed; the review shows %.3f of %d; in a picture %.1f more than one on a thing, %.1f on what stands, %.1f on nothing' % (
        name, len(listed), np.mean([hit for _, hit in r['sizes']]), len(r['sizes']), r['more'] / n, r['resting'] / n, r['nothing'] / n))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('do', choices=('truth', 'run', 'score', 'card'))
    p.add_argument('--clips')
    p.add_argument('--outlines', help='what outline.py wrote')
    p.add_argument('--out')
    p.add_argument('--truth')
    p.add_argument('--runs')
    p.add_argument('--net', action='append', default=[], help='name=file, more than once to compare')
    p.add_argument('--parts', type=int, default=2, help='of the closer look')
    p.add_argument('--only', help='clips, with commas, in place of the four of the exam: for choosing rules, take others')
    p.add_argument('--listed', help='card: movers.json of second_pass.py')
    p.add_argument('--start', type=float, default=0.0, help='card: time in the recording of the first picture of the clip')
    p.add_argument('--fps', type=float, default=30.0, help='card: of the clip')
    p.add_argument('--scale', type=float, default=0.5, help='card: pixels of the clip per pixel of the recording')
    a = p.parse_args()
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    dict(truth=truth, run=run, score=score, card=card)[a.do](a)
