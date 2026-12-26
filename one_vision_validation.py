"""One Vision against the scripts it is meant to replace, on the same decoded frames.

Lanes: ``movement`` (known spots in public clips, and movers and still scenes made
from pictures kept out of the training), ``dark`` and ``zoom``.  The haze lane is
``clear_air_validation.py --methods one_vision,...``.  The marks are in
``analysis/one_vision_20261224/MARKS.md``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'tools' / 'one_vision')]
CODE = ['one_vision_air.py', 'one_vision_watch.py', 'one_vision_zoom.py', 'one_vision_align.py', 'one_vision_tracks.py',
        'one_vision_looks.py', 'one_vision_run.py', 'one_vision_engine.py', 'one_vision_night.py', 'clear_air_memory.py', 'one_vision_validation.py', 'tools/one_vision/make_clips.py',
        'tools/one_vision/make_zoom.py', 'fable_view_engine.py', 'fable_view_motion.py', 'fable_view_zoom.py',
        '_09_M5_Fable_MotionISR_Rev3.py', 'motion_sketch_zoom.py', 'clear_air_engine.py']
SPOTS = [(.30, .35, 3.0, .5, 90.0, 1.6), (.70, .60, -1.2, .8, 50.0, 1.4), (.45, .50, .6, -.4, 25.0, 1.2),
         (.80, .30, -2.0, -1.0, 15.0, 1.3), (.25, .75, 1.5, 0.0, -45.0, 2.5), (.60, .25, .25, .15, 60.0, 1.5)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path, count, size):
    cap, out = cv2.VideoCapture(str(path)), []
    while len(out) < count:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA) if f.shape[1::-1] != size else f)
    cap.release()
    return out


def link(frames, mbit=8.0):
    """The frames as they come out of the live link (1080p at ``mbit``)."""
    h, w = frames[0].shape[:2]
    rate = mbit * 1000 * w * h / (1920 * 1080)
    raw = ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}']
    out = subprocess.run(['ffmpeg', '-v', 'error', *raw, '-r', '30', '-i', '-', '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast',
                          '-tune', 'zerolatency', '-profile:v', 'main', '-g', '30', '-sc_threshold', '0', '-b:v', f'{rate:.0f}k', '-maxrate', f'{1.2 * rate:.0f}k',
                          '-bufsize', f'{rate:.0f}k', '-pix_fmt', 'yuv420p', '-f', 'h264', '-'],
                         input=b''.join(f.tobytes() for f in frames), capture_output=True, check=True).stdout
    back = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'h264', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                          input=out, capture_output=True, check=True).stdout
    return list(np.frombuffer(back, np.uint8).reshape(-1, h, w, 3))


def psnr(a, b, mask=None):
    d = (np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2
    return float(-10 * np.log10((d.mean() if mask is None else d[mask].mean()) / 255.0 ** 2 + 1e-12))


# -- movement -----------------------------------------------------------------
def made_sequence(seed, files, frames, moving, size=(960, 540), middle=None):
    """A held-out picture under a drifting camera, with or without movers."""
    import make_clips as C
    C.W, C.H, C.T = *size, frames
    way_rng = np.random.default_rng(10 ** 6 + seed)
    centre = frames / 2 if middle is None else middle       # the frame at which the camera is over the scene

    def camera(_):
        speed = [0.0, 0.3, 1.0, 2.5][seed % 4]
        way, turn, shake = way_rng.uniform(0, 6.3), way_rng.normal(0, 2e-4), way_rng.uniform(0.05, 0.4)
        v = speed * np.array([math.cos(way), 0.7 * math.sin(way)])
        middle, mats, path = np.array([[1, 0, C.W / 2], [0, 1, C.H / 2], [0, 0, 1.0]]), [], []
        for i in range(frames):
            k = i - centre
            p = v * k + way_rng.normal(0, shake, 2)
            c, s = math.cos(turn * k), math.sin(turn * k)
            mats.append(middle @ np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1]]) @ np.linalg.inv(middle))
            path.append(v * k)
        return mats, np.array(path), speed
    yuv, truth, speed = C.one((seed, files, moving, camera))
    return [cv2.cvtColor(f, cv2.COLOR_YUV2BGR_I420) for f in yuv], truth, speed


def follow(name, frames, options):
    """Confirmed tracks per frame: id, x, y."""
    device, folder = options['device'], options['weights']
    out, ms = [], []
    if name in ('one_vision', 'one_vision_turns'):
        from one_vision_engine import OneVision
        e = OneVision(device, folder=folder, look='natural')
        e.turns = name == 'one_vision_turns'        # as on a chip that cannot run both large nets for every picture
        for i, f in enumerate(frames):
            r = e.process(f, i / 30.0)
            out.append([(t.id, t.x, t.y) for t in r.tracks])
            ms += [r.ms['total']] if r.ms else []       # an exact repeat of the last picture costs nothing
        return out, ms
    from fable_view_validation import run_fable_motion, run_rev3_motion
    if name.startswith('rev3_'):
        # Rev3 turns itself down when frames take over 35 ms.  The others have no such rule, so all run
        # in full; the count must not depend on how busy the test machine is.
        import importlib
        importlib.import_module('_09_M5_Fable_MotionISR_Rev3').Pipeline.note_loop_ms = lambda self, ms: None
    stamps = [i / 30.0 for i in range(len(frames))]
    if name == 'fable_view':
        return run_fable_motion(frames, stamps, device)
    return run_rev3_motion(frames, stamps, device, name.replace('rev3_', '').replace('_', '-'))


def judge(tracks, truth, sizes, spare=()):
    """``truth``: frames x things x 2, NaN when out of sight.  ``spare``: x, y and size per
    frame of things that do move but are not asked for; a track on one counts neither way."""
    n = truth.shape[1]
    first, held, seen, false, ids = [None] * n, [0] * n, [0] * n, {}, [set() for _ in range(n)]
    h, w = sizes['shape']
    for i, (now, places) in enumerate(zip(tracks, truth)):
        inside = [np.isfinite(p).all() and 0 <= p[0] < w and 0 <= p[1] < h for p in places]
        got = set()
        for tid, x, y in now:
            d = [math.hypot(x - p[0], y - p[1]) - 0.6 * s if np.isfinite(p).all() else 1e9 for p, s in zip(places, sizes['size'])]
            if d and min(d) < 14.0:
                j = int(np.argmin(d))
                got.add(j)
                ids[j].add(tid)
            elif len(spare) and any(math.hypot(x - p[0], y - p[1]) - 0.6 * p[2] < 14.0 for p in spare[i] if np.isfinite(p).all()):
                continue
            else:
                false[tid] = false.get(tid, 0) + 1
        for j in range(n):
            seen[j] += inside[j]
            if j in got:
                held[j] += inside[j]
                first[j] = i if first[j] is None else first[j]
    return {'things': n, 'found': sum(f is not None for f in first), 'frames_to_confirm': first,
            'share_held': [round(h / max(s, 1), 2) for h, s in zip(held, seen)], 'identities': [len(v) for v in ids],
            'other_tracks': len(false), 'other_track_frames': sum(false.values())}


def spread(rows, value, tries=10000):
    """95 % interval of a sum over cases, cases drawn again with replacement."""
    v = np.array([value(r) for r in rows], np.float64)
    pick = np.random.default_rng(0).integers(0, len(v), (tries, len(v)))
    return [round(float(q), 1) for q in np.percentile(v[pick].sum(1), (2.5, 97.5))]


def at_most(count, minutes):
    """The highest rate per minute that shows this few one time in twenty."""
    rate = float(count)
    while sum(math.exp(k * math.log(max(rate, 1e-9)) - rate - math.lgamma(k + 1)) for k in range(count + 1)) > 0.05:
        rate += 0.01
    return round(rate / minutes, 1)


def movement_case(job):
    kind, spec, method, options = job
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    size = (960, 540)
    kind, night = kind.removesuffix(' by night'), kind.endswith(' by night')
    if kind == 'spots':
        frames = read(spec, options['lead'] + options['frames'], size)
        truth = np.full((len(frames), len(SPOTS), 2), np.nan)
        shown, lead = [], max(0, min(options['lead'], len(frames) - 60))
        for i, f in enumerate(frames):
            x = f.astype(np.float32)
            for j, (px, py, vx, vy, c, s) in enumerate(SPOTS):
                fx, fy = px * size[0] + vx * (i - lead), py * size[1] + vy * (i - lead)
                truth[i, j] = fx, fy
                r = int(4 * s + 2)
                xa, xb, ya, yb = max(0, int(fx) - r), min(size[0], int(fx) + r + 1), max(0, int(fy) - r), min(size[1], int(fy) + r + 1)
                if xb > xa and yb > ya:
                    yy, xx = np.mgrid[ya:yb, xa:xb]
                    x[ya:yb, xa:xb] += (np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * s * s)) * c)[..., None]
            shown.append(np.clip(x + 0.5, 0, 255).astype(np.uint8))
        frames, sizes, spare = link(shown), [4 * s[5] for s in SPOTS], ()
    else:
        lead = options['lead']
        frames, t, _ = made_sequence(spec, options['files'], lead + options['frames'], kind == 'movers', size, lead + options['frames'] / 2)
        # Things that hardly creep, or that are not in the picture while the count runs, are not asked for.
        there = ((t[lead:, :, :2] >= 0) & (t[lead:, :, :2] < size)).all(2).sum(0)
        keep = [j for j in range(t.shape[1]) if there[j] >= 15 and
                math.hypot(*np.nanmedian(t[:, j, 2:4], 0)) >= 0.18]
        truth, sizes = t[:, keep, :2].astype(np.float64), [float(t[0, j, 4]) for j in keep]
        spare = t[:, [j for j in range(t.shape[1]) if j not in keep]][:, :, [0, 1, 4]].astype(np.float64)
    if night:
        from fable_view_selftest import low_light
        rng = np.random.default_rng(7)
        frames = link([low_light(f, rng, scale=options['light'])[0] for f in frames])
        kind += ' by night'
    t0 = time.time()
    tracks, ms = follow(method, frames, options)
    # Every method has seen the scene before the count begins, as in flight.
    row = judge(tracks[lead:], truth[lead:], {'shape': size[::-1], 'size': sizes}, spare[lead:])
    row.update(frames=len(frames) - lead, lead_in=lead, seconds=round(time.time() - t0, 1), sizes=[round(s, 1) for s in sizes])
    return kind, spec, method, row


# -- darkness -------------------------------------------------------------------
def dark_case(job):
    path, options = job
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from fable_view_engine import FableConfig, FableEngine
    from clear_air_validation import tone_match
    from fable_view_selftest import low_light
    from one_vision_engine import OneVision
    rng = np.random.default_rng(7)
    pairs = [low_light(f, rng, scale=options['light']) for f in read(path, options['dark_frames'], (960, 540))]
    seen = link([p[0] for p in pairs])
    ours = OneVision(options['device'], folder=options['weights'], look='night', detect=False)
    fable = FableEngine(FableConfig(device=options['device'], night='auto', detect=False))
    rows = {'unprocessed': [], 'fable_view': [], 'one_vision': []}
    for i, (f, (_, clean)) in enumerate(zip(seen, pairs)):
        r = ours.process(f, i / 30.0)
        fable.process(f, i / 30.0)
        if i < len(pairs) - 12:
            continue
        truth = clean * 255.0
        y, c = ours.calmed
        mine = ours.ops.bgr(torch.cat([y, torch.nn.functional.interpolate(c, scale_factor=2, mode='bilinear', align_corners=False)], 1))
        mine = mine[0].permute(1, 2, 0).cpu().numpy()[:540, :960] * 255.0
        theirs = fable.last_estimate[0].permute(1, 2, 0).cpu().numpy() * 255.0
        for who, picture in (('unprocessed', f), ('fable_view', theirs), ('one_vision', mine)):
            rows[who].append(psnr(picture, truth))
            # Grain below black is cut off and grain above is bent by the curve, so the
            # mean of any number of frames is a little too dark or too bright.  Here
            # every method first gets the curve that suits the truth best.
            fit = tone_match(picture.astype(np.float32), truth.astype(np.float32), np.ones(truth.shape[:2], bool))
            rows.setdefault(who + ', best curve', []).append(psnr(fit, truth))
    name = Path(path).stem
    if options['pictures']:
        cv2.imwrite(f"{options['out']}/dark_{name}.jpg", np.vstack([np.hstack([f, r.image])]))
    return name, {k: round(float(np.mean(v)), 3) for k, v in rows.items()}


# -- zoom -----------------------------------------------------------------------
def zoom_case(job):
    seed, options = job
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    import make_clips as C
    import make_zoom as Z
    from fable_view_engine import FableConfig, FableEngine
    from motion_sketch_zoom import enlarge
    from one_vision_engine import OneVision
    # Only photos that need no enlarging: an enlarged one has nothing sharp to give back.
    T, live = 30, (480, 352)
    Z.W, Z.H, Z.T, C.W, C.H, C.T = 960, 704, T, 960, 704, T
    Z.KEEP, Z.MOMENTS = list(range(T)), (T - 1,)
    # The clip maker returns brightness; colour is not scored.
    grey, true, _ = Z.one((seed, options['large']))
    frames = [cv2.cvtColor(np.clip((g.astype(np.float32) - 16) * 255 / 219 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) for g in grey]
    truth = np.clip((true[0].astype(np.float32) - 16) * 255 / 219, 0, 255)
    ours = OneVision(options['device'], folder=options['weights'], look='natural', detect=False)
    fable = FableEngine(FableConfig(device=options['device'], night='off', detect=False))
    # Its window keeps the turn and the size the ground had at the click, so its own map is needed to lay it on the truth.
    place, held = fable.zoom._window_matrix, {}

    def noted(*a, **k):
        held['map'] = place(*a, **k)
        return held['map']
    fable.zoom._window_matrix = noted
    for i, f in enumerate(frames):
        if i == 4:
            ours.look_at(live[0] / 2, live[1] / 2)
            fable.zoom.set_point(live[0] / 2, live[1] / 2, fable.stab.to_canvas)
        r, q = ours.process(f, i / 30.0), fable.process(f, i / 30.0)
    z = r.zoom
    # The window starts on a whole live pixel, and live pixel i holds the sharp pixels 2i and 2i + 1.
    x0, y0 = (2 * math.floor(p - z.width / 2 + 0.5 + 1e-6) for p in (z.x, z.y))
    cut = lambda v: v[24:-24, 24:-24]
    want = cut(truth[y0:y0 + 640, x0:x0 + 640])
    grey_of = lambda v: v[..., 1].astype(np.float32)
    # The untouched window must match the truth best where it is laid; anything else is a fault of this file.
    near = {(dx, dy): psnr(grey_of(z.raw)[24:-24, 24:-24], truth[y0 + dy + 24:y0 + dy + 616, x0 + dx + 24:x0 + dx + 616])
            for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    off = max(near, key=near.get)
    rows = {'one frame, bicubic': psnr(cut(grey_of(z.raw)), want), 'one_vision': psnr(cut(grey_of(z.image)), want)}
    # Motion Sketch: its own enlargement of the present frame.
    lx, ly = x0 // 2, y0 // 2
    sketch = cv2.resize(enlarge(frames[-1][ly:ly + 320, lx:lx + 320]), (640, 640), interpolation=cv2.INTER_CUBIC)
    rows['motion_sketch'] = psnr(cut(grey_of(sketch)), want)
    v, full = q.zoom, truth[y0:y0 + 640, x0:x0 + 640]
    if v is not None:
        dense = np.array([[0.5, 0, x0 / 2 - 0.25], [0, 0.5, y0 / 2 - 0.25], [0, 0, 1.0]])
        A = (np.linalg.inv(held['map']) @ dense)[:2]
        lay = lambda p: cv2.warpAffine(p, A, (640, 640), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        there = cv2.erode(lay(np.full(v.image.shape[:2], 255, np.uint8)), np.ones((25, 25), np.uint8), borderValue=0) > 250
        there[:24] = there[-24:] = there[:, :24] = there[:, -24:] = False
        # Every method on exactly the pixels that Fable View shows as well.
        for name, picture in (('fable_view', lay(v.image)), ('fable_view, one frame', lay(v.raw)), ('one_vision', z.image),
                              ('one frame, bicubic', z.raw), ('motion_sketch', sketch)):
            rows[name + ', shared window'] = psnr(grey_of(picture), full, there)
    if options['pictures']:
        cv2.imwrite(f"{options['out']}/zoom_{seed}.png", np.hstack([z.raw, z.image, cv2.cvtColor(truth[y0:y0 + 640, x0:x0 + 640].astype(np.uint8), cv2.COLOR_GRAY2BGR)]))
    return seed, {k: round(v, 3) for k, v in rows.items()} | {'frames_used': round(z.looks, 2), 'truth_off_by': off}


def one_case(job):
    lane, what = job
    return lane, {'movement': movement_case, 'dark': dark_case, 'zoom': zoom_case}[lane](what)


def put(results, lane, got):
    if lane == 'movement':
        kind, spec, method, row = got
        results.setdefault(lane, {}).setdefault(kind, {}).setdefault(Path(str(spec)).stem, {})[method] = row
    else:
        results.setdefault(lane, {})[got[0]] = got[1]


def told(results):
    """What the results say, in lines."""
    for kind, cases in results.get('movement', {}).items():
        for m in sorted({m for c in cases.values() for m in c}, key=lambda m: (m != 'one_vision', m)):
            r = [c[m] for c in cases.values() if m in c]
            minutes = sum(q['frames'] for q in r) / 1800
            print(f"{kind:15} {m:16} {len(r)} sequences, found {sum(q['found'] for q in r)} of {sum(q['things'] for q in r)}, "
                  f"other tracks {sum(q['other_tracks'] for q in r)} in {minutes:.1f} min, held "
                  f"{np.mean([h for q in r for h in q['share_held']] or [0]):.2f}, false per minute at most "
                  f"{at_most(sum(q['other_tracks'] for q in r), minutes)}")
            pairs = [(c['one_vision'], c[m]) for c in cases.values() if m != 'one_vision' and m in c and 'one_vision' in c]
            if pairs:
                print(f"        One Vision minus {m}: found {sum(a['found'] - b['found'] for a, b in pairs)} "
                      f"{spread(pairs, lambda q: q[0]['found'] - q[1]['found'])}, other tracks "
                      f"{sum(a['other_tracks'] - b['other_tracks'] for a, b in pairs)} "
                      f"{spread(pairs, lambda q: q[0]['other_tracks'] - q[1]['other_tracks'])}")
    for lane in ('dark', 'zoom'):
        rows = results.get(lane)
        if not rows:
            continue
        if lane == 'zoom':
            wrong = [k for k, r in rows.items() if tuple(r['truth_off_by']) != (0, 0)]
            if len(wrong) > len(rows) // 4:
                raise SystemExit('zoom: the truth does not lie under the window in cases %s' % wrong)
        names = sorted({k for r in rows.values() for k in r} - {'truth_off_by', 'frames_used'})
        print(lane, len(rows), 'cases', {k: round(float(np.mean([r[k] for r in rows.values() if k in r])), 2) for k in names})
        for k in names:
            ours = 'one_vision' + ''.join(k.partition(', ')[1:] if k.endswith((', shared window', ', best curve')) else '').replace('one frame, ', '')
            both = [r[ours] - r[k] for r in rows.values() if ours in r and k in r]
            if k != ours and both:
                print(f'        One Vision minus {k}: {np.mean(both):+.2f} dB +- {1.96 * np.std(both, ddof=1) / len(both) ** 0.5 if len(both) > 1 else 0:.2f}, '
                      f'median {np.median(both):+.2f}, closer in {np.mean(np.array(both) > 0):.0%}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--clips', nargs='*', default=[], help='clear public clips kept out of the training')
    p.add_argument('--pictures', help='text file with pictures kept out of the training')
    p.add_argument('--weights', default=str(ROOT / 'one_vision_weights'))
    p.add_argument('--output-dir', help='a new folder')
    p.add_argument('--part', default='0/1', help='k/n: every n-th case, from the k-th, to share the work among machines')
    p.add_argument('--read', nargs='*', help='only put the receipts of such parts together')
    p.add_argument('--lanes', default='movement,dark,zoom')
    p.add_argument('--methods', default='one_vision,fable_view,rev3_search,rev3_small_game')
    p.add_argument('--device', default='cpu')
    p.add_argument('--frames', type=int, default=90)
    p.add_argument('--lead', type=int, default=75, help='frames before the count begins; Motion Rev3 calibrates for 66')
    p.add_argument('--sequences', type=int, default=40)
    p.add_argument('--still', type=int, default=60)
    p.add_argument('--night', type=int, default=0, help='so many of the sequences with and without movers again, darkened as in the darkness lane')
    p.add_argument('--zooms', type=int, default=24)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--keep-pictures', action='store_true', help='write comparison pictures; keep them out of version control')
    a = p.parse_args(argv)
    if a.read:
        whole = {}
        for f in a.read:
            got = json.loads(Path(f).read_text())['results']
            for lane, rows in got.items():
                if lane != 'movement':
                    whole.setdefault(lane, {}).update(rows)
                for kind, cases in rows.items() if lane == 'movement' else ():
                    for spec, by in cases.items():
                        whole.setdefault(lane, {}).setdefault(kind, {}).setdefault(spec, {}).update(by)
        return told(whole)
    if not a.output_dir:
        p.error('--output-dir is missing')
    a.clips = [str(q) for c in a.clips for q in (sorted(Path(c).glob('*.mkv')) + sorted(Path(c).glob('*.mp4')) if Path(c).is_dir() else [c])]
    out = Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit('%s already holds results; evidence is never overwritten' % out)
    out.mkdir(parents=True, exist_ok=True)
    files = Path(a.pictures).read_text().split() if a.pictures else []
    large = [f for f in files if (lambda s: s[1] >= 1020 and s[0] >= 764)(cv2.imread(f).shape)] if 'zoom' in a.lanes else []
    options = dict(device=a.device, weights=a.weights, files=files, large=large, frames=a.frames, lead=a.lead, dark_frames=30, light=0.05, out=str(out), pictures=a.keep_pictures)
    import torch
    receipt = {'command': ' '.join(['one_vision_validation.py'] + (argv or sys.argv[1:])), 'machine': platform.platform(), 'torch': torch.__version__,
               'opencv': cv2.__version__, 'ffmpeg': subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True).stdout.splitlines()[0],
               'code_sha256': {n: sha256(ROOT / n) for n in CODE}, 'weights_sha256': {q.name: sha256(q) for q in sorted(Path(a.weights).glob('*.pt'))},
               'clips_sha256': {Path(c).name: sha256(c) for c in a.clips}, 'pictures': len(files), 'results': {}}
    lanes, methods = a.lanes.split(','), a.methods.split(',')
    jobs = []
    if 'movement' in lanes:
        jobs += [('movement', ('spots', c, m, options)) for c in a.clips for m in methods]
        jobs += [('movement', ('movers', 910008 + k, m, options)) for k in range(a.sequences) for m in methods]
        jobs += [('movement', ('still', 930000 + k, m, options)) for k in range(a.still) for m in methods]
        jobs += [('movement', ('movers by night', 910008 + k, m, options)) for k in range(a.night) for m in methods]
        jobs += [('movement', ('still by night', 930000 + k, m, options)) for k in range(a.night) for m in methods]
    if 'dark' in lanes:
        jobs += [('dark', (c, options)) for c in a.clips]
    if 'zoom' in lanes:
        jobs += [('zoom', (920000 + k, options)) for k in range(a.zooms)]
    k, n = map(int, a.part.split('/'))
    with mp.get_context('spawn').Pool(a.jobs, maxtasksperchild=4) as pool:
        for lane, got in pool.imap_unordered(one_case, jobs[k::n]):
            put(receipt['results'], lane, got)
            (out / 'receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    told(receipt['results'])
    print('receipt:', out / 'receipt.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
