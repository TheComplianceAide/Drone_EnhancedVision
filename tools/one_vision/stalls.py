"""How well a followed thing is held on a feed that stalls.

Movers are laid into public pictures under a drifting camera, so their places
are known.  The feed runs normally, or it repeats its picture and catches up in
the rhythm of one real recording (``STALL``: ``=`` is the last picture again).
The nets run once for each scene.  Then every mover is followed in turn, by
each engine named, on the same marks.

    python tools/one_vision/stalls.py --pictures FOLDER --seeds 7100-7131 --output-dir NEW \\
        --engine before=OLD_one_vision_engine.py --engine now=one_vision_engine.py

A share of frames is of those in which the mover is in the picture.  *Right*:
said to be held and within 0.6 of its size and 14 pixels.  *Wrong place*: said
to be held and not there, or not in the picture any more."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import multiprocessing as mp
import pickle
import sys
import textwrap
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools' / 'one_vision')]
STALL = '.....=...====....======.==.=.=......=...=........=.....==......=====...=..=...........=....'
W, H, FRAMES, LEAD = 960, 540, 140, 50


def scene(seed, stall, files):
    import one_vision_validation as V
    frames, truth, _ = V.made_sequence(seed, files, FRAMES, True, (W, H), 70)
    shown = list(range(FRAMES))
    if stall:
        for i in range(LEAD, FRAMES):
            shown[i] = shown[i - 1] if STALL[(i - LEAD) % len(STALL)] == '=' else min(i, shown[i - 1] + 3)
    pace = [math.hypot(*np.nanmedian(truth[:, j, 2:4], 0)) for j in range(truth.shape[1])]
    return V.link([frames[i] for i in shown]), truth[shown, :, :2].astype(float), truth[0, :, 4].astype(float).tolist(), pace


def marks(job):
    """The marks of one scene, kept for every engine."""
    seed, stall, files, folder, out = job
    import torch
    from one_vision_engine import OneVision
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    frames, truth, size, pace = scene(seed, stall, files)
    engine, keep = OneVision('cpu', folder=folder, look='natural'), []

    def zoom(self, full, frame, image, motion, tracks, rest=False):
        old = next((p for p in self.history.past if self.stamp - p.stamp > 0.25), None)
        keep.append((self.stamp, None if motion is None else np.array(motion), [dict(vars(t), trail=()) for t in tracks],
                     None if old is None else (old.stamp, np.array(old.back))))
    engine._zoom = types.MethodType(zoom, engine)
    for i, f in enumerate(frames):
        n = len(keep)
        engine.process(f, i / 30.0)
        if len(keep) == n:
            keep.append(None)                   # the same picture again
    Path(out, '%d_%d.pkl' % (seed, stall)).write_bytes(pickle.dumps((seed, stall, keep, truth, size, pace)))
    return seed, stall


def lock(path):
    """The part of an engine that follows, without the zoom net."""
    spec = importlib.util.spec_from_file_location('engine_' + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8], path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    source = textwrap.dedent(inspect.getsource(module.OneVision._zoom))
    names = dict(module.__dict__)
    exec(source[:source.index('    asked = self.look')] + '    return lost, note\n', names)
    return module.OneVision, names['_zoom']


def held(made, state, frames, keep, truth, size, pace, thing):
    e = made.__new__(made)
    e.target = e.where = e.held = e.face = e.at = e.sure = e.moved = e.view = None
    e.way, e.pace, e.stamp, e.width, e.calm, e.look, e.size = [], 0.0, 0.0, 120, 0, 'natural', (H, W, 3)
    out, last, following = [], None, False
    inside = lambda p: bool(np.isfinite(p).all() and 0 <= p[0] < W and 0 <= p[1] < H)
    for i, (f, k) in enumerate(zip(frames, keep)):
        p = truth[i, thing]
        if k is not None:
            e.stamp, motion, tracks, old = k
            tracks = [SimpleNamespace(**t) for t in tracks]
            e.history = SimpleNamespace(past=[] if old is None else [SimpleNamespace(stamp=old[0], back=old[1], frame=frames[round(old[0] * 30)])])
            if not following and LEAD - 15 <= i < LEAD + 10 and pace[thing] >= 0.5 and inside(p):
                on = [t.id for t in tracks if not t.coasting and math.hypot(t.x - p[0], t.y - p[1]) - 0.6 * size[thing] < 6]
                if on:
                    following = True
                    e.follow(on[0])
            if not following:
                continue
            got = state(e, f, f, None, motion, tracks)
            last = 'gone' if got is None or got[0] else 'look' if 'look' in got[1] else 'held'
        elif not following:
            continue
        off = math.hypot(e.where[0] - p[0], e.where[1] - p[1]) if e.where is not None and np.isfinite(p).all() else 1e3
        out.append((last, round(off, 1), inside(p)))
    return out


def judged(job):
    path, engines, files = job
    cv2.setNumThreads(1)
    seed, stall, keep, truth, size, pace = pickle.loads(Path(path).read_bytes())
    frames, rows = scene(seed, stall, files)[0], []
    for name, code in engines:
        made, state = lock(code)
        for j in range(truth.shape[1]):
            out = held(made, state, frames, keep, truth, size, pace, j)
            near = 0.6 * size[j] + 14
            if out:
                rows.append(dict(seed=seed, stall=stall, thing=j, size=round(size[j], 1), engine=name, frames=sum(v for _, _, v in out),
                                 right=sum(v and s != 'gone' and d <= near for s, d, v in out), lost=sum(v and s == 'gone' for s, _, v in out),
                                 wrong=sum(s != 'gone' and (d > near or not v) for s, d, v in out), by_look=sum(s == 'look' for s, _, _ in out)))
    return rows


def told(rows):
    names, by = list(dict.fromkeys(r['engine'] for r in rows)), defaultdict(dict)
    total = lambda q, key: sum(r[key] for r in q)
    for stall in (0, 1):
        for name in names:
            q = [r for r in rows if r['stall'] == stall and r['engine'] == name]
            if q:
                n = total(q, 'frames')
                print('%-8s %-8s followed %d, frames %d: right %.1f %%, lost %.1f %%, wrong place %d frames, by its look %d' % (
                    'stalls' if stall else 'runs', name, len(q), n, 100 * total(q, 'right') / n, 100 * total(q, 'lost') / n, total(q, 'wrong'), total(q, 'by_look')))
    for r in rows:
        by[r['stall'], r['seed'], r['thing']][r['engine']] = r
    for stall in (0, 1):
        for name in names[:-1]:
            places = defaultdict(lambda: np.zeros(2))
            for (s, seed, _), v in by.items():
                if s == stall and name in v and names[-1] in v:
                    places[seed] += v[names[-1]]['right'] - v[name]['right'], v[name]['frames']
            if places:
                m = np.array(list(places.values()))
                d = m[np.random.default_rng(0).integers(0, len(m), (10000, len(m)))].sum(1)
                print('%-8s %s minus %s: %+.2f points, 95 %% interval %+.2f to %+.2f over %d scenes' % (
                    'stalls' if stall else 'runs', names[-1], name, 100 * m[:, 0].sum() / m[:, 1].sum(), *np.percentile(100 * d[:, 0] / d[:, 1], (2.5, 97.5)), len(m)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pictures', required=True, help='folder with public pictures')
    p.add_argument('--seeds', default='7100-7131')
    p.add_argument('--engine', action='append', required=True, help='NAME=FILE, the last one is compared with the others')
    p.add_argument('--weights', default=str(ROOT / 'one_vision_weights'))
    p.add_argument('--output-dir', required=True, help='a new folder')
    p.add_argument('--marks', help='folder of an earlier run: use the marks kept there and make only those that are missing')
    p.add_argument('--jobs', type=int, default=4)
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True)
    files = sorted(str(f) for f in Path(a.pictures).rglob('*.jpg'))
    first, last = map(int, a.seeds.split('-'))
    engines = [e.split('=', 1) for e in a.engine]
    kept = Path(a.marks) if a.marks else out
    wanted = [(s, k) for s in range(first, last + 1) for k in (0, 1)]
    # A process for each scene: the nets keep memory.  One that is killed ends the run with an error.
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context('spawn'), max_tasks_per_child=1) as pool:
        list(pool.map(marks, [(*w, files, a.weights, str(kept)) for w in wanted if not (kept / ('%d_%d.pkl' % w)).exists()]))
        rows = [r for q in pool.map(judged, [(str(kept / ('%d_%d.pkl' % w)), engines, files) for w in wanted]) for r in q]
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    rows.sort(key=lambda r: (r['stall'], r['seed'], r['thing']))
    (out / 'stalls.json').write_text(json.dumps(dict(command=sys.argv[1:], pictures=len(files), seeds=a.seeds, engines={n: sha(f) for n, f in engines},
                                                     weights={n: sha(Path(a.weights) / n) for n in ('watch.pt',)}, rows=rows), indent=1) + '\n')
    told(rows)


if __name__ == '__main__':
    main()
