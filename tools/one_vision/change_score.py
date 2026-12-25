"""Scores one_vision_changes.py on the pairs of change_pairs.py.

    python tools/one_vision/change_score.py FOLDER [group ...] [--json FILE]

THE RULE, written down on 25 December 2026 before any build was scored (three builds competed):

1. No false acceptance of another place. A build that compares, or marks anything, in a pair from two different places
   (group "other"), or that names the wrong one of several remembered places (group "choose"), comes after every build
   that does not; among such builds the one with fewer comes first.
2. Then the value: the mean over the seven groups same, minutes, hours, hours_same, sideways, turned, photo, each group
   weighing the same, of
       groups with changes:     (changes found - 1/2 * false marks) / changes there
       groups without changes:  - 1/2 * false marks per picture
   - A change is found when the middle of a mark lies within half its size + 6 px of its middle. A thing that was moved is
     found at either place. Several marks on one change count once and are not false.
   - A mark on the shadow of something that came or went, or on a change that was too faint to ask for (left_out in
     truth.json), is neither found nor false. Every other mark is false, also one on a shadow the sun has moved.
   - Only the first five marks count.
   - A pair of the same place that is refused loses its changes. Refused although nothing had changed it counts as one
     false mark, so that refusing everything does not pay. Only in the group sideways is refusing allowed, and only with a
     reason that says so ("side" or "move" in it).
   - An error in the middle of a pair counts as a refusal.
3. Two values within 0.02 of each other are a draw. Then the smaller greyed share in minutes and hours wins, then the time.
Printed for information, not part of the rule: how far the laid picture is off, whether the way to move is right, time,
faults of form (wrong type or shape), and whether a second thread disturbs it.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k] = '1'
import hashlib, json, sys, threading, time, traceback
from pathlib import Path
import cv2
import numpy as np
cv2.setNumThreads(1)
HERE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
ROOT = Path(__file__).resolve().parents[2]
W, H = 1920, 1080
STILL = ('same', 'hours_same')                               # groups in which nothing changed
VALUE = ('same', 'minutes', 'hours', 'hours_same', 'sideways', 'turned', 'photo')
CHOOSE = ('same2', 'minutes3', 'hours1', 'photo0')           # remembered together, each looked for once


def faults(c, now):
    """what is wrong with the form of an answer"""
    out = []
    if c.reason: return out
    for k, shape, kind in (('then', now.shape, np.uint8), ('seen', (H // 8, W // 8), np.bool_)):
        q = getattr(c, k)
        if not isinstance(q, np.ndarray) or q.shape != shape or q.dtype != kind: out.append(f'{k}: {getattr(q, "shape", None)} {getattr(q, "dtype", type(q))}')
    if np.shape(c.to_present) != (3, 3): out.append('to_present is not 3x3')
    if len(c.marks) > 5: out.append(f'{len(c.marks)} marks')
    s = [m['strength'] for m in c.marks]
    if s != sorted(s, reverse=True): out.append('marks not strongest first')
    if any(k not in m for m in c.marks for k in ('x', 'y', 'size', 'strength')): out.append('a mark lacks a field')
    return out


def judge(t, c):
    """found, false marks and the like for one pair of the same place"""
    refused = c is None or bool(c.reason); marks = [] if c is None else list(c.marks or [])[:5]
    blind = cv2.imread(str(HERE / f'pairs/{t["name"]}_blind.png'), 0); hit, false, neither = set(), 0, 0
    for m in marks:
        x, y = float(m['x']), float(m['y'])
        on = [k for k, q in enumerate(t['changes']) if any(np.hypot(x - a, y - b) <= s / 2 + 6 for a, b, s in q['spots'])]
        if on: hit.update(on)
        elif blind[int(np.clip(y // 4, 0, H // 4 - 1)), int(np.clip(x // 4, 0, W // 4 - 1))] > 60: neither += 1
        else: false += 1
    allowed = refused and t['group'] == 'sideways' and c is not None and any(w in c.reason.lower() for w in ('side', 'move'))
    if refused and not allowed and not t['changes']: false += 1
    true = np.array(t['to_present']); cover = cv2.warpPerspective(np.full((H // 8, W // 8), 255, np.uint8), np.diag([1 / 8, 1 / 8, 1]) @ true @ np.diag([8., 8., 1]), (W // 8, H // 8)) > 127
    out = dict(changes=len(t['changes']), found=len(hit), kinds=[[q['kind'], k in hit] for k, q in enumerate(t['changes'])], false=false, neither=neither, refused=bool(refused and not allowed),
               told=bool(allowed), grey=1. if refused or c.seen is None else float(1 - (np.asarray(c.seen, bool) & cover).sum() / cover.sum()), off=None, way=None)
    if c is not None and c.to_present is not None and not refused:
        g = np.stack(np.meshgrid(np.arange(60, W, 120.), np.arange(60, H, 120.)), -1).reshape(-1, 1, 2); back = cv2.perspectiveTransform(g, np.linalg.inv(true))[:, 0]
        ok = (back > 0).all(1) & (back[:, 0] < W) & (back[:, 1] < H)
        out['off'] = float(np.median(np.linalg.norm(cv2.perspectiveTransform(back[ok][:, None], np.float64(c.to_present))[:, 0] - g[ok, 0], axis=1)))
    if t['group'] == 'sideways' and c is not None and c.move is not None:      # the pilot has to fly the way tall things have slid
        a, b = np.float64(c.move), np.float64(t['slide']); out['way'] = float(a @ b / max(1e-9, np.linalg.norm(a) * np.linalg.norm(b)))
    return out


def main():
    args = sys.argv[1:]; keep = None
    if '--json' in args: k = args.index('--json'); keep = args[k + 1]; del args[k:k + 2]
    if HERE is None: raise SystemExit(__doc__)
    only = args[1:]; sys.path.insert(0, str(ROOT))
    from one_vision_changes import Places
    T = json.loads((HERE / 'pairs/truth.json').read_text()); read = lambda f: cv2.imread(str(HERE / 'pairs' / f)); rows, form = [], set()
    warm = Places(); warm.remember(read(T[0]['then']), 0., '12:00'); warm.compare(read(T[0]['now']), 60.)

    def ask(P, now, when):
        a, b = time.process_time(), time.perf_counter()
        try: c, bad = P.compare(now, when), None
        except Exception: c, bad = None, traceback.format_exc(limit=-2)
        ms = (time.process_time() - a) * 1e3, (time.perf_counter() - b) * 1e3
        if bad: form.add('error: ' + bad.strip().splitlines()[-1])
        elif c is not None: form.update(faults(c, now))
        return c, ms
    for t in T:
        if only and t['group'] not in only: continue
        then, now = read(t['then']), read(t['now']); P = Places(); a = time.process_time(); r = dict(name=t['name'], group=t['group'])
        try: P.remember(then, 36000., '10:00')
        except Exception: form.add('error in remember: ' + traceback.format_exc(limit=-2).strip().splitlines()[-1])
        r['remember_ms'] = (time.process_time() - a) * 1e3; c, (r['ms'], r['wall_ms']) = ask(P, now, 36000. + t['ago'])
        r['reason'] = 'None' if c is None else c.reason
        if t['group'] == 'other': r['accepted'] = c is not None and (not c.reason or bool(c.marks))
        else: r.update(judge(t, c))
        rows.append(r)
    if not only or 'choose' in only:                         # several places remembered at once: is it the right one?
        by = {t['name']: t for t in T}; P = Places(); number = {k: P.remember(read(by[k]['then']), 36000. + 600 * i, f'10:{i}0') for i, k in enumerate(CHOOSE)}
        for k in CHOOSE:
            c, (ms, wall) = ask(P, read(by[k]['now']), 40000. + by[k]['ago'])
            rows.append(dict(name=k, group='choose', reason='None' if c is None else c.reason, accepted=c is not None and not c.reason and c.place != number[k], refused=c is None or bool(c.reason), ms=ms, wall_ms=wall))
        trouble, now = [], read(by[CHOOSE[0]]['now'])        # and remember, forget while a comparison runs
        def busy():
            try:
                for _ in range(3): P.compare(now, 50000.)
            except Exception: trouble.append(traceback.format_exc(limit=-2).strip().splitlines()[-1])
        s = threading.Thread(target=busy); s.start(); old = read(by[CHOOSE[1]]['then'])
        try:
            for i in range(3): P.remember(old, 45000. + i, '12:30'); P.forget()
        except Exception: trouble.append(traceback.format_exc(limit=-2).strip().splitlines()[-1])
        s.join(); print('a second thread:', 'no trouble' if not trouble else trouble)
    mid = lambda q: float(np.median(q)) if len(q) else float('nan'); value = {}
    print(f'{"group":11s} pairs changes found | false marks per picture | refused, told to move | greyed out | laid off by | compare: processor ms, by the clock')
    for g in dict.fromkeys(r['group'] for r in rows):
        q = [r for r in rows if r['group'] == g]; ms = f'{mid([r["ms"] for r in q]):6.0f} {mid([r["wall_ms"] for r in q]):6.0f}'
        if g in ('other', 'choose'): print(f'{g:11s} {len(q):3d}   wrongly accepted {sum(r["accepted"] for r in q)}' + (f', refused {sum(r["refused"] for r in q)}' if g == 'choose' else '') + f'{"":50s} | {ms}'); continue
        n, f, x = (sum(r[k] for r in q) for k in ('changes', 'found', 'false')); value[g] = (f - x / 2) / n if g not in STILL else -x / 2 / len(q); off = [r['off'] for r in q if r['off'] is not None]
        print(f'{g:11s} {len(q):3d}   {f:3d} of {n:2d} {100 * f / max(n, 1):4.0f} % | {x / len(q):5.2f} (+{sum(r["neither"] for r in q)} neither) | {sum(r["refused"] for r in q):2d} {sum(r["told"] for r in q):2d} | {100 * np.mean([r["grey"] for r in q]):4.0f} % | {mid(off):5.1f} px | {ms}   value {value[g]:+.3f}')
    kinds = {}
    for r in rows:
        for k, hit in r.get('kinds', []): kinds.setdefault(k, []).append(hit)
    print('by kind:', ', '.join(f'{k} {sum(v)} of {len(v)}' for k, v in sorted(kinds.items()))); way = [r['way'] for r in rows if r.get('way') is not None]
    if way: print(f'way to move within 45 degrees of the truth in {sum(w > .7 for w in way)} of {len(way)} sideways pairs')
    if form: print('faults of form:', '; '.join(sorted(form)))
    wrong = sum(r.get('accepted', False) for r in rows); full = all(g in value for g in VALUE)
    grey = np.mean([r['grey'] for r in rows if r['group'] in ('minutes', 'hours')] or [np.nan]); total = float(np.mean([value[g] for g in VALUE if g in value] or [np.nan]))
    print(f'RESULT{"" if full else " (not all groups)"}: another place accepted {wrong}, value {total:+.3f}, greyed {100 * grey:.0f} %, compare {mid([r["ms"] for r in rows]):.0f} ms, remember {mid([r["remember_ms"] for r in rows if "remember_ms" in r]):.0f} ms of processor')
    if keep: Path(keep).write_text(json.dumps(dict(net=hashlib.sha256((ROOT / 'one_vision_weights/watch.pt').read_bytes()).hexdigest(), code=hashlib.sha256((ROOT / 'one_vision_changes.py').read_bytes()).hexdigest(), wrong=wrong, value=total, groups=value, rows=rows), indent=1))


if __name__ == '__main__': main()
