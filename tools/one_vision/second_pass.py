"""After landing: what moved in the recording on the aircraft's card.

    python tools/one_vision/second_pass.py --video /Volumes/<card>/DCIM/<file>.MP4 --out ~/OneVisionSecondLook/<new folder>

The recording is only read.  The new folder gets:

    review.mp4      every mover for a few seconds, the surest first: the whole
                    picture with a mark on the left, on the right the card's own
                    pixels around it, enlarged twice, nothing drawn in
    movers.json     the list: when, where, how large, how fast, how sure
    receipt.json    source and code by their hashes, settings, times, warnings

It is a recording, not the live view.  A mover that is not in the list was not
found; that does not mean that nothing moved there.  The list also holds things
that only seem to move, leaves and water above all.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import fable_view_gpu as G                                      # noqa: E402
import one_vision_ops as kernels                                # noqa: E402
from clear_air_ops import best_ops                              # noqa: E402
from fable_view_app import AMBER, BG, FG, SECONDARY, FileSource, Recorder, text      # noqa: E402
from one_vision_card import List, SecondLook                    # noqa: E402
from one_vision_run import WEIGHTS, Net                         # noqa: E402
from own_footage import probe                                   # noqa: E402

OFTEN = 15.0                    # looks a second
CLOSEST = 1.0 / 40.0            # seconds between two pictures that are used: 30 of 60 a second are enough
CODE = ('tools/one_vision/second_pass.py', 'one_vision_card.py', 'one_vision_looks.py', 'one_vision_tracks.py', 'one_vision_watch.py',
        'one_vision_align.py', 'one_vision_ops.py', 'one_vision_run.py', 'fable_view_registration.py')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 22), b''):
            h.update(part)
    return h.hexdigest()


def ffmpeg():
    return subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True).stdout.partition('\n')[0]


def pictures(path, start, seconds, warnings=None):
    """Decoded pictures with their own times, no two closer than ``CLOSEST``.  A time that
    runs back begins a new stretch; that is said and no picture is left out for it."""
    source, last = FileSource(path, realtime=False, start_pts=start), None
    try:
        while True:
            frame, stamp, fresh = source.poll(block=True)
            if not fresh:
                if not source.ended:
                    raise RuntimeError('the recording stopped delivering pictures before its end')
                return
            if seconds and stamp > (start or 0.0) + seconds:
                return
            if last is not None and stamp < last and warnings is not None:
                warnings.append('the time of the recording runs back at %s: what is there is looked at as a new stretch' % clock(stamp))
            if last is None or not 0.0 <= stamp - last < CLOSEST:
                last = stamp
                yield frame, stamp
    finally:
        source.close()


def clock(t):
    return '%02d:%04.1f' % (int(t) // 60, t % 60)


def sheet(frame, f, stamp, word, number, of, size=(1920, 1080)):
    """One picture of the review."""
    W, H = size
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:] = BG
    h, w = frame.shape[:2]
    x, y, wide = f.at(stamp)
    here = f.places[0][0] - 0.1 <= stamp <= f.places[-1][0] + 0.1
    side, top = 640, 150
    whole = cv2.resize(frame, (W - side - 24, round((W - side - 24) * h / w)), interpolation=cv2.INTER_AREA)
    k = whole.shape[1] / w
    if here:
        a = max(14, int(0.8 * wide * k) + 8)
        cv2.rectangle(whole, (int(x * k) - a, int(y * k) - a), (int(x * k) + a, int(y * k) + a), AMBER, 2, cv2.LINE_AA)
    canvas[top:top + whole.shape[0], :whole.shape[1]] = whole[:H - top]
    n = side // 2
    x0, y0 = int(np.clip(round(x) - n // 2, 0, max(w - n, 0))), int(np.clip(round(y) - n // 2, 0, max(h - n, 0)))
    part = frame[y0:y0 + n, x0:x0 + n]
    part = cv2.resize(part, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    canvas[top:top + part.shape[0], W - side:W - side + part.shape[1]] = part
    text(canvas, 'Mover %d of %d at %s' % (number, of, clock(stamp)), 20, 24, 40, FG, True)
    text(canvas, word, 20, 84, 30, SECONDARY, True)
    text(canvas, 'Recording from the card, not live', 20, H - 60, 26, SECONDARY)
    text(canvas, 'Untouched, 2x', W - side, top + side + 16, 26, SECONDARY)
    return canvas


def review(path, video, rows, warnings, seconds=3.0):
    """The movers one after the other.  One that cannot be shown is named and the next one follows."""
    recorder, shown = Recorder(path, (1920, 1080), 30.0), 0
    try:
        for i, (f, word) in enumerate(rows, 1):
            start = max(f.places[0][0] - 0.5, 0.0)
            try:
                for frame, stamp in pictures(video, start, min(seconds, f.places[-1][0] - start + 0.5)):
                    recorder.write(sheet(frame, f, stamp, word, i, len(rows)))
                    shown += 1
            except RuntimeError as exc:
                warnings.append('mover %d is not or not wholly in the review, the recording could not be read there: %s' % (i, exc))
    finally:
        recorder.close()
    return shown


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', required=True, help='recording from the card; it is only read')
    p.add_argument('--out', required=True, help='new folder, outside the repository')
    p.add_argument('--start', type=float, help='begin at this time of the recording, in seconds')
    p.add_argument('--seconds', type=float, help='look at this much of it')
    p.add_argument('--most', type=int, default=40, help='most movers in the review; the list holds all')
    p.add_argument('--bar', type=float, help='certainty at which a cue counts neither way')
    p.add_argument('--both-ways', action='store_true', help='also compare with what comes after each picture: twice the time, a little more found')
    p.add_argument('--device', choices=('auto', 'mps', 'cpu'), default='auto')
    p.add_argument('--require-mps', action='store_true')
    p.add_argument('--weights', default=str(WEIGHTS))
    p.add_argument('--no-review', action='store_true')
    a = p.parse_args(argv)
    video, out = Path(a.video).expanduser().resolve(), Path(a.out).expanduser().resolve()
    if not video.is_file():
        raise SystemExit(f'{video} is not there: is the card in?')
    if out == video.parent or video.parent in out.parents:
        raise SystemExit('--out lies beside the recording: that is only read')
    if out == ROOT or ROOT in out.parents:
        raise SystemExit('--out lies in the repository, which is public: choose a folder outside')
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty: choose a new folder')
    told = probe(video)
    if 'why' in told:
        raise SystemExit(f'the recording cannot be read: {told["why"]}')
    out.mkdir(parents=True, exist_ok=True)
    warnings = []
    if told['flat']:
        warnings.append('10-bit or HDR recording: its flat colours are not what the net learned from')
    if told['width'] < 2560:
        warnings.append('the recording is hardly larger than the live picture: little more can be found in it')

    begun, device = time.time(), G.select_device(a.device, a.require_mps)
    net = Net('watch', device, a.weights)
    second = SecondLook(net, best_ops(device)[0].split, kernels.best(device)[0], ahead=a.both_ways,
                        every=int(np.clip(round(min(told['fps'], 30.0) / OFTEN), 1, 8)))
    movers = List()
    if a.bar:
        movers.tracker.USUAL = a.bar
    first = last = None
    count, said, whole = 0, time.time(), a.seconds or told['seconds'] - (a.start or 0.0)

    def take(looks):
        for k in looks:
            movers.add(k)
    try:
        for frame, stamp in pictures(video, a.start, a.seconds, warnings):
            first, last, count = stamp if first is None else first, stamp, count + 1
            take(second.add(frame, stamp))
            if time.time() - said > 10:
                said = time.time()
                print('%s of %s looked at, %d movers, %.1f times as long as the recording' % (
                    clock(stamp - first), clock(whole), len(movers.found), (said - begun) / max(stamp - first, 0.1)), flush=True)
    except KeyboardInterrupt:       # what was looked at so far is still listed
        warnings.append('stopped by hand at %s of the recording: nothing after it was looked at' % clock(last or 0.0))
    if first is None:
        raise SystemExit('no picture could be read')
    take(second.end())
    looked = time.time() - begun

    listed = []
    h, w = second.shape
    for i, f in enumerate(movers.surest(), 1):
        listed.append(dict(number=i, began=round(f.began, 3), ended=round(f.ended, 3), sure=round(f.firm, 3), size=round(float(np.median([q[3] for q in f.places])), 1),
                           pixels_per_second=round(float(np.median([q[4] for q in f.places])), 1), places=[[round(v, 2) for v in q[:3]] for q in f.places]))
    word = lambda f: 'In sight %.0f s, %.0f pixels large' % (max(f.ended - f.began, 1.0), np.median([q[3] for q in f.places]))
    # The list first: whatever happens to the review, the looking was not for nothing.
    (out / 'movers.json').write_text(json.dumps(listed, indent=1))
    shown = 0
    if listed and not a.no_review:
        shown = review(out / 'review.mp4', video, [(f, word(f)) for f in movers.surest()[:a.most]], warnings)
    receipt = dict(what='second look at a recording from the card, not live', source=str(video), source_bytes=told['bytes'], source_sha256=sha(video),
                   source_told={k: told.get(k) for k in ('width', 'height', 'fps', 'codec', 'pixels', 'seconds', 'taken')},
                   looked_from=first, looked_to=last, pictures=count, looks=second.looks, tiles=second.tiles_run, camera_lost=second.unfollowed,
                   settings=dict(every=second.every, both_ways=second.ahead, bar=movers.tracker.USUAL), device=str(device), net_ran_on=net.used, net=net.report,
                   seconds_for_looking=round(looked, 1), seconds_in_all=round(time.time() - begun, 1), movers=len(listed),
                   review_pictures=shown, review_holds=min(len(listed), a.most), warnings=warnings, ffmpeg=ffmpeg(),
                   code={n: sha(ROOT / n) for n in CODE if (ROOT / n).exists()}, weights=sha(Path(a.weights) / 'watch.pt'), command=sys.argv,
                   means='Marks are things the movement net took for movers in the recording. Not in the list does not mean that nothing moved.')
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=1, default=str))
    print('%d movers in %s; looking took %.1f times as long as the recording' % (len(listed), clock(last - first), looked / max(last - first, 0.1)))
    for v in warnings:
        print('NOTE', v)
    return receipt


if __name__ == '__main__':
    main()
