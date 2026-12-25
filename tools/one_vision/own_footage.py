"""Look through one's own drone footage where it lies, and take training pictures from it.

The footage stays on its drive: every video is opened there, read only at the
moments that are looked at, never copied and never changed.  What is kept
locally are single pictures, at most ``--limit-gb`` of them together, and a
list of what was found.

    python tools/one_vision/own_footage.py --footage "/Volumes/<share>/<folder>" --out ~/OneVisionTraining --look
    python tools/one_vision/own_footage.py --footage "/Volumes/<share>/<folder>" --out ~/OneVisionTraining

``--look`` only lists the videos and makes one overview picture.  Without it
the pictures are taken as well, together with the lists that ``make_clips.py``
and ``make_zoom.py`` read:

    pics_train.txt   clear daylight pictures to learn from
    pics_held.txt    the same from other flying days, never learned from
    pics_dark.txt    taken in the dark (``make_clips.py --dark``)
    pics_flat.txt    10-bit or HDR recordings: their flat colours look like haze

Nothing here tells haze from clear air: before the haze net learns from these
pictures the hazy ones have to be taken out.  The footage is private and this
repository is public: an ``--out`` inside the repository is refused.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIDEOS = {'.mp4', '.mov', '.mkv', '.avi', '.mts', '.m4v'}       # not .LRF: DJI's small copies of the same videos
WIDE = 1920


def videos(folder):
    found = sorted(p for p in folder.rglob('*') if p.suffix.lower() in VIDEOS and not p.name.startswith('._') and p.is_file())
    return found


def probe(path):
    """What the file says about itself; ``why`` if it cannot be read."""
    row = {'file': str(path), 'bytes': path.stat().st_size}
    try:
        r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                            'stream=width,height,avg_frame_rate,codec_name,pix_fmt,color_transfer:format=duration:format_tags=creation_time',
                            '-of', 'json', str(path)], capture_output=True, text=True, timeout=180)
        told = json.loads(r.stdout or '{}')
        s, f = (told.get('streams') or [None])[0], told.get('format', {})
        if s is None or 'duration' not in f:
            return dict(row, why=(r.stderr.strip().split(': ')[-1][:200] or 'no video in it'))
        top, under = (float(v) for v in s.get('avg_frame_rate', '0/1').split('/'))
        when = f.get('tags', {}).get('creation_time', '')
        return dict(row, width=s['width'], height=s['height'], fps=round(top / max(under, 1.0), 3), codec=s.get('codec_name'),
                    pixels=s.get('pix_fmt', ''), seconds=float(f['duration']), taken=when,
                    flat='10' in s.get('pix_fmt', '') or s.get('color_transfer') in ('arib-std-b67', 'smpte2084'))
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return dict(row, why=repr(error)[:200])


def day(row):
    """The flying day: pictures of one day are either all learned from or none."""
    named = re.search(r'(20\d{6})', Path(row['file']).name)
    return named.group(1) if named else row['taken'][:10] or str(Path(row['file']).parent)


def hold_back(days, share, book):
    """The flying days that are never learned from.  Once chosen they stay."""
    if book.exists():
        return set(json.loads(book.read_text()))
    by_lot = sorted(days, key=lambda d: hashlib.sha256(d.encode()).hexdigest())
    held = by_lot[:max(round(share * len(days)), 1)] if len(days) > 1 else []
    book.write_text(json.dumps(held))
    return set(held)


def picture(path, second):
    """One picture at that time.  Only this part of the file is read."""
    r = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{second:.3f}', '-i', str(path), '-frames:v', '1',
                        '-vf', f'scale=min({WIDE}\\,iw):-2:flags=area', '-f', 'image2pipe', '-c:v', 'png', '-'], capture_output=True, timeout=300)
    x = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
    return x, r.stderr.decode(errors='replace').strip()[-200:]


def measures(x):
    grey = cv2.cvtColor(cv2.resize(x, (960, round(960 * x.shape[0] / x.shape[1])), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return {'light': float(np.median(grey)), 'spread': float(grey.std()), 'sharp': float(cv2.Laplacian(grey, cv2.CV_32F).std())}


def used(folder):
    return sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())


def overview(rows, path, most=60):
    """One small picture per video, evenly over all of them."""
    some = [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, min(most, len(rows))).round().astype(int))]
    tiles, failed = [], []
    for r in some:
        x, why = picture(r['file'], 0.4 * r['seconds'])
        if x is None:
            failed.append(f"{r['file']}: {why}")
            x = np.zeros((180, 320, 3), np.uint8)
        x = cv2.resize(x, (320, 180), interpolation=cv2.INTER_AREA)
        cv2.putText(x, f"{Path(r['file']).name[:30]} {r['width']}x{r['height']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(x)
    tiles += [np.zeros((180, 320, 3), np.uint8)] * (-len(tiles) % 6)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return failed


def take(rows, out, every, most, limit, held, jobs):
    """Pictures from all videos in turn, so that a full disk allowance still holds some of each."""
    (out / 'pictures').mkdir(exist_ok=True)
    book = out / 'pictures.jsonl'
    known = {}
    if book.exists():
        for line in book.read_text().splitlines():
            r = json.loads(line)
            known[r['name']] = r
    plan = []
    for r in rows:
        n = int(min(max(r['seconds'] // every, 1), most))
        short = hashlib.sha256(r['file'].encode()).hexdigest()[:12]
        plan.append([(r, f'{short}_{k:03d}', (k + 0.5) * r['seconds'] / n) for k in range(n)])
    turns = [p[k] for k in range(most) for p in plan if k < len(p)]
    room, last, full = limit - used(out), {}, False

    def one(job):
        r, name, second = job
        if name in known:
            return name, known[name], None
        x, why = picture(r['file'], second)
        return name, {'name': name, 'file': r['file'], 'second': round(second, 3), 'held': day(r) in held, 'flat': r['flat'],
                      **({'why': why or 'no picture'} if x is None else measures(x))}, x

    with ThreadPoolExecutor(jobs) as pool, book.open('a') as notes:
        for k in range(0, len(turns), 4 * jobs):
            for name, note, x in pool.map(one, turns[k:k + 4 * jobs]):
                if name in known:
                    continue
                if x is not None:
                    small = cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
                    before = last.setdefault(note['file'], [])
                    if any(np.abs(small - b).mean() < 5.0 for b in before):
                        note['left'] = 'like another one of this video'
                    elif note['sharp'] < 3.0 or note['spread'] < 8.0:
                        note['left'] = 'blurred or empty'
                    else:
                        ok, data = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        if len(data) > room:
                            full = True
                            break
                        (out / 'pictures' / f'{name}.jpg').write_bytes(data.tobytes())
                        room -= len(data)
                        before.append(small)
                known[name] = note
                notes.write(json.dumps(note) + '\n')
            notes.flush()
            print(f'{min(k + 4 * jobs, len(turns))} of {len(turns)} moments looked at, {(limit - room) / 1e9:.2f} GB used', flush=True)
            if full:
                print('the disk allowance is used up: stopped', flush=True)
                break
    return list(known.values()), full


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--footage', required=True, help='folder on the drive; it is only read')
    p.add_argument('--out', required=True, help='local folder for the pictures and lists')
    p.add_argument('--look', action='store_true', help='only list the videos and make the overview')
    p.add_argument('--limit-gb', type=float, default=3.0, help='most the local folder may hold')
    p.add_argument('--leave-gb', type=float, default=20.0, help='stop if less than this is free on the local disk')
    p.add_argument('--every', type=float, default=10.0, help='seconds between two pictures of a video')
    p.add_argument('--most', type=int, default=40, help='most pictures of one video')
    p.add_argument('--held', type=float, default=0.15, help='share of the flying days that is never learned from')
    p.add_argument('--jobs', type=int, default=3)
    a = p.parse_args()
    footage, out = Path(a.footage).expanduser().resolve(), Path(a.out).expanduser().resolve()
    if not footage.is_dir():
        raise SystemExit(f'{footage} is not there: is the drive connected?')
    if out == footage or footage in out.parents:
        raise SystemExit('--out lies on the footage drive: it is only read')
    if out == ROOT or ROOT in out.parents:
        raise SystemExit('--out lies in the repository, which is public: choose a folder outside')
    for tool in ('ffmpeg', 'ffprobe'):
        if shutil.which(tool) is None:
            raise SystemExit(f'{tool} is not installed')
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    limit = int(1e9 * min(a.limit_gb, used(out) / 1e9 + free - a.leave_gb))
    if limit <= used(out):
        raise SystemExit(f'only {free:.0f} GB free here, {a.leave_gb:.0f} GB are to stay free: nothing taken')

    start, files = time.time(), videos(footage)
    if not files:
        raise SystemExit(f'no videos under {footage}')
    with ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(probe, files))
    bad, rows = [r for r in rows if 'why' in r], [r for r in rows if 'why' not in r and r['seconds'] > 0.5]
    if not rows:
        raise SystemExit(f'none of the {len(files)} videos can be read, the first: {bad[0]["why"]}')
    days = {day(r) for r in rows}
    held = hold_back(days, a.held, out / 'days_held_back.json')
    told = {'footage': str(footage), 'videos': len(files), 'cannot_be_read': bad, 'hours': round(sum(r['seconds'] for r in rows) / 3600, 2),
            'gigabytes_on_the_drive': round(sum(r['bytes'] for r in rows) / 1e9, 1), 'flying_days': len(days),
            'days_held_back': sorted(held), 'rows': rows}
    failed = overview(rows, out / 'overview.jpg')
    told['overview_failed'] = failed
    (out / 'footage.json').write_text(json.dumps(told, indent=1))
    sizes = {}
    for r in rows:
        key = f"{r['width']}x{r['height']} {r['codec']}{' 10-bit or HDR' if r['flat'] else ''}"
        sizes[key] = sizes.get(key, 0) + 1
    print(f"{len(files)} videos, {told['hours']} hours, {told['gigabytes_on_the_drive']} GB, {len(days)} flying days; cannot be read: {len(bad)}")
    print(', '.join(f'{n} x {k}' for k, n in sorted(sizes.items(), key=lambda v: -v[1])))
    for r in bad[:5]:
        print('CANNOT BE READ', Path(r['file']).name, r['why'])
    if not a.look:
        notes, full = take(rows, out, a.every, a.most, limit, held, a.jobs)
        kept = [n for n in notes if 'why' not in n and 'left' not in n]
        lists = {'dark': [n for n in kept if n['light'] < 45], 'flat': [n for n in kept if n['light'] >= 45 and n['flat']]}
        bright = [n for n in kept if n['light'] >= 45 and not n['flat']]
        lists.update(train=[n for n in bright if not n['held']], held=[n for n in bright if n['held']])
        for name, some in lists.items():
            (out / f'pics_{name}.txt').write_text(''.join(f"{out / 'pictures' / n['name']}.jpg\n" for n in some))
        lost = [n for n in notes if 'why' in n]
        print('pictures:', ', '.join(f'{len(v)} {k}' for k, v in lists.items()), f"; left out {sum('left' in n for n in notes)}, failed {len(lost)}")
        for n in lost[:5]:
            print('FAILED', Path(n['file']).name, n['second'], n['why'])
        if full:
            print('NOT ALL OF THE FOOTAGE IS IN IT: the disk allowance was used up first')
        if len(lost) > 0.02 * len(notes):
            raise SystemExit('too many pictures could not be read')
    print(f'{used(out) / 1e9:.2f} GB used in {out}, nothing written to the drive, {time.time() - start:.0f} s')


if __name__ == '__main__':
    main()
