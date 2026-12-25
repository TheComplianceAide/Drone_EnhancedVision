"""Fetch the training pictures again, by name, and bring them into the form the
makers read.

``pictures.txt`` names every picture and whether it is held back from training:
photos of Open Images V7 and single frames of YouTube-UGC clips.  Who took them
and under which licence is in
``analysis/one_vision_20261224/TRAINING_PICTURES.csv``.  They were chosen
because no haze, night or border shows in them.  Clips used for scoring are not
among them."""
import argparse
import hashlib
import multiprocessing as mp
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PHOTOS = 'https://open-images-dataset.s3.amazonaws.com/{}/{}.jpg'
CLIPS = 'https://storage.googleapis.com/ugc-dataset/original_videos_h264/{}_crf_10_ss_00_t_20.0.mp4'


def fetch(job):
    """Why the picture did not come, or None."""
    name, folder = job
    out = Path(folder) / name
    if out.exists():
        return None
    why = ''
    for _ in range(3):
        try:
            if name.startswith('photos/'):
                for part in ('train', 'validation', 'test'):
                    try:
                        with urllib.request.urlopen(PHOTOS.format(part, out.stem), timeout=60) as r:
                            data = r.read()
                        out.write_bytes(data)
                        return None
                    except urllib.error.HTTPError as e:
                        why = f'{part}: {e}'
                        if e.code not in (403, 404):
                            raise
            else:
                clip, second = out.stem.rsplit('_', 1)
                r = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-ss', str(int(second)), '-i', CLIPS.format(clip), '-frames:v', '1',
                                    str(out)], capture_output=True, text=True, timeout=300)
                if r.returncode == 0 and out.exists():
                    return None
                why = r.stderr[-200:].strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            why = repr(e)
    return f'{name}: {why}'


def ready(job):
    """The piece of it that is used, at 640 x 360, and how much of that is sky."""
    import cv2
    import clear_air_validation as V
    name, folder = job
    cv2.setNumThreads(1)
    x = cv2.imread(str(Path(folder) / name))
    if x is None:
        return None
    h, w = x.shape[:2]
    r = np.random.default_rng(int(hashlib.sha1(name.encode()).hexdigest()[:8], 16))
    ch = min(h, w * 9 // 16)
    cw = ch * 16 // 9
    y, left = int(r.integers(0, h - ch + 1)), (w - cw) // 2
    x = cv2.resize(x[y:y + ch, left:left + cw], (640, 360), interpolation=cv2.INTER_AREA)
    sky = cv2.resize(V.sky_of(x), (320, 180), interpolation=cv2.INTER_AREA)
    return x.transpose(2, 0, 1), (sky * 255).astype(np.uint8)[None]


def hill(seed):
    """How far away a made landscape is, for the haze."""
    import clear_air_validation as V
    r = V.hill_range(135, 240, seed)
    low, high = np.quantile(r[-17:], 0.5), np.quantile(r[:17], 0.5)
    return np.clip((r - low) / max(high - low, 1e-3), -0.3, 1.4).astype(np.float32)[None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--every', type=int, default=1, help='only every so many-th picture, for a trial')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--plain', action='store_true', help='only fetch: the clip makers read the pictures as they are')
    p.add_argument('--only', choices=('held', 'exam'), help='only fetch those held back, for scoring settings, or those of the final score')
    a = p.parse_args()
    out = Path(a.out).resolve()
    rows = [line.split() for line in (Path(__file__).parent / 'pictures.txt').read_text().splitlines()][::a.every]
    if a.only == 'exam':
        rows = [line.split() for line in (Path(__file__).parent / 'exam_pictures.txt').read_text().splitlines()]
    elif a.only:
        rows = [r for r in rows if r[0] == a.only]
    for k in ('photos', 'stills'):
        (out / k).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(24) as pool:
        missing = [x for x in pool.map(fetch, ((name, str(out)) for _, name in rows)) if x]
    print(len(rows), 'pictures,', len(missing), 'missing', missing[:5], flush=True)
    if len(missing) > 0.02 * len(rows):
        raise SystemExit('too many pictures are missing')
    gone = {m.split(':')[0] for m in missing}
    rows = [r for r in rows if r[1] not in gone]
    for use in ('train', 'held', 'exam'):
        (out / f'pics_{use}.txt').write_text('\n'.join(str(out / name) for u, name in rows if u == use))
    if a.plain or a.only:
        return
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        got = [(r, x) for r, x in zip(rows, pool.imap(ready, ((name, str(out)) for _, name in rows), 8)) if x is not None]
        hills = np.stack(pool.map(hill, range(10000, 10400)))
    if len(got) < len(rows):
        print(len(rows) - len(got), 'cannot be read', flush=True)
    np.save(out / 'pictures.npy', np.stack([x[0] for _, x in got]))
    np.save(out / 'skies.npy', np.stack([x[1] for _, x in got]))
    np.save(out / 'held.npy', np.array([r[0] == 'held' for r, _ in got]))
    np.save(out / 'hills.npy', hills)
    print(len(got), 'ready, held back', sum(r[0] == 'held' for r, _ in got), flush=True)


if __name__ == '__main__':
    main()
