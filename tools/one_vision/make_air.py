"""Hazy pictures with their truth and with what Clear Air measures on them.

The haze net corrects Clear Air's measurement instead of starting from nothing,
so it has to be trained on that measurement, mistakes included.  Measuring takes
longer than a training step, so it is done once, here."""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
SHAPES = {'seen': ((270, 480, 3), np.uint8), 'clear': ((136, 240, 3), np.uint8), 'veil': ((136, 240), np.uint8),
          'sky': ((136, 240), np.uint8), 'value': ((5,), np.float32), 'guess': ((2, 68, 120), np.uint8),
          'guessed': ((5,), np.float32)}


def clean(count):
    """Which of the pictures have no haze of their own."""
    import torch
    here = Path(__file__).resolve().parent
    names = [line.split()[1] for line in (here / 'pictures.txt').read_text().splitlines()]
    if len(names) != count:
        raise SystemExit(f'{count} pictures for {len(names)} names: which are the hazy ones is not known')
    hazy = set((here / 'hazy_pictures.txt').read_text().split())
    return torch.tensor([n not in hazy for n in names])


def job(a):
    import cv2
    import torch
    import torch.nn.functional as F
    from one_vision_air import cells, encode
    from one_vision_engine import measured
    from clear_air_atmosphere import _Cells
    from train_air import Maker
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    data, out, first, count, seed, held = a
    pictures, skies, hills, kept = (torch.from_numpy(np.load(Path(data) / f'{k}.npy', mmap_mode='c')) for k in ('pictures', 'skies', 'hills', 'held'))
    maker = Maker(pictures, skies, hills, torch.nonzero((kept if held else ~kept) & clean(len(pictures)))[:, 0], seed)
    files = {k: np.load(Path(out) / f'{k}.npy', mmap_mode='r+') for k in SHAPES}
    code = lambda x: (x.clamp(0, 1) * 255 + 0.5).byte().numpy()
    seen, clear, veil, value, sky = maker.batch(count)
    files['seen'][first:first + count] = code(seen.permute(0, 2, 3, 1))
    files['clear'][first:first + count] = code(encode(cells(clear)).permute(0, 2, 3, 1))
    files['veil'][first:first + count] = code(cells(veil))[:, 0]
    files['sky'][first:first + count] = code(cells(sky))[:, 0]
    files['value'][first:first + count] = value[:, :, 0, 0].numpy()
    for i in range(first, first + count):
        maps, numbers = measured(_Cells(np.ascontiguousarray(files['seen'][i])))
        files['guess'][i], files['guessed'][i] = np.clip(maps * 255 + 0.5, 0, 255).astype(np.uint8), numbers
    return first


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--count', type=int, default=8192)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--held', action='store_true')
    p.add_argument('--jobs', type=int, default=4)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True)
    for k, (shape, kind) in SHAPES.items():
        np.lib.format.open_memmap(out / f'{k}.npy', 'w+', kind, (a.count, *shape))
    n, start = 16, time.time()
    todo = [(a.data, a.out, i, min(n, a.count - i), a.first + i, a.held) for i in range(0, a.count, n)]
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for k, _ in enumerate(pool.imap_unordered(job, todo)):
            if k % 32 == 31:
                print((k + 1) * n, round(time.time() - start), 's', flush=True)
    print('done', a.count, round(time.time() - start), 's')


if __name__ == '__main__':
    main()
