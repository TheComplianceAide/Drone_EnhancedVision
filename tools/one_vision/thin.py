"""Keep every other scene of a set, so that more kinds of sets fit on one disk.  python thin.py <0 or 1> <folder> ..."""
import os
import sys
from pathlib import Path

import numpy as np


def thin(folder, first, step=2):
    """Rows ``first``, ``first + step``, ... of every array.  All arrays of a set have one row for each scene."""
    files = sorted(Path(folder).glob('*.npy'))
    long = {f.name: len(np.load(f, mmap_mode='r')) for f in files}
    if not files or len(set(long.values())) != 1:
        raise SystemExit(f'{folder}: not a set, or its arrays do not belong together: {long}')
    for f in files:
        a = np.load(f, mmap_mode='r')
        kept = np.lib.format.open_memmap(f.with_suffix('.part'), 'w+', a.dtype, (len(range(first, len(a), step)), *a.shape[1:]))
        for k, at in enumerate(range(first, len(a), step)):
            kept[k] = a[at]
        kept.flush()
        del kept, a
        os.replace(f.with_suffix('.part'), f)
    print(f'{folder}: {long[files[0].name]} scenes, {len(np.load(files[0], mmap_mode="r"))} kept')


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in ('0', '1'):
        raise SystemExit(__doc__)
    for d in sys.argv[2:]:
        thin(d, int(sys.argv[1]))
