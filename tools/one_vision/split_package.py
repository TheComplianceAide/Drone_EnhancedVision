"""Divides the numbers of a packed net into pieces that GitHub takes (under 100 MB each).  Run after packing the naming net.

    python tools/one_vision/split_package.py one_vision_weights/one_vision_names.mlpackage
"""
import sys
from pathlib import Path

PIECE = 95 * 1024 * 1024

package = Path(sys.argv[1])
data = (package / 'Data' / 'com.apple.CoreML' / 'weights' / 'weight.bin').read_bytes()
folder = package.with_suffix('.pieces')
folder.mkdir(exist_ok=True)
for old in folder.glob('weight.bin.*'):
    old.unlink()
for n, at in enumerate(range(0, len(data), PIECE)):
    (folder / ('weight.bin.%d' % n)).write_bytes(data[at:at + PIECE])
print(folder, [p.stat().st_size for p in sorted(folder.iterdir())])
