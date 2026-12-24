"""Checks of the repository's own CPU self-test with grid_sample refusing what
PyTorch 2.10.0's Apple GPU backend refuses.  usage: ROOT OUT.json GROUP"""
import json, sys, time; from pathlib import Path
root = Path(sys.argv[1]); sys.path[:0] = [str(root), str(root / 'tests')]
import torch, torch.nn.functional as F
import test_fable_view as T, fable_view_selftest as K, fable_view_gpu as G
F.grid_sample = T.apple_gpu_before_2_11
assert not G.native_bicubic('cpu')
report, t = K.Report(), time.monotonic()
if sys.argv[3] == 'night':
    world = K.make_world()
    K.check_night(report, world, 'cpu', 'hover', 9.0); K.check_night(report, world, 'cpu', 'pan', 8.0)
    K.check_no_ghost(report, world, 'cpu')
else:
    fine = K.zoom_world()
    K.check_zoom(report, fine, 'cpu', 'hover', 2.0); K.check_zoom(report, fine, 'cpu', 'pan', 1.5)
    K.check_zoom_native(report, fine, 'cpu')
    K.check_motion(report, K.make_world(), 'cpu', 'pan')
print('PASS' if report.ok else 'FAIL', len(report.rows), 'checks', round(time.monotonic() - t), 's')
Path(sys.argv[2]).write_text(json.dumps({'torch': torch.__version__, 'device': 'cpu', 'native_bicubic': False,
    'grid_sample': 'refuses border padding and bicubic mode, as PyTorch 2.10.0 MPS', 'passed': report.ok, 'checks': report.rows}, indent=2, default=str) + '\n')
sys.exit(0 if report.ok else 1)
