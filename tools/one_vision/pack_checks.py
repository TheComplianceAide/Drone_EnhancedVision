"""What the finder and the naming net answer to the test picture.  Run after packing either of them.

On the graphics chip: there they agree with the nets they were made from (0.004
at most, 26 December 2026).  On the plain processor the finder answers with no
numbers at all.

    python tools/one_vision/pack_checks.py
"""
import sys
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HOME))
import coremltools as ct                        # noqa: E402
import one_vision_names as names                # noqa: E402
import one_vision_things as things              # noqa: E402
from one_vision_run import CHECKS, trial        # noqa: E402

folder, out = HOME / 'one_vision_weights', {}
for word, part, answer in (('names', names, 'look'), ('things', things, 'sure')):
    net = ct.models.MLModel(str(folder / part.PACKAGE), compute_units=ct.ComputeUnit.CPU_AND_GPU)
    v = np.asarray(net.predict({'picture': trial(part.SIDE)})[answer], np.float32)[0]
    out[word] = v / np.linalg.norm(v) if word == 'names' else v.max(0)
if not all(np.isfinite(v).all() for v in out.values()):
    sys.exit('A net answered with something that is no number: nothing written')
np.savez(folder / CHECKS, **out)
print({k: (v.shape, float(np.abs(v).max())) for k, v in out.items()})
