"""Runs the nets on the Apple Neural Engine, the GPU or the processor.

Each net exists twice: as a Core ML model (``one_vision_coreml.py`` makes it)
and as PyTorch.  At the start both are given the same test input on every
processor there is.  A processor whose answer differs from the reference is
refused, and among the rest the fastest is taken; the Neural Engine is
preferred when it is nearly as fast, because it leaves the GPU to the picture.
What was measured, and why something was not used, can be read in ``report``.

The comparison is not a formality: wrong results of the Neural Engine have been
reported for some chips and some convolutions (Apple feedback FB25067476).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from one_vision_coreml import packed, parts
from one_vision_direct import Direct
from one_vision_air import SPREAD
from one_vision_zoom import make, make2

WEIGHTS = Path(__file__).resolve().parent / 'one_vision_weights'
NEARLY = 1.4                    # the Neural Engine may take this many times as long
SAME = 0.03                     # largest difference from the reference, share of the range
SAME_PICTURE = 0.01             # the same for the zoomed picture: two and a half grey levels
CACHE = Path.home() / 'Library' / 'Caches' / 'DroneVision' / 'one_vision'
# Raw memory between us and Core ML.  On an M4 Pro (2026-12-25) the answers were the same to the last digit
# and the movement net with its copies took 15 ms instead of 21.  ONE_VISION_SHARED_MEMORY=0 switches it off.
SHARE = os.environ.get('ONE_VISION_SHARED_MEMORY') != '0'
UNITS = {'neural engine': 'CPU_AND_NE', 'gpu (Core ML)': 'CPU_AND_GPU'}


def likely(example):
    """The test input: soft shapes with grain, as pictures have, in the range of
    ``example``.  The same every time."""
    rng, out = np.random.default_rng(11), []
    for x in example:
        b, c, h, w = x.shape
        base = torch.zeros(b, 1, h, w)
        for cells, k in ((5, 0.5), (17, 0.3), (61, 0.2)):
            n = torch.from_numpy(rng.random((b, 1, cells, cells + 2))).float()
            base += k * torch.nn.functional.interpolate(n, size=(h, w), mode='bilinear', align_corners=False)
        grain = torch.from_numpy(rng.normal(0, 0.02, x.shape)).float()
        out.append((base * 1.4 - 0.2 + grain).clamp(0, 1) * (x.max() - x.min()) + x.min())
    return out


def apart(name, got, truth, example, module=None):
    """How far off an answer is, by what the app makes of it, and how far it may
    be.  The zoom net answers with figures before a softmax, of which only the
    picture made with them counts.  The haze net answers with corrections: its
    maps go through a curve (at its steepest here), its numbers are measured by
    how much such a number usually has to be corrected.  In the movement net
    every channel counts against its own range."""
    if not all(torch.isfinite(v).all() for v in got):
        return float('inf'), SAME
    if name.startswith('zoom2'):
        stack, many = (v.float().cpu() for v in example[:2])
        made = [make2(stack.clamp(0, 1), *(v.float().cpu() for v in x), module.filters.detach().float().cpu(), many)[1] for x in (got, truth)]
        return float((made[0] - made[1]).abs().max()), SAME_PICTURE
    if name.startswith('zoom'):
        made = [make(example[0].float().cpu(), *(v.float().cpu() for v in x)) for x in (got, truth)]
        return float((made[0] - made[1]).abs().max()), SAME_PICTURE
    if name.startswith('air'):
        maps = (torch.sigmoid(got[0].float()) - torch.sigmoid(truth[0].float())).abs().max()
        numbers = ((got[1] - truth[1]).float().abs() / torch.tensor(SPREAD).view(1, -1, 1, 1)).max()
        return max(float(maps), float(numbers)), SAME
    return max(float(((a - b).abs().amax((0, 2, 3)) / b.abs().amax((0, 2, 3)).clamp_min(1e-3)).max()) for a, b in zip(got, truth)), SAME


def load(ct, package, unit):
    """The model, compiled once per version of the file and then kept.  It is never
    loaded from anywhere else: what the system makes of it for the Neural Engine
    is remembered by the place of the compiled model."""
    mark = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(package).rglob('*')) if p.is_file())).hexdigest()[:12]
    kept = CACHE / mark / (Path(package).stem + '.mlmodelc')
    units = getattr(ct.ComputeUnit, unit)
    if kept.exists():
        try:
            return ct.models.CompiledMLModel(str(kept), compute_units=units), kept
        except Exception as exc:                        # a damaged or outdated copy: made again below
            print('One Vision: kept model not usable (%s), compiling again' % exc, flush=True)
            shutil.rmtree(kept)
    kept.parent.mkdir(parents=True, exist_ok=True)
    ct.models.utils.compile_model(str(package), str(kept))
    return ct.models.CompiledMLModel(str(kept), compute_units=units), kept


class Held:
    """What was handed to Core ML, held until Core ML has let go of it.

    coremltools 9.0 gives Core ML the memory of a numpy array, and Core ML gives
    it back later, on a thread of its own, without Python's lock.  If that was the
    last hold, the array is taken apart there and Python can crash, seconds
    after the net was used (apple/coremltools #2827; mended after 9.0, #2829).
    So the last hold is always dropped here."""

    def __init__(self):
        self.feeds = []

    def add(self, feed):
        # Only read, never through Python, which would change the number.
        def free(at):
            return all(ctypes.c_ssize_t.from_address(a).value <= 1 for a in at)
        self.feeds = [(f, at) for f, at in self.feeds if not free(at)]
        self.feeds.append((feed, [id(v) for v in feed.values()]))
        return dict(feed)                           # coremltools writes into the one it gets


def joined(package):
    """The numbers of a large net are kept in pieces beside it, because GitHub takes no file over
    100 MB.  At the first start they are put together, to the last bit as they were."""
    package = Path(package)
    pieces = sorted(package.with_suffix('.pieces').glob('weight.bin.*'))
    whole = package / 'Data' / 'com.apple.CoreML' / 'weights' / 'weight.bin'
    if pieces and (not whole.exists() or whole.stat().st_size != sum(p.stat().st_size for p in pieces)):
        whole.parent.mkdir(parents=True, exist_ok=True)
        part = whole.with_name('weight.%d.part' % os.getpid())      # nobody finds half a file, also when two start at once
        try:
            with part.open('wb') as f:
                for p in pieces:
                    f.write(p.read_bytes())
            os.replace(part, whole)
        finally:
            part.unlink(missing_ok=True)


CHECKS = 'one_vision_checks.npz'


def trial(side):
    """A made-up picture, soft like a real one and the same on every computer: 1 x 3 x side x side."""
    x = np.random.default_rng(7).random((12, 12, 3)).astype(np.float32)
    return np.clip(cv2.resize(x, (side, side), interpolation=cv2.INTER_CUBIC), 0, 1).transpose(2, 0, 1)[None].astype(np.float16)


def agrees(folder, name, got, most):
    """The answer to ``trial`` against the one it gave when it was packed."""
    d = np.load(Path(folder) / CHECKS)[name]
    off = float(np.abs(np.asarray(got, np.float32) - d).max())
    if not off <= most:                                 # also for what is no number
        raise ValueError('its answer to the test picture is off by %.3g, %.3g allowed' % (off, most))
    return off


def absent(what, exc):
    if not isinstance(exc, (ImportError, FileNotFoundError)):
        print('One Vision: %s not used (%s: %s)' % (what, type(exc).__name__, exc), file=sys.stderr, flush=True)


class Quick:
    """A net of one fixed size in a thread of its own: numpy in, numpy out, and nobody waits while it runs."""

    def __init__(self, package, unit, inputs, outputs):
        import coremltools as ct
        joined(package)
        if not Path(package).exists():
            raise FileNotFoundError(str(package))
        self.held, self.names, self.outputs = Held(), list(inputs), list(outputs)
        self.model, compiled = load(ct, package, unit)
        self.direct = None
        if SHARE:
            try:
                direct = Direct(compiled, unit, inputs, outputs)
                x = [np.random.default_rng(0).random(s, np.float32).astype(np.float16) for s in inputs.values()]
                one, two = self._slow(x), self._fast(direct, x)
                if all(np.abs(a - b).max() < 0.01 * max(np.abs(a).max(), 1e-3) for a, b in zip(one, two)):
                    self.direct, self.model = direct, None
            except Exception as exc:                    # without PyObjC: slower, and Python stands still meanwhile
                print('One Vision: no shared memory for %s (%s)' % (Path(package).stem, exc), file=sys.stderr, flush=True)

    @staticmethod
    def _fast(direct, x):
        return [v.numpy() for v in direct.run([torch.from_numpy(v) for v in x], torch.device('cpu'))]

    def _slow(self, x):
        got = self.model.predict(self.held.add(dict(zip(self.names, x))))
        return [np.asarray(got[n], np.float32) for n in self.outputs]

    def __call__(self, *x):
        return self._slow(x) if self.direct is None else self._fast(self.direct, x)


def planned(ct, compiled, unit):
    """Share of the work Core ML means to do on each processor, by its own estimate."""
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(str(compiled), compute_units=getattr(ct.ComputeUnit, unit))
    out = {}
    for op in plan.model_structure.program.functions['main'].block.operations:
        where, cost = plan.get_compute_device_usage_for_mlprogram_operation(op), plan.get_estimated_cost_for_mlprogram_operation(op)
        if where is not None and cost is not None:
            name = type(where.preferred_compute_device).__name__.replace('ML', '').replace('ComputeDevice', '')
            out[name] = out.get(name, 0.0) + cost.weight
    return {k: round(v, 2) for k, v in out.items()}


class Net:
    """``net(*arrays or tensors)`` -> list of tensors on ``device``."""

    def __init__(self, name, device, folder=WEIGHTS, shapes=None, try_coreml=True, module=None):
        self.name, self.device, self.report, self.lock = name, torch.device(device), {}, threading.RLock()
        self.held = Held()
        found = parts(folder, (name,))[name] if module is None else module
        self.module, example, self.inputs, self.outputs = found
        self.module = self.module.to(self.device)
        example = likely(example if shapes is None else [torch.rand(s) for s in shapes])
        self.shapes = [tuple(x.shape) for x in example]
        self.plain = {'mps': 'gpu', 'cpu': 'processor'}.get(self.device.type, self.device.type)
        self.model, self.kind, self.used = None, self.plain, self.plain      # chosen; and what the last call ran on
        torch_ms, truth = self._time(self._torch, example)
        self.report[self.kind] = {'ms': torch_ms}
        package = Path(folder) / f'one_vision_{name}.mlpackage' if folder is not None else None
        if not try_coreml:
            return
        if package is None or not package.exists():
            self.report['Core ML'] = {'not used': 'no model file'}
            return
        try:
            import coremltools as ct
        except ImportError as exc:
            self.report['Core ML'] = {'not used': str(exc)}
            return
        best = (torch_ms, self.kind, None)
        for kind, unit in UNITS.items():
            try:
                model, compiled = load(ct, package, unit)
                ms, got = self._time(lambda *x: self._coreml(model, x), example)
                try:                                # the same without copies, if asked for, right and faster
                    if not SHARE:
                        raise RuntimeError('switched off')
                    there = Direct(compiled, unit, {n: v.shape for n, v in zip(self.inputs, packed(self.module, example))},
                                   {n: v.shape for n, v in zip(self.outputs, truth)})
                    quick, same = self._time(lambda *x: self._coreml(there, x), example)
                    other = max(float((a - b).abs().max() / b.abs().max().clamp_min(1e-3)) for a, b in zip(same, got))
                    self.report[kind + ', shared memory'] = {'ms': quick, 'difference': round(other, 5)}
                    if other < 0.002 and quick < 1.25 * ms:      # nobody has to wait for it: worth a little time
                        model, ms, got = there, quick, same
                except Exception as exc:            # without PyObjC, or not taken: through coremltools, slower
                    self.report[kind + ', shared memory'] = {'not used': f'{type(exc).__name__}: {exc}'[:200]}
            except Exception as exc:                    # said in the report; the others still count
                self.report[kind] = {'not used': f'{type(exc).__name__}: {exc}'[:300]}
                continue
            off, limit = apart(name, got, truth, example, self.module)
            self.report[kind] = {'ms': ms, 'difference': round(off, 4)}
            try:
                self.report[kind]['planned'] = planned(ct, compiled, unit)
            except Exception as exc:                    # only a read-out; older systems lack it
                self.report[kind]['planned'] = f'not known: {type(exc).__name__}'
            share = self.report[kind]['planned']
            there = {'neural engine': 'NeuralEngine', 'gpu (Core ML)': 'GPU'}[kind]
            if isinstance(share, dict) and share and share.get(there, 0.0) < 0.5 * sum(share.values()):
                # Core ML says nothing when it cannot: it runs the net on the processor.
                self.report[kind]['not used'] = 'Core ML would run it on the processor'
                continue
            if not off <= limit:
                self.report[kind]['not used'] = 'its answer differs'
                continue
            if ms < best[0] or (kind == 'neural engine' and ms < NEARLY * torch_ms):
                best = (ms / (NEARLY if kind == 'neural engine' else 1.0), kind, model)
        _, self.kind, self.model = best

    def _time(self, run, example):
        example = [x.to(self.device) for x in example]
        out = run(*example)
        took = []
        for _ in range(5):
            t = time.perf_counter()
            out = run(*example)
            if self.device.type == 'mps':
                torch.mps.synchronize()
            took.append(1000.0 * (time.perf_counter() - t))
        return round(float(np.median(took)), 2), [o.float().cpu() for o in out]

    @torch.inference_mode()
    def _torch(self, *x):
        return list(self.module(*x))

    @torch.inference_mode()
    def _coreml(self, model, x):
        if isinstance(model, Direct):
            got = model.run(packed(self.module, x), self.device)
            if not math.isfinite(sum(v.sum() for v in got).item()):
                raise ValueError('it gave invalid numbers')
            return got
        feed = {n: v.detach().float().cpu().numpy() for n, v in zip(self.inputs, packed(self.module, x))}
        got = model.predict(self.held.add(feed))
        got = [np.asarray(got[n], np.float32) for n in self.outputs]
        if not all(np.isfinite(v.sum()) for v in got):
            raise ValueError('it gave invalid numbers')
        return [torch.from_numpy(v).to(self.device) for v in got]

    def beside(self, *x):
        """In another size and in PyTorch, without waiting for the answer; what
        the net is said to run on stays what it was."""
        with self.lock:
            return self._torch(*[v.to(self.device) for v in x])

    def __call__(self, *x):
        """Any size; Core ML has one fixed size, other sizes go to PyTorch."""
        with self.lock:
            fits = self.model is not None and [tuple(v.shape) for v in x] == self.shapes
            self.used = self.kind if fits else self.plain
            if fits:
                try:
                    return self._coreml(self.model, x)
                except Exception as exc:
                    self._stopped(exc)
            return self._torch(*[v.to(self.device) for v in x])

    def _stopped(self, exc):
        """Said here, in the receipt and under More; PyTorch goes on."""
        why = f'{type(exc).__name__}: {exc}'[:200]
        print('One Vision: %s net stopped on the %s (%s), goes on on the %s' % (self.name, self.kind, why, self.plain), file=sys.stderr, flush=True)
        self.report.setdefault(self.kind, {})['not used'] = 'stopped while running: ' + why
        self.model, self.kind, self.used = None, self.plain, self.plain

    def quick(self, shape):
        """Whether it takes its input as it is packed, for a first input of this shape."""
        return isinstance(self.model, Direct) and tuple(shape) == self.shapes[0]

    @torch.inference_mode()
    def given(self, *seen, numbers=1, half=False, meanwhile=None):
        """For the packed input: the first ``numbers`` answers as numbers of the processor, the others on ``device``.
        ``None`` if it stopped; then it has to be asked the long way."""
        with self.lock:
            try:
                got = self.model.run(seen, self.device, self.outputs[:numbers], half, meanwhile)
                if not all(np.isfinite(v.sum()) for v in got[:numbers]):        # of the others the caller has to say it
                    raise ValueError('it gave invalid numbers')
                self.used = self.kind
                return got
            except Exception as exc:
                self._stopped(exc)
                return None
