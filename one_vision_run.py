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

import hashlib
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch

from one_vision_coreml import parts

WEIGHTS = Path(__file__).resolve().parent / 'one_vision_weights'
NEARLY = 1.4                    # the Neural Engine may take this many times as long
SAME = 0.03                     # largest difference from the reference, share of the range
CACHE = Path.home() / 'Library' / 'Caches' / 'DroneVision' / 'one_vision'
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


def load(ct, package, unit):
    """The model, compiled once per version of the file and then kept."""
    mark = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(package).rglob('*')) if p.is_file())).hexdigest()[:12]
    kept = CACHE / mark / (Path(package).stem + '.mlmodelc')
    units = getattr(ct.ComputeUnit, unit)
    if kept.exists():
        try:
            return ct.models.CompiledMLModel(str(kept), compute_units=units), kept
        except Exception as exc:                        # a damaged or outdated copy: made again below
            print('One Vision: kept model not usable (%s), compiling again' % exc, flush=True)
            shutil.rmtree(kept)
    model = ct.models.MLModel(str(package), compute_units=units)
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(model.get_compiled_model_path(), kept, dirs_exist_ok=True)
    return model, kept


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
        self.name, self.device, self.report, self.lock = name, torch.device(device), {}, threading.Lock()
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
            except Exception as exc:                    # said in the report; the others still count
                self.report[kind] = {'not used': f'{type(exc).__name__}: {exc}'[:300]}
                continue
            off = max(float((a - b).abs().max() / b.abs().max().clamp_min(1e-3)) for a, b in zip(got, truth))
            self.report[kind] = {'ms': ms, 'difference': round(off, 4)}
            try:
                self.report[kind]['planned'] = planned(ct, compiled, unit)
            except Exception as exc:                    # only a read-out; older systems lack it
                self.report[kind]['planned'] = f'not known: {type(exc).__name__}'
            if off > SAME:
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

    def _coreml(self, model, x):
        feed = {n: v.detach().float().cpu().numpy() for n, v in zip(self.inputs, x)}
        got = model.predict(feed)
        return [torch.from_numpy(np.array(got[n], np.float32)).to(self.device) for n in self.outputs]

    def __call__(self, *x):
        """Any size; Core ML has one fixed size, other sizes go to PyTorch."""
        with self.lock:
            fits = self.model is not None and [tuple(v.shape) for v in x] == self.shapes
            self.used = self.kind if fits else self.plain
            if fits:
                return self._coreml(self.model, x)
            return self._torch(*[v.to(self.device) for v in x])
