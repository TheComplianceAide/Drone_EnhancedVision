"""Runs the nets on the Apple Neural Engine, the GPU or the processor.

Each net exists twice: as a Core ML model (``one_vision_coreml.py`` makes it)
and as PyTorch.  At the start both are given the same test input on every
processor there is.  A processor whose answer differs from the reference is
refused, and among the rest the fastest is taken; the Neural Engine is
preferred when it is nearly as fast, because it leaves the GPU to the picture.
What was measured, and why something was not used, can be read in ``report``.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import torch

from one_vision_coreml import parts

WEIGHTS = Path(__file__).resolve().parent / 'one_vision_weights'
NEARLY = 1.4                    # the Neural Engine may take this many times as long
SAME = 0.03                     # largest difference from the reference, share of the range
UNITS = {'neural engine': 'CPU_AND_NE', 'gpu (Core ML)': 'CPU_AND_GPU'}


class Net:
    """``net(*arrays or tensors)`` -> list of tensors on ``device``."""

    def __init__(self, name, device, folder=WEIGHTS, shapes=None, try_coreml=True, module=None):
        self.name, self.device, self.report, self.lock = name, torch.device(device), {}, threading.Lock()
        found = parts(folder, (name,))[name] if module is None else module
        self.module, example, self.inputs, self.outputs = found
        self.module = self.module.to(self.device)
        if shapes is not None:
            example = [torch.rand(s) for s in shapes]
        self.shapes = [tuple(x.shape) for x in example]
        self.model, self.kind = None, {'mps': 'gpu', 'cpu': 'processor'}.get(self.device.type, self.device.type)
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
                model = ct.models.MLModel(str(package), compute_units=getattr(ct.ComputeUnit, unit))
                ms, got = self._time(lambda *x: self._coreml(model, x), example)
            except Exception as exc:                    # said in the report; the others still count
                self.report[kind] = {'not used': f'{type(exc).__name__}: {exc}'[:300]}
                continue
            off = max(float((a - b).abs().max() / b.abs().max().clamp_min(1e-3)) for a, b in zip(got, truth))
            self.report[kind] = {'ms': ms, 'difference': round(off, 4)}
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
            if self.model is not None and [tuple(v.shape) for v in x] == self.shapes:
                return self._coreml(self.model, x)
            return self._torch(*[v.to(self.device) for v in x])
