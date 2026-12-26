"""Turn the nets into Core ML models for the Apple Neural Engine and GPU.

Runs on any machine; checking the result needs a Mac (``--check``).  Every
model has fixed sizes and half precision, and only operations the Neural
Engine has.  What a net is given is packed before (``pack``), in full
precision: eight times the difference of two frames loses its last digits when
the frames are cut to half precision first.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import one_vision_air as air
import one_vision_watch as watch
import one_vision_zoom as zoom

FRAME = (1088, 1920)            # the whole picture, filled up to a multiple of 32
SMALLER = (736, 1280)           # and as a 720p feed, or a slower computer, needs it
WINDOW = 320                    # the zoom window, in pixels of the live picture
NARROW = 224                    # and for close views up to 160 pixels wide: half the work, the same picture


class Watch(nn.Module):
    """The watch net with its inputs packed, and the cue as a certainty."""
    pack = staticmethod(watch.pack)

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, luma, chroma):
        return self.decide(self.pack(luma, chroma))

    def decide(self, x):
        cue, share = self.net(x)
        return torch.cat([torch.sigmoid(cue[:, :1]), cue[:, 1:]], 1), share


NAMES = ('air', 'watch', 'watch_720', 'dark', 'dark_720', 'zoom', 'zoom_224', 'zoom2', 'zoom2_224')


def parts(folder=None, names=NAMES):
    """name -> (module, example inputs, input names, output names).  A module
    with a ``pack`` is given in Core ML what ``pack`` makes of the inputs."""
    def load(net, name):
        path = None if folder is None else Path(folder) / f'{name}.pt'
        if path is not None:
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['net'])
        return net.eval()
    n = len(zoom.LAGS)

    def watching(h, w, name='watch'):
        net = watch.WatchNet().eval() if folder is None else watch.of(torch.load(Path(folder) / f'{name}.pt', map_location='cpu', weights_only=True)['net'])
        return (Watch(net), (torch.rand(1, len(watch.LAGS), h, w), torch.rand(1, 6, h // 2, w // 2) - 0.5),
                ('seen',), ('cues', 'shares'))

    def zooming(side):
        return (load(zoom.ZoomNet(), 'zoom'), (torch.rand(1, n, 2 * side, 2 * side), torch.rand(1, 4 * n, side, side)),
                ('seen',), ('shares', 'taps'))

    def zooming2(side):
        n, cells = len(zoom.LAGS2), side // zoom.CELL
        return (load(zoom.Zoom2Net(), 'zoom2'), (torch.rand(1, n + 1, 2 * side, 2 * side), zoom.OLDEST * torch.rand(1, 1, 2 * side, 2 * side),
                                                 2 * torch.rand(1, 4 * n, cells, cells) - 1), ('seen', 'phase'), ('shares', 'taps'))
    made = {
        'air': lambda: (load(air.AirNet(), 'air'), (torch.rand(1, 3, *air.INPUT), 2 * torch.rand(1, *air.GUESS) - 1), ('picture', 'guess'), ('maps', 'numbers')),
        'watch': lambda: watching(*FRAME),
        'watch_720': lambda: watching(*SMALLER),
        'dark': lambda: watching(*FRAME, 'dark'),
        'dark_720': lambda: watching(*SMALLER, 'dark'),
        'zoom': lambda: zooming(WINDOW),
        'zoom_224': lambda: zooming(NARROW),
        'zoom2': lambda: zooming2(WINDOW),
        'zoom2_224': lambda: zooming2(NARROW),
    }
    return {n: made[n]() for n in names}


class Builder:
    """The nets once more, written in Core ML's own operations.  Batch norms
    are folded into the convolutions before them."""

    def __init__(self):
        from coremltools.converters.mil import Builder as mb
        self.mb = mb

    def conv(self, x, layer, norm=None):
        w = layer.weight.detach().double()
        b = torch.zeros(len(w), dtype=torch.double) if layer.bias is None else layer.bias.detach().double()
        if norm is not None:
            scale = norm.weight.detach().double() / torch.sqrt(norm.running_var.double() + norm.eps)
            w = w * scale.view(-1, 1, 1, 1)
            b = b * scale + norm.bias.detach().double() - norm.running_mean.double() * scale
        p = layer.padding[0]
        return self.mb.conv(x=x, weight=w.float().numpy(), bias=b.float().numpy(), strides=list(layer.stride),
                            pad_type='custom', pad=[p, p, p, p])

    def run(self, x, module):
        """Any nesting of the pieces the nets are made of."""
        if isinstance(module, air.Block):
            y = self.run(x, module.a)
            return self.mb.relu(x=self.mb.add(x=x, y=self.conv(y, module.b[0], module.b[1])))
        if isinstance(module, zoom.Step):
            return self.mb.relu(x=self.mb.add(x=x, y=self.conv(self.mb.relu(x=self.conv(x, module.a)), module.b)))
        if isinstance(module, nn.Conv2d):
            return self.conv(x, module)
        if isinstance(module, nn.ReLU):
            return self.mb.relu(x=x)
        if not isinstance(module, nn.Sequential):
            raise TypeError(f'no Core ML form for {type(module).__name__}')
        steps, i = list(module), 0
        while i < len(steps):
            if isinstance(steps[i], nn.Conv2d) and i + 1 < len(steps) and isinstance(steps[i + 1], nn.BatchNorm2d):
                x, i = self.conv(x, steps[i], steps[i + 1]), i + 2
            else:
                x, i = self.run(x, steps[i]), i + 1
        return x

    def cat(self, *xs):
        return self.mb.concat(values=list(xs), axis=1)

    def twice(self, x, like=None, k=2):
        x = self.mb.upsample_bilinear(x=x, scale_factor_height=k, scale_factor_width=k, align_corners=False)
        if like is not None and x.shape[2:] != like.shape[2:]:
            x = self.mb.slice_by_size(x=x, begin=[0, 0, 0, 0], size=[1, x.shape[1], *like.shape[2:]])
        return x

    def channels(self, x, first, count):
        return self.mb.slice_by_size(x=x, begin=[0, first, 0, 0], size=[1, count, *x.shape[2:]])

    def scaled(self, x, k, plus=0.0):
        x = self.mb.mul(x=x, y=np.float32(k))
        return self.mb.add(x=x, y=np.float32(plus)) if plus else x

    def air(self, net, x, told):
        mb = self.mb
        two = dict(kernel_sizes=[2, 2], strides=[2, 2], pad_type='valid')
        dark = self.scaled(mb.max_pool(x=self.scaled(x, -1.0), **two), -1.0)
        x = self.scaled(self.cat(mb.avg_pool(x=x, **two), dark, mb.max_pool(x=x, **two)), 2.0, -1.0)
        x = self.cat(x, told)
        e0 = self.run(x, net.stem)
        e1 = self.run(e0, net.down1)
        e2 = self.run(e1, net.down2)
        e3 = self.run(e2, net.down3)
        whole = mb.reduce_mean(x=self.run(e3, net.whole), axes=[2, 3], keep_dims=True)
        y = mb.relu(x=mb.add(x=e3, y=self.run(whole, net.back)))
        y = self.run(self.cat(self.twice(y, e2), e2), net.up2)
        y = self.run(self.cat(self.twice(y, e1), e1), net.up1)
        y = self.run(self.cat(self.twice(y, e0), e0), net.up0)
        numbers = mb.mul(x=self.run(whole, net.globals), y=net.spread.numpy())
        return self.run(y, net.maps), numbers

    def watch(self, module, x):
        mb, net = self.mb, module.net

        def seen(net):
            e0 = self.run(x, net.stem)
            e1 = self.run(e0, net.down1)
            e2 = self.run(e1, net.down2)
            y = self.run(self.cat(self.twice(e2), e1), net.up1)
            return self.run(self.cat(self.twice(y), e0), net.up0)
        if isinstance(net, watch.Pair):
            y = seen(net.one)
            cue = self.scaled(mb.add(x=self.run(y, net.one.cue), y=self.run(seen(net.two), net.two.cue)), 0.5)
            cue = self.cat(self.scaled(self.channels(cue, 0, 1), net.SCALE, net.SHIFT), self.channels(cue, 1, 5))
            net = net.one
        else:
            y = seen(net)
            cue = self.run(y, net.cue)
        cues = mb.concat(values=[mb.sigmoid(x=self.channels(cue, 0, 1)), self.channels(cue, 1, 5)], axis=1)
        return cues, self.run(y, net.share)

    def zoom(self, net, x):
        mb = self.mb
        x = self.run(self.run(x, net.stem), net.body)
        x = self.run(self.run(self.cat(x, self.twice(self.run(x, net.down))), net.up), net.tail)
        return self.run(x, net.share), self.run(x, net.taps)

    def zoom2(self, net, x, phase):
        on = lambda x, layer: self.mb.relu(x=self.conv(x, layer))
        x = self.run(on(self.cat(x, self.twice(phase, k=zoom.CELL)), net.stem), net.body)
        y = self.run(on(x, net.down), net.mid)
        wide = self.conv(self.run(on(y, net.deep), net.quarter), net.rise)
        y = self.run(self.mb.relu(x=self.mb.add(x=y, y=self.twice(wide))), net.mid2)
        x = self.run(on(self.cat(x, self.twice(y)), net.up), net.tail)
        return self.run(x, net.share), self.run(x, net.taps)


def packed(module, inputs):
    """What the Core ML form of ``module`` is given for these inputs."""
    made = module.pack(*inputs) if hasattr(module, 'pack') else inputs
    return tuple(made) if isinstance(made, (tuple, list)) else (made,)


def convert(name, module, inputs, names, results):
    import coremltools as ct
    from coremltools.converters.mil.mil import Function, Program, types
    build = Builder()
    kinds = {n: build.mb.placeholder(shape=tuple(x.shape), dtype=types.fp16) for n, x in zip(names, packed(module, inputs))}
    program = Program()
    with Function(kinds, opset_version=ct.target.macOS15) as body:
        made = getattr(build, {'dark': 'watch'}.get(name.split('_')[0], name.split('_')[0]))(module, *(build.mb.cast(x=body.inputs[n], dtype='fp32') for n in names))
        # In and out in half precision, the Neural Engine's own.
        body.set_outputs([build.mb.cast(x=v, dtype='fp16', name=n) for n, v in zip(results, made)])
        program.add_function('main', body)
    return ct.convert(program, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                      minimum_deployment_target=ct.target.macOS15)


def check(name, path, module, inputs, names, results, units):
    """Time on each processor, and the largest difference from PyTorch."""
    import coremltools as ct
    from one_vision_run import apart, likely
    inputs = likely(inputs)                 # as at the start of the app: soft shapes with grain, not white noise
    with torch.no_grad():
        truth = [t.numpy() for t in module(*inputs)]
    feed = {n: x.numpy().astype(np.float32) for n, x in zip(names, packed(module, inputs))}
    out = {}
    for unit in units:
        model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, unit))
        model.predict(feed)
        took = []
        for _ in range(15):
            t = time.perf_counter()
            got = model.predict(feed)
            took.append(1000 * (time.perf_counter() - t))
        # Every channel against its own range: a large one must not hide a wrong small one.
        off = {n: round(float((np.abs(got[n] - v).max((0, 2, 3)) / np.maximum(np.abs(v).max((0, 2, 3)), 1e-3)).max()), 5) for n, v in zip(results, truth)}
        out[unit] = {'median_ms': round(float(np.median(took)), 1), 'slowest_ms': round(max(took), 1), 'largest_difference': off}
        used, limit = apart(name, [torch.from_numpy(np.asarray(got[n], np.float32)) for n in results], [torch.from_numpy(v) for v in truth], inputs, module)
        out[unit].update(as_used=round(used, 5), may_be=limit)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', help='folder with air.pt, watch.pt and zoom.pt; without it untrained nets, for speed only')
    p.add_argument('--out', required=True)
    p.add_argument('--check', action='store_true', help='run the models; needs a Mac')
    p.add_argument('--only', default=','.join(NAMES))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    report = {}
    for name, (module, inputs, names, results) in parts(a.weights, a.only.split(',')).items():
        if a.weights is None:           # some layers start at nothing, and nothing always agrees with nothing
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d) and not layer.weight.any():
                    nn.init.normal_(layer.weight, 0, 0.02)
        path = out / f'one_vision_{name}.mlpackage'
        t = time.time()
        convert(name, module, inputs, names, results).save(str(path))
        report[name] = {'numbers': sum(q.numel() for q in module.parameters()), 'converted_seconds': round(time.time() - t, 1)}
        if a.check:
            report[name]['run'] = check(name, path, module, inputs, names, results, ('CPU_ONLY', 'CPU_AND_GPU', 'CPU_AND_NE'))
        print(name, json.dumps(report[name]), flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    wrong = [f'{name} on {unit}: {result} {off:.3f}' for name, r in report.items() for unit, u in r.get('run', {}).items()
             for result, off in u['largest_difference'].items() if not off <= 0.03]
    print('single figures that differ by more than 3 %, each channel against its own range:', '; '.join(wrong) or 'none')
    refused = [f'{name} on {unit}: {u["as_used"]:.4f} of {u["may_be"]}' for name, r in report.items() for unit, u in r.get('run', {}).items()
               if not u['as_used'] <= u['may_be']]
    print('refused by the app:', '; '.join(refused) or 'none')
    return 1 if refused else 0


if __name__ == '__main__':
    sys.exit(main())
