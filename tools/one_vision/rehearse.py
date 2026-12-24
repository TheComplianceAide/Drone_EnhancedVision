"""The whole engine on this machine's GPU, and the same frames on its processor.

Without ``--weights`` the nets are random: then only speed, agreement and the
absence of failures mean anything."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import one_vision_air as air                    # noqa: E402
import one_vision_coreml as coreml              # noqa: E402
import one_vision_watch as watch                # noqa: E402
import one_vision_zoom as zoom                  # noqa: E402
from one_vision_engine import OneVision         # noqa: E402
from one_vision_selftest import view, world     # noqa: E402


def random_nets(folder):
    torch.manual_seed(0)
    eyes = air.AirNet()
    for layer in (eyes.maps, eyes.globals):
        torch.nn.init.normal_(layer.weight, 0, 0.02)
    for name, net in (('air', eyes), ('watch', watch.WatchNet()), ('zoom', zoom.ZoomNet())):
        torch.save({'net': net.state_dict()}, Path(folder) / f'{name}.pt')


def frames(h, w, count):
    rng = np.random.default_rng(2)
    scene = world(h + 160, w + 240, seed=6)
    for i in range(count):
        f = view(scene, 60 + 1.7 * i, 50 + 0.6 * i, h, w)
        yield np.clip(f + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights')
    p.add_argument('--device', default='auto')
    p.add_argument('--frames', type=int, default=20)
    p.add_argument('--sizes', default='1920x1080,1280x720')
    p.add_argument('--agree', action='store_true', help='also compare with the processor, at a small size')
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as made:
        folder = a.weights
        if folder is None:
            folder = made
            random_nets(made)
            if sys.platform == 'darwin':
                for name in coreml.NAMES:
                    coreml.convert(name, *coreml.parts(made, (name,))[name]).save(str(Path(made) / f'one_vision_{name}.mlpackage'))
        e = OneVision(a.device, folder=folder)
        print('device', e.device, 'warning', e.warning or 'none')
        for n, net in (*e.nets.items(), *([('watch_720', e.smaller)] if e.smaller else [])):
            print(n, 'on the', net.kind, json.dumps(net.report))
        for size in a.sizes.split(','):
            w, h = map(int, size.split('x'))
            for look in ('clear', 'night', 'natural'):
                e.reset()
                e.release()
                e.look, rows = look, []
                for i, f in enumerate(frames(h, w, a.frames)):
                    if i == 3:
                        e.look_at(w // 2, h // 2)
                    r = e.process(f, i / 30.0)
                    rows.append(r.ms)
                part = {k: round(float(np.median([q[k] for q in rows[a.frames // 2:]])), 1) for k in rows[-1]}
                print(size, look, 'ms', json.dumps(part), 'nets', json.dumps(r.settings['nets']))
        if a.agree:
            other = OneVision('cpu', folder=folder, try_coreml=False)
            for look in ('clear', 'night'):
                e.reset(), other.reset(), e.release(), other.release()
                e.look = other.look = look
                for i, f in enumerate(frames(544, 960, 8)):
                    if i == 2:
                        e.look_at(480, 270), other.look_at(480, 270)
                    x, y = e.process(f, i / 30.0), other.process(f, i / 30.0)
                d, z = (np.abs(u.astype(int) - v) for u, v in ((x.image, y.image), (x.zoom.image, y.zoom.image)))
                print('against the processor,', look, ': picture mean %.2f, 99.9 %% %.0f; zoom mean %.2f, 99.9 %% %.0f codes'
                      % (d.mean(), np.percentile(d, 99.9), z.mean(), np.percentile(z, 99.9)))
        e.close()


if __name__ == '__main__':
    main()
