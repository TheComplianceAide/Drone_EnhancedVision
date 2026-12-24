"""What an Apple machine offers a neural net, and how fast one of a given size
runs on each of its processors.  Prints, and on GitHub also writes the lines as
notices so they can be read without opening the log."""
import os
import platform
import subprocess
import time

import numpy as np

LINES = []


def say(*words):
    line = ' '.join(str(w) for w in words)
    LINES.append(line)
    print(line, flush=True)


def net(width, height, channels, layers):
    """A plain stack on a frame cut into 4 x 4 blocks: the shape of the real one."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    rng = np.random.default_rng(0)
    h, w = height // 4, width // 4

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 48, h, w))], opset_version=ct.target.macOS15)
    def program(x):
        before = 48
        for _ in range(layers):
            k = (rng.standard_normal((channels, before, 3, 3)) / np.sqrt(9 * before)).astype(np.float32)
            x = mb.relu(x=mb.conv(x=x, weight=k, pad_type='same'))
            before = channels
        return mb.reduce_mean(x=x, axes=[1], keep_dims=True, name='y')

    model = ct.convert(program, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                       minimum_deployment_target=ct.target.macOS15)
    macs = h * w * 9 * (48 * channels + (layers - 1) * channels ** 2)
    return model, macs / 1e9


def main():
    say(platform.platform(), platform.machine())
    for key in ('machdep.cpu.brand_string', 'hw.ncpu', 'hw.memsize'):
        say(key, subprocess.run(['sysctl', '-n', key], capture_output=True, text=True).stdout.strip())
    import torch
    say('torch', torch.__version__, 'mps', torch.backends.mps.is_available())
    import coremltools as ct
    say('coremltools', ct.__version__)
    try:
        from coremltools.models.compute_device import MLComputeDevice
        say('Core ML devices', [type(d).__name__ for d in MLComputeDevice.get_all_compute_devices()])
    except Exception as error:              # reported, and the timing below still runs
        say('Core ML devices could not be listed:', repr(error))
    model, giga = net(1920, 1088, 32, 8)
    path = '/tmp/probe.mlpackage'
    model.save(path)
    x = np.random.default_rng(1).random((1, 48, 272, 480), dtype=np.float32)
    first = None
    for unit in ('CPU_ONLY', 'CPU_AND_GPU', 'CPU_AND_NE', 'ALL'):
        try:
            m = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, unit))
            m.predict({'x': x})
            took = []
            for _ in range(20):
                t = time.perf_counter()
                y = m.predict({'x': x})['y']
                took.append(1000 * (time.perf_counter() - t))
            first = y if first is None else first
            say(f'{unit}: {giga:.1f} billion steps, median {np.median(took):.1f} ms, slowest {max(took):.1f} ms, '
                f'largest difference from the processor {np.abs(y - first).max():.2e}')
        except Exception as error:          # one processor missing must not hide the others
            say(unit, 'failed:', repr(error)[:300])
    if os.environ.get('GITHUB_ACTIONS'):
        print('::notice title=Apple probe::' + '%0A'.join(s.replace('%', '%25') for s in LINES))


if __name__ == '__main__':
    main()
