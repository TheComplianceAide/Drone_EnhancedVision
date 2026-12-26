"""Put trained nets into the folder the app reads: half precision, and Core ML.

``pack.py --air a.pt --watch b.pt --zoom c.pt --out one_vision_weights``.  The
half-precision numbers are what every processor gets, so the check at start-up
compares like with like.  A net that is not named stays in the folder as it is:
``pack.py --zoom2 d.pt --coreml --out one_vision_weights``."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import one_vision_coreml as C       # noqa: E402

NETS = 'air', 'watch', 'zoom', 'zoom2', 'dark'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in NETS:
        p.add_argument('--' + name)
    p.add_argument('--out', required=True)
    p.add_argument('--coreml', action='store_true', help='also write the Core ML models; needs coremltools')
    a = p.parse_args()
    out, new = Path(a.out), [n for n in NETS if getattr(a, n)]
    made = json.loads((out / 'made.json').read_text()) if (out / 'made.json').exists() else {}
    out.mkdir(parents=True, exist_ok=True)
    for name in new:
        saved = torch.load(getattr(a, name), weights_only=True, map_location='cpu')
        net = {k: v.half() if v.is_floating_point() else v for k, v in saved['net'].items()}
        path = out / f'{name}.pt'
        torch.save({'net': net, 'step': saved.get('step')}, path)
        made[path.name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'steps_trained': saved.get('steps', saved.get('step')),
                           'made_from': hashlib.sha256(Path(getattr(a, name)).read_bytes()).hexdigest()}
    if a.coreml:
        for name, (module, inputs, names, results) in C.parts(str(out), [n for n in C.NAMES if n.split('_')[0] in new]).items():
            path = out / f'one_vision_{name}.mlpackage'
            C.convert(name, module, inputs, names, results).save(str(path))
            made[path.name] = {'bytes': sum(f.stat().st_size for f in path.rglob('*') if f.is_file())}
    (out / 'made.json').write_text(json.dumps(made, indent=1) + '\n')
    print(json.dumps(made, indent=1))


if __name__ == '__main__':
    main()
