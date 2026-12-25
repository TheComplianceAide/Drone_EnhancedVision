"""The mean of nets that were trained side by side from the same start.

Each run saw other clips in another order.  Their mean lies nearer to the middle
of what they all agree on and is steadier than any one of them.  That holds only
for runs with a common start; ``train_*.py --score`` tells whether it did."""
import argparse
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--best', action='store_true', help='their best states and not their last ones')
    p.add_argument('nets', nargs='+')
    a = p.parse_args()
    runs = [torch.load(n, weights_only=True, map_location='cpu') for n in a.nets]
    kept = [r['net' if a.best else 'last'] for r in runs]
    net = {k: torch.stack([d[k].double() for d in kept]).mean(0).to(v.dtype) if v.is_floating_point() else v for k, v in kept[0].items()}
    torch.save({'net': net, 'steps': sum(r['steps'] for r in runs), 'of': [Path(n).name for n in a.nets]}, a.out)
    print(a.out, 'from', len(runs), 'runs,', sum(r['steps'] for r in runs), 'steps in all')


if __name__ == '__main__':
    main()
