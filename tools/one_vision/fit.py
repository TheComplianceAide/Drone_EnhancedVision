"""The training loop that the three nets of One Vision share."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch


def options(rate, batch):
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True, help='a folder of the makers, or several with commas between')
    p.add_argument('--held', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--hours', type=float, default=1.0)
    p.add_argument('--batch', type=int, default=batch)
    p.add_argument('--rate', type=float, default=rate)
    p.add_argument('--start', help='a net to go on from')
    p.add_argument('--part', type=float, nargs=2, default=(0.0, 1.0), help='which part of the whole training this is: sets the pace')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--every', type=int, default=1500, help='steps between scorings')
    p.add_argument('--score', action='store_true', help='only score --start')
    return p


class Rows:
    """One array of the makers, from one folder or from several with commas between."""

    def __init__(self, folders, name):
        self.parts = [np.load(Path(d) / f'{name}.npy', mmap_mode='r') for d in folders.split(',')]
        self.starts = np.cumsum([0] + [len(p) for p in self.parts])

    def __len__(self):
        return int(self.starts[-1])

    def __getitem__(self, at):
        k, *more = at if isinstance(at, tuple) else (at,)
        part = int(np.searchsorted(self.starts, k, 'right')) - 1
        return self.parts[part][(int(k - self.starts[part]), *more)]

    def all(self, room=None):
        """Everything at once.  ``room``: the axis on which sets may differ; the missing places are filled with NaN."""
        if room is None:
            return np.concatenate(self.parts)
        most = max(p.shape[room] for p in self.parts)
        fill = lambda p: np.pad(p, [(0, most - p.shape[room] if k == room else 0) for k in range(p.ndim)], constant_values=np.nan)
        return np.concatenate([fill(p) for p in self.parts])


class Stream(torch.utils.data.IterableDataset):
    """Batches made on the other cores while the net is at work."""

    def __init__(self, source, a):
        self.source, self.a = source, a

    def __iter__(self):
        torch.set_num_threads(1)
        clips, *size = self.source(self.a, [self.a.seed, torch.utils.data.get_worker_info().id])
        while True:
            yield clips.batch(*size)


def same(x):
    return x


def moved(x, device):
    """A batch on ``device``, whatever it is made of.  Never with ``non_blocking``:
    on Apple's GPU such a copy may read memory that was given back already
    (pytorch/pytorch issue 189690), and the net learns from rubbish."""
    if isinstance(x, dict):
        return {k: moved(v, device) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return tuple(moved(v, device) for v in x)
    return x.to(device) if isinstance(x, torch.Tensor) else x


def halves(device):
    """Half precision where it is known to train well; the Mac's GPU trains in full."""
    return torch.autocast(device, torch.bfloat16, enabled=device in ('cpu', 'cuda'))


def fit(net, source, losses, score, a, decay, clip):
    """Train for ``a.hours``.  ``source(a, seed)`` gives what makes the batches and
    the sizes it is asked for, in every worker.  ``losses(net, batch, step)`` gives the loss and a
    dict of figures; ``score(net)`` a figure to bring down and a dict to print.
    Kept are the mean of the last weights where it scored best (``net``) and at
    the end (``last``), which is what several runs are averaged from."""
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    net.to(a.device, memory_format=torch.channels_last)
    if a.start:
        net.load_state_dict(torch.load(a.start, weights_only=True, map_location=a.device)['net'])
    net.eval()
    best, given = score(net)
    print(json.dumps({'numbers': sum(q.numel() for q in net.parameters()), 'given': given, 'worth': round(best, 5)}), flush=True)
    if a.score:
        return
    copy = lambda: {k: v.clone() for k, v in net.state_dict().items()}
    kept = {'net': copy(), 'step': 0, 'held': given, 'worth': best}
    batches = iter(torch.utils.data.DataLoader(Stream(source, a), batch_size=None, num_workers=a.workers, prefetch_factor=6,
                                               collate_fn=same, multiprocessing_context='spawn' if sys.platform == 'darwin' else 'fork'))
    opt = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=decay)
    average, run = copy(), {}
    start, step, share, spoiled = time.time(), 0, 0.0, 0
    while share < 1:
        share = min(1.0, (time.time() - start) / (3600 * a.hours))
        whole = a.part[0] + (a.part[1] - a.part[0]) * share
        for q in opt.param_groups:
            q['lr'] = a.rate * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * whole)))
        net.train()
        before = [v.clone() for v in net.buffers()]
        loss, part = losses(net, moved(next(batches), a.device), step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        slope = float(torch.nn.utils.clip_grad_norm_(net.parameters(), clip))
        if math.isfinite(slope) and math.isfinite(float(loss.detach())):
            opt.step()
            with torch.no_grad():
                k = min(0.998, (step + 1) / (step + 10))
                for n, v in net.state_dict().items():
                    average[n] = average[n] * k + v * (1 - k) if v.is_floating_point() else v.clone()
        else:                                           # said aloud, never learned from, and no more than a few
            spoiled += 1
            print(json.dumps({'step': step, 'left out': spoiled, 'loss': str(float(loss.detach())), 'slope': str(slope)}), flush=True)
            if spoiled > 20:
                raise SystemExit(f'{spoiled} batches without a finite loss or slope by step {step}')
            for v, old in zip(net.buffers(), before):
                v.copy_(old)
            part = {}
        if step % 10 == 0:
            for n, v in part.items():
                run[n] = run.get(n, float(v)) * 0.85 + 0.15 * float(v)
        step += 1
        if step % a.every == 0 or share == 1:           # the last and slowest steps count too
            now = copy()
            net.load_state_dict(average)
            net.eval()
            worth, got = score(net)
            print(json.dumps({'step': step, 'minutes': round((time.time() - start) / 60, 1), 'train': {n: round(v, 4) for n, v in run.items()},
                              'held': got, 'worth': round(worth, 5)}), flush=True)
            if worth < best:
                best, kept = worth, {'net': copy(), 'step': step, 'held': got, 'worth': worth}
            cpu = lambda d: {k: v.cpu() for k, v in d.items()}
            torch.save(kept | {'net': cpu(kept['net']), 'last': cpu(average), 'steps': step}, a.out)
            net.load_state_dict(now)
