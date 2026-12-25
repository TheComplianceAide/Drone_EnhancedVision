"""Take the nets out of the log of a training run and check every one against its
sha256.  usage: log folder"""
import base64
import hashlib
import io
import lzma
import re
import sys
from pathlib import Path

import torch


def main():
    log, folder = Path(sys.argv[1]).read_text(errors='replace'), Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    nets = re.findall(r'^\S+ NET (\S+) ([0-9a-f]{64}) (\d+)\s*$', log, re.M)
    if not nets:
        raise SystemExit('no net in this log')
    for name, sha, length in nets:
        parts = {int(k): v for k, v in re.findall(r'^\S+ PART %s (\d+) (\S+)\s*$' % re.escape(name), log, re.M)}
        text = ''.join(parts[k] for k in sorted(parts))
        if sorted(parts) != list(range(len(parts))) or len(text) != int(length):
            raise SystemExit(f'{name}: the text is not whole, {len(text)} of {length} characters')
        x = base64.b85decode(text)
        if hashlib.sha256(x).hexdigest() != sha:
            raise SystemExit(f'{name}: sha256 does not agree')
        d = torch.load(io.BytesIO(lzma.decompress(x)), weights_only=True, map_location='cpu')
        d['net'] = {k: v.float() if v.is_floating_point() else v for k, v in d['net'].items()}
        torch.save(d, folder / name)
        print(name, sha, d['steps'], 'steps', sum(v.numel() for v in d['net'].values()), 'numbers')


if __name__ == '__main__':
    main()
