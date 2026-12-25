"""Print a trained net as text, half precision, for a log that is all one can fetch.
usage: name file.  ``read_nets.py`` puts it together again and checks it."""
import base64
import hashlib
import io
import lzma
import sys

import torch


def main():
    name, path = sys.argv[1:3]
    d = torch.load(path, weights_only=True, map_location='cpu')
    b = io.BytesIO()
    torch.save({'net': {k: v.half() if v.is_floating_point() else v for k, v in d['net'].items()}, 'steps': d.get('steps')}, b)
    x = lzma.compress(b.getvalue())
    text = base64.b85encode(x).decode()
    print('NET', name, hashlib.sha256(x).hexdigest(), len(text))
    for i in range(0, len(text), 4000):
        print('PART', name, i // 4000, text[i:i + 4000])


if __name__ == '__main__':
    main()
