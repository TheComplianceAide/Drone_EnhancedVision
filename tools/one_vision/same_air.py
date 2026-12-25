"""A test of a haze measurement on real footage, with an answer.

When the camera zooms in, the air in front of a place stays the same.  So the
share of the light that the air adds there must come out the same in the wide
picture and in the close one.  Take two moments of one recording a few seconds
apart, one before and one after the zoom:

    python tools/one_vision/same_air.py --source REC --wide 2.7 --close 21.3

The close picture is searched in the wide one.  A measurement that says much
less in the wide picture overlooks the air there; one that says much more in
the close picture takes grey ground for air.  Agreement does not prove that
either is right.  ``--drawn`` first replaces what another program drew over the
video in pure colours by the nearest decoded pixels.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))


def frame_at(source, second):
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000.0)
    ok = cap.grab()
    stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0         # of the frame that came, which is not always the one asked for
    ok, frame = cap.retrieve() if ok else (False, None)
    cap.release()
    if not ok:
        raise SystemExit(f'no frame at {second} s in {source}')
    return frame, stamp


def without_drawn(frame):
    b, g, r = [frame[..., i].astype(int) for i in range(3)]
    drawn = ((g - np.maximum(b, r) > 60) | (np.minimum(r, g) - b > 70)).astype(np.uint8)
    drawn = cv2.dilate(drawn, np.ones((5, 5), np.uint8))
    _, label = cv2.distanceTransformWithLabels(drawn, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    spot, free = np.zeros(label.max() + 1, int), np.nonzero(drawn.ravel() == 0)[0]
    spot[label.ravel()[free]] = free
    return frame.reshape(-1, 3)[spot[label.ravel()]].reshape(frame.shape), float(drawn.mean())


def find(wide, close, scales=np.linspace(1.5, 24, 91)):
    """Where the close picture lies in the wide one: match, scale, x, y, width, height."""
    a, b = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in (wide, close)]
    best = (-1.0,)
    for k in scales:
        small = cv2.resize(b, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        if min(small.shape) < 24:
            break
        _, match, _, at = cv2.minMaxLoc(cv2.matchTemplate(a, small, cv2.TM_CCOEFF_NORMED))
        if match > best[0]:
            best = (match, float(k), *at, small.shape[1], small.shape[0])
    return best


def share(veil, box):
    h, w = veil.shape
    x0, y0, x1, y1 = box
    return float(np.mean(veil[int(y0 * h):max(int(y0 * h) + 1, int(np.ceil(y1 * h))), int(x0 * w):max(int(x0 * w) + 1, int(np.ceil(x1 * w)))]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--wide', required=True, type=float, help='seconds')
    p.add_argument('--close', required=True, type=float, help='seconds')
    p.add_argument('--weights', type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--drawn', action='store_true')
    a = p.parse_args()
    from one_vision_engine import WEIGHTS, OneVision
    (F, stamps), gone = zip(*[frame_at(a.source, s) for s in (a.wide, a.close)]), None
    if a.drawn:
        F, gone = zip(*[without_drawn(f) for f in F])
    match, scale, x, y, w, h = find(*F)
    H, W = F[0].shape[:2]
    boxes = (x / W, y / H, (x + w) / W, (y + h) / H), (0.0, 0.0, 1.0, 1.0)
    out = {'source_sha256': hashlib.sha256(a.source.read_bytes()).hexdigest(), 'asked_s': [a.wide, a.close], 'decoded_pts_s': [round(t, 4) for t in stamps], 'drawn_share': gone,
           'match': round(match, 3), 'scale': round(scale, 2), 'place_in_wide': [x, y, w, h], 'veil': {}}
    if match < 0.8:
        raise SystemExit(f'the close picture was not found in the wide one (match {match:.2f}, needs 0.80)')
    for air in ('measured', 'net'):
        out['veil'][air] = {}
        for name, frame, box in zip(('wide', 'close'), F, boxes):
            e = OneVision(a.device, folder=a.weights or WEIGHTS, look='clear', detect=False, air=air)
            for i in range(4):
                r = e.process(np.ascontiguousarray(frame), i / 15)
            e.close()
            out['veil'][air][name] = round(share(r.air.veil, box), 3)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
