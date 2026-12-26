"""The exam on real people (``real_movers.py``) for the whole app as it runs live: finder, names and decision net included.

    python tools/one_vision/real_app.py outline --clips folder --out boxes.pkl
    python tools/one_vision/real_movers.py truth --clips folder --outlines boxes.pkl --out truth
    python tools/one_vision/real_app.py run --clips folder --out runs --name present [--app another/checkout]
    python tools/one_vision/real_movers.py score --truth truth --runs runs

``--clips`` holds what ``fetch_place.sh`` makes.  ``outline`` stands in for
``outline.py`` where there is no TensorFlow: torchvision's Faster R-CNN v2
(COCO, BSD), which is not in the app either.  Only marks shown as sure count.
``--app`` scores an older version on the same clips.
"""
import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('DRONE_VISION_NO_RELAUNCH', '1')
ROOT, WHICH = Path(__file__).resolve().parents[2], range(32, 101, 6)


def outline(a):
    import torch
    from torchvision.models import detection
    from outline import MOVES, alone
    net = detection.fasterrcnn_resnet50_fpn_v2(weights=detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_score_thresh=0.2, box_detections_per_img=200).eval()

    def look(part, x, y):
        with torch.no_grad():
            q = net([torch.from_numpy(part[..., ::-1].copy()).permute(2, 0, 1).float() / 255])[0]
        known = np.isin(q['labels'].numpy(), list(MOVES))
        return np.column_stack([q['boxes'].numpy() + [x, y, x, y], q['scores'].numpy(), q['labels'].numpy()])[known]

    said = {}
    for path in sorted(Path(a.clips).glob('*.mkv')):
        w, h = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', str(path)],
                                       capture_output=True, text=True, check=True).stdout.strip().split(',')[:2])
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-frames:v', str(WHICH[-1] + 1), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True, check=True).stdout
        frames, said[path.name] = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3), {}
        for i in (i for i in WHICH if i < len(frames)):
            f, ph, pw = frames[i], round(h * .58), round(w * .58)
            rows = [look(f, 0, 0)]
            for y in (0, h - ph):
                for x in (0, w - pw):
                    r = look(f[y:y + ph, x:x + pw], x, y)
                    cut = ((x > 0) & (r[:, 0] < x + 4)) | ((y > 0) & (r[:, 1] < y + 4)) | ((x + pw < w) & (r[:, 2] > x + pw - 4)) | ((y + ph < h) & (r[:, 3] > y + ph - 4))
                    rows.append(r[~cut])
            said[path.name][i] = alone(np.concatenate(rows))
        print(path.name, {i: len(v) for i, v in said[path.name].items()}, flush=True)
    Path(a.out).write_bytes(pickle.dumps(said))


def run(a):
    if a.app:
        sys.path.insert(0, str(Path(a.app).resolve()))
        from one_vision_engine import OneVision     # before ``real_movers`` puts this checkout in front
        from real_movers import frames
    else:
        from real_movers import frames
        from one_vision_engine import OneVision
    e = OneVision(device=a.device, require_mps=a.device == 'mps', look='natural')
    if hasattr(e, 'parts'):
        e.parts = a.parts
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(a.clips).glob('*.mkv')):
        pictures, fps = frames(path, link=True)
        e.reset()
        out = []
        for i, f in enumerate(pictures):
            seen = e.process(np.ascontiguousarray(f), i / fps)
            out.append([(t.id, t.x, t.y, t.size, t.sure, t.coasting) for t in seen.tracks if not getattr(t, 'unsure', False)])
        (Path(a.out) / f'{a.name}.{path.stem}.pkl').write_bytes(pickle.dumps(out))
        print(path.name, len(out), 'pictures', flush=True)
    e.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('do', choices=('outline', 'run'))
    p.add_argument('--clips', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--name', default='present')
    p.add_argument('--app', help='another checkout to score')
    p.add_argument('--device', default='mps')
    p.add_argument('--parts', type=int, default=0, help='of the closer look; on an M4 Pro there is no time for any')
    a = p.parse_args()
    dict(outline=outline, run=run)[a.do](a)
