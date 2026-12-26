"""Outlines people, vehicles, animals and balls in pictures, with a public detector.

This never runs in the app.  It says what is what in *public clips*, for the
exam (``real_movers.py``) and for the training (``make_true.py``).  The detector
is EfficientDet-D6 of the TensorFlow model garden, trained on COCO, Apache 2.0:

    https://storage.googleapis.com/download.tensorflow.org/models/object_detection/tf2/20200711/efficientdet_d6_coco17_tpu-32.tar.gz
    SHA-256 796209613617e3c870e42b94bb406ceaae52ee1c992e6b9c8efd6b5003bfb934

It needs TensorFlow, which the app does not; give it an environment of its own.
It says "person", never who.

    python outline.py --model folder/saved_model --out boxes.pkl clip.mkv 32,36,40 [clip2.mkv 32,36 ...]
"""
import argparse
import os
import pickle
import subprocess

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import numpy as np

# What can move of its own accord, or gets moved: COCO's numbers.
MOVES = {1: 'person', 2: 'bicycle', 3: 'vehicle', 4: 'vehicle', 6: 'vehicle', 7: 'vehicle', 8: 'vehicle', 9: 'boat', 5: 'aircraft',
         16: 'animal', 17: 'animal', 18: 'animal', 19: 'animal', 20: 'animal', 21: 'animal', 22: 'animal', 23: 'animal', 24: 'animal', 25: 'animal',
         34: 'ball', 37: 'ball', 38: 'kite', 36: 'person', 42: 'person'}


class Outliner:
    def __init__(self, model, threads=2):
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        self.tf, self.net = tf, tf.saved_model.load(str(model))

    def __call__(self, bgr, least=0.2):
        """Rows of x0, y0, x1, y1, certainty, COCO number, in pixels.  A large picture is looked at whole and in four overlapping pieces, for what is far away."""
        h, w = bgr.shape[:2]
        rows = [self.look(bgr, 0, 0, least)]
        if w > 1000:
            ph, pw = round(h * .58), round(w * .58)
            for y in (0, h - ph):
                for x in (0, w - pw):
                    r = self.look(bgr[y:y + ph, x:x + pw], x, y, least)
                    # What the edge of a piece cuts through is the whole picture's business.
                    cut = ((x > 0) & (r[:, 0] < x + 4)) | ((y > 0) & (r[:, 1] < y + 4)) | ((x + pw < w) & (r[:, 2] > x + pw - 4)) | ((y + ph < h) & (r[:, 3] > y + ph - 4))
                    rows.append(r[~cut])
        return alone(np.concatenate(rows))

    def look(self, bgr, x, y, least):
        q = self.net(self.tf.constant(np.ascontiguousarray(bgr[None, ..., ::-1])))
        b, s, c = (q[k][0].numpy() for k in ('detection_boxes', 'detection_scores', 'detection_classes'))
        ok = (s >= least) & np.isin(c, list(MOVES))
        b = b[ok] * np.tile(bgr.shape[:2], 2)
        return np.column_stack([b[:, 1] + x, b[:, 0] + y, b[:, 3] + x, b[:, 2] + y, s[ok], c[ok]])


def alone(rows, most=0.55):
    """One row per thing: of two that share more than ``most`` of the smaller one, for the same kind, the surer stays."""
    rows, keep = rows[np.argsort(-rows[:, 4])], []
    for r in rows:
        for k in keep:
            if MOVES[int(k[5])] != MOVES[int(r[5])]:
                continue
            both = max(0, min(r[2], k[2]) - max(r[0], k[0])) * max(0, min(r[3], k[3]) - max(r[1], k[1]))
            a, b = ((q[2] - q[0]) * (q[3] - q[1]) for q in (r, k))
            if both > most * (a + b - both) or both > 0.8 * min(a, b):
                break
        else:
            keep.append(r)
    return np.array(keep).reshape(-1, 6)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('jobs', nargs='+')
    a = p.parse_args()
    see, said = Outliner(a.model, a.threads), {}
    for path, which in zip(a.jobs[::2], a.jobs[1::2]):
        w, h = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path],
                                       capture_output=True, text=True, check=True).stdout.strip().split(',')[:2])
        want = sorted(map(int, which.split(',')))
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', path, '-frames:v', str(want[-1] + 1), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True, check=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
        said[path] = {i: see(fr[i]) for i in want if i < len(fr)}
        print(path, {i: len(v) for i, v in said[path].items()}, flush=True)
        with open(a.out, 'wb') as f:
            pickle.dump(said, f)


if __name__ == '__main__':
    main()
