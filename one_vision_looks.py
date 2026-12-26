"""More than one look at a picture with the same movement net.

The net was trained on things of 2 to 38 pixels.  What is larger fills more
than it can see at once: it marks an edge here and a wheel there, or nothing.
A quarter of the size, a thing of 40 to 160 pixels is one of 10 to 40, which
is what the net knows best.  So the past that was laid on the present anyway is
made four times smaller and the same net is asked again.  That costs a
sixteenth of the usual look.  Only places come back, never pixels, and only
those of large things: small ones stay with the usual look.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SHRINK = 4
LARGE = 40.0                    # from this size on, in pixels, the small picture is asked
PAD = 32                        # the net halves its cells of four up to three times


def small(luma, chroma, k=SHRINK):
    """What the net is given, ``k`` times smaller, filled up at the right and below."""
    luma, chroma = F.avg_pool2d(luma, k), F.avg_pool2d(chroma, k)
    h, w = luma.shape[-2:]
    down, right = -h % PAD, -w % PAD
    if down or right:
        luma = F.pad(luma, (0, right, 0, down), mode='replicate')
        chroma = F.pad(chroma, (0, right // 2, 0, down // 2), mode='replicate')
    return luma, chroma


def grown(rows, shape, k=SHRINK, least=LARGE):
    """Rows of ``peaks`` on the small picture as rows in the picture: place, step, size, certainty."""
    rows = np.array(rows, dtype=np.float64).reshape(-1, 6)
    rows[:, :2] = (rows[:, :2] + 0.5) * k - 0.5
    rows[:, 2:5] *= k
    h, w = shape
    return rows[(rows[:, 4] >= least) & (rows[:, 0] < w) & (rows[:, 1] < h)]


def one_each(usual, large):
    """The cues of both looks, the surest first.  Of a large thing one cue is
    left: what the usual look saw of it, parts that go the same way inside its
    body, are the same thing.  What goes another way there is its own."""
    usual = np.asarray(usual, dtype=np.float64).reshape(-1, 6)
    if not len(large):
        return usual
    keep = np.ones(len(usual), bool)
    stay = []
    for c in large[np.argsort(-large[:, 5], kind='stable')]:
        if any(np.hypot(c[0] - o[0], c[1] - o[1]) < 0.5 * max(c[4], o[4]) for o in stay):
            continue
        stay.append(c)
        if len(usual):
            inside = np.hypot(usual[:, 0] - c[0], usual[:, 1] - c[1]) < 0.6 * c[4]
            along = np.hypot(usual[:, 2] - c[2], usual[:, 3] - c[3]) < 1.0 + 0.4 * np.hypot(c[2], c[3])
            keep &= ~(inside & along)
    r = np.concatenate([usual[keep], np.array(stay)])
    return r[np.argsort(-r[:, 5], kind='stable')]
