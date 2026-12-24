"""Scene memory for Clear Air: several looks at the same ground, merged.

The air multiplies what the video link damaged, so the enhanced picture
shimmers at every keyframe unless the decoded pixels are steadied first.  The
memory keeps one picture of the scene in a fixed frame of reference.  Each new
frame is laid onto it with the measured camera motion; where the two agree
within coding noise the memory averages, where they do not (a boat, a flag,
parallax) it starts again from the new frame at once.  Nothing older than the
current frame is ever shown where the scene has changed.

What is averaged and what is not is decided per pixel, so on the move the
near ground simply passes through and only the slow, hazy distance settles.

Measured on H.264 at the link rate, neighbouring frames share most of their
coding error; 16 frames remove about a quarter of it at the finest size and a
third at the next, not the three quarters independent noise would allow.
``evidence`` reports that honest figure to the renderer.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from fable_view_gpu import GridCache, box_blur, sample
from fable_view_registration import corner_shift

IDENTITY = np.eye(3)


def sharp_sample(image, grid):
    """Catmull-Rom resampling from one bilinear fetch.

    Catmull-Rom at fraction ``a`` equals bilinear at ``a`` followed by the
    second difference weighted with ``-a (1 - a) / 2``, in each direction.
    """
    h, w = image.shape[-2:]
    x = ((grid[..., 0] + 1.0) * w - 1.0) * 0.5
    y = ((grid[..., 1] + 1.0) * h - 1.0) * 0.5
    ax, ay = (x - torch.floor(x)).unsqueeze(1), (y - torch.floor(y)).unsqueeze(1)
    out = sample(image, grid)
    p = F.pad(out, (1, 1, 0, 0), mode='replicate')
    out = out - 0.5 * ax * (1.0 - ax) * (p[..., :-2] + p[..., 2:] - 2.0 * out)
    p = F.pad(out, (0, 0, 1, 1), mode='replicate')
    return out - 0.5 * ay * (1.0 - ay) * (p[..., :-2, :] + p[..., 2:, :] - 2.0 * out)


class SceneMemory:
    """``update`` takes the decoded picture and returns the steadied one."""

    def __init__(self, device, depth=24, noise=1.6):
        self.device = device
        self.depth = float(depth)
        self.noise = float(noise)           # code units a repeated look may differ by
        self.grids = GridCache(device)
        self.luma = torch.tensor([0.0722, 0.7152, 0.2126], device=device).view(1, 3, 1, 1) * 255.0
        self.reset()

    def reset(self):
        self.picture = None
        self.count = None
        self.pose = IDENTITY.copy()         # memory pixels -> current frame pixels
        self.rekeys = 0

    def _start(self, x):
        self.picture = x.clone()
        self.count = torch.ones_like(x[:, :1])
        self.pose = IDENTITY.copy()
        return x, self.count

    def update(self, x, motion):
        """``motion`` maps previous-frame pixels to current-frame pixels, or is
        ``None`` when it could not be measured."""
        h, w = x.shape[-2:]
        if self.picture is None or self.picture.shape != x.shape or motion is None:
            return self._start(x)
        pose = motion @ self.pose
        self.pose = pose / pose[2, 2]
        if self._stale(w, h):
            # Carry the memory over to the current view, once.
            grid, inside = self.grids.grid(np.linalg.inv(self.pose), (h, w), (h, w))
            self.picture = sharp_sample(self.picture, grid).clamp(0.0, 1.0)
            self.count = 1.0 + (sample(self.count, grid) - 1.0) * inside * 0.7
            self.picture = self.picture + (x - self.picture) * (1.0 - inside)
            self.pose = IDENTITY.copy()
            self.rekeys += 1
        moved = corner_shift(self.pose, w, h) > 0.02
        if moved:
            grid, inside = self.grids.grid(self.pose, (h, w), (h, w))
            y = sharp_sample(x, grid)
        else:
            y, inside = x, torch.ones_like(self.count)

        # Agreement: the difference, smoothed to the size of a coding block
        # corner, against coding noise plus what a tenth of a pixel of
        # misregistration makes of the local gradient.
        diff = ((y - self.picture) * self.luma).sum(1, keepdim=True)
        spread = (self.picture * self.luma).sum(1, keepdim=True)
        dx = F.pad(spread[..., 1:] - spread[..., :-1], (0, 1, 0, 0), mode='replicate')
        dy = F.pad(spread[..., 1:, :] - spread[..., :-1, :], (0, 0, 0, 1), mode='replicate')
        allowed = self.noise ** 2 + 0.02 * box_blur(dx * dx + dy * dy, 2)
        excess = torch.maximum(box_blur(diff * diff, 2), 4.0 * box_blur(diff, 2) ** 2) / allowed
        agree = ((3.0 - excess) / 2.0).clamp(0.0, 1.0)

        count = (self.count * agree + 1.0).clamp_max(self.depth)
        rate = inside / count
        self.count = torch.where(inside > 0.5, count, self.count)
        self.picture = self.picture + (y - self.picture) * rate
        if not moved:
            return self.picture, self.count
        grid, inside = self.grids.grid(np.linalg.inv(self.pose), (h, w), (h, w))
        view = sharp_sample(self.picture, grid).clamp(0.0, 1.0)
        looks = 1.0 + (sample(self.count, grid) - 1.0) * inside
        # A pixel seen once is shown exactly as decoded, not resampled.
        blend = ((looks - 1.0) / 2.0).clamp(0.0, 1.0)
        return x + (view - x) * blend, looks

    def _stale(self, w, h):
        m = self.pose
        scale = float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))
        return corner_shift(m, w, h) > 0.04 * w or abs(scale - 1.0) > 0.03

    @staticmethod
    def evidence(looks):
        """How far ``looks`` lower the evidence floors of the two finest bands."""
        return 1.0 / (1.0 + (looks - 1.0) / 45.0), 1.0 / (1.0 + (looks - 1.0) / 30.0)
