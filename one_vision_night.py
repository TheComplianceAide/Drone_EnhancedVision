"""The long memory of the night look.

Grain in the dark is several times what the link adds by day, so many more
frames have to go into a pixel.  This memory is Clear Air's, with three things
taken over from Fable View's night picture, which was 1 to 2 dB cleaner:

* What counts as a change.  The grain is measured as it depends on brightness,
  and a small error in laying the frames is allowed for on edges.  A moderate
  change has to be seen in two frames running, for a dark picture is full of
  specks that last for one.
* Every frame is laid on the memory itself, not only on the frame before it.
* It is moved by whole pixels while the camera only slides, so that nothing is
  resampled again and again.

It is kept from hiding people by ``kept_apart`` in the engine."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from clear_air_memory import SceneMemory
from clear_air_ops import box
from fable_view_gpu import smoothstep, subsample_numpy
from fable_view_night import NoiseModel
from fable_view_registration import corner_shift
from one_vision_ops import coarse

LAID = 0.2                      # pixels: how far off a frame may be laid on the memory
CHANGE = 3.2, 5.5, 9.0          # times the grain: may be a change, is one if seen twice, is one at once


class NightMemory(SceneMemory):
    moved_over = 1.0

    def reset(self):
        super().reset()
        self.before, self.fed = None, 0

    def forget(self):
        """Another scene: the grain is another one too."""
        self.reset()
        self.grain = NoiseModel()

    def expected(self, motion):
        """The memory as one more earlier picture for the fit, or None.  From
        frame to frame alone small errors add up, and a long average blurs."""
        if self.y is None or motion is None:
            return None
        return SimpleNamespace(small=coarse(self.y), back=np.linalg.inv(motion @ self.pose))

    def plan(self, motion, h, w, laid=None):
        """``laid``: what ``expected`` gave, after the fit."""
        if laid is not None:
            motion = np.linalg.inv(self.pose @ laid.back)
        step, pose = super().plan(motion, h, w)
        if step != 'carry':
            return step, pose
        # Too far for the picture kept: over by whole pixels, if the camera only slid.
        x, y, z = pose @ np.array([w / 2, h / 2, 1.0])
        by = [2 * round((v / z - m / 2) / 2) for v, m in ((x, w), (y, h))]      # even, for the colour has half the size
        rest = np.array([[1.0, 0, -by[0]], [0, 1.0, -by[1]], [0, 0, 1.0]]) @ pose
        if max(abs(by[0]) / w, abs(by[1]) / h) > 0.5 or corner_shift(rest, w, h) > 0.03 * w:
            self.before = None
            return step, pose
        self.y, self.c, self.count = self._over(self.y, *by), self._over(self.c, by[0] // 2, by[1] // 2), self._over(self.count, by[0] // 2, by[1] // 2, 0.0)
        self.before = None if self.before is None else self._over(self.before, by[0] // 2, by[1] // 2, 0.0)
        self.pose = rest / rest[2, 2]
        return 'move', self.pose

    @staticmethod
    def _over(x, right, down, fill=None):
        """Moved by whole pixels; what comes in at the border is its edge, or ``fill``."""
        h, w = x.shape[-2:]
        i = torch.arange(h, device=x.device) - down
        j = torch.arange(w, device=x.device) - right
        out = x[..., i.clamp(0, h - 1), :][..., j.clamp(0, w - 1)]
        if fill is not None:
            out = torch.where(((i >= 0) & (i < h))[:, None] & ((j >= 0) & (j < w)), out, fill)
        return out.contiguous()

    def _agree(self, now_y, now_c):
        here = F.avg_pool2d(self.y, 2) / 255.0
        raw = torch.cat([self.ops.compare(now_y, self.y)[:, :1], now_c - self.c], 1) / 255.0
        wide = box(raw, 1)
        size = torch.maximum(wide[:, :1].abs(), wide[:, 1:].abs().amax(1, keepdim=True))
        gx = F.pad(here[..., :, 2:] - here[..., :, :-2], (1, 1, 0, 0)) * 0.25
        gy = F.pad(here[..., 2:, :] - here[..., :-2, :], (0, 0, 1, 1)) * 0.25
        steep = gx * gx + gy * gy
        grain = self.grain.kappa ** 2 * self.grain.sigma2(here) * (1.0 + 1.0 / self.count.clamp_min(1.0))
        off = size / torch.sqrt(grain + LAID ** 2 * steep)
        now = F.max_pool2d(smoothstep(off, *CHANGE[:2]), 3, 1, 1)
        at_once = (F.max_pool2d(off, 3, 1, 1) > CHANGE[2]).to(now.dtype)
        before = torch.zeros_like(now) if self.before is None or self.before.shape != now.shape else self.before
        self.before = now
        if self.fed % 3 == 0:
            told = subsample_numpy(torch.cat([raw[:, :1], wide[:, :1], here, self.count, torch.sqrt(steep)], 1), 4)
            self.grain.update(told[0], told[1], told[2], told[3], np.ones_like(told[0]), told[4])
        self.fed += 1
        return 1.0 - now * torch.maximum(before, at_once)
