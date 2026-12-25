"""Scene memory for Clear Air: several looks at the same ground, merged.

The air multiplies what the video link damaged, so the enhanced picture
shimmers at every keyframe unless the decoded pixels are steadied first.  The
memory keeps one picture of the scene in a fixed frame of reference.  Each new
frame is laid onto it with the measured camera motion; where the two agree
within coding noise the memory averages, where they do not (a boat, a flag,
parallax) it starts again from the new frame at once.  Nothing older than the
current frame is ever shown where the scene has changed.

What is averaged and what is not is decided per place, so on the move the
near ground simply passes through and only the slow, hazy distance settles.

"Within coding noise" is measured, not assumed.  Each area of about 32 pixels
keeps a running figure of how much repeated looks differ there, and a change
counts when it stands clear of that figure: as a shift of brightness over six
pixels or over two, as a change of texture, or as a change of colour alone.
What still gets lost is an object about as faint as the coding noise around it
(three code units, or a speck of three pixels at five); ``clear_air_validation``
measures the limit.

Measured on H.264 at the link rate, neighbouring frames share most of their
coding error; 16 frames remove about a quarter of it at the finest size and a
third at the next, not the three quarters independent noise would allow.
``evidence`` reports that honest figure to the renderer.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from clear_air_ops import BACK, BACK_HALF, POSE, POSE_HALF, SAME, box, up
from fable_view_registration import corner_shift

IDENTITY = np.eye(3)
FOOT = 255.0 * 0.099                    # offset of the video transfer curve, code units


# Four ways a place can differ from the memory: brightness over six pixels,
# mean square over six pixels, colour, brightness over two pixels.
START = (0.25, 1.4, 1.0, 0.4)           # noise taken for granted before it is measured, code units squared
LEAST = (0.35, 0.6, 0.5, 0.5)           # code units, always allowed
MOST = (0.8, 1.8, 1.2, 1.0)             # code units, never taken for noise beyond this
CLEAR_OF = (5.0, 1.8, 4.0, 8.0)         # times the noise at which a change starts to count
PACE = 1.0 / 24.0                       # how fast the noise figures follow, per frame


class SceneMemory:
    """``plan`` decides on the CPU what a frame needs; ``update`` then takes
    the decoded planes and returns the steadied ones."""
    moved_over = 0.7                            # what looks are still worth when the memory was resampled

    def __init__(self, ops, depth=24):
        self.ops = ops
        self.depth = float(depth)
        self.rekeys = 0
        plane = lambda v, power=1: torch.tensor(v, dtype=torch.float32, device=ops.device).view(1, 4, 1, 1) ** power
        self.first, self.least, self.most, self.clear_of = plane(START), plane(LEAST, 2), plane(MOST, 2), plane(CLEAR_OF)
        self.noise = None
        self.reset()

    def reset(self):
        """Forget the scene.  The noise belongs to the link and is kept."""
        self.y = self.c = self.count = None
        self.pose = IDENTITY.copy()             # memory pixels -> current frame pixels

    def plan(self, motion, h, w):
        """``motion`` maps previous-frame pixels to current-frame pixels, or is
        ``None`` when it could not be measured.  Returns what to do and the
        pose the control block has to carry."""
        if self.y is None or self.y.shape[-2:] != (h, w) or motion is None:
            self.y = None
            self.pose = IDENTITY.copy()
            return 'start', IDENTITY
        pose = motion @ self.pose
        self.pose = pose / pose[2, 2]
        scale = float(np.sqrt(abs(np.linalg.det(self.pose[:2, :2]))))
        shift = corner_shift(self.pose, w, h)
        if shift > 0.04 * w or abs(scale - 1.0) > 0.03:
            pose, self.pose = self.pose, IDENTITY.copy()
            return 'carry', pose
        return ('move', self.pose) if shift > 0.02 else ('still', IDENTITY)

    def update(self, y, c, step, exposure=1.0):
        """Steadied brightness and colour, and the number of agreeing looks at
        half size.  ``exposure`` is how much brighter the same ground is in
        this frame than in the last one, in linear light: a slow change of the
        camera's exposure hides below the coding noise, frame by frame, and the
        remembered picture would trail behind it."""
        ops, (h, w) = self.ops, y.shape[-2:]
        if step == 'start':
            self.y, self.c = y, c
            self.count = torch.ones_like(c[:, :1])
            if self.noise is None or self.noise.shape[-2:] != (h // 32, w // 32):
                self.noise = self.first.expand(1, 4, h // 32, w // 32).clone()
            return y, c, self.count
        if exposure != 1.0:
            # A factor in linear light is a factor on the transfer curve, about its foot.
            scale = float(exposure) ** 0.45
            self.y = (self.y + FOOT) * scale - FOOT
            self.c = self.c * scale
        if step == 'carry':
            # Move the memory over to the current view, once, and go on as if still.
            seen = ops.inside(BACK_HALF, h // 2, w // 2)
            self.count = 1.0 + (ops.warp(self.count, BACK_HALF, cubic=False) - 1.0) * seen * self.moved_over
            self.y = ops.merge(y, ops.warp(self.y, BACK), torch.ones_like(seen), BACK)
            self.c = c + (ops.warp(self.c, BACK_HALF, cubic=False) - c) * seen
            self.rekeys += 1
        moving = step == 'move'
        now_y = ops.warp(y, POSE) if moving else y
        now_c = ops.warp(c, POSE_HALF, cubic=False) if moving else c

        agree = self._agree(now_y, now_c)
        count = (self.count * agree + 1.0).clamp_max(self.depth)
        rate = 1.0 / count
        if moving:
            seen = ops.inside(POSE_HALF, h // 2, w // 2)
            self.count = torch.where(seen > 0.5, count, self.count)
            self.c = self.c + (now_c - self.c) * rate * seen
            self.y = ops.merge(self.y, now_y, rate, POSE)
            looks = 1.0 + (ops.warp(self.count, BACK_HALF, cubic=False) - 1.0) * ops.inside(BACK_HALF, h // 2, w // 2)
            return ops.view(y, self.y, looks, BACK), ops.view(c, self.c, looks, BACK_HALF), looks
        self.count = count
        self.c = self.c + (c - self.c) * rate
        self.y = ops.merge(self.y, y, rate, SAME)
        return self.y, self.c, self.count

    def _agree(self, now_y, now_c):
        """Where this frame, laid on the memory, shows what the memory shows: 0..1 at half size."""
        near = self.ops.compare(now_y, self.y)
        wide = box(near, 1)
        dc = now_c - self.c
        tint = box(torch.cat([dc, (dc * dc).sum(1, keepdim=True)], 1), 1)
        seen_change = torch.cat([wide[:, 0:1] ** 2, wide[:, 1:2],
                                 (tint[:, 0:2] ** 2).sum(1, keepdim=True) + 0.25 * tint[:, 2:3], near[:, 0:1] ** 2], 1)
        noise = torch.minimum(up(self.noise, near), self.most)
        # A keyframe shifts everything a little at once; that is the link, not the scene.
        pulse = (seen_change / (noise + self.least / 9.0)).clamp_max(4.0).mean((2, 3), keepdim=True).clamp(1.0, 3.0)
        noise = noise * pulse
        excess = (seen_change / (self.clear_of * (noise + 0.25 * self.least))).amax(1, keepdim=True)
        agree = ((3.0 - excess) / 2.0).clamp(0.0, 1.0)
        learned = F.avg_pool2d(torch.minimum(seen_change, 4.0 * noise + self.least), 16)
        self.noise = self.noise + (learned - self.noise) * PACE
        # Full-size pixels read this map between its nodes; a change reaches
        # one node further so its outline does not keep a trace of the past.
        return -F.max_pool2d(F.pad(-agree, (1, 1, 1, 1), mode='replicate'), 3, 1)

    @staticmethod
    def evidence(looks):
        """How far ``looks`` lower the evidence floors of the two finest bands."""
        return 1.0 / (1.0 + (looks - 1.0) / 45.0), 1.0 / (1.0 + (looks - 1.0) / 30.0)
