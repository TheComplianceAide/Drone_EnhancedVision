# Experiment receipt: Fable View sampling on recorded drone footage

Status: `PASS_NON_RELEASE`

**Not run on an Apple GPU, on native night footage or on original DJI files.** CPU only.

Date: 2026-12-24 (UTC). Follows `../fable_view_sampling_20261224_6502cd92`, same code, and answers its review: that receipt used generated scenes and one frozen camera motion.

Question: with each run measuring its own camera motion on real footage, does the changed sampler alter what Fable View shows or detects?

## Method

Eight cases of 45 to 70 consecutive frames, picture area 1920x588, from the July 5 clips in `../video_review_20260705/highlights/_drone_only_clips` (hashes and PTS in `real_footage.json`). Each ran four ways on identical decoded frames, PyTorch 2.10.0, one thread:

- **original**: the code before the change (commit `5f4f26c`)
- **new**: the changed code, built-in bicubic available, as on PyTorch 2.11 or later
- **refused**: the changed code with `grid_sample` refusing what PyTorch 2.10.0's Apple GPU backend refuses
- **noise**: the original with random +-5e-6 added to every bicubic sample, to show how far rounding alone moves the engine

## Result, each against the original

**new** is identical in all eight cases: every display and zoom pixel, camera motion, detector threshold map, canvas move and track.

**refused**:

| Case | Display, worst frame | Same, noise | Zoom, largest difference (levels) | Same, noise | Track marks within 3 px |
|---|---:|---:|---:|---:|---:|
| Lake hover, boats and wakes | identical | identical | 15 | 32 | none confirmed |
| Travelling over shoreline, trees, roofs (16 canvas moves) | identical | identical | 1 | 1 | none confirmed |
| Skyline, zoom on a mast (20 frames stacked) | identical | identical | 2 | 8 | 3 of 3 |
| Lake hover, night averaging forced on | 38.1 dB | 38.3 dB | 118 | 118 | none confirmed |
| Travelling, darkened to simulate night | 34.0 dB | 32.8 dB | 205 | 168 | none confirmed |
| Lake hover with five objects added | identical | identical | 17 | 34 | none confirmed |
| Skyline with five objects added | identical | identical | 6 | 15 | 282 of 282 |
| Second lake view with five objects added | identical | identical | 1 | 1 | 179 of 179 |

By day the displayed picture is the decoded frame, so "identical" there says nothing about the sampler; the zoom, the detector and the tracks do.

When frames are averaged, the refused path and the noise control part from the original by similar amounts. The engine registers each frame against its previous output, so any last-bit difference grows. No threshold was set for these two rows in advance.

## Limits

- The clips are screen recordings of an earlier app: enlarged, compressed, 15 to 39 % near-repeated frames, some with old boxes and a cursor drawn in. They are real camera motion and scenery, not clean camera files.
- The darkened case is simulated. **Native night was not run**, nor a 4K source for the zoom. Both need the DJI originals listed in `../fable_view_20261127_b55ce41c`, which are not in the repository.
- Objects added to the first lake clip were not confirmed by any version, the original included. That clip changes look partway through. It is a result about the clip and the detector, not about this change.
- These are comparisons between versions. They say nothing about how many real movers are found.

## Commands

From the repository root, with the original code checked out in `<baseline>` (`git worktree add <baseline> 5f4f26c`), for each case in `CASES`:

```sh
.venv/bin/python <this directory>/real_footage.py run <baseline> original <case> <dir>/<case>.original.pkl
.venv/bin/python <this directory>/real_footage.py run . new <case> <dir>/<case>.new.pkl
.venv/bin/python <this directory>/real_footage.py run . refused <case> <dir>/<case>.refused.pkl
.venv/bin/python <this directory>/real_footage.py run <baseline> noise <case> <dir>/<case>.noise.pkl
.venv/bin/python <this directory>/real_footage.py compare <dir> <out.json>
```

Still open on a Mac with the DJI originals: `fable_view_validation.py --device mps --require-mps --no-procedural` with `--source` and `--night-source`, as in `../fable_view_20261127_b55ce41c`.
