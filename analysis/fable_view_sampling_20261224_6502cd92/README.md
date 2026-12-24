# Experiment receipt: Fable View image sampling without border padding or MPS bicubic

Status: `PASS_NON_RELEASE`

**Not run on an Apple GPU.** Everything here ran on a Linux x86 CPU. No Mac was reachable from the session.

Date: 2026-12-24 (UTC)  
Operator/agent: Claude, cloud session  
Objective: let Astra Fable View run with `--device mps --require-mps` on PyTorch 2.10 and earlier, with the same pictures.  
Claim this run is allowed to support: the sampler gives border padding's result on CPU to float32 coordinate precision, and Fable View no longer makes the two `grid_sample` requests that PyTorch 2.10.0's MPS source refuses.  
Claims explicitly out of scope: a successful run on the M5 MacBook Pro, frame rate there, flight behaviour.

## What the PyTorch source says

`aten/src/ATen/native/mps/operations/GridSampler.mm`, read at each tag:

| Version | Border padding | Bicubic mode |
|---|---|---|
| 2.8.0, 2.9.1, 2.10.0 | raises `MPS: Unsupported Border padding mode` | raises `MPS: Unsupported Bicubic interpolation` |
| 2.11.0, 2.12.1 | supported | supported |

The second refusal was not in the original report. Fable View samples the camera frame, the night mean and the zoom in bicubic mode, so changing the padding alone would have moved the crash one line down. With both refusals imitated on CPU, the original code stops on its first frame with the border message; with border allowed, it stops with the bicubic one.

The other tensor operations recorded in a night, motion and zoom run (62, plus the three the new code adds) all have an MPS or device-independent implementation in 2.10.0's `native_functions.yaml`. Its padding, pooling and resize sources show no refusal that applies to these calls. The Landscape looks (`motion_sketch_*`) were not part of that recording.

Which machine ran which version: the September receipts that name the M5 show 2.10.0, and so does the 2026-10-16 AstraOct26 receipt, which does not name its machine. Fable View's own GPU receipts (`../fable_view_20261127_b55ce41c`) are from the M4 Pro Mac mini on 2.12.1, where the original calls work. What is installed on the M5 today is not known.

## The change

- Nearest and bilinear, every device: coordinates held at the centres of the outermost pixels, then zero padding.
- Bicubic where PyTorch supports it: the built-in call, unchanged.
- Bicubic where it refuses: replicate the edge by three pixels and sum the 16 weighted neighbours with `index_select`. Holding the coordinates is not equivalent here; it is wrong by up to 0.26 of full scale at the rim.
- The validity masks are unchanged. `selftest.json` now records `native_bicubic`.

## Gates

| Gate | Threshold | Result |
|---|---|---|
| Replacement against border padding; nearest, bilinear, bicubic; float32 and float64; 1x1 to 2160x1216; points up to 1e6 picture half-widths outside | 4 x eps x picture size | pass |
| Same, up to 3840x2160, float32 (`precision.log`) | below native's own rounding error against float64 | nearest 0; bilinear 2.1e-5 against 2.2e-4; bicubic 1.3e-4 against 2.9e-4 |
| Engine with 2.10.0's refusals imitated, same recorded camera motion (night, motion, zoom, both kinds of canvas move) | 1e-4 of full scale; zoom 1 level | pass |
| Original code against new code, built-in bicubic available (`original_vs_new.log`) | report | identical |
| `tests/test_fable_view.py` on PyTorch 2.10.0 and 2.12.1 | all pass | 28 run, 0 failed, 1 skipped (Metal only, skipped before too) on both |
| Rest of the repository's tests on 2.10.0 | all pass | 178 run, 0 failed, 10 skipped |
| `_FableView.py --selftest --device cpu` on 2.10.0 | 18 of 18 | 18 of 18, exit 0; one of them, CPU against GPU, is a skip that the self-test counts as passed |
| Seven of its checks with the refusals imitated (night x2, ghosting, panning motion, zoom x3) | all pass | 7 of 7 |

## Warnings

- **Speed on an older PyTorch is unknown and will be lower.** On this CPU the 16-neighbour bicubic takes about ten times the built-in call (730 ms against 74 ms, 2200x1240, one thread). Fable View makes one such call per frame by day, three at night, more with the zoom open. The M4 Pro already needed 41 ms a frame with the built-in call. PyTorch 2.11 or later on the M5 avoids this path.
- Without a fixed camera motion, two runs that differ only in the last bit drift apart in dark scenes: each frame is registered against the previous output picture. Adding noise of 5e-6 to the original sampler does the same, so it is a property of the engine and not of this change. The engine test therefore replays one recorded motion.
- No demonstration video: the operator's picture and controls are meant to be unchanged.

## Commands

```sh
env DRONE_VISION_NO_RELAUNCH=1 .venv/bin/python -m unittest discover -s tests -p 'test_fable_view.py'
.venv/bin/python _FableView.py --selftest --device cpu --output-dir <new directory>
env DRONE_VISION_NO_RELAUNCH=1 .venv/bin/python <this directory>/precision.py        # from the repository root
env DRONE_VISION_NO_RELAUNCH=1 .venv/bin/python <this directory>/refused_selftest.py . <out.json> night   # or zoom
```

Still open, on the M5: `.venv/bin/python _FableView.py --selftest --device mps --require-mps --output-dir <new directory>`. It reports the PyTorch version, which bicubic ran, and the frame time.

Python 3.11, OpenCV 5.1.0, NumPy 2.4.6. Code hashes: `code_sha256.txt`; original: `baseline_sha256.txt`.
