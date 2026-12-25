# Experiment receipt: Clear Air on dark clips it had not been scored on

> Pointer, added later the same day: the experiment proposed at the end was run and led to a repair. See [the colour of the air](../clear_air_colour_of_the_air_20261224_9bb42c6/README.md). Nothing below was changed.

Status: `FAIL`. The smoke repair does not hold on all of these clips. The repair stays in the code because colour got better on average; that is a judgement, not a passed gate.

Date/time and timezone: 24 December 2026, 11:30 to 11:46 UTC
Operator/agent: Claude Code
Objective: find out whether the smoke repair of the [third receipt](../clear_air_20261224_5243940/README.md) also works on dark footage it was not tried on.
Hypothesis: with the repair, zoomed smoke in dark pictures keeps its colour and nothing else gets worse.
Claim this run is allowed to support: how old and new code compare on these 24 cases.
Claims explicitly out of scope: speed on the MacBook, real smoke, real flight, night footage.

## Provenance

| Item | Path or identity | SHA-256 |
|---|---|---|
| Flight catalog | not used; no flight recording in this run | |
| Source: coast at dusk | YouTube-UGC `Vlog_2160P-2b2d`, crf 10 copy | `b27e80d29dc1c9ec79354b7703b2c2d43f1d4aa490b24e1f084ccc28a0e0e630` |
| Source: lane | YouTube-UGC `Vlog_1080P-2cda`, crf 10 copy | `8aa79892031d2dd2adcf67206ab4afbac329f8872a095088b857cb419cc2aa7c` |
| Source: shore | YouTube-UGC `Vlog_720P-11c5`, crf 10 copy | `9fde854e45097b4872433fa50fcf458b854fb70e44a006a009b23e83e99515c8` |
| Baseline, `clear_air_atmosphere.py` | commit `3542200` | `de105e9f6bb0bb7378a95e4151679096cd5d9f420effbfa3aaa1c53ec5504f86` |
| Candidate, `clear_air_atmosphere.py` | commit `5669f4b` (same as `5243940`) | `34e84594b156501d57b3b466adb5745f76bda3869702417a41e402d0b52dd5f3` |
| Shared: `clear_air_engine.py` | same in both | `ff6f284048f3bbc59eeeeb1d87f9ed6aaa8d8b2e35db685d490ebca29b0c9874` |
| Shared: `clear_air_memory.py` | same in both | `49de31e498243da26d98aac77fb0bdd702d07e70a24600d9e7a3bbc3ec1bbf0b` |
| Shared: `clear_air_ops.py` | same in both | `44a2aebcb3f69ee6c6ab3994f82517317fcd98cdb96feb27d633bf5d9520a02c` |
| Validator, `clear_air_validation.py` | same in both | `24beb8ca2fc04c18c41a725412360384013ba0dc32d93617f2fbfcd6e30825fa` |

Scene catalog ID(s): none
Decoded source PTS / ROI / frame budget: coast from 16.0 s, lane from 11.0 s, shore from 0.5 s. 40 frames per case, 3 of them scored. Wide is the whole frame; zoom is its lower middle, without sky.

How new the clips are: the coast was never used here. It is a hand-held clip, not a drone clip. `lane` and `shore` were scored before at normal brightness and are darkened by computation here, so only the darkness is new. Clips and settings were chosen before any result was seen.

Derived-fixture commands ([darken.py](how/darken.py) takes away two stops of light):

```bash
ffmpeg -ss 16 -t 3.5 -i Vlog_2160P-2b2d.mp4 -vf "scale=1920:1080:flags=lanczos,format=yuv420p" -an -c:v ffv1 -level 3 -slices 16 coast.mkv
ffmpeg -ss 11 -t 4 -i Vlog_1080P-2cda.mp4 -c:v ffv1 -pix_fmt yuv420p lane.mkv
ffmpeg -ss 0.5 -t 4 -i Vlog_720P-11c5.mp4 -c:v ffv1 -pix_fmt yuv420p shore.mkv
python darken.py lane.mkv lane_dark.mkv REPO
python darken.py shore.mkv shore_dark.mkv REPO
```

```
f786680415590166732c8e62601a9199df0027097a05132f70f4795d3ac724b5  coast.mkv
1a9b5198bacd5256ed62c8d58c532ffe4483043524908da885c81a04c57f63fa  lane_dark.mkv
cc1398b6fd61408464d945fee9e1da5beef0a484b2465130f74ba373fac3ce19  shore_dark.mkv
```

## Runtime

Exact command: [score.sh](how/score.sh)
Versions: Python 3.11.18, OpenCV 5.1.0, NumPy 2.4.6, PyTorch 2.16.0, FFmpeg 6.1.1
Device/backend: CPU, no Apple GPU
Profile and operator controls: defaults
Environment assumptions: computed haze (light, heavy, dim, smoke), camera sets its own exposure, x264 at 5.5 Mbit/s

## Acceptance gates

No limits were written down before this run. These are the two parts of the hypothesis.

| Gate | Threshold | Baseline | Candidate | Result |
|---|---:|---:|---:|---|
| Zoomed smoke, near, colour error below the untouched picture | all 3 clips | 0 of 3 | 2 of 3 | FAIL |
| Mean PSNR as shown not lower than before | all 6 rows below | | 2 of 6 | FAIL |

PSNR as shown (higher is better), then colour error (lower is better), means:

| | cases | untouched | before | now |
| --- | --- | --- | --- | --- |
| wide, near | 12 | 19.7 dB, 7.5 | 21.8 dB, 6.5 | 21.5 dB, 6.4 |
| wide, middle | 11 | 16.8 dB, 7.7 | 18.0 dB, 7.6 | 18.0 dB, 7.1 |
| wide, far | 8 | 12.7 dB, 7.1 | 12.9 dB, 11.5 | 12.6 dB, 8.2 |
| zoom, near | 12 | 19.1 dB, 8.4 | 22.0 dB, 10.2 | 22.2 dB, 7.8 |
| zoom, middle | 10 | 17.2 dB, 8.4 | 19.5 dB, 11.9 | 18.5 dB, 8.7 |
| zoom, far | 3 | 15.1 dB, 4.5 | 14.5 dB, 13.6 | 11.2 dB, 6.0 |

Failures, out of 56 comparisons with the untouched picture ([all cases](logs/all_cases.log), [before](scores/before.json), [now](scores/now.json)):

- PSNR as shown is behind the untouched picture in 13, before and now.
- Colour is behind the untouched picture in 31 before and 22 now.
- Smoke over the dry grass of the coast is as ochre as before: colour error 26 before, 27 now, 6 untouched.
- Zoomed views lose brightness accuracy against the old code: 1.0 dB in the middle distance, 3.3 dB far away.

Warnings: the far zoom row has only 3 cases. The haze follows the same law the app assumes.
Timing distribution: in the score files. CPU times with four jobs side by side; they say nothing about the MacBook.

## Visual review

Untouched, before, now, true: [three cases side by side](sheets/untouched_before_now_true.jpg). Larger, with the untouched picture, the exact inversion and the true scene: [sheets](sheets/).
Inspection: by the agent, on the sheets, which are reduced in size. Not inspected at original resolution.
What is seen: smoke over the darkened lake goes from ochre to neutral, but the far bank and sky are shown much brighter than they are. Coast in smoke stays ochre. Coast in dim haze turns greyer, with a teal corner.
Operator usefulness: structure is easier to see than in the untouched picture; colour and brightness cannot be trusted in dark smoke.

## Conclusion

Measured facts: the repair improves mean colour in all six rows. It does not repair smoke over the coast's dry grass, and it makes zoomed views less accurate in brightness.
Inference: with the best tone curve for each, old and new code differ by 0.4 dB at most, so what is lost is mostly brightness and not detail. Likely, the tone step brightens a dark scene more when more air is taken out. That step was not changed or tested alone.
Decision: keep the repair and state the limits in `CLEAR_AIR.md`.
Open evidence or ground truth: real smoke, real dark flights, the MacBook.
Next smallest falsifiable experiment: score these 24 cases again with the tone step's lift held to the old code's value. If the far zoom loss stays, the inference above is wrong.

Pictures are made from YouTube-UGC clips ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); coast: 'Long Overdue - Komodo trip Vlog 2017 part 1' by Felix Huray; lane: 'My Supercar Vlog: Helicopter Drone Fun' by Supercars of London; shore: 'LAGO DO MAICÁ SANTARÉM' by Lucas Campos); haze was added, two clips were darkened, all were compressed again and processed.
