# Clear Air: receipt of 24 December 2026

> **Superseded and partly wrong.** The scores below give every method the best tone curve fitted to the true scene, which takes even haze out of the untouched picture for free. The section "Where it is worse than the untouched picture" is an effect of that curve for `lane`, not something you would see. Three real faults were found while checking this and are fixed. Current numbers: [second receipt](../clear_air_20261224_3542200d/README.md). Everything below is left as it was written.

**In short.** Clear Air takes haze out of the live picture by measuring the air from the picture itself. On your own hazy lake recordings the change is obvious to the eye. On clear footage with computed haze, where the true scene is known, it comes closer to the truth than the untouched picture in most near and middle-distance cases, and on average closer than every other method tried there. It does not win everywhere: on the two clips it had never seen, the textbook method did as well or better in about half of the single cases and was ahead at far distance in wide views.

**Not done.** It has not run on an Apple GPU, so its speed on the MacBook is unknown, and it has not flown. Everything here ran on a Linux computer with four processor cores and no GPU, where the Metal kernels were compiled as C++ and run on the processor. Frame times in these files are from that computer and say nothing about the MacBook.

## Match with the true scene

Clear clips had haze added by the haze law, were sent through H.264 at the drone link's rate (5.5 Mbit/s, a keyframe every two seconds), and were cleared. PSNR against the clear original, higher is better; then colour error (CIELAB, lower is better). `near` is ground that keeps more than 60% of its light, `middle` 30 to 60%, `far` 12 to 30%, `edge` 4 to 12%. Wide is the whole picture, zoom is a crop with no sky and little depth. Six kinds of air: light, heavy, patchy, hills, dim, smoke.

### Two clips not used for tuning ([scores](scores/unseen.json))

| **wide** | near | middle | far | edge |
| --- | --- | --- | --- | --- |
| Decoded, untouched | 18.0 dB, 6.9 | 15.6 dB, 6.9 | 10.4 dB, 8.6 | 10.8 dB, 10.3 |
| Local contrast (CLAHE) | 17.9 dB, 7.3 | 16.6 dB, 7.0 | 12.4 dB, 7.7 | 11.4 dB, 9.0 |
| Textbook dark channel | 19.6 dB, 7.4 | 17.8 dB, 9.2 | 12.8 dB, 13.1 | 11.0 dB, 16.4 |
| Astra ImageScout Rev3 | 18.0 dB, 7.1 | 15.6 dB, 7.1 | 10.4 dB, 8.7 | 10.9 dB, 10.4 |
| Motion Sketch Landscape | 18.2 dB, 7.5 | 16.2 dB, 7.3 | 10.8 dB, 8.5 | 10.6 dB, 10.3 |
| **Clear Air** | 20.5 dB, 4.5 | 18.0 dB, 6.1 | 12.2 dB, 7.7 | 10.9 dB, 9.9 |
| Exact inverse with the true air (not reachable) | 28.5 dB, 2.6 | 26.3 dB, 3.9 | 22.4 dB, 6.1 | 17.5 dB, 10.6 |

| **zoom** | near | middle | far | edge |
| --- | --- | --- | --- | --- |
| Decoded, untouched | 21.8 dB, 3.7 | 18.9 dB, 4.9 | 13.8 dB, 4.3 | - |
| Local contrast (CLAHE) | 18.9 dB, 6.4 | 16.5 dB, 7.6 | 17.3 dB, 4.2 | - |
| Textbook dark channel | 21.9 dB, 5.3 | 20.3 dB, 6.7 | 16.5 dB, 3.9 | - |
| Astra ImageScout Rev3 | 21.9 dB, 3.8 | 19.1 dB, 4.9 | 13.6 dB, 4.4 | - |
| Motion Sketch Landscape | 21.6 dB, 4.9 | 19.2 dB, 6.2 | 13.8 dB, 4.0 | - |
| **Clear Air** | 23.0 dB, 4.3 | 20.7 dB, 5.9 | 16.8 dB, 3.4 | - |
| Exact inverse with the true air (not reachable) | 27.4 dB, 2.6 | 26.9 dB, 3.2 | 23.6 dB, 4.4 | - |

| Cases won by Clear Air | against untouched | against dark channel |
| --- | --- | --- |
| wide, near | 11 of 12 | 6 of 12 |
| wide, middle | 11 of 12 | 6 of 12 |
| zoom, near | 8 of 12 | 8 of 12 |
| wide, far | 8 of 10 | 3 of 10 |
| zoom, middle | 7 of 9 | 5 of 9 |
| zoom, far | 1 of 1 | 1 of 1 |

Two clips are a small sample. The first look at them was taken before a last fix ([scores](scores/unseen_first_look_before_the_tree_fix.json)): wide near: 20.1 dB against 17.5 untouched and 19.3 dark channel; wide middle: 18.1 dB against 15.8 untouched and 18.0 dark channel; wide far: 13.3 dB against 11.2 untouched and 13.8 dark channel; zoom near: 21.9 dB against 20.8 untouched and 20.9 dark channel; zoom middle: 20.1 dB against 18.3 untouched and 20.0 dark channel; zoom far: 12.7 dB against 10.8 untouched and 13.6 dark channel. That look showed trees against the sky left hazy in `shore`; the fix for it was then made and checked on `shore` and on made scenes. So `shore` is no longer strictly unseen for trees and masts. The mask that decides what counts as ground was corrected at the same time, which is why the untouched picture's numbers moved as well.

### Three clips used while building it ([scores](scores/tuned.json))

| **wide** | near | middle | far | edge |
| --- | --- | --- | --- | --- |
| Decoded, untouched | 21.4 dB, 7.0 | 19.7 dB, 7.3 | 16.4 dB, 9.1 | 15.3 dB, 11.9 |
| Local contrast (CLAHE) | 22.0 dB, 7.3 | 21.0 dB, 8.1 | 17.7 dB, 9.6 | 15.7 dB, 11.0 |
| Textbook dark channel | 22.5 dB, 8.3 | 20.9 dB, 8.2 | 17.8 dB, 10.3 | 15.4 dB, 12.1 |
| Astra ImageScout Rev3 | 21.5 dB, 7.1 | 19.8 dB, 7.3 | 16.4 dB, 9.1 | 15.3 dB, 12.1 |
| Motion Sketch Landscape | 21.7 dB, 7.1 | 20.2 dB, 7.2 | 16.8 dB, 9.3 | 15.3 dB, 11.6 |
| **Clear Air** | 24.0 dB, 5.7 | 22.0 dB, 6.4 | 16.8 dB, 9.8 | 15.0 dB, 12.9 |
| Exact inverse with the true air (not reachable) | 28.3 dB, 3.3 | 26.1 dB, 4.4 | 21.2 dB, 8.2 | 15.6 dB, 18.5 |

| **zoom** | near | middle | far | edge |
| --- | --- | --- | --- | --- |
| Decoded, untouched | 22.2 dB, 7.3 | 20.7 dB, 7.3 | 17.0 dB, 7.4 | 15.1 dB, 5.3 |
| Local contrast (CLAHE) | 21.9 dB, 7.6 | 21.1 dB, 8.1 | 18.7 dB, 8.9 | 14.5 dB, 5.8 |
| Textbook dark channel | 24.2 dB, 6.4 | 22.6 dB, 6.8 | 18.8 dB, 9.5 | 14.4 dB, 13.8 |
| Astra ImageScout Rev3 | 22.3 dB, 7.5 | 20.8 dB, 7.4 | 17.0 dB, 7.3 | 15.0 dB, 5.4 |
| Motion Sketch Landscape | 22.2 dB, 7.8 | 20.9 dB, 7.5 | 17.3 dB, 7.2 | 15.2 dB, 6.2 |
| **Clear Air** | 25.0 dB, 4.7 | 22.7 dB, 6.0 | 19.1 dB, 9.5 | 14.7 dB, 13.3 |
| Exact inverse with the true air (not reachable) | 28.3 dB, 3.3 | 26.7 dB, 4.2 | 21.3 dB, 7.9 | 16.4 dB, 11.0 |

| Cases won by Clear Air | against untouched | against dark channel |
| --- | --- | --- |
| wide, near | 16 of 18 | 15 of 18 |
| wide, middle | 17 of 18 | 13 of 18 |
| zoom, near | 14 of 18 | 12 of 18 |
| zoom, middle | 12 of 16 | 8 of 16 |
| wide, far | 9 of 15 | 5 of 15 |
| zoom, far | 6 of 6 | 4 of 6 |

### Where it is worse than the untouched picture

Lightly hazed zoomed views of deep shade (`lane` in light, dim and smoke, zoomed: up to 3.3 dB worse: too dark, slightly teal), dim haze and smoke in general, and the far edge. Pictures: [light haze, zoomed](sheets/lane_light_zoom.jpg), [smoke](sheets/lane_smoke.jpg), [fog banks](sheets/lane_patchy.jpg). For comparison, good cases: [heavy haze](sheets/lane_heavy.jpg), [trees against the sky](sheets/shore_light.jpg).

The computed haze follows the same law Clear Air assumes. These scores prove the arithmetic and the noise control. They do not prove the weather.

## Real footage

Three stretches cut from two screen recordings of real flights of 5 July 2026. The drone video in them had been compressed twice, and an older app had drawn green marks into it. Those marks and two thin lines were painted over from their surroundings before the test ([how](how/prepare_recording.py)); a few remain, and the mouse arrow is part of the recording. The "untouched" picture in the demo is that prepared clip. The recordings themselves were not changed.

- Hover, shimmer of still ground from frame to frame, in levels out of 255: untouched 0.53 / 0.53 / 0.69, cleared with steadying 0.81 / 0.87 / 0.84, cleared without it 2.31 / 2.53 / 2.00 (lake / skyline / cove).
- Small moving things put into those hovers keep 0.38 to 1.02 of their strength. The faint ones lose most ([list](logs/scores_hover.log)).
- Brightness [frame by frame](scores/brightness_frame_by_frame.json). The largest jumps are at zoom jumps: 27 levels at skyline frame 111 (10 in the source), 15 at frame 691 (5 in the source). Outside zoom jumps, damaged video and jumps in the source itself, the largest step is about 7.
- The detail law was fitted on the three clips above. On the two others its brightness limits hold; for colour they would be about one and a half times stricter ([numbers](scores/evidence_unseen.json)), so weak colour detail is amplified somewhat too much.

## Live over RTMP

The pinned media server (4.2.8), a recording published to `rtmp://127.0.0.1:1935/live/mavic3`, and the real app window, 46 seconds. The publisher was killed after 20 seconds and came back 8 seconds later. The app always worked on the newest frame (1159 decoded, 174 shown on this slow computer), dimmed the picture, said how old it was, and reconnected by itself ([receipt](app_runs/live_rtmp.json), [log](logs/rtmp_app.log)). This is not the aircraft or its radio link. Delay from camera to screen was not measured.

This test found a fault: the window recording skipped the time when no picture arrived, so a stall looked like smooth video. Fixed in the recorder that Clear Air and Fable View share, with a test.

## Checks

- Self-test: [all checks inside their limits](logs/selftest_cpu.log) on the reference path. Run it on the MacBook with `.venv/bin/python _ClearAir.py --selftest --device mps --require-mps`.
- Unit tests of the whole repository: [259 run, none failed, 11 skipped](logs/unit_tests.log). Skipped tests need an Apple GPU or files that are not here.
- Not run: anything on Apple hardware; the aircraft link; the flight catalogue of 14 July (its raw files are not in this checkout).

## Demo videos

Handed to the owner in the chat; not in this public repository.

```
3f0f96493d7902097985155eddcde1976af71aa4dc51eb3649929a40a237980c  Clear_Air_demo.mp4 (91 s; replay in the real app window, truth comparison, live RTMP, weak spots)
520210113a17b3b5fb404ffa5db0d91083b95b6465c307ffc0583d40164ce053  Clear_Air_uncut_minute_top_untouched_bottom_cleared.mp4
```

App receipts for each stretch are in [app_runs](app_runs/). The demo and the scores were made with commit `65ba2ce`; the recorder fix came after and changes no picture.

## Provenance

Scripts are in [how](how/) with `WORK`, `SCRATCH` and `REPO` in place of folder names. Python 3.11, torch 2.16.0, OpenCV 5.1.0, NumPy 2.4.6, FFmpeg 6.1.1. Exact encoder commands, controls and frame counts are in the score files.

```
1ae2d90f48ccf4b4fc6e2931c87e5fec431d84b8e03311fd22282984926908ae  _ClearAir.py
c7eb3f5b5b9ddaa18f35465de61e807628692e8d1428c22a8e689e94ddff9d30  clear_air_app.py
cee75bbc377ea2d034e44d7983dd612b917e1e3cc3c216f51888525f94b7e952  clear_air_atmosphere.py
f207dbb163eec16208d65b8979ef14e4e549fe4302e0e1d9da66340b12e7af60  clear_air_engine.py
c63a1b26950815ce61ffbd44bd5bcf8abcaf13840caa87e4301876a54359602e  clear_air_evidence.py
49de31e498243da26d98aac77fb0bdd702d07e70a24600d9e7a3bbc3ec1bbf0b  clear_air_memory.py
44a2aebcb3f69ee6c6ab3994f82517317fcd98cdb96feb27d633bf5d9520a02c  clear_air_ops.py
4397ee6aeaa19c5ebf1a255eecd055c673ade644eb665481295ef35f159fdea7  clear_air_selftest.py
1165c95c6eb2717e2345ba76f10051517898957694e7267042fe31396e829fc1  clear_air_validation.py
3c3fd57f220e24d2c51cbb62d4db12ae1b6daa5243936495d046c7a55291317c  fable_view_app.py
c5cd6d0c34748b6a0862b9995c9a8544b40439938898a6d4e6d06672342cb3e0  m5_field_launch.py
40ebff10c78decea12ee1c428ba8044dba0d61ca8508a3ef9efa34a210fc3567  tests/test_clear_air.py
```

| Clip | SHA-256 | Source |
| --- | --- | --- |
| lane | 09fb7ec60ec7ac66e041a6c55e92ca6fbe8f464de6eb550e45c1d7a4e94b70d6 | YouTube-UGC `Vlog_1080P-2cda`, 11 s to 15 s |
| shore | 105df5c9b5a081f312210245486e9d393e1efe661ae6fe095b4b7c114a1a102c | YouTube-UGC `Vlog_720P-11c5`, 0.5 s to 4.5 s |
| forest | 177abf1f9f04935baaf84273b36ff6dff00d522008e4ef0c17af41947822887b | YouTube-UGC `Vlog_2160P-0577`, 6.5 s to 15.7 s |
| houses | bf72ea16e28672872f7730b6872d883fb948dc61caf62c769306f40973337cae | YouTube-UGC `Vlog_2160P-0577`, 16.1 s to 19.9 s |
| ranch | b114c80c539b504c62a8749e74bd4dfa89d107c30d03100aef2036336c5d3608 | Netflix Chimera aerial, frames 300 to 539 (CC BY-NC-ND; no picture of it here) |
| skyline | 44703958eb40a886908c8b4a8179a70e8461db4e21b3aff2f290b642733c71d1 | `mac_screen_20260705_122938_20min.mov`, 943 s to 1023 s, prepared as above |
| cove | dfc16fe3de41b606f9278002f1dec42a469e300c2738c4bed4d0a3522a6d2583 | the same recording, 1030 s to 1195 s. Only chunks part-004 (d7faa71494315d9f...) and part-005 (c705d0f4893da377...) of it were fetched. |
| lake | 888c3d30d911399605df26860f77a4902f35942d795f1053621811c5d12c4680 | `mac_screen_20260705_124955_20min_continued.mov`, from the start (SHA-256 98fbfdfda65f6983f06dcd608c8d727b09a63ecfc6064b071625ecc687cdfe22) |

The pictures in [sheets](sheets/) are made from YouTube-UGC clips ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); lane: 'My Supercar Vlog: Helicopter Drone Fun' by Supercars of London; shore: 'LAGO DO MAICÁ SANTARÉM' by Lucas Campos). Haze was added, the clips were compressed again and processed.
