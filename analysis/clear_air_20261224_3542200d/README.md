# Clear Air: second receipt of 24 December 2026

> The ochre picture in zoomed smoke described below is repaired in the [third receipt](../clear_air_20261224_5243940/README.md). The rest stands.

**In short.** Clear Air takes haze out of the live picture by measuring the air from the picture itself. This receipt replaces the scores of the [first one](../clear_air_20261224_65ba2cec/README.md). While re-checking that one I found that its score was unfair in one direction and blind in another, and behind it three real faults in the picture. All three are fixed here (commit `3542200`), and everything was run again.

On the two clips that were not used to build it, with a camera that sets its own exposure, the cleared picture is closer to the real scene than the untouched one in every scored near, middle and far case. On the three clips used while building it, it is not: see the list under that table.

It is no clean sweep: at far distance in wide views the textbook method is ahead, and pale scenes come out too dark.

**Not done.** It has not run on an Apple GPU, so its speed on the MacBook is unknown, and it has not flown. Everything here ran on a Linux computer with four processor cores and no GPU, where the Metal kernels were compiled as C++ and run on the processor. Frame times in these files say nothing about the MacBook.

## What was wrong, and what changed

1. **The score.** The first receipt gave every method the best tone curve fitted to the true scene before comparing. In even haze that curve alone takes the haze out of the *untouched* picture, so the untouched picture looked far better than what you see on the screen. The table now has both numbers. The computed haze was also only ever added, so it made the picture brighter than a real camera would leave it, and that hid a cleared picture that was too dark. `--metered` now holds the hazy picture at the brightness an automatic exposure would.
2. **Too dark.** With such a camera the cleared picture came out too dark, because the camera had closed down for the haze. At least three quarters of that light, in stops, is now given back.
3. **Smoke had the wrong colour.** Without a skyline the air was read up to three quarters too bright. It is now read off the band where the ground is lost. On 6,279 frames of real flight video that rule fired once, on a frame with a clear sky in view, where the sky decides anyway ([log](logs/smoke_rule_on_real_frames.log)). So nothing changes there.
4. **A black and orange flash** for one frame after a zoom jump. Mean brightness jumped by 27 levels at that frame; now by 9 (the untouched picture jumps by 10).

The first receipt said that lightly hazed zoomed views of deep shade (`lane`) come out up to 3.3 dB worse and too dark. That was the fitted tone curve, not the picture. As shown, they are better than the untouched picture.

## Match with the true scene

Clear clips had haze added by the haze law, were sent through H.264 at the drone link's rate (5.5 Mbit/s, one key frame in 60), and were cleared. Each cell: PSNR as shown / PSNR after the best tone curve fitted to the truth, higher is better; then colour error as shown (CIELAB, lower is better). `near` keeps more than 60 percent of the light, `middle` 30 to 60, `far` 12 to 30. Wide is the whole picture, zoom is a crop with no sky and little depth. Six kinds of air: light, heavy, patchy, hills, dim, smoke.

### Not used to build it, camera sets its own exposure ([scores](scores/unseen_metered.json))

| **wide** | near | middle | far |
| --- | --- | --- | --- |
| Decoded, untouched | 17.2 / 18.1 dB, 9.9 | 11.1 / 15.6 dB, 12.2 | 7.8 / 10.3 dB, 11.6 |
| Local contrast (CLAHE) | 19.1 / 18.4 dB, 9.9 | 12.7 / 16.9 dB, 12.2 | 8.9 / 12.4 dB, 11.6 |
| Textbook dark channel | 15.5 / 19.6 dB, 9.5 | 15.2 / 17.8 dB, 15.5 | 12.2 / 12.8 dB, 21.1 |
| Astra ImageScout Rev3 | 17.9 / 18.1 dB, 9.7 | 11.7 / 15.7 dB, 12.4 | 8.1 / 10.3 dB, 12.1 |
| Motion Sketch Landscape | 20.0 / 18.2 dB, 8.8 | 11.9 / 16.1 dB, 12.6 | 7.8 / 10.7 dB, 13.3 |
| **Clear Air** | 21.3 / 20.6 dB, 6.0 | 16.5 / 18.1 dB, 8.5 | 10.6 / 12.3 dB, 11.0 |

| **zoom** | near | middle | far |
| --- | --- | --- | --- |
| Decoded, untouched | 17.3 / 21.8 dB, 9.9 | 13.5 / 18.9 dB, 10.7 | 11.3 / 13.6 dB, 4.3 |
| Local contrast (CLAHE) | 19.4 / 19.5 dB, 10.0 | 14.8 / 16.9 dB, 10.8 | 13.7 / 18.1 dB, 4.4 |
| Textbook dark channel | 15.8 / 21.9 dB, 8.5 | 16.2 / 20.3 dB, 11.5 | 13.8 / 16.6 dB, 4.4 |
| Astra ImageScout Rev3 | 17.4 / 22.0 dB, 9.8 | 14.1 / 19.0 dB, 10.8 | 11.6 / 13.7 dB, 4.2 |
| Motion Sketch Landscape | 21.1 / 21.7 dB, 8.7 | 16.0 / 19.2 dB, 10.5 | 11.7 / 13.7 dB, 4.0 |
| **Clear Air** | 21.6 / 23.0 dB, 7.4 | 19.3 / 20.6 dB, 9.0 | 16.9 / 16.7 dB, 4.2 |

| Cases where Clear Air is closer to the truth | than untouched | than dark channel | than CLAHE | than Landscape | than dark channel, tone matched |
| --- | --- | --- | --- | --- | --- |
| wide, near | 12 of 12 | 12 | 10 | 9 | 6 |
| wide, middle | 12 of 12 | 9 | 12 | 12 | 6 |
| wide, far | 10 of 10 | 3 | 10 | 10 | 4 |
| zoom, near | 12 of 12 | 12 | 9 | 7 | 7 |
| zoom, middle | 9 of 9 | 9 | 9 | 7 | 6 |
| zoom, far | 1 of 1 | 1 | 1 | 1 | 1 |

Worse than the untouched picture as shown: none.

Two clips are a small sample, and `shore` was looked at once for the fix for trees against the sky (first receipt).

### Used while building it, camera sets its own exposure ([scores](scores/tuned_metered.json))

| **wide** | near | middle | far |
| --- | --- | --- | --- |
| Decoded, untouched | 16.4 / 21.4 dB, 12.3 | 13.5 / 19.7 dB, 12.0 | 12.1 / 16.4 dB, 12.2 |
| Local contrast (CLAHE) | 17.1 / 22.3 dB, 12.3 | 15.0 / 21.1 dB, 12.0 | 13.0 / 17.9 dB, 12.2 |
| Textbook dark channel | 16.0 / 22.5 dB, 12.9 | 15.4 / 21.0 dB, 17.2 | 13.9 / 17.8 dB, 21.4 |
| Astra ImageScout Rev3 | 17.6 / 21.5 dB, 12.1 | 14.5 / 19.8 dB, 12.1 | 12.7 / 16.4 dB, 12.5 |
| Motion Sketch Landscape | 17.7 / 21.7 dB, 12.1 | 14.7 / 20.2 dB, 12.7 | 12.5 / 16.8 dB, 13.2 |
| **Clear Air** | 19.1 / 23.8 dB, 7.0 | 17.7 / 22.0 dB, 7.9 | 14.5 / 17.3 dB, 11.1 |

| **zoom** | near | middle | far |
| --- | --- | --- | --- |
| Decoded, untouched | 19.7 / 22.1 dB, 14.2 | 17.7 / 20.4 dB, 11.4 | 16.4 / 16.7 dB, 9.4 |
| Local contrast (CLAHE) | 20.1 / 22.3 dB, 14.2 | 18.4 / 21.4 dB, 11.4 | 16.5 / 18.3 dB, 9.4 |
| Textbook dark channel | 14.0 / 24.0 dB, 12.5 | 14.6 / 22.3 dB, 12.5 | 15.9 / 18.6 dB, 13.9 |
| Astra ImageScout Rev3 | 19.3 / 22.3 dB, 14.1 | 18.1 / 20.6 dB, 11.6 | 16.9 / 16.8 dB, 9.9 |
| Motion Sketch Landscape | 20.9 / 22.3 dB, 13.6 | 17.9 / 20.6 dB, 12.1 | 15.6 / 17.0 dB, 10.9 |
| **Clear Air** | 21.8 / 24.7 dB, 6.7 | 19.8 / 22.4 dB, 9.2 | 17.8 / 18.4 dB, 15.9 |

| Cases where Clear Air is closer to the truth | than untouched | than dark channel | than CLAHE | than Landscape | than dark channel, tone matched |
| --- | --- | --- | --- | --- | --- |
| wide, near | 15 of 18 | 12 | 15 | 12 | 15 |
| wide, middle | 18 of 18 | 12 | 15 | 16 | 13 |
| wide, far | 15 of 15 | 7 | 13 | 14 | 4 |
| zoom, near | 12 of 18 | 18 | 12 | 11 | 13 |
| zoom, middle | 14 of 16 | 16 | 12 | 11 | 7 |
| zoom, far | 5 of 6 | 5 | 6 | 5 | 3 |

Worse than the untouched picture as shown: houses light wide near -0.6 dB; houses patchy wide near -2.8 dB; houses hills wide near -2.2 dB; houses light zoom near -2.3 dB; houses heavy zoom near -4.4 dB; houses patchy zoom near -4.5 dB; houses hills zoom near -2.7 dB; houses dim zoom near -3.4 dB; houses smoke zoom near -1.3 dB; houses heavy zoom middle -1.7 dB; houses smoke zoom middle -0.5 dB; forest smoke zoom far -2.2 dB.

`houses` is a pale scene, and pale ground partly reads as haze: [the worst of them](sheets/worse_houses_heavy_zoom.jpg). [Smoke over the zoomed forest](sheets/worse_forest_smoke_zoom.jpg) turns ochre. The cause is known and not fixed: the picture is dark, there is no sky and no place where the ground is lost, so the app falls back on its usual brightness for air (0.55 in linear light, where 99.5 percent of this picture is below 0.12). The smoke then counts as a thin veil, and a thin veil gets the colour of daylight haze instead of its own. A repair changes the air in every view without sky, so it needs the whole set of scores and real recordings again.

### Fixed exposure, as in the first receipt

- Not used to build it ([scores](scores/unseen.json)), untouched → cleared, dB as shown: wide near 15.2 → 20.7, middle 9.4 → 15.2, far 6.4 → 9.5; zoom near 15.7 → 20.0, middle 11.5 → 17.1, far 9.3 → 12.0.
- Used while building it ([scores](scores/tuned.json)): wide near 14.7 → 19.9, middle 11.7 → 17.3, far 10.3 → 12.8; zoom near 15.1 → 19.6, middle 12.0 → 16.9, far 8.5 → 12.7.
- The same two sets with the code of the first receipt: [unseen](scores/before_unseen_code_65ba2ce.json) wide near 15.2 → 21.2, middle 9.4 → 15.7, far 6.4 → 9.8; zoom near 15.7 → 22.6, middle 11.5 → 18.8, far 9.3 → 14.8; [tuned](scores/before_tuned_code_65ba2ce.json) wide near 14.7 → 18.6, middle 11.7 → 16.3, far 10.3 → 12.3; zoom near 15.1 → 18.9, middle 12.0 → 16.5, far 8.5 → 14.3. 

### What the changes bought

Camera sets its own exposure, code of the first receipt → this code, dB as shown ([unseen](scores/before_unseen_metered_code_65ba2ce.json), [tuned](scores/before_tuned_metered_code_65ba2ce.json)):

- Not used to build it: wide near 21.3 → 21.3, middle 16.5 → 16.5, far 10.6 → 10.6; zoom near 21.2 → 21.6, middle 19.2 → 19.3, far 16.9 → 16.9; worse than untouched in 0 → 0 scored places.
- Used while building it: wide near 18.1 → 19.1, middle 16.7 → 17.7, far 13.7 → 14.5; zoom near 20.6 → 21.8, middle 18.7 → 19.8, far 17.7 → 17.8; worse than untouched in 21 → 12 scored places.

So the changes help the clips they were made on by about 1 dB and do next to nothing on the two others, apart from zoomed views up close. With a fixed exposure they cost 0.5 dB (wide, near) to 2.8 dB (zoomed, far) on the two others. A drone camera left on automatic sets its own exposure, so that case was given priority.

The textbook dark channel is ahead at far distance in wide views. It pays for that with a dark, strongly coloured picture; the colour errors show it.

The computed haze follows the same law Clear Air assumes. These scores prove the arithmetic and the noise control. They do not prove the weather.

Pictures: [heavy haze](sheets/lane_heavy.jpg), [smoke](sheets/lane_smoke.jpg), [smoke without a skyline](sheets/houses_smoke.jpg), [a shore](sheets/shore_heavy.jpg), [fog banks, only thinned](sheets/lane_patchy.jpg).

## Real footage

The same three stretches as in the first receipt: two screen recordings of real flights of 5 July 2026, compressed twice, with green marks of an older app painted over ([how](../clear_air_20261224_65ba2cec/how/prepare_recording.py)). The recordings themselves were not changed.

- Hover, shimmer of still ground from frame to frame, in levels out of 255: untouched 0.53 / 0.53 / 0.69, cleared with steadying 0.84 / 0.91 / 0.94, cleared without it 2.40 / 2.68 / 2.33 (lake / skyline / cove).
- Small moving things put into those hovers keep 0.38 to 1.02 of their strength. The faint ones lose most ([list](logs/scores_hover.log)). Switch Steady off when looking for one.
- Brightness [frame by frame](scores/brightness_frame_by_frame.json), 1,810 frames. Largest step now 15 levels at skyline frame 691, a zoom jump (5 in the source). Steps beyond those of the source, summed: skyline 158 → 148, lake 79 → 62, cove 44 → 50. The cove got slightly worse in one fast stretch (frames 822 to 826).
- Lake frame 751 (two scene changes in two frames) still has dark treetops for one frame.

## Live over RTMP, with this code

The pinned media server (4.2.8), a recording published to `rtmp://127.0.0.1:1935/live/mavic3`, and the real app window, 47 seconds. The publisher was killed after 20 seconds and came back 8 seconds later. The app worked on the newest frame (1170 decoded, 151 shown on this slow computer), dimmed the picture, said how old it was, and reconnected by itself ([receipt](app_runs/live_rtmp.json), [log](logs/rtmp_app.log)). This is not the aircraft or its radio link. Delay from camera to screen was not measured.

## Checks

- Self-test: [log](logs/selftest_cpu.log), on the reference path. Run it on the MacBook with `.venv/bin/python _ClearAir.py --selftest --device mps --require-mps`.
- Unit tests of the whole repository: [263 run, OK (skipped=11)](logs/unit_tests.log). Skipped tests need an Apple GPU or files that are not here. The tests for the flash and for the light given back were seen to fail without their fix.
- Not run: anything on Apple hardware; the aircraft link; the flight catalogue of 14 July (its raw files are not in this checkout).

## Demo videos

Handed to the owner in the chat; not in this public repository.

```
737a357628a6bc608047419138302b3b1ea92cb4f19dd8429bbf42e2d6915e47  Clear_Air_demo_second_version.mp4
cbbb805f89e1c6ee4b341dd2eb422ab69cecce54e600d504aa62e08909cd6102  Clear_Air_uncut_minute_second_version.mp4
```

App receipts for each stretch are in [app_runs](app_runs/). Everything was made with the code below.

## Provenance

Scripts are in [how](how/) with `WORK`, `SCRATCH` and `REPO` in place of folder names. Python 3.11, torch 2.16.0, OpenCV 5.1.0, NumPy 2.4.6, FFmpeg 6.1.1. Exact encoder commands, controls and frame counts are in the score files.

```
1ae2d90f48ccf4b4fc6e2931c87e5fec431d84b8e03311fd22282984926908ae  _ClearAir.py
c7eb3f5b5b9ddaa18f35465de61e807628692e8d1428c22a8e689e94ddff9d30  clear_air_app.py
de105e9f6bb0bb7378a95e4151679096cd5d9f420effbfa3aaa1c53ec5504f86  clear_air_atmosphere.py
ff6f284048f3bbc59eeeeb1d87f9ed6aaa8d8b2e35db685d490ebca29b0c9874  clear_air_engine.py
c63a1b26950815ce61ffbd44bd5bcf8abcaf13840caa87e4301876a54359602e  clear_air_evidence.py
49de31e498243da26d98aac77fb0bdd702d07e70a24600d9e7a3bbc3ec1bbf0b  clear_air_memory.py
44a2aebcb3f69ee6c6ab3994f82517317fcd98cdb96feb27d633bf5d9520a02c  clear_air_ops.py
6f2573f936599494536fb2807bf36e05f779b43d7ade46c640af7be5587d33b0  clear_air_selftest.py
24beb8ca2fc04c18c41a725412360384013ba0dc32d93617f2fbfcd6e30825fa  clear_air_validation.py
3c3fd57f220e24d2c51cbb62d4db12ae1b6daa5243936495d046c7a55291317c  fable_view_app.py
c5cd6d0c34748b6a0862b9995c9a8544b40439938898a6d4e6d06672342cb3e0  m5_field_launch.py
1087a2317ee94658282d6b096b91c48264821d0f06907a0eb5bc65c118974704  tests/test_clear_air.py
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

The pictures in [sheets](sheets/) are made from YouTube-UGC clips ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); lane: 'My Supercar Vlog: Helicopter Drone Fun' by Supercars of London; shore: 'LAGO DO MAICÁ SANTARÉM' by Lucas Campos; forest and houses: 'Aerial Cinematography | AlexGV' by ~Vlogs by Alex~). Haze was added, the clips were compressed again and processed.
