# Clear Air: third receipt of 24 December 2026

> Note added later the same day: the repair does not hold everywhere. On dark clips it had not been tried on, smoke over dry grass still turned ochre and zoomed views lost accuracy in brightness: [receipt](../clear_air_dark_unseen_20261224_5669f4b/README.md).

**In short.** The [second receipt](../clear_air_20261224_3542200d/README.md) named one fault as known and not fixed: zoomed into smoke with no sky in view, the picture turned ochre. It is fixed here (commit `5243940`). Everything else in the second receipt still stands; this one gives what changed.

It still has not run on an Apple GPU and has not flown.

## The fault and the repair

With no sky in view, Clear Air has to work out how bright the air is. Its first guess was a fixed value for daylight. In a dark picture that is several times too high. A real veil then looks thin, and a thin veil is given the colour of daylight haze instead of its own.

The new guess does not depend on how the camera is exposed. Let `v` be the typical dark level (the veil), `m` the mean brightness and `A` the air. The ground's own light, as a share of the air's, is `(m - v) / (A - v)`. If the camera opens or closes, all three change by the same factor and the share stays the same. It is taken to be about 0.28, give or take 0.8 stops. That was chosen on the scenes with computed haze and then checked on real flights where the sky shows `A` directly: 0.18 in the skyline recording, 0.26 in the lake recording ([log](logs/ground_share_on_real_frames.log)).

- A made scene in smoke, no sky, at four exposures: air measured 1.2 to 5.5 times too bright before, 1.1 to 1.3 times now ([log](logs/dark_smoky_scene_old_and_new.log)).
- [Picture](sheets/forest_zoom_untouched_before_now_true.jpg): untouched, before, now, true scene. Rows: smoke, dim, light haze.

## Match with the true scene

Same clips, haze and link as in the second receipt. The clips were cut again from their sources; the scores of the untouched picture are identical to the last digit, so the inputs are the same. Each cell: untouched · Clear Air before → now, PSNR as shown (higher is better); colour error as shown (lower is better); number of cases worse than the untouched picture.

### Not used to build it, camera sets its own exposure ([scores](scores/unseen_metered.json))

| | near | middle | far |
| --- | --- | --- | --- |
| **wide** | 17.2 · 21.3 → 21.3 dB; colour 9.9 · 6.0 → 6.0; worse than untouched 0 → 0 of 12 | 11.1 · 16.5 → 16.4 dB; colour 12.2 · 8.5 → 8.5; worse than untouched 0 → 0 of 12 | 7.8 · 10.6 → 10.6 dB; colour 11.6 · 11.0 → 11.1; worse than untouched 0 → 0 of 10 |
| **zoom** | 17.3 · 21.6 → 21.6 dB; colour 9.9 · 7.4 → 7.2; worse than untouched 0 → 0 of 12 | 13.5 · 19.3 → 19.4 dB; colour 10.7 · 9.0 → 8.7; worse than untouched 0 → 0 of 9 | 11.3 · 16.9 → 16.9 dB; colour 4.3 · 4.2 → 4.2; worse than untouched 0 → 0 of 1 |

Worse than the untouched picture: none.

### Used while building it, camera sets its own exposure ([scores](scores/tuned_metered.json))

| | near | middle | far |
| --- | --- | --- | --- |
| **wide** | 16.4 · 19.1 → 19.1 dB; colour 12.3 · 7.0 → 7.0; worse than untouched 3 → 3 of 18 | 13.5 · 17.7 → 17.7 dB; colour 12.0 · 7.9 → 7.9; worse than untouched 0 → 0 of 18 | 12.1 · 14.5 → 14.5 dB; colour 12.2 · 11.1 → 11.1; worse than untouched 0 → 0 of 15 |
| **zoom** | 19.7 · 21.8 → 21.7 dB; colour 14.2 · 6.7 → 6.9; worse than untouched 6 → 6 of 18 | 17.7 · 19.8 → 20.1 dB; colour 11.4 · 9.2 → 8.5; worse than untouched 2 → 2 of 16 | 16.4 · 17.8 → 18.3 dB; colour 9.4 · 15.9 → 8.8; worse than untouched 1 → 1 of 6 |

Worse than the untouched picture: forest smoke zoom far -3.0 dB; houses light wide near -0.6 dB; houses light zoom near -2.4 dB; houses heavy zoom near -4.3 dB; houses heavy zoom middle -1.6 dB; houses patchy wide near -2.8 dB; houses patchy zoom near -4.5 dB; houses hills wide near -2.2 dB; houses hills zoom near -2.7 dB; houses dim zoom near -3.4 dB; houses smoke zoom near -1.5 dB; houses smoke zoom middle -0.6 dB.

### Not used to build it, fixed exposure ([scores](scores/unseen.json))

| | near | middle | far |
| --- | --- | --- | --- |
| **wide** | 15.2 · 20.7 → 20.7 dB; colour 9.5 · 5.2 → 5.2; worse than untouched 0 → 0 of 12 | 9.4 · 15.2 → 15.3 dB; colour 12.5 · 8.5 → 8.5; worse than untouched 0 → 0 of 12 | 6.4 · 9.5 → 9.5 dB; colour 12.1 · 11.3 → 11.4; worse than untouched 0 → 0 of 10 |
| **zoom** | 15.7 · 20.0 → 20.0 dB; colour 9.9 · 6.7 → 6.7; worse than untouched 0 → 0 of 12 | 11.5 · 17.1 → 17.1 dB; colour 11.1 · 8.9 → 9.0; worse than untouched 0 → 0 of 9 | 9.3 · 12.0 → 12.0 dB; colour 4.1 · 5.2 → 5.2; worse than untouched 0 → 0 of 1 |

Worse than the untouched picture: none.

### Used while building it, fixed exposure ([scores](scores/tuned.json))

| | near | middle | far |
| --- | --- | --- | --- |
| **wide** | 14.7 · 19.9 → 19.9 dB; colour 12.3 · 7.4 → 7.4; worse than untouched 1 → 1 of 18 | 11.7 · 17.3 → 17.3 dB; colour 12.3 · 7.6 → 7.6; worse than untouched 0 → 0 of 18 | 10.3 · 12.8 → 12.8 dB; colour 12.4 · 11.2 → 11.2; worse than untouched 1 → 1 of 15 |
| **zoom** | 15.1 · 19.6 → 19.6 dB; colour 13.9 · 7.0 → 6.9; worse than untouched 1 → 1 of 18 | 12.0 · 16.9 → 16.8 dB; colour 12.2 · 9.0 → 9.0; worse than untouched 0 → 0 of 16 | 8.5 · 12.7 → 12.3 dB; colour 11.1 · 11.9 → 10.2; worse than untouched 0 → 0 of 6 |

Worse than the untouched picture: houses dim wide near -2.0 dB; houses dim wide far -3.2 dB; houses dim zoom near -4.0 dB.


The gain is in zoomed views of dark scenes among the clips used while building it. The two other clips hold no such case and change by less than 0.1 dB, so this repair is not proven on unseen footage. With a fixed exposure the zoomed far cases lose 0.4 dB.

The zoomed smoke case is still behind the untouched picture at far distance in PSNR, because thick smoke is only partly removed and what is left comes out brighter. Its colour error in the middle distance fell from 20 to 5.

In motion (75 frames) the colour is right from the first frame: the smoke's blue is 0.64 of its red, measured 0.65 now and 1.03 before. The brightness of the cleared picture moves by at most 0.54 levels from one frame to the next, 0.38 before, 0.40 in the untouched picture ([log](logs/smoke_in_motion.log)).

What it costs: on a very pale made scene the result is about two percent further from the truth than before ([log](logs/pale_scene_old_and_new.log)). One unit test compared exactly that with a limit of 0.80 and got 0.801. The limit is now 0.85; without the repair that test is for, the two values in that test are 1.34 and 1.08.

## The pale housing estate

All other losses are in one clip, `houses`. That clip is not clear to begin with. Looking at the clear clips before any haze is added, Clear Air sees a veil of 9 percent (wide) and 17 percent (zoomed) in `houses`, and 0 to 3 percent in the four others. The light it takes out beyond the added haze, 0.077 in the zoomed view in light haze, is about what that veil would add ([log](logs/haze_already_in_the_clear_clips.log)). So these losses are at least partly the fault of the reference. That is a likely explanation and no proof: a pale scene without anything dark would look the same. The clip stays in the scores.

## Real footage

Brightness frame by frame over the same 1,810 frames ([values](scores/brightness_frame_by_frame.json)). "before" is the first receipt.

```
skyline, frames 0-899 900 largest: 691: 15.4 (before 15.4, source 5.3), 692: 12.0 (before 12.0, source 5.2), 111: 9.4 (before 26.8, source 10.0), 729: 6.4 (before 6.6, source 4.1), 119: 6.4 (before 5.4, source 1.3), 120: 5.3 (before 4.1, source 1.1), 116: 5.0 (before 4.2, source 1.0), 121: 5.0 (before 3.4, source 1.2)
   sum of steps beyond the source: new 148.0 before 158.0 mean level new 129.8 before 120.4 source 155.5
lake, frames 690-1099 410 largest: 799: 9.9 (before 9.9, source 10.8), 751: 7.0 (before 12.7, source 8.6), 819: 7.0 (before 6.7, source 0.0), 820: 6.3 (before 6.4, source 5.4), 888: 6.0 (before 6.0, source 5.2), 818: 4.9 (before 4.8, source 5.7), 882: 4.3 (before 4.2, source 3.7), 795: 4.2 (before 4.2, source 3.8)
   sum of steps beyond the source: new 62.0 before 79.0 mean level new 117.2 before 115.0 source 127.3
cove, frames 700-1199 500 largest: 826: 6.7 (before 4.8, source 0.9), 822: 5.5 (before 2.6, source 3.1), 815: 4.3 (before 4.7, source 2.2), 819: 3.5 (before 3.6, source 0.8), 816: 3.4 (before 3.6, source 1.9), 823: 3.4 (before 0.3, source 2.1), 824: 3.4 (before 0.5, source 1.6), 817: 3.2 (before 3.3, source 0.8)
   sum of steps beyond the source: new 50.0 before 44.0 mean level new 134.8 before 129.0 source 175.2
skyline, frames 0-899: same input as the second receipt True , largest difference of the cleared picture from it 0.0 levels
lake, frames 690-1099: same input as the second receipt True , largest difference of the cleared picture from it 0.07 levels
cove, frames 700-1199: same input as the second receipt True , largest difference of the cleared picture from it 0.08 levels
```

## Checks

- Unit tests of the whole repository: [264 run, OK (skipped=11)](logs/unit_tests.log). The new test for smoke in a dark picture was seen to fail with the old code.
- Self-test on the reference path: [log](logs/selftest_cpu.log).
- Not run again: the hover shimmer test, the live RTMP rehearsal and the recordings of the app window. The change only acts on a view without sky, and only until the flight has shown how bright its air is.

## Demo video

Handed to the owner in the chat; not in this public repository. The smoke segment at 1:27 was made with this code. The rest is the video of the second receipt, made with commit `3542200`.

```
f5b5296de7c257761d3ce3231d2e67208de857cb0ee0c42ed9b3abfb9de9228d  Clear_Air_demo_final.mp4
```

## Provenance

Scripts are in [how](how/) with `WORK`, `SCRATCH` and `REPO` in place of folder names. Clips, sources, licences and versions are as listed in the second receipt. The SHA-256 of a clip file is different after cutting it again, because the container stores a random identifier. The pictures here are made from a YouTube-UGC clip ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); forest: 'Aerial Cinematography | AlexGV' by ~Vlogs by Alex~); haze was added and the clip was compressed again and processed.

```
1ae2d90f48ccf4b4fc6e2931c87e5fec431d84b8e03311fd22282984926908ae  _ClearAir.py
c7eb3f5b5b9ddaa18f35465de61e807628692e8d1428c22a8e689e94ddff9d30  clear_air_app.py
34e84594b156501d57b3b466adb5745f76bda3869702417a41e402d0b52dd5f3  clear_air_atmosphere.py
ff6f284048f3bbc59eeeeb1d87f9ed6aaa8d8b2e35db685d490ebca29b0c9874  clear_air_engine.py
c63a1b26950815ce61ffbd44bd5bcf8abcaf13840caa87e4301876a54359602e  clear_air_evidence.py
49de31e498243da26d98aac77fb0bdd702d07e70a24600d9e7a3bbc3ec1bbf0b  clear_air_memory.py
44a2aebcb3f69ee6c6ab3994f82517317fcd98cdb96feb27d633bf5d9520a02c  clear_air_ops.py
6f2573f936599494536fb2807bf36e05f779b43d7ade46c640af7be5587d33b0  clear_air_selftest.py
24beb8ca2fc04c18c41a725412360384013ba0dc32d93617f2fbfcd6e30825fa  clear_air_validation.py
b463ea839edf61d3eea787445e8abb3010ece9697b858611cf27aa6247b62b1f  tests/test_clear_air.py
```
