# Experiment receipt: Clear Air finds the colour of the air by itself

Status: `FAIL` against the marks written down beforehand. The third and last exam, on five places never used before, is better than the old code in every row for brightness and in four of five for colour, but it does not meet all four marks. The new code stays because the pictures are closer to the truth on average; that is a judgement, not a passed gate.

Date/time and timezone: 24 December 2026, 11:50 to 16:00 UTC
Operator/agent: Claude Code
Objective: repair the failures of the [dark-clip receipt](../clear_air_dark_unseen_20261224_5669f4b/README.md): smoke over warm ground turns ochre, dark scenes are shown too bright.
Hypothesis: if the colour of the air is measured from the variety of the ground instead of assumed, colour gets better on places the code has not seen, and nothing else gets worse.
Claim this run is allowed to support: how old and new code compare on computed haze over these clips, and that brightness and colour stay as steady as before on two real recordings.
Claims explicitly out of scope: speed on the MacBook, real smoke, real flight, night footage.

## What changed

1. **Colour of the air** (`veil_colour`). In every window the dark level holds the air's light and a little of the ground's. The ground has a different colour in every window, the air has the same. The lines from each window's mean through its dark level meet in the colour of the air. How far to follow the lines is found by where they agree best.
2. **What it can be** (`air_colour`). That colour is weighed against three explanations: daylight haze; other air, which runs from blue to brown and is never green; or the ground itself.
3. **What is taken out** (`AS_SEEN`). A third of the way, light is taken out in the colour it was seen in. See "Colour slid" below.
4. **Colour far away** (`COLOUR_DOUBT`). Behind thick air, broad colour is shown only as far as it exceeds what a wrong air colour would cause.
5. **Brightness** (`_measure_tone`). The cleared ground is never shown brighter than it was decoded.

## Provenance

| Item | Path or identity | SHA-256 |
|---|---|---|
| Flight catalog | not used | |
| Baseline, `clear_air_atmosphere.py` | commit `5669f4b` | `34e84594b156501d57b3b466adb5745f76bda3869702417a41e402d0b52dd5f3` |
| Baseline, `clear_air_engine.py` | commit `5669f4b` | `ff6f284048f3bbc59eeeeb1d87f9ed6aaa8d8b2e35db685d490ebca29b0c9874` |
| First try, `clear_air_atmosphere.py` | not kept; changes 1, 4, 5 and a weaker form of 2 | `1c30dfd8bdad0d5a1f017afd899a9256a1ea491ca46a0904b33d911f3734240c` |
| Second try, `clear_air_atmosphere.py` | commit `2d0cb04`, without change 3 | `a38886f26de5651f5e64b2efc2d705b6e52174e265d763bac02135b065bfaba0` |
| Candidate, `clear_air_atmosphere.py` | commit `9bb42c6` | `ec44156cbef503e036a4918a47acc7fb1acf48d21e30648dd7833d3f9812c12f` |
| Candidate, `clear_air_engine.py` | commit `9bb42c6` | `d3899db6332dcaba804f3fba8616bff13017d50435431afb25d75e48a6ddd2a1` |
| Shared: `clear_air_memory.py` | same in all | `49de31e498243da26d98aac77fb0bdd702d07e70a24600d9e7a3bbc3ec1bbf0b` |
| Shared: `clear_air_ops.py` | same in all | `44a2aebcb3f69ee6c6ab3994f82517317fcd98cdb96feb27d633bf5d9520a02c` |
| Validator, `clear_air_validation.py` | same in all | `24beb8ca2fc04c18c41a725412360384013ba0dc32d93617f2fbfcd6e30825fa` |

Scene catalog ID(s): none
Sources: YouTube-UGC, crf 10 copies, cut with FFmpeg and scaled to at most 1920 wide. The start second is the last column. The score files hold the hash of every cut clip.

| Exam | Place | File | SHA-256 of the file | from |
|---|---|---|---|---|
| 1 | pitch | `Sports_2160P-3d85` | `8a8ba44ce44536836f29268f672c7d35832858cd8bc5390e820c353a6a0f8ee4` | 14 s |
| 1 | earth | `Sports_720P-4b69` | `569d25df51aab0fe4b4322ca9fe85629f798a988c63e9cd31a85bb93ac215396` | 7 s |
| 1 | track | `Sports_2160P-0455` | `99ae381399278277d295602a3ce652e7dc6eab4bedb92850391f5fe21336538d` | 7 s |
| 1 | palms | `Sports_2160P-4e9f` | `2b0991dcbb61f0a081325e1a77fa1a64ae4915336440805f2e39d158da950da3` | 7 s |
| 1 | reef | `Vlog_2160P-4655` | `d48edeb876791becbd72a04611cfedc551ddff3a14252d2f8d86f68dc6bb5229` | 7 s |
| 2 | football | `Sports_2160P-5ef3` | `21bc6c6a791d07e9268d5d58e0a981d9a9987bcacbcbbda72dc7908371f226f3` | 7 s |
| 2 | road | `Vlog_1080P-4f26` | `8a086b4496d4b1e88ba090648cff13271855a84ae6a853aeada4c74693789fa6` | 14 s |
| 2 | meadow | `Vlog_2160P-4419` | `635ee9569bb1b9b18f586dde9631f7a22f298b9780386bdba238be2162ce0b64` | 4 s |
| 2 | dryfield | `Sports_720P-17fb` | `7d3657e691c9a5655eeb082080aa6ef0c7132490be72efd69eafb489c1c803ef` | 0.5 s |
| 2 | lawn | `Vlog_1080P-5904` | `d2bd310700aa6d2e2f96d7d4672d2dfcaadb23f7510f3099b2b7f5e1f719042c` | 14 s |
| 3 | soil | `Vlog_1080P-62fc` | `83d89aea1fa3ba2a7947bcb9918062f780238c56efa4839854f36d1504370ba0` | 1 s |
| 3 | woods | `Vlog_2160P-6629` | `149de2f9755a2c69b62ea00c0d1b7e069b5afb47fc71fef1b8083ed3f99def0e` | 0.5 s |
| 3 | field | `Sports_1080P-15d1` | `2a9c843fda39aaa06ac14c616a30fb3b89e1cac3e08398ac12e367eae27cb1d8` | 7 s |
| 3 | infield | `Sports_1080P-0d0c` | `9f343545eafcbda0965296eafcad000ad86444ba394c5e417a2d84c13c49b6ef` | 7 s |
| 3 | rally | `Sports_1080P-7584` | `fa5cd5b94fbeeb45427b0cde36da86c6663def6ad1a16de2d539425e2fa1ef4e` | 14 s |

These are ordinary clips, not drone clips. The places were chosen from thumbnails for their ground, before anything was scored; two of exam 2 were replaced before scoring ([places](logs/exam2_places.txt)). The dark cases are those of the earlier receipt; their score files show the same decoded input.

Real recordings: two screen recordings by the owner, cropped to the live picture (`803daf3e…`, 600 frames from the start; `63819d33…`, 400 frames from frame 700, both at 15 frames a second). Their pictures are not in this repository.

Decoded source PTS / ROI / frame budget: 40 frames per case, 3 of them scored. Wide is the whole frame; zoom is its lower middle.
Derived-fixture command, example:

```bash
ffmpeg -ss 1 -t 4 -i Vlog_1080P-62fc.mp4 -vf "scale='min(1920,iw)':-2:flags=lanczos,format=yuv420p" -an -c:v ffv1 -level 3 -slices 16 soil.mkv
```

## Runtime

Exact commands: [exam 1](how/exam1.sh), [exam 2](how/exam2.sh), [exam 3 and the final runs](how/exam3.sh)
Versions: Python 3.11.18, OpenCV 5.1.0, NumPy 2.4.6, PyTorch 2.16.0, FFmpeg 6.1.1
Device/backend: CPU, no Apple GPU
Profile and operator controls: defaults
Environment assumptions: computed haze (light, heavy, dim, smoke), camera sets its own exposure, x264 at 5.5 Mbit/s

## Acceptance gates

Written down before each exam ([1](logs/exam1_marks.txt), [2](logs/exam2_marks.txt), [3](logs/exam3_marks.txt)), the same each time. Candidate against baseline, on the places of the exam:

| Gate | Threshold | Exam 1, first try | Exam 2, second try | Exam 3, candidate |
|---|---:|---:|---:|---:|
| 1. Rows where mean PSNR as shown fell by more than 0.1 dB | 0 | 2, FAIL | 2, FAIL | 0, PASS |
| 2. Rows where the mean colour error rose by more than 0.2 | 0 | 2, FAIL | 1, FAIL | 1, FAIL |
| 3. Zoomed smoke, near, colour better than untouched | 4 of 5 | 3, FAIL | 3, FAIL | 2, FAIL |
| 4a. PSNR behind the untouched picture, of 90 | not more | 33 → 35, FAIL | 4 → 5, FAIL | 15 → 16, FAIL |
| 4b. Colour behind the untouched picture, of 90 | not more | 32 → 29, PASS | 22 → 26, FAIL | 49 → 41, PASS |

Only a first look at a place is an exam. After exams 1 and 2 the code was changed because of what they showed, so those places are training material for the candidate.

**Exam 3, the candidate on places it had never seen** ([all cases](logs/exam3.log)). PSNR as shown, higher is better, then colour error, lower is better:

| | cases | untouched | before | now |
| --- | --- | --- | --- | --- |
| wide, near | 20 | 19.4 dB, 6.6 | 22.0 dB, 6.1 | 22.0 dB, 6.7 |
| wide, middle | 20 | 15.5 dB, 11.1 | 20.2 dB, 10.5 | 20.4 dB, 9.4 |
| wide, far | 15 | 12.8 dB, 15.5 | 15.9 dB, 17.3 | 16.1 dB, 15.0 |
| zoom, near | 20 | 21.0 dB, 5.9 | 22.5 dB, 6.1 | 22.8 dB, 5.7 |
| zoom, middle | 15 | 18.7 dB, 7.5 | 21.3 dB, 8.2 | 21.6 dB, 6.9 |

**The candidate on all places**, means over near, middle and far, wide and zoom. Only the first line is held out:

| | comparisons | untouched | before | now | behind untouched, PSNR | behind untouched, colour |
| --- | --- | --- | --- | --- | --- | --- |
| exam 3 | 90 | 17.7 dB, 9.1 | 20.6 dB, 9.3 | 20.8 dB, 8.5 | 15 → 16 | 49 → 41 |
| [exam 1](logs/exam1.log) | 90 | 18.4 dB, 13.3 | 19.7 dB, 10.7 | 19.6 dB, 10.4 | 33 → 33 | 32 → 30 |
| [exam 2](logs/exam2.log) | 90 | 16.1 dB, 13.3 | 20.5 dB, 10.0 | 20.8 dB, 8.5 | 4 → 5 | 22 → 15 |
| [dark cases](logs/dark.log) of the earlier receipt | 56 | 17.3 dB, 7.7 | 18.6 dB, 7.5 | 19.6 dB, 5.8 | 13 → 9 | 22 → 16 |

On exam 1 the candidate is still behind the old code close by in zoomed views: 0.6 dB and 1.7 in colour. All of the colour loss and most of the other comes from the plain lawn and the red soil. Smoke over the coast's dry grass, zoomed, near: colour error 26.8 before, 6.3 now, 5.6 untouched.

What each exam taught:

- **Exam 1** broke the first try. Its colour was right within 0.05 (log) on the places it was built with and off by 0.27 on the new ones. Over a lawn or red soil all windows have one colour, their lines are one line, and they agree on the ground's colour. Hence explanation 3 and "never green".
- **Exam 2** showed the colour of the air found well on new places ([found against true](logs/colour_found_against_true.log)), but lost colour close by in wide views.
- **Exam 1 again**, with the second try, was worse than the old code close by, though the air's colour was now nearly right ([scores](logs/exam1_second_try.log)). So the colour was slid from the truth to what was seen and every picture was scored: the best picture is not at the truth but a quarter to a half of the way ([colour slid](logs/colour_slid_from_true_to_seen.log)). The veil always carries some ground light. Hence change 3. The amount, 0.3, is from a flat optimum over 15 places ([amounts](logs/amount_let_through.log)).
- Each of the colour, far-colour and brightness changes helps by itself on the places of exam 2 ([one piece switched off](logs/one_piece_switched_off.log); single frames, second try).

Failures in exam 3:

- Close by in wide views the colour is 0.6 worse than before. Most of it is the sports field seen wide.
- Zoomed smoke has better colour than the untouched picture close by in only 2 of 5 places (soil, infield).
- `rally`, pale grey gravel, stays behind the untouched picture in most near cases, as before: gravel without black spots reads as haze and comes out too dark.
- Smoke over a plain lawn comes out too green, worse than before (exam 1, `pitch`).

Warnings: the haze follows the same law the app assumes. In exam 1 and 2 the candidate's numbers are not held out. While the final runs were being made, the machine once ran out of memory; it killed one render for the demo, which was made again. No scoring run was hit.

Steadiness on the real recordings, per frame ([log](logs/steadiness_real_recordings.log)): brightness changes beyond those of the source add up to 99 (96 before) over 600 frames and to 46 (47 before) over 400. The median colour step falls from 0.045 to 0.036 and from 0.032 to 0.022. The largest one is 3.7 (3.5 before) and 0.5 (0.7 before).

Timing distribution: in the score files; CPU times with four jobs side by side, which say nothing about the MacBook. Measuring the air takes 46 ms on one processor core with the second try (42 to 49 ms before).

## Visual review

Untouched, before, now, true, from left to right: [soil in smoke](sheets/soil_smoke_zoom.jpg) and [field in haze](sheets/field_heavy_zoom.jpg), both from exam 3; [coast in smoke](sheets/coast_smoke_zoom.jpg), the failure of the earlier receipt; [gravel in light haze](sheets/rally_light_zoom.jpg), a weak spot. Reduced in size.
Original-resolution inspection completed by: the agent, on pieces of football, road, lawn, meadow and the real forest recording, with the second try. The candidate was inspected on the reduced pictures and in the demo only.
What is seen: no halos, no double contours. Blue paint on the field comes out too dark. Far trees in the real forest are greyer and look painted at high zoom. The meadow in heavy haze stays darker than it was.
Operator usefulness: structure and colour are easier to read than in the untouched picture on all of these. Colour is still an estimate.

Demo video, given to the owner and not in this repository because it holds personal recordings: `Clear_Air_demo_24_December_final.mp4`, 91 s, `14dd172d2ea0bb2271542c8a5e8fadcacb16eee0b7ce1bae4cc2384651c0352a`, made with [demo5.py](how/demo5.py). It is the picture engine's output, not the app window. The app window, controls and live path did not change and were not rehearsed again.

Tests: `tests.test_clear_air`, 67 pass, 5 of them new. [Whole suite](logs/whole_test_suite.log): 269 run, 11 skipped for want of an Apple GPU, no failure. [Built-in self-test](logs/self_test.log): PASS on the CPU.

## Conclusion

Measured facts: on five places never used, brightness is closer to the truth in all rows (up to 0.3 dB) and colour in four of five (up to 2.3). Dry grass in smoke is no longer ochre. Marks 2 and 3 still fail, and mark 4a fails by one case.
Inference: what is left close by in wide views is the amount of haze, not its colour: ground with nothing black in it reads as haze.
Decision: keep the new code. State the limits in `CLEAR_AIR.md`.
Open evidence or ground truth: real smoke, a real flight, the MacBook's GPU.
Next smallest falsifiable experiment: on `rally` and `field`, give the engine the true amount of haze and keep its colour. If the near colour error in wide views does not fall below the old code's, the inference above is wrong.

Pictures are made from YouTube-UGC clips ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); coast: 'Long Overdue - Komodo trip Vlog 2017 part 1' by Felix Huray; field: 'CHUNG KET GIAI BONG DA CONG AN NINH THUAN 2017-H1' by Quan Tran; rally: 'RallySprint Eskiltuna del2 2014' by GalskapMotorsportcom; soil: 'Vlog #4: paseo a baños Taira al noreste de Calama' by Simon Zlachevsky); haze was added, and all were compressed again and processed.
