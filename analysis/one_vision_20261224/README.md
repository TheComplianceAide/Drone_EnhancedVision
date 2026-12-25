# Experiment receipt: One Vision, three small nets for haze, movement and zoom in one window

Status: `DRAFT`. The haze net is being trained once more; the haze row is open.

Date/time and timezone: 24 and 25 December 2026, UTC
Operator/agent: Claude Code
Objective: one system that does motion tracking, super zoom, sharper resolution, clear air and night vision together, using the Neural Engine and the GPU at the same time, measured against the present scripts.
Hypothesis: small nets that only decide how decoded pixels are weighted beat the hand-written rules in all lanes and still cannot invent anything.
Claim this run is allowed to support: how One Vision, Clear Air, Fable View, Motion Rev3 and Motion Sketch compare on computed haze, computed darkness, movers laid into public pictures and clips, and pictures photographed at half their resolution.
Claims explicitly out of scope: speed on the MacBook, the Neural Engine, real haze, real night, detection in flight.

## Marks

Written before the training: [MARKS.md](MARKS.md). What is measured and how often, written before the first exam run: [EXAM.md](EXAM.md).

| Lane | Mark | One Vision | Best other | Result |
| --- | --- | --- | --- | --- |
| Haze | 1.0 dB better than Clear Air, colour error no larger, brightness error smaller than untouched in 90 % | HAZE_ROW | | |
| Movement, found | at least as many as the best | 72 of 81 | Fable View 63 | **met** |
| Movement, false, where nothing moves | no more than the best that finds half | 11 in 3 minutes | Rev3 search 54 | **met** |
| Darkness | 1.0 dB better | 33.11 dB | Fable View 32.62 dB | **missed**: 0.50 dB better |
| Zoom | 0.5 dB better | 29.03 dB | Motion Sketch 27.36 dB | **met**: 1.67 dB better |
| Same answers in Core ML | within 3 % | 5.0 % | | **missed** on single figures |

All rows but the first and the last: GitHub Actions run 51749201894, commit ab218b7, movement net `fa9e6d79`, zoom net `7fcd5062`, 25 December 2026. Every number with its interval: [exam_results.txt](exam_results.txt).

What else that run says:

| | One Vision | Fable View | Rev3 search | Rev3 small-game |
| --- | --- | --- | --- | --- |
| Movers found, 40 sequences | 72 of 81 | 63 | 41 | 54 |
| False tracks in those, 2 minutes | 14 | 56 | 61 | 279 |
| False tracks where nothing moves, 3 minutes | 11 | 65 | 54 | 391 |
| Movers found in the dark, 12 sequences | 6 of 25 | 3 | 2 | 4 |
| Six small spots laid into the 17 clips | 68 of 102 | 27 | 20 | 36 |
| Other tracks in those clips, 0.8 minutes | 315 | 66 | 205 | 340 |

- **Core ML.** The mark counted every single figure a net gives. Three of the five models have figures that differ by more than 3 %: haze 3.1 %, zoom 3.7 %, small zoom 5.0 %. What the app makes of the zoom net's figures, the picture, differs by at most 0.26 % of the range, which is less than one grey level. The app therefore judges the zoom net by its picture (limit 1 %), the haze net by the haze it leads to and the movement net channel by channel (3 % each). That was decided after the miss, so the mark stays missed. Run 51757334402, commit 45c84f6, on a Mac without a Neural Engine: the same models may answer differently on one.
- **In the dark three of four movers are missed.** By every program, and by this one too. That it found 6 and the others 2 to 4 may be chance: every interval includes zero. False tracks in the dark: 3 with movers and 2 without; Rev3 search has fewer, 2 and 0.
- **Many other tracks in the clips.** In most of the 17 clips people, cars or water really move, and nobody has marked them. So the 315 are real movers and false ones together, and how many are which is not known. It is nearly five times what Fable View marks.
- **Darkness, the best of it.** With the tone curve that suits the truth best, which nobody in the field can apply, the lead over Fable View is 0.79 dB. That misses the mark as well.
- **Dim people at night**, 40 scenes. A single frame shows 52 of 153 people who walk. This picture averages 5 of them away, Fable View 12, its strongest setting 34. Of 156 who stand, a single frame shows 49, this picture 91, Fable View 80, its strongest setting 94. It is 2.1 dB closer to the truth than Fable View and level with the strongest setting; where nobody passed, the strongest setting is 0.3 dB closer. The price for all averaging: those who walk keep 0.32 of their contrast, in a single frame 0.71, in an average of five 0.53, in Fable View 0.27.

## What was seen before the exam

Said here because it weakens the result:

- The 17 clips are the ones Clear Air was scored on. They were kept out of the training, but they are not new.
- 24 of the 136 haze cases (pitch, reef, soil) were looked at during development.
- All 136 were scored once before, with an early haze net and 6 of 40 frames given to it.
- Movement and zoom were developed on pictures held back from the training. None of the 214 exam pictures was used for that.

## Wrong turns

- The first haze training used a wrong brightness curve. It was thrown away and repeated.
- The first zoom training was stopped after 40 checking agents found faults in its data: the truth was one pixel off, and the clips stopped where the encoder was still settling.
- The movement net was trained twice for the second reason. The first one only served as the start of the second.
- The first training run on GitHub's Macs (51694752355) gave nets that were not numbers. The cause was a known fault of PyTorch, issue 189690: copies to the Apple GPU that do not wait can arrive damaged. The run was thrown away and repeated with copies that wait.
- Two ideas were measured and dropped: a further filter for the night (at most 0.3 dB, a perfect chooser 0.6) and holding on to the haze map between frames (0.0 to 0.1 dB).

- Two attempts at finding more movers in the dark, on 40 darkened made sequences with 96 movers and 16 without (seeds 971000 and 981000, not the exam's). Neither was taken over. A second movement net trained on dark scenes only: 36 found with 23 false tracks, the usual one 30 with 10, or 35 with 31 at a lower bar. The long clean average of the ground in place of the oldest frame, without training for it, on the first 34 movers: 16 with 14 false tracks against 14 with 16. That one may be worth a training.

## Faults that only real footage showed

The scores were good while each of these was there.

- **Ghosts.** What was in one frame only shone through the average of five at a seventh of its strength. Seen on a real recording with a mouse pointer in it. Now an older picture has no say where the newest one denies it.
- **Burnt walls.** The light held back for the haze was given back to white walls too. A real barn kept 1.8 levels of detail, it has 9.7 as decoded. Now bright surroundings are held at white: 6.0. It is still flatter than the feed.
- **Dim people averaged away at night.** The average with the best decibels lost most of the dim people who walk. Now it may not overrule the last five frames. Checked on 12 scenes nobody had used: of 20 dim walkers a single frame shows, 2 are lost; Fable View loses 6, its strongest setting 13. The 40 scenes of the exam are above.

## What changed since last time

Two sets of 44 made-up returns, made after the code was finished. Reproduce with `tools/one_vision/change_pairs.py` (seeds 880000 and 990000) and `change_score.py`.

| | found | false rings | other place accepted |
| --- | --- | --- | --- |
| within minutes | 40 of 40 | 0 | |
| from another side or height, or real photos | 50 of 55 | 1 | |
| after hours, other light | 16 of 39 | 0 | |
| all | 106 of 134 | 1 | 0 of 8 |

The output itself: [what_changed_results.txt](what_changed_results.txt). These are the figures with the final movement net; with the one before it 109 were found. Not found: more than half of what changed when the light is another, a third of the people (23 of 34 found), anything in water or at its shore. No real return after minutes or hours was available.

## What else on this branch changed, and where it reaches

These faults were found while One Vision was built, in code that other windows use too. The fixes are on this branch only, not in the pull request of Clear Air.

| Fix | One Vision | Clear Air | Fable View, Astra Oct 26, Motion Sketch | The four field builds and the older scripts |
| --- | --- | --- | --- | --- |
| The live feed ran as many pictures late as the computer has cores, less one, because every decoder thread holds one back (`rtmp_latest.py`) | yes | yes | yes | yes: all that open the feed through `rtmp_latest.py`, among them Motion Rev3, ImageScout Rev3, SuperRes Rev4 and NightVision Max Rev3 |
| After a broken link old pictures were shown as live (`astra_oct26_runtime.py`) | yes | yes | yes | no |
| The window says how far behind it is | yes | yes | no | no |
| A slow disk or a broken recording held up the window (`Recorder`) | yes | yes | Fable View | no |
| White walls burnt out where the haze net knows the exposure (`keep_lights`) | yes | not needed: it does not give that light back | no | no |
| Violet shade behind thick air (`veil_tint`) | yes | had it already | no | no |

The frozen Rev1 scripts were not edited.

## Hashes and commands

| Net | Numbers | SHA-256 | Trained |
| --- | --- | --- | --- |
| Haze | 1,343,463 | AIR_SHA | AIR_RUN |
| Movement | 835,098 | `fa9e6d79611b2fd287157a7868e86feb7250bf659b4869657db4246f6d59cdde` | run 51708160185, 34,634 steps |
| Zoom | 725,608 | `7fcd5062a7170c7983bbbec0e7c2bbab004bdda2c1e65c07cf99921e1f4f1154` | the same run, 73,167 steps, mean of three |

- Movement, darkness, zoom and dim people: the commands are in `.github/workflows/one-vision-exam.yml`, haze in `one-vision-exam-haze.yml`. Every clip is fetched by `tools/one_vision/fetch_place.sh`, which prints its SHA-256 into the log.
- One real place before and after zooming in: `python tools/one_vision/same_air.py --source <recording> --wide <s> --close <s> --drawn`.
- Self-test and tests: the last section of `ONE_VISION.md`.

## Runtime

Training, scoring and the Mac check ran on GitHub's free machines (`.github/workflows/one-vision-*.yml`, `apple-hardware-check.yml`). The trained nets came back as text in the job log and were checked by their SHA-256. The machines have two to four processors, no graphics, Linux and Python 3.11; the Mac is an M1 seen through a virtual GPU, without a Neural Engine. Times there: a 1920 x 1080 frame with haze, movement and zoom takes about 180 ms when the nets take turns and 254 ms when they do not. **The speed on the MacBook is not known.**
