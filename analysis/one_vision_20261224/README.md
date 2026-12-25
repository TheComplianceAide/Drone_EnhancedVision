# Experiment receipt: One Vision, three small nets for haze, movement and zoom in one window

Status: `FINISHED`, 25 December 2026. Three of six marks met, three missed: haze, darkness and the single figures in Core ML. Controlled evidence, not flown.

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
| Haze | 1.0 dB better than Clear Air, colour error no larger, brightness error smaller than untouched in 90 % | 0.80 dB better; colour error 0.49 smaller; closer than untouched in 87 % | | **missed**: 0.2 dB and 3 points short |
| Movement, found | at least as many as the best | 72 of 81 | Fable View 63 | **met** |
| Movement, false, where nothing moves | no more than the best that finds half | 11 in 3 minutes | Rev3 search 54 | **met** |
| Darkness | 1.0 dB better | 33.11 dB | Fable View 32.62 dB | **missed**: 0.50 dB better |
| Zoom | 0.5 dB better | 29.03 dB | Motion Sketch 27.36 dB | **met**: 1.67 dB better |
| Same answers in Core ML | within 3 % | 5.0 % | | **missed** on single figures of the zoom net |

Haze: run 51768448669, commit 9fa9b79, haze net `ac078fb3`, once. Core ML: runs 51757334402 and 51768448656. The other rows: GitHub Actions run 51749201894, commit ab218b7, movement net `fa9e6d79`, zoom net `7fcd5062`, 25 December 2026. Every number with its interval: [exam_results.txt](exam_results.txt).

What else the runs say:

| | One Vision | Fable View | Rev3 search | Rev3 small-game |
| --- | --- | --- | --- | --- |
| Movers found, 40 sequences | 72 of 81 | 63 | 41 | 54 |
| False tracks in those, 2 minutes | 14 | 56 | 61 | 279 |
| False tracks where nothing moves, 3 minutes | 11 | 65 | 54 | 391 |
| Movers found in the dark, 12 sequences | 6 of 25 | 3 | 2 | 4 |
| Six small spots laid into the 17 clips | 68 of 102 | 27 | 20 | 36 |
| Other tracks in those clips, 0.8 minutes | 315 | 66 | 205 | 340 |

- **Haze.** Better than Clear Air by 0.80 dB (95 % interval over places 0.45 to 1.17), in 14 of 17 places. It misses the mark of 1.0 dB, and the second condition too: closer to the truth than the untouched picture in 87.0 % of 307 comparisons, not 90 (Clear Air: 83.4 %). The lead comes from whole pictures, 1.09 dB; in zoomed ones it is 0.36 dB. No lead in football and palms, behind at the pitch and the reef by 0.3 dB. At the pitch the untouched picture is better than either. With Clear Air's own measurement the app gives the same as Clear Air, 0.01 dB apart.
- **Core ML.** The mark counted every single figure a net gives. Two of the five models have figures that differ by more than 3 %: zoom 3.7 %, small zoom 5.0 %; the haze net before the last training had 3.1 %, the present one has 0.7 %. What the app makes of the zoom net's figures, the picture, differs by at most 0.26 % of the range, which is less than one grey level. The app therefore judges the zoom net by its picture (limit 1 %), the haze net by the haze it leads to and the movement net channel by channel (3 % each). That was decided after the miss, so the mark stays missed. All on a Mac without a Neural Engine: the same models may answer differently on one.
- **In the dark three of four movers are missed.** By every program, and by this one too. That it found 6 and the others 2 to 4 may be chance: every interval includes zero. False tracks in the dark: 3 with movers and 2 without; Rev3 search has fewer, 2 and 0.
- **Many other tracks in the clips.** In most of the 17 clips people, cars or water really move, and nobody has marked them. So the 315 are real movers and false ones together, and how many are which is not known. It is nearly five times what Fable View marks.
- **Darkness, the best of it.** With the tone curve that suits the truth best, which nobody in the field can apply, the lead over Fable View is 0.79 dB. That misses the mark as well.
- **Dim people at night**, 40 scenes. A single frame shows 52 of 153 people who walk. This picture averages 5 of them away, Fable View 12, its strongest setting 34. Of 156 who stand, a single frame shows 49, this picture 91, Fable View 80, its strongest setting 94. It is 2.1 dB closer to the truth than Fable View and level with the strongest setting; where nobody passed, the strongest setting is 0.3 dB closer. The price for all averaging: those who walk keep 0.32 of their contrast, in a single frame 0.71, in an average of five 0.53, in Fable View 0.27.

## Over whole recordings

Both of the owner's recordings, every second frame, haze part only, with the new net and with Clear Air's own measurement. Numbers in grey levels.

| | Feed | Clear Air's measurement | Haze net |
| --- | --- | --- | --- |
| Lake, 29 s: contrast of the picture | | 55.7 | 73.2 |
| largest jump beyond the feed's own | | 0.4 | 1.6 |
| Woods and lake, 76 s, with fast zooms: contrast | | 45.7 | 59.1 |
| jumps beyond the feed's own, 95 of 100 below | | 0.7 | 1.8 |

More contrast is not proof of a truer picture. Looked at with every frame, three moments jump more: when the camera steps its own exposure down behind haze, the picture steps by 22 levels (15 with Clear Air's measurement, 5 in the feed), and where the drone changes lenses one single picture is shown untouched.

## The demo

84 seconds of the app's own window on both recordings of the owner and two public clips, with a line of text above it. Given to the owner, not in this repository, because the recordings are private. SHA-256 `d17d7a9b6b7fec56d3e36e5da8cc16c4138f9182e54abbfe61fac9ec1eb62e68`. It shows these failures, the first one mended:

- **The lock on a boat dropped in plain sight, found with this demo and mended after it.** Followed for 20 frames of 15 a second, lost for 27, followed for 5, then behind a tree. The first guess was the line another program had drawn there; without that line the same thing happened. The cause is the feed in the recording: it stalls, the same picture comes up to seven times in a row, nothing moves, and the movement net marks nothing. Now the thing is found again by its look while nothing marks it (`_by_its_look`). The first version of that held a click on the hull and lost a click on the roof, because the patch of the roof matched the roof's own edge a few pixels on; the patch now grows until nothing beside it looks the same, and one that still fits is not exchanged for a newer one. The click of the demo now holds in the app for 3.2 seconds, 48 frames, until the tree covers the boat; run frame by frame, a click on the hull holds for 53 frames and one on the roof for 50. One recording, one boat; how it does on movers whose places are known is in the next section. The marks themselves and the exam are not touched by this.
- Marks on the frame, the cross and the pointer of the other program, and on something small in the trees that cannot be told.
- Several marks for each person close by.

## Following on a feed that stalls

Added on 25 December. Movers laid into still pictures under a drifting camera, 960 x 540, through the simulated link; their places are known. The pictures are 568 stills from the 17 public clips of the final score, clear, hazy and cleared: many pictures, but only 17 places. 90 of 140 frames count. The feed runs normally, or it repeats its picture and catches up in the rhythm of the boat recording. Every mover that gets a mark is followed. *Before* is the engine of commit `0d5e740`.

| 32 scenes, seeds 7200 to 7231 | Right place | TARGET LOST in plain sight | Said to be held, but on a wrong place |
| --- | --- | --- | --- |
| Normal feed, before | 91.3 % | 8.5 % | 76 frames |
| Normal feed, commit `349814c` | 89.8 % | 7.6 % | 143 |
| Normal feed, now | 91.8 % | 7.4 % | 93 |
| Stalling feed, before | 66.8 % | 25.3 % | 275 |
| Stalling feed, commit `349814c` | 68.2 % | 19.7 % | 413 |
| Stalling feed, now | 68.7 % | 23.0 % | 286 |

**The check.** Run once, after the last change to the engine, on 32 other scenes (seeds 7300 to 7331) laid into the 214 photos of the final score, which no net was trained with:

| 21 scenes with a followed mover, 42 movers | Right place | TARGET LOST in plain sight | On a wrong place |
| --- | --- | --- | --- |
| Normal feed, before, `349814c` and now | 94.0 % | 5.6 % | 117 frames |
| Stalling feed, before | 82.9 % | 12.4 % | 253 |
| Stalling feed, `349814c` | 88.2 % | 9.3 % | 173 |
| Stalling feed, now (`7719f18`) | 88.2 % | 9.3 % | 169 |

Now minus before on the stalling feed: +5.24 points, 95 % interval 1.50 to 9.82. Every row: `follow_stalls_check_20261225.json`.

- **The first hold by look was a step back and was on the branch for almost four hours.** It held patches of ground: they fit where they were taken for as long as one looks. A patch that stands on the ground for longer than a feed stalls is now given up, and the search goes on from where the mover last went on.
- After a stall a mover was looked for in the wrong place, because its speed of that moment was wrong. It is now taken from its places over the last second.
- **The 32 scenes of the first table were used to find those faults, so they are no exam.** Now minus before: +0.48 points on the normal feed (95 % interval 0.00 to 1.24) and +1.91 on the stalling one (0.37 to 3.65), over 16 scenes with a followed mover.
- A stall still costs a followed mover something: it is lost in plain sight for 9 % of the time in the check and for 23 % in the scenes above.
- Tried and dropped: telling repeated pictures from new ones by what the movers must have done, and giving the net only the new ones (followed 79 % instead of 84 % on 20 other stalling scenes); matching only the pixels of the mover (no difference).
- Whether a real aircraft link stalls like that is not known. The rhythm is from a screen recording of a player.

Command: `python tools/one_vision/stalls.py --pictures <folder of public pictures> --seeds 7200-7231 --engine before=<old engine> --engine now=one_vision_engine.py --output-dir <new folder>`. Every row and the SHA-256 of both engines: `follow_stalls_20261225.json`.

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
- **A haze net that overlooked the haze.** The net with the best score on held-out photos (28.3 dB, Clear Air 24.1) saw 9 % of added light at a real barn where Clear Air sees 33 %, and the picture stayed grey. The lines another program had drawn over that recording misled it, many training photos had haze of their own that was called clear, and the computed haze never followed the outline of things. It was trained once more without these faults, and the choice among six nets was made by a rule written beforehand, on that recording and on new held-out pictures: [haze_choice.txt](haze_choice.txt). Only one of the six passed, and by little. The exam came after that choice.
- **Violet woods.** Shaded woods behind thick haze turned violet whenever a net measured the air, because Clear Air's rule against that was not applied. Now it is.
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
| Haze | 1,343,463 | `ac078fb3b880c5bab0511aed6c4227b7da2df7120e0068ec3bf9e07fb72aa79b` | run 51751488076, 6,561 steps from the beginning |
| Movement | 835,098 | `fa9e6d79611b2fd287157a7868e86feb7250bf659b4869657db4246f6d59cdde` | run 51708160185, 34,634 steps |
| Zoom | 725,608 | `7fcd5062a7170c7983bbbec0e7c2bbab004bdda2c1e65c07cf99921e1f4f1154` | the same run, 73,167 steps, mean of three |

- Movement, darkness, zoom and dim people: the commands are in `.github/workflows/one-vision-exam.yml`, haze in `one-vision-exam-haze.yml`. Every clip is fetched by `tools/one_vision/fetch_place.sh`, which prints its SHA-256 into the log.
- One real place before and after zooming in: `python tools/one_vision/same_air.py --source <recording> --wide <s> --close <s> --drawn`.
- Self-test and tests: the last section of `ONE_VISION.md`.

## Runtime

Training, scoring and the Mac check ran on GitHub's free machines (`.github/workflows/one-vision-*.yml`, `apple-hardware-check.yml`). The trained nets came back as text in the job log and were checked by their SHA-256. The machines have two to four processors, no graphics, Linux and Python 3.11; the Mac is an M1 seen through a virtual GPU, without a Neural Engine. Times there: a 1920 x 1080 frame with haze, movement and zoom takes about 180 ms when the nets take turns and 254 ms when they do not. **The speed on the MacBook is not known.**
