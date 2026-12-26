# One Vision, second receipt: what 58 agents brought, and a test on real people

26 December 2026. The nets are the ones of the [first receipt](../one_vision_20261224/README.md): movement net `fa9e6d79`, unchanged. What changed is how it is asked, and what is known about it.

Nothing here has flown. Everything ran on a processor in the cloud, not on the MacBook.

## In short

| Piece | Result | On what |
| --- | --- | --- |
| Large movers | marked in 99 of 100 pictures, before 30 | made scenes, 48 to 160 pixels |
| Tiny movers | 74 of 100 found, before 62; false marks 4 and 4 | 42 made scenes nobody had seen, 2 to 6 pixels |
| Not seen for N s, last place | works in the tests | made scenes |
| Feed check | works in the tests | files of known data rate |
| Second look at the card | 62 to 64 % of the time followed, live 44 % | 4 made scenes nobody had seen, 39 movers |
| The same on a real 4K recording | its review shows 76 of 100 running players, 40 at first | one public recording of football |
| **Real people in the live view** | **62 of 100** (84 in the best recording, 42 in the worst), 60 at first; per picture 1.7 marks on nothing, 3.5 at first, and 2.2 double ones, 4.6 at first | four public recordings of football |
| **The same on recordings nobody had looked at** | **51 of 100** (76 in the best moment, 41 in the worst); 55 without comb edges; per picture 0.5 marks on nothing, 0.8 double ones | six moments of four other recordings of football, 621 movers |

## 1. Large movers

The net was trained on things of up to 38 pixels. A look at the same frames at a quarter of the size finds the larger ones. Eight made scenes for each size:

| Size in pixels | Marked before | Now | Tracks on nothing, before and now |
| --- | --- | --- | --- |
| 48 | 87 % | 100 % | 1, 2 |
| 64 | 51 % | 100 % | 0, 0 |
| 96 | 0 % | 100 % | 0, 0 |
| 128 | 0 % | 100 % | 1, 2 |
| 160 | 13 % | 95 % | 0, 0 |

"Marked" means a mark on its middle. Raw: [large_movers.json](large_movers.json).

## 2. Tiny movers

In a hover the net also looks at parts of the frame laid twice as large. Movers of 2 to 6 pixels, 42 scenes with seeds that no earlier test had used (96000 to 96041):

| Extra looks per picture | Found | Tracks on nothing | Usual sizes found |
| --- | --- | --- | --- |
| 0 | 61.7 % | 4 | 71 of 76 |
| 1 | 70.5 % | 3 | 71 |
| **2 (the app's most)** | **74.0 %** (+12.4 points, 95 % range 8.8 to 16.2) | 4 | 72 |
| 4 | 74.0 % | 10 | 72 |

An earlier set of 40 scenes (95000 to 95039) was used to find the rule that a tiny mover's mark goes 0.4 s after it was last seen. It is not counted. Raw, both sets: [tiny_movers.jsonl](tiny_movers.jsonl). While the camera travels the extra look rests, because it marks the ground then. So **the gain is for a hover only**.

## 3. Second look at the card

Four made 4K scenes with seeds nobody had used (9900 to 9903), 39 movers, tracks on nothing in brackets:

| Threshold | Live 1080p | Card, shrunk to 1080p | Card, full size |
| --- | --- | --- | --- |
| 0.35 (used) | 44 % (0) | 56 % (0) | **64 % (0)** |
| 0.55 (used until today) | 40 % (0) | 54 % (0) | 62 % (0) |

Given is the share of the time a mover was in sight and marked.

A public 4K recording of football (YouTube-UGC `Sports_2160P-5ef3`, CC BY 4.0, four seconds from second 7) showed what the made scenes did not. Of the 164 running players in 12 pictures of it, the review shows:

| | Threshold | Shown | Further marks on the same player, per picture | On what stands | On nothing | Listed |
| --- | --- | --- | --- | --- | --- | --- |
| At first | 0.55 | 40 of 100 | 1.3 | 1.3 | 0.7 | 56 |
| Lower threshold | 0.35 | 63 of 100 | 3.5 | 1.8 | 0.8 | 92 |
| **Rules of section 4 as well (used)** | **0.35** | **76 of 100** | 2.8 | 1.8 | 0.9 | 105 |
| The same with | 0.25 | 78 of 100 | 5.3 | 2.9 | 1.2 | 130 |

**Correction.** Earlier versions of this page said 43, 71 and 86 of 100. They counted every track, also while it was not seen and only carried on by its last speed. The review never shows that. The table above takes each listed mover between its first and last place, as the review draws it (`real_movers.py card`). These players are also part of the exam in section 4, on which the first rule was found.

The first run on this recording failed: the decoder gave up after 15 seconds, and the finished list was lost. It now waits two minutes, says what is wrong, and writes the list before the review video.

Four seconds took this processor 69 times as long. The speed on a Mac has not been measured.

## 4. Real people in the live view

Truth: [outline.py](../../tools/one_vision/outline.py) (EfficientDet-D6, a public detector, Apache 2.0) outlines people, vehicles and balls in the clean recording. One moves if the picture under it changes against 8 frames before and after, both laid on it, in at least 15 % of the outline. The outlines were looked at. The feed goes through the live link at 5.5 Mbit/s.

| Recording, 1080p | Moving things | Marked | More than one mark on a thing | On what stands | On nothing |
| --- | --- | --- | --- | --- | --- |
| `Sports_2160P-5ef3`, camera nearly still | 164 | 84 % | 12.2 per picture | 0.8 | 5.6 |
| `Sports_2160P-4e9f`, between palms | 169 | 60 % | 2.7 | 0.8 | 4.2 |
| `Sports_1080P-15d1`, camera pans quickly | 86 | 48 % | 3.2 | 0.1 | 1.4 |
| `Sports_2160P-3d85`, wide pitch, camera flies | 114 | **34 %** | 0.5 | 1.0 | 3.0 |
| All four | 533 | **60 %** | 4.6 | 0.7 | 3.5 |

By height, all four: below 48 pixels (mostly balls) 70 % of 33, 48 to 96 pixels **30 % of 117**, 96 to 192 pixels 64 % of 307, larger 86 % of 76.

**One fault was in the app.** The look at a quarter of the size sometimes answers "something large here" without being sure. That cue used to wipe out every usual cue inside it that went the same way, however sure: on the wide pitch players marked at 0.9 vanished for a guess at 0.2. Now a large cue below 0.35 gives way to a surer one inside it (`one_each`, `SURE`).

| Recording | Before | With the rule | More than one mark on a thing | On what stands | On nothing |
| --- | --- | --- | --- | --- | --- |
| Camera nearly still | 84 % | 85 % | 13.9 | 0.9 | 6.0 |
| Between palms | 60 % | 63 % | 3.5 | 0.8 | 4.4 |
| Camera pans quickly | 48 % | 51 % | 4.3 | 0.1 | 1.9 |
| Wide pitch | 34 % | **46 %** | 0.6 | 1.0 | 3.2 |
| All four | 60 % | **64 %** | 5.6 | 0.7 | 3.9 |

By height with the rule: 48 to 96 pixels 35 %, 96 to 192 pixels 69 %, larger 88 %. The 40 made scenes with large movers stay at 99 of 100.

The fault was found on the wide pitch, which is part of this exam, so these figures are no longer untouched. Three recordings outside it (`Sports_720P-2c80`, `Sports_1080P-6571`, `Sports_720P-5e39`; 170 moving things) went from 66.5 to 67.1 %: no harm, and no gain worth the name. A milder form of the rule was taken because the stricter one took a sure large mover apart into its pieces.

**A second fault: leftovers.** A mover the net does not see for a moment used to keep its mark for up to 0.9 seconds, moved on by its last speed. Of the 21 marks in a picture 9 were such leftovers, and 3.3 of the 3.9 on nothing. A mark now goes 0.2 seconds after its last cue (`marked`, `KEEP`); the track and its number live on, and a followed mover keeps its mark.

| Marks stay without a cue for | Three recordings outside the exam: marked | On nothing | The exam: marked | On nothing |
| --- | --- | --- | --- | --- |
| up to 0.9 s (before) | 66.5 % | 1.3 | 64.4 % | 3.9 |
| 0.4 s | 65.3 % | 1.1 | 63.8 % | 3.0 |
| **0.2 s** | **64.7 %** | **0.6** | **62.3 %** | **1.8** |
| 0.1 s | 62.9 % | 0.4 | 60.8 % | 1.2 |
| not at all | 58.8 % | 0.2 | 52.5 % | 0.6 |

0.2 s was chosen on the three recordings outside the exam. Also hiding a leftover beside a mark that is seen took away more doubles, but marks then blinked twice as often; it was left out. A mark comes back after it was hidden about 4 times a second over the whole picture in the exam, 1.7 times before.

With both rules, `real_movers.py` as it is now:

| Recording | Marked | More than one mark on a thing | On what stands | On nothing |
| --- | --- | --- | --- | --- |
| Camera nearly still | 85 % | 10.8 | 0.8 | 2.1 |
| Between palms | 60 % | 3.3 | 0.5 | 2.1 |
| Camera pans quickly | 51 % | 3.8 | 0.1 | 1.0 |
| Wide pitch | 42 % | 0.2 | 0.8 | 1.9 |
| **All four** | **62 %** | **4.5** | **0.5** | **1.8** |

Made scenes, the same with and without the second and third rule: 30 of 38 movers found by day, 10 of 19 in the dark, 108 of 160 of 2 to 6 pixels. Tracks on nothing fell from 7 to 5 by day and from 1 to 0 in the dark, and were on screen for 13 pictures instead of 58 by day. These seeds (1000 and up) had been used before.

**Third: one body, one mark.** Head, shirt and shoe of a runner go different ways, so the net sees three things. Of marks that stand one above the other (centres less than half a size apart sideways and 1.2 sizes up or down) only the largest is shown. Who led goes on leading, and who was hidden comes out only when it is clearly apart.

| | Three recordings outside the exam: marked | More than one on a thing | The exam: marked | More than one | Marks coming back, per second |
| --- | --- | --- | --- | --- | --- |
| Without | 64.7 % | 2.0 | 62.3 % | 4.5 | 4.0 |
| The surest stays | 64.1 % | 1.2 | 62.1 % | 2.5 | 11.5 |
| **The largest stays, and keeps leading (used)** | **64.7 %** | **1.2** | **61.7 %** | **2.2** | **5.0** |

With all three rules, `real_movers.py` as it is now:

| Recording | Marked | More than one mark on a thing | On what stands | On nothing |
| --- | --- | --- | --- | --- |
| Camera nearly still | 84 % | 5.4 | 0.8 | 1.8 |
| Between palms | 59 % | 1.5 | 0.5 | 2.1 |
| Camera pans quickly | 51 % | 1.6 | 0.1 | 1.0 |
| Wide pitch | 42 % | 0.2 | 0.8 | 1.8 |
| **All four** | **62 %** (61.7) | **2.2** | **0.5** | **1.7** |
| All four, at first | 60 % (59.8) | 4.6 | 0.7 | 3.5 |

**What is still wrong in the window**: a player near the camera still carries more than one mark now and then, some grey leftovers stand beside a runner who turned, and on the wide pitch more than half of the movers have none. That is the net, not the rules.

A first version of this test took everything that changed for a thing: shadows, leaves, single shoes. It said 31 %. That was wrong, and is not used.

**Why**: everything that moved in the training was stiff. The next training uses 345 public clips of real people, vehicles and animals. What the net made from it must reach was written down first: [PASS_MARKS.md](PASS_MARKS.md).

**Seen in the window**: a demo of 65 seconds with this version (before and after on two of the recordings, what is still wrong, and three pieces of the owner's own recordings) was given to the owner. It is not in the repository, because it shows the owner's footage. SHA-256 starts `c3fd0faede6a79a7`.

## 5. What the agents tried and what was left out

Fourteen goals, each explored twice and then attacked by a third agent. All verdicts in their own words: [swarm_verdicts.json](swarm_verdicts.json).

| Left out | Why |
| --- | --- |
| Where a hidden vehicle comes out again | right in 7 scenes, wrong in 9 |
| Relief of things in the colour of the ground | 68 of 100 in made scenes; at half the data rate about 100 wrong marks in every picture; missed a car in a real clip |
| Seeing through walls | an ordinary camera gets no light from there |
| A tracker for crowds | 2 of 47 numbers survived a pause of more than a second |
| A longer memory for the night | losses in some hovers, and the grain pulsed |
| Naming person, vehicle, animal | one name in four wrong, about half of the animals called a person |
| Finding a mover again after more than 10 s | mostly silent, and with several about one claim in four wrong |
| Nets beside the picture | the haze of the scene before after a cut; no gain measured on an Apple chip |

## Tests

- 162 tests of One Vision pass on this processor (864 s).
- With the three rules of section 4 all 165 tests of One Vision pass (468 s).
- GitHub's Mac passed all of its checks for the commit before this one, with PyTorch 2.7.1, 2.9.1 and the newest. With PyTorch 2.5.1 one check of Clear Air fails, as it did before this work: the joined GPU steps are not used there.

## Do it again

```sh
.venv/bin/python -m unittest tests.test_one_vision tests.test_one_vision_changes tests.test_one_vision_looks tests.test_one_vision_card tests.test_one_vision_feed
.venv/bin/python tools/one_vision/card_score.py run --pictures <list> --first 9900 --count 4 --out <folder>
.venv/bin/python tools/one_vision/card_score.py told --out <folder>
python tools/one_vision/outline.py --model <saved_model> --out boxes.pkl football.mkv $(seq -s, 32 6 100) pitch.mkv $(seq -s, 32 6 100)     # needs TensorFlow
.venv/bin/python tools/one_vision/real_movers.py truth --clips <folder> --outlines boxes.pkl --out truth
.venv/bin/python tools/one_vision/real_movers.py run --clips <folder> --out runs --net present=one_vision_weights/watch.pt
.venv/bin/python tools/one_vision/real_movers.py score --truth truth --runs runs
```

| Code | SHA-256 starts |
| --- | --- |
| `one_vision_looks.py` | `32400899c3b3c30d` |
| `one_vision_tracks.py` | `5e24913fa05e6b05` |
| `one_vision_engine.py` | `4119633f87bb9720` |
| `one_vision_app.py` | `eb99985151941707` |
| `one_vision_card.py` | `18226ded2cd72a14` |
| `one_vision_feed.py` | `c0fa97b9ce2e7fda` |
| `tools/one_vision/second_pass.py` | `56d38264d7de9058` |
| `tools/one_vision/card_score.py` | `1f864f26b23eb619` |
| `tools/one_vision/feeds.py` | `3fe8a78caca1f53f` |
| `tools/one_vision/outline.py` | `5f83963c90995f03` |
| `tools/one_vision/real_movers.py` | `a41389996e2b2b18` |
| `tools/one_vision/make_true.py` | `705461a63d50c2c3` |
| `one_vision_weights/watch.pt` | `fa9e6d79611b2fd2` |
