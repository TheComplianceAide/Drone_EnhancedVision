# What a new movement net has to meet

Written on 26 December 2026, before the first new net was scored. "Present" is
`one_vision_weights/watch.pt` of commit 6b80c44, SHA-256 starting `fa9e6d79`,
run through the same code on the same pictures. Every mark is scored on seeds
no earlier score used.

| | Where | Mark |
|---|---|---|
| 1 | The movement lane of `one_vision_validation.py`, new seeds: vehicles and people of 2 to 38 pixels by day | Found no less than present, other marks no more than present |
| 2 | Drawn animals laid into real wind and water (ten cuts of public clips), new seeds | A cue above 0.3 in at least 55 % of the frames in which an animal moves (31 % for present in the swarm's test), and at most 0.2 false marks per frame |
| 3 | Tiny movers, 2 to 6 pixels, 0.2 to 1 pixel per frame, new seeds, the usual look alone | At least 8 points more found than present, other tracks no more than present |
| 4 | Movers in the dark, 40 scenes, each also by day | At least 5 points more of those found by day are kept, other tracks no more than present |
| 5 | Averaging: the `calm` figure on the clips held back | No more than 1 % worse than present on any of the three held sets |
| 6 | The 17 public clips and the owner's recordings, every confirmed mark | No more than 10 % more marks than present that are nothing when looked at |

A new net replaces the present one only if marks 1, 5 and 6 hold and at least
one of 2, 3 and 4 does. If it does not, the present net stays and this
directory says so.

The training is `.github/workflows/one-vision-movers.yml`: 2 settings with 2
runs each, and one run without the new clips. Which of them is scored here is
decided by the clips held back, not by these marks.

## Added on 26 December, 02:15 UTC, before any new net was scored: real people

The marks above hold only things that were drawn or laid in. The present net
was then tried on public recordings of real people
(`tools/one_vision/real_movers.py`; the truth comes from a detector and from
the recording itself). It marked 60 % of the 533 moving people and balls in the four
clips (84, 60, 48 and 34 %), with 3.5 marks per picture on nothing, 0.7 on what
stands and 4.6 further marks on something already marked.

| | Where | Mark |
|---|---|---|
| 7 | The five nets being trained now, `real_movers.py`, all four clips | Reported, and no less than present minus 3 points |
| 8 | A net trained on real scenes (`make_true.py`), same four clips | At least 15 points more marked than present, marks on nothing and on what stands together no more than present |
| 9 | The same net, marks 1, 5 and 6 above | Hold as written |

A net trained on real scenes replaces the present one only if 8 and 9 hold.
**Added at 03:20 UTC, still before any new net was scored.** One rule of the app
changed: an unsure large cue no longer wipes out surer marks inside it. With it
the present net marks 64 % of the 533, with 3.9 marks per picture on nothing,
0.7 on what stands and 5.6 further ones. Old and new nets are all scored with
this rule.

**Added at 04:00 UTC, still before any new net was scored.** A second rule: a
mark goes 0.2 seconds after its last cue. With both rules the present net marks
62.3 % of the 533, with 1.8 marks per picture on nothing, 0.5 on what stands and
4.5 further ones. Old and new nets are scored with both. Mark 8 therefore asks
for 77.3 %, with no more than 2.3 marks on nothing and on what stands together.
That is harder than what was written above in both figures.

**Added at 04:35 UTC, still before any new net was scored.** A third rule: of
marks one above the other, the parts of one person, one stays. With all three
the present net marks 61.7 %, with 1.7 marks per picture on nothing, 0.5 on what
stands and 2.2 further ones. The bars of mark 8 stay as they are: 77.3 %, and
2.3 marks on nothing and on what stands together. Mark 7 asks for no less than
58.7 %.

Which run is scored is decided on the held-out real scenes (`true-held`, 24
clips by authors who are in no other set) together with the held-out made ones.

## Round one, scored 26 December, 06:10 UTC: the present net stays

Scored was `usual-1` (SHA-256 of the printed net starts `5f4d0ac1`), the best of
the seven by the held-back scenes. New seeds from 110000 on, both nets on the
same pictures and through the same rules.

| | Present | New | Asked | |
|---|---|---|---|---|
| 1 Movers by day, 30 scenes | 69 of 75, 4 other tracks | 69 of 75, 2 | no fewer, no more | holds; in 20 scenes where nothing moves it had 2 other tracks, present none |
| 2 Animals, 10 scenes | 40 % | 45 %, 0.14 false marks per frame | 55 %, at most 0.2 | **missed** |
| 3 Tiny, 24 scenes | 139 of 240 (58 %), 4 | 153 of 240 (64 %), 4 | 8 points more | **missed**, 6 more |
| 4 Dark, 40 scenes, of those found by day | 27 of 76 (36 %), 8 | 29 of 77 (38 %), 16 | 5 points more, other tracks no more | **missed** in both |
| 5 `calm` on three held sets | 0.928, 0.889, 0.931 | 0.928, 0.874, 0.926 | at most 1 % worse | holds |
| 6 Public clips and the owner's | | | | not looked at: 2, 3 and 4 already failed |
| 7 Real people | 61.73 % | 58.72 % | no less than 58.73 % | **missed**, by a hair |

On the clips held back it had looked far better: of drawn animals and tiny
movers 46 of 100 at 0.1 false cues per megapixel, present 17. Little of that
reaches the marks on the screen, because the tracker collects weak cues over
several pictures anyway. The held-back figure picks a run. It is not a result.
Every scene of the lanes: [round_one.jsonl](round_one.jsonl).

**Also tried and dropped: more picture sizes.** The net reads the picture at
full and at quarter size. With a half-size look added, real movers marked went
from 59.5 to between 62.5 and 64.7 % on the four exam clips, but on the three
clips kept for choosing settings (hockey, big65, car) from 64.1 down to between
57.1 and 62.9 %. Settings are chosen on the second set, so the app keeps its two
sizes. (These figures come from a separate set of stored looks and do not
compare with the 61.7 % above.)

## Round two, started 26 December, 05:10 UTC

`one-vision-real.yml` goes on from the net `usual-1` of the first round, chosen
by the held-back made scenes alone (58 of 100 movers at 0.1 false cues per
megapixel; the present net 42). A quarter, a half or three quarters of each
lesson come from the 4,064 real scenes. Which of its nets is scored on marks 8
and 9 is decided by the held-back scenes, the real ones (`true-held`) first.

**Ended 10:32 UTC. The choice, written at 10:45 UTC before any of these nets saw an
exam clip.** Movers found at 0.1 false cues per megapixel, held-back scenes:

| | Real scenes (347) | Made, usual (347) | Made, dark (389) | Made, animals and tiny (413) |
|---|---|---|---|---|
| Present | 0 % | 61 % | 45 % | 17 % |
| Start of this round, `usual-1` | 0 % | 62 % | 50 % | 46 % |
| `some-1`, a quarter real | 57 % | 59 % | 50 % | 40 % |
| `half-1` | 67 % | 58 % | 50 % | 41 % |
| `half-2` | 71 % | 57 % | 52 % | 35 % |
| `most-1`, three quarters real | **75 %** | 43 % | 48 % | 33 % |
| `most-2` | 75 % | 42 % | 49 % | 31 % |
| Mean of the two halves | 65 % | 59 % | 49 % | 39 % |
| Mean of the two mosts | 72 % | 51 % | 49 % | 34 % |
| Mean of all four | 69 % | 57 % | 48 % | 38 % |

By the rule above `most-1` is the one that marks 8, 9 and 10 decide on. It has lost
18 points on made scenes by day, so mark 1 is where it is likely to fail. `half-2`,
the best on real scenes among those that kept the made ones, is run beside it and
reported. If only `half-2` passes, it has been picked with the exam in view, and
it needs six more moments nobody has looked at before it may go into the app.
The present net's 0 % is no mistake of the count: the same figure at 1 false cue
per megapixel is 5 %. It says how foreign those cut-together scenes are to it, not
how it does in a recording, where it marks 51 to 62 %.

## Added on 26 December, 08:15 UTC, before any net was run on them: a second exam of real people

The four clips of mark 7 have been looked at often, and one of the app's rules
was found on them. So there is a second exam: six moments out of four public
recordings of football, in a yard, on snow, at a goal and in a hall
(`tools/one_vision/second_places.txt`, YouTube-UGC, CC BY 4.0, all by one
author). No net learned from them. Four stills of another match by the same
author are among the training pictures. The moments were
chosen by what they show, not by any score. They are 1024 x 576 pixels, smaller than the
drone's picture, and all are football.

Mark 10: a new net marks at least 5 points more of the movers there than the
present one, with no more marks on what stands and on nothing.

**Scored 08:47 UTC**, present net and the best of round one, 621 moving people
and balls:

| | Present | Round one | |
|---|---|---|---|
| yard | 55 % | 39 % | |
| snow | 76 % | 71 % | |
| snowplay | 45 % | 40 % | |
| goal | 41 % | 20 % | many people behind a fence |
| hall | 50 % | 39 % | |
| halfway | 42 % | 20 % | camera swings |
| **All** | **51.2 %** | **37.8 %** | |
| Per picture: double, on what stands, on nothing | 0.8, 0.1, 0.5 | 0.3, 0.1, 0.3 | |

So the four clips of mark 7 flatter the app: 61.7 % there, 51.2 % here. For
mark 10 a new net needs at least 56.2 % here.

The recordings turned out to be interlaced: whatever moves has comb edges, which
a drone's picture does not have. The same moments with the comb taken out
(`fetch_place.sh NAME FOLDER smooth`, 610 movers): present 55.2 %, round one
44.8 %; on nothing 0.7 and 0.6. Mark 10 is decided on the clips as first cut. This
second figure is reported beside it.
