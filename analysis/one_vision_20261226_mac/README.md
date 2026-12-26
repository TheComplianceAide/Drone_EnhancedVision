# One Vision, the night on the Mac: 25 to 26 December 2026

What was built, how it was measured, and what did not work. "Before" is commit `6b80c44`. The recordings are the owner's; they are not in this repository, and no picture of them is.

## What is new

1. **Marks are believed by more than their look** (`one_vision_doubt.py`, `one_vision_trust.py`). The camera's motion is taken out of every trail, a cut-out is shown to a naming net, and a tiny decision net weighs all of it.
2. **Whole things with names** (`one_vision_things.py`, `one_vision_names.py`): people, animals, boats, vehicles, birds; also those that stand.
3. **What lands or stops stays marked** (`one_vision_rest.py`).
4. **A followed car that is out of sight** is searched where it can have gone (`one_vision_hidden.py`).
5. **The movement net** was taught further on real flights with movers laid in.
6. **The zoom** is a new net with a memory that lies fixed on the ground, and the close view holds its place better.
7. **A movement net for the dark** takes over when the picture is dark.
8. **The follow lock** no longer takes what it learned while a thing went under a tree for the thing itself, and asks for a clearer match after a gap.

## Moving things, day

Clips of 8 seconds from flights of four days that no net learned from, coded like the live link, with birds, people, cars and patches laid in. The first eight were used for tuning, the other eight only to check. They were checked three times, each time after a change, so the last figures flatter a little.

| Clips that were kept aside, 126 movers | Before | Now |
| --- | --- | --- |
| Marked as sure, share of all moments | 60 % | 57 % |
| Marked at least once | 92 | 99 |
| Sure marks on nothing, a picture | 8.23 | 1.35 |
| Things laid in that stand still, marked | 42 % | 21 % |

| Clips used for tuning, 131 movers | Before | Now |
| --- | --- | --- |
| Marked as sure | 72 % | 73 % |
| Sure marks on nothing, a picture | 5.62 | 1.21 |

Weakest: birds under 12 pixels (48 %) and people under 12 pixels (34 %) in the clips kept aside. Before: 42 % and 47 %.

## Real people, recordings nobody trained on

The four public recordings of `tools/one_vision/real_movers.py` (YouTube-UGC, CC BY 4.0: football seen from a drone and from the stand), through the live link, 656 moving people and balls. Truth: torchvision's Faster R-CNN, which is not in the app, and whether the picture under an outline changes. Scored is the whole app (`tools/one_vision/real_app.py`), and only marks shown as sure.

| | Before | Now |
| --- | --- | --- |
| Marked, all | 56 % | **74 %** |
| 48 to 96 pixels tall | 32 % | 73 % |
| 96 to 192 pixels tall | 65 % | 86 % |
| Below 24 pixels, nearly all balls | 44 % | 25 % |
| More than one mark on a thing, a picture | 4.7 | 0.5 |
| Marks on nothing, a picture | 3.5 | 0.9 |
| Marks on people who stand, a picture | 0.8 | 4.5 |

The six moments of `tools/one_vision/second_places.txt`, which nobody had looked at when they were chosen, 713 moving people and balls, scored once:

| | Before | Now |
| --- | --- | --- |
| Marked, all | 41 % | **72 %** |
| 48 to 96 pixels tall | 37 % | 66 % |
| 96 to 192 pixels tall | 48 % | 89 % |
| Below 48 pixels | 23 % | 14 % |
| More than one mark on a thing, a picture | 1.2 | 0.6 |
| Marks on nothing, a picture | 0.9 | 0.4 |
| Marks on people who stand, a picture | 0.2 | 1.5 |

A ball at somebody's feet shares that person's frame and counts as missed in both tables: 30 of the 77 below 24 pixels in the first. People who stand are marked on purpose since they are recognised. The figures of `analysis/one_vision_20261226/README.md` are for the net and the tracker alone and with another detector's outlines.

## Together with the cloud session's work

The closer look for tiny movers and the look for large ones cost time, and a movement net that rests every second picture loses more than they bring. Eight tuning clips, an M4 Pro:

| | Sure | Sure marks on nothing |
| --- | --- | --- |
| The movement net sees every picture, no extra look | 73 % | 1.14 |
| With two quarters looked at closer | 70 % | 1.23 |
| One quarter looked at closer, the nets take turns | 65 % | 0.84 |

So the closer look runs only when there is time to spare; on an M4 Pro at 30 pictures a second there is none. Those clips fly; how much it brings in a hover with these nets was not measured. The look for large movers is used only without the finder: with it, a flock at half size was marked 88 instead of 99 % of the time, and real people 70 instead of 74 %.

A figure depends a little on the computer's pace, because the finder and the naming net run beside the picture: two scores at once gave 69 % and 0.78 where one alone gave 72 % and 1.17.

## Real birds and real water

| Recording | Before | Now |
| --- | --- | --- |
| Flock over a river, in the air, sure | 97 % | 100 % |
| The same at half the size | 65 % | 99 % |
| After landing | 23 % | 76 % |
| Geese on water, three recordings | 2, 3, 15 % | 75, 94, 96 % |
| Surf, three recordings: sure marks on nothing, a picture | 1.27, 1.45, 0.86 | 0.03, 0.16, 0.19 |

The decision net learned from marks on these same recordings. On surf it had not learned from, it let 0.1 to 0.2 a picture through.

## Dusk and night

The eight tuning clips made dark (few photons, sensor noise, gain, the link): sure 54 % at dusk, 23 % at night (before: 54 % and 26 %, with four times and three times as many marks on nothing). Tried:

| At night | Sure |
| --- | --- |
| as it is | 23 % |
| cut-outs made brighter for the naming net | 23 % |
| the movement net given three pictures averaged at every moment | 26 % |
| a movement net taught with night clips too | 28 % |
| the link at 40 instead of 8 Mbit/s | 31 % |
| both the link at 40 Mbit/s and pictures averaged | 36 % |
| **a net for the dark, 13 pictures averaged to five (in the app)** | **32 %** |

At night the movement net itself saw too little: a cue on 56 of 100 movers, against 92 by day. The steps after it lost more too (23 of those 56 ended as sure marks, by day 71 of the 92), but they cannot bring back what the net does not see. So a second movement net takes over when the picture is darker on average than 52 of 255, and gives back above 58. Each of its pictures but the newest is averaged with its two neighbours. That is made once for every picture and used while it grows old, so it costs 2 to 3 ms and the net still sees 30 pictures a second.

It learned from fewer than 2,000 pieces of the owner's flights by day, made dark by chance amounts, starting from the net that had seen some night clips. After 9,000 steps it was best; after 31,000 it marked 29 instead of 32. Eight clips that nobody had used for the night, 126 movers (a first, slower form of the averaging had 24 %, 60 and 0.69 there):

| At night, clips kept aside | Version of 24 December | Usual net | Net for the dark |
| --- | --- | --- | --- |
| Marked as sure | 24 % | 19 % | 23 % |
| Marked at least once | 56 | 48 | 51 |
| Sure marks on nothing, a picture | 1.36 | 0.67 | 0.55 |

At dusk both nets did equally well (52 and 53 %), so there the usual one stays. A decision net taught on marks in the dark was worse than the one there is: at the same number of false marks 58 instead of 66 of 100, on flights it had not learned from (the present one knew them by day). All of this is daylight made dark by computing; no real night flight has been measured.

## Hidden cars

Cars painted into real flights, one of them followed, which is not drawn for some seconds and goes on where it would have gone. Followed again, right, by time out of sight (an earlier version of this page wrongly said the cars were real):

| | 2 s | 3.5 s | 5 s |
| --- | --- | --- | --- |
| Before | 6 of 6 | 0 of 7 | 0 of 7 |
| Now | 6 of 6 | 4 of 7 | 4 of 7 |

In 2 of the 20 a wrong place was followed at the end.

## Zoom

On 28 places clicked in real flights the close view stayed within 10 pixels of the place in 18 (before: 10); the middle error was 3 pixels instead of 23. On 72 made-up clips it is 1.36 dB closer to the truth (1.5 were asked for, so that mark is missed) and small letters are misread 34 % less often. On real flights the picture itself looks nearly the same as before.

## Speed

M4 Pro, 24 GB, 1920 x 1080 at true speed: 29.7 to 30.1 pictures a second. The movement net sees all of them in a quiet scene, 22 a second in a busy one, 15 with the close view open. The Mac in the field has not been measured.

## What did not work

- **A second round of teaching for the movement net**, five hours, with night clips: water 64 % (67 % before), real birds 45 % (62 %) at one false answer a picture. Not used. Blends of the two were no better.
- **The naming net in 8 bits**: likeness to the original only 0.88 on real cut-outs. It is kept in half precision, in two pieces.
- **The naming net alone as the judge**: it hid most small people and cars (13 % sure on the tuning clips). That is why there is a decision net.
- **A decision net taught on crowded clips only** doubted one small thing in a quiet picture. Now it is also taught that.
