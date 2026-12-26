# The neural network of Astra One Vision

As of 26 December 2026. How to use the app: [ONE_VISION.md](ONE_VISION.md). Every test result: [first receipt](analysis/one_vision_20261224/README.md), [second receipt](analysis/one_vision_20261226/README.md).

## In short

It is three small neural nets that work together on the live picture of the drone, on the Mac itself. Nothing goes to the internet.

| Net | Its question | What the pilot gets |
| --- | --- | --- |
| **Haze** | How much of this light is only haze? | A clear picture of far ground |
| **Movement** | What moves over the ground, where, how fast, how big? And which older frames may be averaged here? | Marks on movers, following, a cleaner picture in the dark |
| **Zoom** | Which of the last eight frames shows this spot best? | A sharper close view |

The nets **decide**, they do not paint. The picture is always made from pixels the camera recorded. This is the main difference from "AI upscaling", which makes detail up.

Together they have 2.9 million numbers, about 6 MB. That is tiny on purpose: they have to run on every frame.

## One frame, step by step

1. The newest frame of the feed is decoded.
2. The processor measures how the camera moved. The GPU lays earlier frames exactly on top of the new one.
3. The **movement net** looks at five frames: now and 1, 3, 8 and 16 frames ago, about half a second. It does so up to four times: the whole frame, the whole frame at a quarter of the size for large movers, and in a hover two quarters of the frame at twice the size for tiny ones.
4. The **haze net** looks at the whole frame, small, beside the main work.
5. The GPU averages what may be averaged, takes the haze out and sets the brightness.
6. If the close view is open, the **zoom net** looks at that window in eight frames, up to 16 frames back.
7. The tracker joins the marks of single frames to movers with a number, and holds a followed one by its look when the net marks nothing.

## The three nets

All are convolutional nets in U shape: they look at fine detail and at a wider view together. They use only steps that the Apple Neural Engine can run, in fixed sizes and half precision.

| | Haze | Movement | Zoom |
| --- | --- | --- | --- |
| Code | `one_vision_air.py` | `one_vision_watch.py` | `one_vision_zoom.py` |
| Numbers | 1,343,463 | 835,098 | 725,608 |
| Convolutions | 25 | 23 | 21 |
| Widths | 32, 48, 80, 128 | 32, 64, 96 | 48, 96 |
| Sees | the frame at 480 x 270, and what the formulas of Clear Air measured in it | brightness and colour of five frames at full size | eight frames on a grid of double density, and where each frame's pixels lie on it |
| Answers | maps of haze and sky, the colour of the air (3 numbers), its exponent, the light the camera held back | per 4 x 4 pixels: a mover or not, where, its step per frame, its size; and the share of each frame | the share of each frame, and a 5 x 5 filter per pixel that adds up to one |
| Limits in the code | an untrained net gives exactly Clear Air's result | an older frame has no say where the newest one denies it | a pixel may leave the range of its neighbours by 35 % of that range at most |
| Trained | 6,561 steps | 34,634 steps | 73,167 steps |
| SHA-256 | `ac078fb3` | `fa9e6d79` | `7fcd5062` |

## What they learned from

- 5,692 public photos (Open Images, CC BY 2.0) and frames of 102 public clips (YouTube-UGC, CC BY 4.0). Haze: 4,634 of the photos.
- The scenes are made from them, so the truth is known: a drifting camera, movers laid in, haze, darkness, sensor noise, trees that stand up, water and leaves that sway, and the compression of the live link.
- What is rewarded. Haze: closeness to the clear picture, colour counted extra. Movement: movers found at the right place, speed and size, false marks punished, and a clean picture. Zoom: closeness to the sharp picture and its edges.
- **No net has learned from the owner's footage so far.** One of the owner's recordings helped to choose among six finished haze nets.

Training code: `tools/one_vision/` (`make_clips.py`, `make_zoom.py`, `make_air.py`, then `train_watch.py`, `train_zoom.py`, `train_air.py`).

## How it uses the Apple chip

- **Neural Engine**: the nets, through Core ML. **GPU**: laying frames on top of each other, averaging, haze, brightness, with Metal. **Processor**: camera movement, tracks, the window.
- At every start each net gets a test picture on every processor. One that answers differently is refused, the fastest of the others is used. **M** in the app shows which.
- On 25 December the owner's MacBook opened the app on its GPU, and the app chose the Neural Engine for all five models. **How many frames per second it reaches there has not been measured.** GitHub's Mac, which has no Neural Engine, manages 4 to 6 with haze, movement and zoom at once.

## How good it is

Six marks were set before the training. **Three were met, three missed.**

| | Result | Mark |
| --- | --- | --- |
| Movers found by day | 72 of 81; the best of the older programs 63 | met |
| False marks where nothing moves | 11 in 3 minutes; the best older one 54 | met |
| Zoom | 1.67 dB closer to the truth than the best older one | met |
| Haze | 0.80 dB better than Clear Air, 1.0 wanted | **missed** |
| Dark picture | 0.50 dB better than Fable View, 1.0 wanted | **missed** |
| Same answers in Core ML | up to 5.0 % apart in a single figure, 3 % allowed | **missed** |

These are made scenes and public clips. Real haze, real night and finding movers in flight have not been measured.

### Real people: the weak spot found on 26 December

The made-up scenes only hold things that slide along stiffly. Real people swing arms and legs. So the net was tried on public football recordings (1080p, through the live link). A public detector outlines every person, vehicle and ball there, and the recording itself shows which of them move.

| Public recording | Moving people and balls that got a mark |
| --- | --- |
| Camera nearly still, players near | 84 of 100 |
| Pitch between palms | 59 of 100 |
| Camera pans quickly | 51 of 100 |
| Wide pitch, camera flies slowly | **42 of 100** |
| **All four together** | **62 of 100** |
| Six moments of other recordings, never looked at before 26 December (`second_places.txt`) | **51 of 100**, 55 without the comb edges of these old recordings |
| Of these, 48 to 96 pixels tall | **32 of 100** |
| Of these, 96 to 192 pixels tall | 66 of 100 |
| Of these, larger | 86 of 100 |

- A runner near the camera often gets several marks (head, shirt, feet): 5 too many in a picture of the first recording. Before 26 December it was 12. Of marks that stand one above the other only the largest is shown now.
- About two marks in a picture stand where nothing moves. Before 26 December it was three to four.
- The review of the 4K original after landing showed 40 of 100 of these players. Its threshold had been set on made-up scenes. With a lower one it shows 63, and with the next point 76. (An earlier version of this page said 43, 71 and 86. That counted moments in which a player was not seen.)
- One fault was in the app, not in the net. The look at a quarter of the size sometimes guesses "something large here", and that guess wiped out players the net had already seen. A guess now gives way to a surer mark. All four together went from 60 to 64, the wide pitch from 34 to 46. The fault was found on one of these recordings, so part of the gain may be luck: on three other recordings the rule changed almost nothing (67 of 100 before and after).
- A second fault: when the net loses a player for a moment, the mark went on by itself for up to a second and drifted away from the player. Nearly half of all marks were such leftovers. A mark now goes 0.2 seconds after the last sighting, unless you follow that mover. It keeps its number if it is seen again. Marks on nothing fell from 3.9 to 1.8 in a picture. The price is two of 100 players: 62 instead of 64.

This is why the next training uses real people.

## What it cannot do

- **In the dark it finds 6 of 25 movers.** That is the weakest point.
- It does not say what a mover is: person, animal or vehicle.
- It does not estimate where a vehicle goes once it is out of sight. A followed mover that is hidden is reported as **TARGET LOST**, with a ring where it was last seen.
- It does not see through walls. No net can do that with an ordinary camera: the light never reaches it.
- It does not recognise who somebody is, and is not meant to.

## What the 58 agents brought

They tested fourteen goals. Each goal was explored twice, then a different model tried to break the result. Six pieces were built and reviewed. What is in the app now:

| New | Measured on made-up scenes nobody had seen before |
| --- | --- |
| **Large movers.** The movement net also looks at the frame at a quarter of its size. | A mover of 48 to 160 pixels is marked in 99 of 100 pictures. Before: 30. |
| **Tiny movers.** In a hover the net also looks at two quarters of the frame, twice as large. | 74 of 100 movers of 2 to 6 pixels found. Before: 62. False marks the same, 4 in 42 scenes. |
| **Not seen for N s.** A followed mover that disappears leaves a thin ring where it was last seen, and the seconds count. | Does not guess. |
| **Feed check.** The window says when the live picture itself is too poor for small movers. | Tested with files of known data rate. |
| **Second look at the card.** After landing a separate program goes through the 4K recording and makes a review video of what moved. | 23 more of 100 movers followed than live. On a real 4K football recording its review shows 76 of 100 running players. |

What did not make it, and why:

- **Guessing where a hidden vehicle comes out.** It named the right one in 7 scenes and a wrong one in 9. That is worse than saying nothing.
- **Seeing through walls.** Not possible with an ordinary camera: the light never reaches it. What can work is **relief**: a person or a car in the colour of the ground still stands up from it, and a passing camera sees that. On made-up scenes this found 68 of 100. With half the data rate it marked about 100 wrong places in every picture, and on a real clip it missed a car. Not good enough for a live mark.
- **Many movers at once.** The new tracker kept numbers better in crowds, but lost nearly all of them after a pause of the feed of more than a second.
- **A longer memory for the night.** Better in flight, worse in some hovers, and the grain pulsed.
- **Saying what a mover is.** On the app's own marks one name in four was wrong, and about half of the animals were called a person.
- **Finding a mover again** when it comes back later: after more than ten seconds it mostly says nothing, and with several movers about, one claim in four was wrong.
- **Running the nets beside the picture** for more speed: after a cut it showed the haze of the scene before. No gain has been measured on an Apple chip.

## What is being built next

1. **A better movement net, first round: not good enough.** Five versions learned from drawn animals, tiny movers and dark scenes. The best one finds 64 instead of 58 of 100 tiny movers, but it missed three of the marks written down before (`analysis/one_vision_20261226/PASS_MARKS.md`), and with real people it is slightly worse (59 instead of 62 of 100, and 38 instead of 51 on six new moments). So the present net stays in the app.
2. **Second round, learning from real people: running since 26 December, 05:35 UTC, on five of GitHub's Macs.** It goes into the app only if it marks at least 77 of 100 real movers, with no more false marks than today. `tools/one_vision/make_true.py` goes through 345 public clips (CC BY 4.0) as they are: a detector outlines people, vehicles and animals, the recording shows which of them move and how fast, and a small camera flight, night and the live link are laid over it. The recordings in the table above, and everything else by their authors, are kept out. The detector is only used for this. It does not run in the app. The set is finished: 4,064 short scenes from 256 of the clips, with 8,279 moving people, vehicles and animals. In the others the camera could not be followed, or nothing moved.
3. **Learning from the owner's own footage.** `Start_Own_Footage.command` takes still pictures from it on the owner's Mac. The agents' advice was to use it as an exam first: how many of the real animals, people and cars does the present net find? The footage and the pictures stay on the owner's machines.

## Added on the Mac, 26 December

The figures above are those of the nets of 24 December. Since then, on the branch with the work done on the Mac:

- The **movement net** is wider (3.54 million numbers) and was taught further on real flights with movers laid in.
- In the dark a **second movement net** of the same size takes over. It gets 13 pictures averaged to five, and learned from flights made dark. It marks 23 instead of 19 of 100 movers on dark test flights, with somewhat fewer false marks.
- The **zoom net** is a new one (4.68 million numbers). It sees nine frames and its own earlier answers, which lie on a sheet fixed to the ground.
- A **finder** and a **naming net**, both trained by others, say what a thing is. They run beside the picture and never touch it.
- A tiny **decision net** weighs what is known about every mark and says which to believe.

What they reach and what failed: [analysis/one_vision_20261226_mac/README.md](analysis/one_vision_20261226_mac/README.md).
