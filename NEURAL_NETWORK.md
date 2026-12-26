# The neural network of Astra One Vision

As of 25 December 2026. How to use the app: [ONE_VISION.md](ONE_VISION.md). Every test result: [receipt](analysis/one_vision_20261224/README.md).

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
3. The **movement net** looks at five frames: now and 1, 3, 8 and 16 frames ago, about half a second.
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

## What it cannot do

- **In the dark it finds 6 of 25 movers.** That is the weakest point.
- It does not say what a mover is: person, animal or vehicle.
- It does not estimate where a vehicle goes once it is out of sight. A followed mover that is hidden is reported as **TARGET LOST**.
- It does not see through walls. No net can do that with an ordinary camera: the light never reaches it.
- It does not recognise who somebody is, and is not meant to.

## What is being built next

Nothing in this section works yet.

1. **Learning from the owner's own footage.** `Start_Own_Footage.command` takes still pictures from it on the owner's Mac. The plan: a slow teacher sees the full 4K recording, future frames included, and marks what moves; the small live net sees only what the live link would show and learns to find the same. The footage and the pictures stay on the owner's machines.
2. **58 agents** test fourteen goals: tiny movers, animals, movers in the dark, a travelling camera, where a hidden vehicle is, finding a mover again, many at once, what kind of mover, far zoom, a better feed, the night picture, hidden things, full speed on the chip, and learning from own footage. Each goal is explored twice and attacked once by another model; the best six are built and reviewed.
3. **What proves itself joins the app.** The rule stays: measured against the present net on scenes nobody has seen before, failures written down.

## Added on the Mac, 26 December

The figures above are those of the nets of 24 December. Since then, on the branch with the work done on the Mac:

- The **movement net** is wider (3.54 million numbers) and was taught further on real flights with movers laid in.
- The **zoom net** is a new one (4.68 million numbers). It sees nine frames and its own earlier answers, which lie on a sheet fixed to the ground.
- A **finder** and a **naming net**, both trained by others, say what a thing is. They run beside the picture and never touch it.
- A tiny **decision net** weighs what is known about every mark and says which to believe.

What they reach and what failed: [analysis/one_vision_20261226_mac/README.md](analysis/one_vision_20261226_mac/README.md).
