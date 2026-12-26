# Astra One Vision

One window that finds what moves, takes the haze out, brightens the dark and zooms, live, with three small neural nets built for the Apple chip. Open **Start_DroneVision_Ops.command**, choose **Astra One Vision**, then **Launch**. Or run it directly:

```sh
.venv/bin/python _OneVision.py --device mps --require-mps
.venv/bin/python _OneVision.py --source "/path/to/recording.mp4"
```

One Vision is a side project on its own branch. It is experimental and has not flown. The launcher's default mission is unchanged. Clear Air's code was divided so that One Vision can use its parts; Clear Air's own picture stayed the same, byte for byte, over 40 generated frames.

How the nets are built, trained and scored, in plain words: [NEURAL_NETWORK.md](NEURAL_NETWORK.md).

## What you do

Click a marked mover to follow it in the close view. Click the ground to look there. That is all.

| Control | Key | What it does |
| --- | --- | --- |
| Untouched | Space | The decoded picture as it arrived. Again: back. |
| Compare | C | Untouched on the left, worked on at the right. Drag the line. |
| Look | L | Clear air, Night, Natural. |
| Movers | V | Marks on or off. |
| Tiny movers | Y | Looks closer for tiny movers while you hover. On from the start; the switch is under **More**. |
| Follow next | N | Follows the next mover. |
| Zoom | `+` `-` | Opens the close view in the middle, or steps closer, and after the closest starts again with the widest. The keys stop at the ends. |
| Large | Z | The close view large, the whole picture beside it. |
| Let go | X | Closes the close view. |
| Remember | B | Remembers this place as it looks now, up to twelve of them, until the window closes or **Forget** (F). |
| Then | T | The remembered picture, laid under the present one. Again: back. |
| Save | S | The untouched frame, the picture, both close views and a receipt. |
| More | M | Speed, which processor each net runs on, frames used. Averaging on or off (K), pause (P), start over (R), quit (Q). |

**By its look** means the movement net marks nothing at the moment and the thing is found again by its picture. **TARGET LOST** in red means the mover is gone; the close view stays, live, on the ground where it was last seen, and takes the mover up again only if one of the same size, speed and place turns up within 2.5 seconds. **NOT SEEN FOR 4 s** counts on beside it, and a thin ring in the whole picture, **last seen here**, stays on the ground there for as long as the camera's motion is known. It is the place where the mover was, not a guess where it went. **OUT OF VIEW** means the place you chose has left the picture. **PICTURE FROZEN** means the feed repeats one picture. **BEHIND** means what you see is that many seconds old. **NOT WORKED ON, PICTURE UNTOUCHED** means a frame could not be processed; you then see the decoded picture.

## Tiny, usual and large movers

The movement net looks at the same frames more than once, at different sizes:

- **The whole picture**, always. It was trained for things of 2 to 38 pixels.
- **The whole picture at a quarter of the size**, always, for things of 40 pixels and more. Without it a mover a tenth of the picture wide got no mark at all. In 40 made-up scenes the middle of a mover of 48 to 160 pixels was marked in 30 of 100 pictures before and in 99 of 100 now.
- **Two quarters of the picture at twice the size**, in turns, for things below 10 pixels. In 42 made-up scenes nobody had looked at before it found 74 of 100 tiny movers (2 to 6 pixels, a fifth of a pixel to one pixel a frame) instead of 62, with 4 false marks both ways. Four quarters at a time found no more and gave 10 false marks, so two is the most.

**Hover to find tiny movers.** While the camera travels, near and far ground slide past each other and look like tiny movers. The closer look rests then, and **More** says so. It also needs time the chip has to spare: if pictures take longer than the feed brings them, it is the first thing that is dropped, and **More** says **no time**. A tiny mover that is looked for and not seen loses its mark after 0.4 seconds.

## The feed

**More** also says what arrives: the size of the picture, its data rate, how many pictures a second, how many of them are repeated and the longest wait. If the feed is below 1080 lines or its data rate is too low for small movers, the window says so once in a flight, with what to set in the drone's app, after a minute with the camera moving. It changes nothing on the drone.

## After landing: a second look at the card

The card in the drone holds four times the pixels of the live picture and hardly any traces of the link. This goes through such a recording, tile by tile at full size, and lists what moved:

```sh
.venv/bin/python tools/one_vision/second_pass.py --video "/path/to/DJI_0001.MP4" --out "/path/to/a/new/folder" --device mps --require-mps
```

The recording is only read. The new folder gets `review.mp4` (the surest movers one after the other, each beside an untouched cut-out), `movers.json` (all of them, with times and places) and `receipt.json`. `--start` and `--seconds` take a part of a recording, `--both-ways` also looks at the pictures that come after, for twice the time. A recording on a network drive works; the new folder may not lie beside the recording and not inside this repository.

In made-up scenes nobody had seen it followed 23 more of 100 movers than the live view did on the live link (44 to 41 percent before, 64 to 72 with it). In a real 4K recording of a football match its review showed 76 of 100 running players. It is slow: how slow on the Mac has not been measured. Not in the list never means that nothing moved, and it does not say what a mover is.

## What changed since last time

Press **Remember** over a place. When you are over it again, minutes or hours later, blue rings mark what looks different, and **Then** shows the place as it was. The old picture is laid under the new one through matching corners; what cannot be found again nearby is ringed, and the movement net is asked where that is not plain. Coming back beside the old spot, tall things lean the other way: they are greyed out, not ringed, and the window says which way to move once two comparisons in a row agree on it. The first comparison comes five seconds after Remember.

In 88 made-up returns that nobody had seen while it was built, 106 of 134 changes were ringed, one ring was false, and no other place was taken for the remembered one. Within minutes it found all 40. After hours, when the light has changed, it misses more than half (16 of 39 found), and things as small as a person are missed more often than others (23 of 34). Water, smoke and leaves never look the same twice: they are greyed out, and what stands in them or at the shore is not ringed. At most five rings are shown. On a real recording, 19 seconds apart, it ringed the boat that had left the dock and the one that had come. It also rings anything drawn over the video, such as another program's frame or pointer. **Nothing ringed** never means that nothing changed. Not tried: a real return after hours, night, snow.

## How the chip is used

Three nets make decisions. None of them outputs a picture.

| Net | Looks at | Answers | Size |
| --- | --- | --- | --- |
| Haze | the whole picture at 480 x 270, and what Clear Air measured in it | what is wrong with that measurement: how much light the air adds at every place, the colour of that light, where the sky is, how far the camera closed down | 1.34 million numbers |
| Movement | five frames over half a second, laid exactly on top of each other, at full size | what moves over the ground, how fast, how big; and which of the five may be averaged at each place | 0.84 million numbers |
| Zoom | a window from eight frames, on a grid of double density | how much of each frame to take at every pixel, and a 5 x 5 filter whose weights add up to one | 0.73 million numbers |

- **Neural Engine**: the nets, through Core ML, in half precision and fixed sizes.
- **GPU**: lays the earlier frames onto the present one, averages them, takes the air out and develops the picture, with single Metal passes (`one_vision_ops.py`, `clear_air_ops.py`). Each is compared with a plain PyTorch form at every start.
- **Processor**: camera motion, track numbers, the window.

At the start every net gets the same test picture on every processor there is. One that leads to a different result is refused: more than 3 % for the haze, 3 % in any figure of the movement net, two and a half grey levels in the zoomed picture. Of the others the fastest is used; the Neural Engine is preferred when it is nearly as fast, because that leaves the GPU to the picture. **More** shows what was chosen; the receipt of `--output-dir` also holds the times and why something was not used.

Core ML needs the Python package `coremltools` (`.venv/bin/python -m pip install -r requirements.txt`) and the `.mlpackage` files in `one_vision_weights`. If either is missing, everything runs on the GPU and the window says **Neural Engine not used**, with the reason, at the start and under **More**. Memory shared with Core ML saves copies. It ran without a fault on GitHub's Mac, but not yet with a Neural Engine, so it is off. On the owner's MacBook the app chose the Neural Engine for all five models on 25 December; how fast it was there has not been written down. To try it: install `pyobjc-framework-CoreML` and `pyobjc-framework-Quartz` and start with `ONE_VISION_SHARED_MEMORY=1`.

## Why it cannot make things up

The nets choose weights. The picture is then a weighted mean of pixels that were really decoded, followed by the haze arithmetic of Clear Air or a brightness curve. In the zoom a pixel may leave the range of its neighbours by at most 35 % of that range, which is what makes an edge crisp; even ground stays exactly even whatever the net answers. What an older picture shows and the newest one denies is left out, whatever the net asks for, so that nothing that has gone leaves a ghost. These limits are in the code around the nets, not in their training, and they are tested with random nets (`tests/test_one_vision.py`).

Movement is judged on the decoded frames only. Nothing that is shown is fed back into it.

## Limits

- It has not flown. On the owner's MacBook it opened on 25 December and worked through 114 frames in **Natural** without a fault; **Clear air** stopped there with an error that has been mended since and not been tried there again. Its speed there has not been measured. On GitHub's virtual Mac, which has no Neural Engine, a 1920 x 1080 frame with haze, movement and zoom takes 254 ms, and about 180 ms when the nets take turns. That is 4 to 6 pictures a second.
- If the computer needs longer for a picture than the feed takes to bring the next one, the movement net and the zoom net take turns: each looks at every second picture, and marks move on in between by their own speed. In **Clear air** and **Night** only the zoom net does so, because these pictures need the movement net's answer in every one. **More** shows it. If that is not enough, the picture is worked on at 1280 or 960 wide and the window says so. **Untouched** and the saved `raw.png` keep the size of the feed.
- At night the picture is averaged for as long as the ground stays the same. Things that sway or stand up above the ground are averaged less and keep more grain. Where the long average and the last five frames differ by more than grain, the last five frames are shown, so that somebody dim who walks is seldom averaged away. They do get fainter: walkers keep about a third of their contrast, a single frame shows about 70 %. In 40 made-up night scenes a single frame showed 52 dim walkers; this picture kept 47 of them, Fable View 40 and its strongest setting 18.
- In the dark most movers are missed. In made scenes it found 72 of 81 by day and 6 of 25 at night; Fable View and Motion Rev3 found fewer both times. On real people it is less by day too, see below. **No movers seen** never means that nothing moves.
- The feed does not say how its colours were coded. If it is the newer standard (BT.709), greens look too green and reds too dull, here and in every other window. One recording from the aircraft's own card beside the stream would settle it.
- When the drone's camera steps its exposure behind haze, the picture steps along, and more strongly than the feed. Where the drone changes lenses, one picture is shown untouched.
- Leaves and water that move in the wind can still be marked as movers now and then.
- Haze is computed over clear photos for the training. Real haze can differ: an earlier net that scored best on such photos overlooked most of the haze in a real recording. The present one was chosen on that recording too, by little, and on one place in it. **More** says "Haze net"; to measure as in Clear Air instead, start with `--air measured`. In zoomed views its lead over Clear Air is small.
- Something large, like a person close by, gets several marks: one on the head, one on the feet. The number of movers shown is then too high.
- A followed thing that nothing marks for a moment is held by what it looks like, up to 10 seconds, and the close view says **by its look**. That needs it to have been marked once and to differ from the ground it came over. Turning around, going behind something or a second one like it beside it ends the lock.
- Movers in the training were stiff shapes laid into photos. **Real people are found less well**: in four public football recordings 62 of 100 moving players and balls were marked, 84 in the best (camera nearly still) and 42 in the worst (wide pitch, camera flies slowly). On six moments that nobody had looked at before it was 51 of 100, or 55 with the comb edges of these old recordings taken out: expect about half on new footage, not 62. Between 48 and 96 pixels tall it was 32 of 100. A player near the camera still gets several marks now and then. A net that learns from real people is being made. How many it finds in flight is not known.

## Checks

```sh
.venv/bin/python _OneVision.py --selftest --device mps --require-mps
env DRONE_VISION_NO_RELAUNCH=1 .venv/bin/python -m unittest tests.test_one_vision tests.test_one_vision_changes tests.test_one_vision_looks tests.test_one_vision_card tests.test_one_vision_feed
```

The marks it is judged by were written before the training (`analysis/one_vision_20261224/MARKS.md`), and what is measured before the first run (`EXAM.md` beside it). Three were met, three missed. Met: movers found, false marks, zoom. Missed: haze (0.8 dB better than Clear Air, 1.0 wanted), darkness (0.5 dB better than Fable View, 1.0 wanted), and equal figures in Core ML. All of it: `analysis/one_vision_20261224/README.md`.

## What the nets learned from

Photos from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)): 5,692 for the training, 290 held out, 214 more for the final score only. The haze net learned from 4,634 of them: photos that are hazy themselves were left out. Still frames from YouTube-UGC clips ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): 102 clips for the training, 8 held out; 19 more were used for scoring only. The pictures were cropped, resized and changed: moved, hazed, darkened, compressed. Every one is listed with its author, title and page in `analysis/one_vision_20261224/TRAINING_PICTURES.csv`. The authors do not endorse this project. No footage of the owner was used for the training.
