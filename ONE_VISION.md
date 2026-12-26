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
- **The whole picture at a quarter of the size**, for things of 40 pixels and more. It is used only where the finder is missing: that knows people, animals and vehicles of that size, and this look took a flock of small birds for one large thing (88 instead of 99 of 100 bird marks in one recording) and marked 70 instead of 74 of 100 real moving people. Without it a mover a tenth of the picture wide got no mark at all. In 40 made-up scenes the middle of a mover of 48 to 160 pixels was marked in 30 of 100 pictures before and in 99 of 100 now.
- **Two quarters of the picture at twice the size**, in turns, for things below 10 pixels. In 42 made-up scenes nobody had looked at before it found 74 of 100 tiny movers (2 to 6 pixels, a fifth of a pixel to one pixel a frame) instead of 62, with 4 false marks both ways. Four quarters at a time found no more and gave 10 false marks, so two is the most.

**Hover to find tiny movers.** While the camera travels, near and far ground slide past each other and look like tiny movers. The closer look rests then, and **More** says so. It also needs time the chip has to spare: if pictures take longer than the feed brings them, it is the first thing that is dropped, and **More** says **no time**. On a Mac mini M4 Pro there is no time for it at 30 pictures a second. A tiny mover that is looked for and not seen loses its mark after 0.4 seconds.

## The feed

**More** also says what arrives: the size of the picture, its data rate, how many pictures a second, how many of them are repeated and the longest wait. If the feed is below 1080 lines or its data rate is too low for small movers, the window says so once in a flight, with what to set in the drone's app, after a minute with the camera moving. It changes nothing on the drone.

## After landing: a second look at the card

The card in the drone holds four times the pixels of the live picture and hardly any traces of the link. This goes through such a recording, tile by tile at full size, and lists what moved:

```sh
.venv/bin/python tools/one_vision/second_pass.py --video "/path/to/DJI_0001.MP4" --out "/path/to/a/new/folder" --device mps --require-mps
```

The recording is only read. The new folder gets `review.mp4` (the surest movers one after the other, each beside an untouched cut-out), `movers.json` (all of them, with times and places) and `receipt.json`. `--start` and `--seconds` take a part of a recording, `--both-ways` also looks at the pictures that come after, for twice the time. A recording on a network drive works; the new folder may not lie beside the recording and not inside this repository.

In made-up scenes nobody had seen it followed 23 more of 100 movers than the live view did on the live link (44 to 41 percent before, 64 to 72 with it). In a real 4K recording of a football match its review showed 76 of 100 running players. It is slow: how slow on the Mac has not been measured. Not in the list never means that nothing moved, and it does not say what a mover is.

## What it marks, and what it calls it

- **Moving things** are found by the movement net. Before a mark is shown as sure, a small decision net weighs what is known about it: does it move on its own once the camera's motion is taken out, how far did it get and how straight, how steadily was it seen, do others flicker up around it, and does a cut-out of it look like a thing. Of something ten pixels long the look says little, so a "no" from there does not hide it. Whitecaps, sun glitter and swaying grass mostly fail. What stays in doubt is a small grey square and counts as **unsure**.
- **Whole things**: people, animals, boats and vehicles of 12 pixels or more get one frame around all of them, with a name.
- **Standing things**: when nothing else needs it, the naming net searches the picture for what is parked or standing. A full round takes about five seconds. It has to agree with itself several times, at two sizes of cut-out. What is longer than 40 pixels must also keep its name in six cut-outs taken beside it, tighter and wider: a parked truck does, the tip of a gravel bank that looked like a bear does not.
- **What stops** stays marked. A bird that lands or an animal that stands still is no longer seen by the movement net, so its own small picture is looked for in every new frame. That lasts as long as its picture is found there and the naming net still agrees. Only what was recognised and really went somewhere before is kept this way.
- **Names** are what the thing looks like in a small cut-out. From above a pickup, a van and a car are easily confused; where no name leads, it says **Vehicle**. Bushes, stumps and floating platforms are now and then called an animal or a boat.

**HIDDEN, A GUESS** means that the followed car is out of sight. The coloured rings show where it could be by now, orange likely, blue possible; they grow with time, and places it was seen not to be in are taken out. A broken ring with **Maybe it** and a figure is a candidate. It is taken up again by itself only when place, speed, size, colour and look agree. A car that looks the same can be mistaken for it.

## What changed since last time

Press **Remember** over a place. When you are over it again, minutes or hours later, blue rings mark what looks different, and **Then** shows the place as it was. The old picture is laid under the new one through matching corners; what cannot be found again nearby is ringed, and the movement net is asked where that is not plain. Coming back beside the old spot, tall things lean the other way: they are greyed out, not ringed, and the window says which way to move once two comparisons in a row agree on it. The first comparison comes five seconds after Remember.

In 88 made-up returns that nobody had seen while it was built, 106 of 134 changes were ringed, one ring was false, and no other place was taken for the remembered one. Within minutes it found all 40. After hours, when the light has changed, it misses more than half (16 of 39 found), and things as small as a person are missed more often than others (23 of 34). Water, smoke and leaves never look the same twice: they are greyed out, and what stands in them or at the shore is not ringed. At most five rings are shown. On a real recording, 19 seconds apart, it ringed the boat that had left the dock and the one that had come. It also rings anything drawn over the video, such as another program's frame or pointer. **Nothing ringed** never means that nothing changed. Not tried: a real return after hours, night, snow.

## How the chip is used

Three nets make decisions about the picture. None of them outputs one.

| Net | Looks at | Answers | Size |
| --- | --- | --- | --- |
| Haze | the whole picture at 480 x 270, and what Clear Air measured in it | what is wrong with that measurement: how much light the air adds at every place, the colour of that light, where the sky is, how far the camera closed down | 1.34 million numbers |
| Movement | five frames over half a second, laid exactly on top of each other, at full size | what moves over the ground, how fast, how big; and which of the five may be averaged at each place | 3.54 million numbers |
| Zoom | a window from nine frames, and all its own earlier answers on a sheet that lies fixed on the ground | how much of each frame and of the sheet to take at every pixel, and a 9 x 9 filter whose weights add up to one | 4.68 million numbers |

- **Neural Engine**: the nets, through Core ML, in half precision and fixed sizes.
- **GPU**: lays the earlier frames onto the present one, averages them, takes the air out and develops the picture, with single Metal passes (`one_vision_ops.py`, `clear_air_ops.py`). Each is compared with a plain PyTorch form at every start.
- **Processor**: camera motion, track numbers, the window.

At the start every net gets the same test picture on every processor there is. One that leads to a different result is refused: more than 3 % for the haze, 3 % in any figure of the movement net, two and a half grey levels in the zoomed picture. Of the others the fastest is used; the Neural Engine is preferred when it is nearly as fast, because that leaves the GPU to the picture. **More** shows what was chosen; the receipt of `--output-dir` also holds the times and why something was not used.

Core ML needs the Python package `coremltools` (`.venv/bin/python -m pip install -r requirements.txt`) and the `.mlpackage` files in `one_vision_weights`. If either is missing, everything runs on the GPU and the window says **Neural Engine not used**, with the reason, at the start and under **More**. Memory shared with Core ML saves copies, and nothing else has to wait while a net runs. It needs `pyobjc-framework-CoreML` and `pyobjc-framework-Quartz`; on an M4 Pro its answers were the same to the last digit. `ONE_VISION_SHARED_MEMORY=0` switches it off.

Two larger nets that others trained say what a thing is, and a tiny one decides which marks to believe. None of them touches the picture.

| Net | Looks at | Answers | From |
| --- | --- | --- | --- |
| Finder | pieces of the picture in turn, on the GPU | where a whole thing may be | [D-FINE](https://github.com/Peterande/D-FINE), small, Apache 2.0 |
| Naming net | a cut-out of 224 x 224, on the Neural Engine, about 5 ms each | how much it looks like each of 22 names, four of which mean "no thing" | the picture half of [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224), Apache 2.0 |
| Decision net (`one_vision_trust.py`) | what is known about one mark, 29 figures; no picture | the odds that it is something real that moves | trained here, five of 6,175 numbers, averaged |

The naming net has 176 MB in half precision. Packed smaller, to 8 bits, it was half blind: of vehicles ten pixels long it knew 14 of 100 instead of 71. GitHub takes no file over 100 MB, so it lies in two pieces in `one_vision_names.pieces`, and the first start puts them together. After packing it anew, run `tools/one_vision/pack_checks.py` and `tools/one_vision/split_package.py`. Licences: `one_vision_weights/THIRD_PARTY.md`.

## Why it cannot make things up

The nets choose weights. The picture is then a weighted mean of pixels that were really decoded, followed by the haze arithmetic of Clear Air or a brightness curve. In the zoom a pixel may leave the range of its neighbours by at most 35 % of that range, which is what makes an edge crisp; even ground stays exactly even whatever the net answers. What an older picture shows and the newest one denies is left out, whatever the net asks for, so that nothing that has gone leaves a ghost. These limits are in the code around the nets, not in their training, and they are tested with random nets (`tests/test_one_vision.py`).

Movement is judged on the decoded frames only. Nothing that is shown is fed back into it.

## Limits

- It has not flown. On the owner's MacBook it opened on 25 December and worked through 114 frames in **Natural** without a fault; **Clear air** stopped there with an error that has been mended since and not been tried there again. Its speed there has not been measured. On an M4 Pro (24 GB) it shows 30 pictures a second (29.7 to 30.1) from a 1920 x 1080 recording played at true speed; the movement net sees 22 to 30 of them, depending on the scene, and 15 while the close view is open. On GitHub's virtual Mac, which has no Neural Engine, a 1920 x 1080 frame with haze, movement and zoom takes 254 ms, and about 180 ms when the nets take turns. That is 4 to 6 pictures a second.
- If the computer needs longer for a picture than the feed takes to bring the next one, the movement net and the zoom net take turns: each looks at every second picture, and marks move on in between by their own speed. In **Clear air** and **Night** only the zoom net does so, because these pictures need the movement net's answer in every one. **More** shows it. If that is not enough, the picture is worked on at 1280 or 960 wide and the window says so. **Untouched** and the saved `raw.png` keep the size of the feed.
- At night the picture is averaged for as long as the ground stays the same. Things that sway or stand up above the ground are averaged less and keep more grain. Where the long average and the last five frames differ by more than grain, the last five frames are shown, so that somebody dim who walks is seldom averaged away. They do get fainter: walkers keep about a third of their contrast, a single frame shows about 70 %. In 40 made-up night scenes a single frame showed 52 dim walkers; this picture kept 47 of them, Fable View 40 and its strongest setting 18.
- In the dark most movers are missed. When the picture is darker on average than 52 of 255, a movement net of its own takes over (**More** says "the one for the dark"): it learned from the owner's flights made dark, and is given 13 pictures averaged to five instead of five single ones. The same eight test clips by day, at dusk and at night: 73, 54 and 32 of 100 were marked as sure (22 at night without that net). On eight others that nobody had used for the night it was 23 of 100 instead of 19, with 0.55 marks on nothing in a picture (0.67), and 51 of 126 movers were marked at least once instead of 48. These are flights by day made dark by computing; a real night has not been measured. At five times the data rate the usual net marked 31 instead of 23, so the link costs a part of it and too little light the rest. **No movers seen** never means that nothing moves.
- The feed does not say how its colours were coded. If it is the newer standard (BT.709), greens look too green and reds too dull, here and in every other window. One recording from the aircraft's own card beside the stream would settle it.
- When the drone's camera steps its exposure behind haze, the picture steps along, and more strongly than the feed. Where the drone changes lenses, one picture is shown untouched.
- Leaves and water that move in the wind can still be marked as movers now and then. On three recordings of surf it was 0.03 to 0.2 sure marks in a picture, against 0.9 to 1.5 with the version before. The decision net has learned from surf like this, so other water can be worse.
- Haze is computed over clear photos for the training. Real haze can differ: an earlier net that scored best on such photos overlooked most of the haze in a real recording. The present one was chosen on that recording too, by little, and on one place in it. **More** says "Haze net"; to measure as in Clear Air instead, start with `--air measured`. In zoomed views its lead over Clear Air is small.
- Something large that the finder does not recognise still gets several marks. The number of movers shown is then too high.
- A followed thing that nothing marks for a moment is held by what it looks like, up to 10 seconds, and the close view says **by its look**. That needs it to have been marked once and to differ from the ground it came over. Turning around, going behind something or a second one like it beside it ends the lock.
- Movers in the training were laid into photos and into the owner's flights. On eight clips from flights it never learned from, with 126 movers laid in, 57 of 100 were marked as sure at any moment (the version before: 60) and 99 of the 126 at least once (92), with 1.35 false marks in a picture instead of 8.2. Real movers were counted on two flights only: a flock over a river, sure 100 % of the time in the air and 76 % after landing (97 % and 23 % before), and geese on water, 75 to 96 % (2 to 15 % before). The rules were set on those flights, so others will do worse.
- A followed car that goes out of sight was taken up again, right, in 6 of 6 cases after 2 seconds, 4 of 7 after 3.5 and 4 of 7 after 5 seconds. In 2 of these 20 a wrong place was followed. The version before: 6, 0 and 0. The cars were painted into real flights and not drawn while they counted as hidden; how it does with real cars behind real cover was not counted.
- **Real people** were counted in ten public recordings of football that no net learned from. In four that had been used for comparing before, 74 of 100 moving players and balls were marked as sure (the version of 24 December: 56), with 0.9 marks on nothing in a picture (3.5). In six that nobody had looked at, 72 of 100 (41), with 0.4 on nothing (0.9): expect about that on new footage of this kind. Things below 48 pixels, mostly balls, are missed more often than before (14 instead of 23 of 100 in the six), partly because a ball at somebody's feet shares that person's frame.

## Checks

```sh
.venv/bin/python _OneVision.py --selftest --device mps --require-mps
cd tests && for t in test_one_vision*.py; do env DRONE_VISION_NO_RELAUNCH=1 ../.venv/bin/python -m unittest ${t%.py}; done
```

The marks it is judged by were written before the training (`analysis/one_vision_20261224/MARKS.md`), and what is measured before the first run (`EXAM.md` beside it). Three were met, three missed. Met: movers found, false marks, zoom. Missed: haze (0.8 dB better than Clear Air, 1.0 wanted), darkness (0.5 dB better than Fable View, 1.0 wanted), and equal figures in Core ML. All of it: `analysis/one_vision_20261224/README.md`. The work on the Mac since then, with its figures: `analysis/one_vision_20261226_mac/README.md`.

## What the nets learned from

Photos from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)): 5,692 for the training, 290 held out, 214 more for the final score only. The haze net learned from 4,634 of them: photos that are hazy themselves were left out. Still frames from YouTube-UGC clips ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): 102 clips for the training, 8 held out; 19 more were used for scoring only. The pictures were cropped, resized and changed: moved, hazed, darkened, compressed. Every one is listed with its author, title and page in `analysis/one_vision_20261224/TRAINING_PICTURES.csv`. The authors do not endorse this project. 

The movement net was then taught further on the owner's own flights, with movers laid into them. The zoom net learned from 620 of the photos above and from the same flights, the decision net from marks on them. These recordings are not listed in that table and are not in this repository. Flights of four days were held back from the training and used for scoring.
