# Astra One Vision

One window that finds what moves, takes the haze out, brightens the dark and zooms, live, with three small neural nets built for the Apple chip. Open **Start_DroneVision_Ops.command**, choose **Astra One Vision**, then **Launch**. Or run it directly:

```sh
.venv/bin/python _OneVision.py --device mps --require-mps
.venv/bin/python _OneVision.py --source "/path/to/recording.mp4"
```

One Vision is a side project on its own branch. It is experimental and has not flown. The launcher's default mission is unchanged. Clear Air's code was divided so that One Vision can use its parts; Clear Air's own picture stayed the same, byte for byte, over 40 generated frames.

## What you do

Click a marked mover to follow it in the close view. Click the ground to look there. That is all.

| Control | Key | What it does |
| --- | --- | --- |
| Untouched | Space | The decoded picture as it arrived. Again: back. |
| Compare | C | Untouched on the left, worked on at the right. Drag the line. |
| Look | L | Clear air, Night, Natural. |
| Movers | V | Marks on or off. |
| Follow next | N | Follows the next mover. |
| Zoom | `+` `-` | Opens the close view in the middle, or steps closer, and after the closest starts again with the widest. The keys stop at the ends. |
| Large | Z | The close view large, the whole picture beside it. |
| Let go | X | Closes the close view. |
| Save | S | The untouched frame, the picture, both close views and a receipt. |
| More | M | Speed, which processor each net runs on, frames averaged. Averaging on or off (K), pause (P), start over (R), quit (Q). |

**TARGET LOST** in red means the mover is gone; the close view stays, live, on the ground where it was last seen, and takes the mover up again only if one of the same size, speed and place turns up within 2.5 seconds. **OUT OF VIEW** means the place you chose has left the picture. **PICTURE FROZEN** means the feed repeats one picture. **BEHIND** means what you see is that many seconds old. **NOT WORKED ON, PICTURE UNTOUCHED** means a frame could not be processed; you then see the decoded picture.

## How the chip is used

Three nets make decisions. None of them outputs a picture.

| Net | Looks at | Answers | Size |
| --- | --- | --- | --- |
| Haze | the whole picture at 480 x 270, and what Clear Air measured in it | what is wrong with that measurement: how much light the air adds at every place, the colour of that light, where the sky is, how far the camera closed down | 1.34 million numbers |
| Movement | five frames over half a second, laid exactly on top of each other, at full size | what moves over the ground, how fast, how big; and which of the five may be averaged at each place | 0.84 million numbers |
| Zoom | a window from eight frames, on a grid of double density | how much of each frame to take at every pixel, and a 5 x 5 filter whose weights add up to one | 0.71 million numbers |

- **Neural Engine**: the nets, through Core ML, in half precision and fixed sizes.
- **GPU**: lays the earlier frames onto the present one, averages them, takes the air out and develops the picture, with single Metal passes (`one_vision_ops.py`, `clear_air_ops.py`). Each is compared with a plain PyTorch form at every start.
- **Processor**: camera motion, track numbers, the window.

At the start every net gets the same test picture on every processor there is. One whose answer differs from the reference by more than 3 % is refused, and of the others the fastest is used; the Neural Engine is preferred when it is nearly as fast, because that leaves the GPU to the picture. **More** shows what was chosen; the receipt of `--output-dir` also holds the times and why something was not used.

Core ML needs the Python package `coremltools` (`.venv/bin/python -m pip install -r requirements.txt`) and the `.mlpackage` files in `one_vision_weights`. If either is missing, everything runs on the GPU and the window says **Neural Engine not used**, with the reason, at the start and under **More**. Memory shared with Core ML saves copies. It ran without a fault on GitHub's Mac, but not yet with a Neural Engine, so it is off. To try it: install `pyobjc-framework-CoreML` and `pyobjc-framework-Quartz` and start with `ONE_VISION_SHARED_MEMORY=1`.

## Why it cannot make things up

The nets choose weights. The picture is then a weighted mean of pixels that were really decoded, followed by the haze arithmetic of Clear Air or a brightness curve. In the zoom a pixel may leave the range of its neighbours by at most 35 % of that range, which is what makes an edge crisp; even ground stays exactly even whatever the net answers. These limits are in the code around the nets, not in their training, and they are tested with random nets (`tests/test_one_vision.py`).

Movement is judged on the decoded frames only. Nothing that is shown is fed back into it.

## Limits

- It has not flown, and it has not run on the MacBook. On GitHub's virtual Mac, which has no Neural Engine, a 1920 x 1080 frame with haze, movement and zoom takes about 260 ms.
- If the computer cannot keep up, the picture is worked on at 1280 or 960 wide and the window says so. **Untouched** and the saved `raw.png` keep the size of the feed.
- At night the picture is averaged for as long as the ground stays the same. Things that sway or stand up above the ground are averaged less and keep more grain.
- Leaves and water that move in the wind can still be marked as movers now and then.
- Haze is computed over clear photos for the training. Real haze can differ.
- Movers in the training were laid into photos. How many real movers it finds is not known.

## Checks

```sh
.venv/bin/python _OneVision.py --selftest --device mps --require-mps
env DRONE_VISION_NO_RELAUNCH=1 .venv/bin/python -m unittest tests.test_one_vision
```

The marks it is judged by were written before the training (`analysis/one_vision_20261224/MARKS.md`), and what is measured before the first run (`EXAM.md` beside it).

## What the nets learned from

Photos from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)): 5,692 for the training, 290 held out, 214 more for the final score only. Still frames from YouTube-UGC clips ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): 102 clips for the training, 8 held out; 19 more were used for scoring only. The pictures were cropped, resized and changed: moved, hazed, darkened, compressed. Every one is listed with its author, title and page in `analysis/one_vision_20261224/TRAINING_PICTURES.csv`. The authors do not endorse this project. No footage of the owner was used for the training.
