# Astra One Vision

One window that finds what moves, takes the haze out, brightens the dark and zooms, live, with three small neural nets built for the Apple chip. Open **Start_DroneVision_Ops.command**, choose **Astra One Vision**, then **Launch**. Or run it directly:

```sh
.venv/bin/python _OneVision.py --device mps --require-mps
.venv/bin/python _OneVision.py --source "/path/to/recording.mp4"
```

One Vision is a side project on its own branch. It is experimental and has not flown. The launcher's default mission is unchanged, and none of the other apps was changed by it.

## What you do

Click a marked mover to follow it in the close view. Click the ground to look there. That is all.

| Control | Key | What it does |
| --- | --- | --- |
| Untouched | Space | The decoded picture as it arrived. Again: back. |
| Compare | C | Untouched on the left, worked on at the right. Drag the line. |
| Look | L | Clear air, Night, Natural. |
| Movers | V | Marks on or off. |
| Follow next | N | Follows the next mover. |
| Closer | `+` `-` | How close the close view is. |
| Large | Z | The close view large, the whole picture beside it. |
| Let go | X | Closes the close view. |
| Save | S | The untouched frame, the picture, both close views and a receipt. |
| More | M | Speed, which processor each net runs on, frames averaged. Averaging on or off (K), pause (P), start over (R), quit (Q). |

**TARGET LOST** in red means the mover is gone; the close view stays, live, on the ground where it was last seen. **NOT WORKED ON, PICTURE UNTOUCHED** means a frame could not be processed; you then see the decoded picture.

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

At the start every net gets the same test picture on every processor there is. One whose answer differs from the reference by more than 3 % is refused, and of the others the fastest is used; the Neural Engine is preferred when it is nearly as fast, because that leaves the GPU to the picture. **More** and the receipt show what was chosen and why. Without Core ML everything runs on the GPU.

## Why it cannot make things up

The nets choose weights. The picture is then a weighted mean of pixels that were really decoded, followed by the haze arithmetic of Clear Air or a brightness curve. In the zoom a pixel may leave the range of its neighbours by at most 35 % of that range, which is what makes an edge crisp; even ground stays exactly even whatever the net answers. These limits are in the code around the nets, not in their training, and they are tested with random nets (`tests/test_one_vision.py`).

Movement is judged on the decoded frames only. Nothing that is shown is fed back into it.
