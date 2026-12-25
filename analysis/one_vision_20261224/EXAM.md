# One Vision: what the exam measures, written before it was run

Written 2026-12-25, 01:03 UTC, while the nets were still in training. The pass
marks are in `MARKS.md` and stay as they are. The numbers below are not changed
after the first run. Anything that has to be changed is written down here with
the reason, and both results are kept.

| Lane | What | How many | Counted |
| --- | --- | --- | --- |
| Haze | the 17 public clips, four kinds of computed haze (light, heavy, dim, smoke), wide and zoomed, with automatic exposure | 136 cases | 60 frames each, all given to every method; 4 of them scored |
| Movement, spots | the six Gaussian spots of Fable View's own test, laid into the same 17 clips | 17 sequences | 90 frames after 75 frames of lead |
| Movement, movers | cut-out movers over exam pictures under a moving camera | 40 sequences | the same |
| Movement, nothing moves | still decoys, water, leaves and depth over exam pictures | 60 sequences, 3 minutes | the same |
| Movement in the dark | 12 of the sequences with movers and 12 without, darkened with the noise of the darkness lane | 24 sequences | the same |
| Darkness | the 17 clips darkened with calibrated noise | 17 cases | the last 12 of 30 frames |
| Zoom | exam pictures photographed at half their resolution by a drifting camera | 48 cases | the last frame |

Changed on 2026-12-25, 02:51 UTC, before the first run: the link of the picture
lanes no longer puts in an extra key frame where a scene changes abruptly
(`-sc_threshold 0`), because a drone's encoder has no reason to.

All of it goes through H.264 at the rate of the live link, and all methods get
the same decoded frames: `one_vision_validation.py`, `clear_air_validation.py`,
`.github/workflows/one-vision-exam.yml`.

Movement in the dark has no mark, because nobody had thought of it when the marks
were written. It was added on 2026-12-25, 01:38 UTC, before the first run: a
checking agent had found that an early net sees four in five movers by day and
one in five at night. It is reported beside the marks.

Dim people at night have no mark either, for the same reason. This row was added
on 2026-12-25, 02:51 UTC, before the first run: 40 made-up night scenes over exam
pictures (`tools/one_vision/night_people.py`, seeds 47000 to 47039, `--count 8` on
five machines), each with four dim people who stand and four who walk. It counts
how many a single frame shows, and how many of those each night picture has
averaged away. The night picture was changed because of this measure, on other
scenes over other pictures (seeds 43000 to 43011 to choose, 45000 to 45011 to
check).

**Exam pictures.** 214 photos of Open Images V7, drawn at random (seed 20261224)
from the same 44 kinds of scene as the training pictures, among those that had
never been fetched, then put through the same automatic rule (no border, not
grey, not hazy, not soft): `tools/one_vision/exam_pictures.txt`. No net was
trained on them, no setting was chosen on them, and no score was computed on
them before this was written. Compared by fingerprint with all 5,982 training
and held-out photos; the 12 closest pairs are different scenes.

**The 17 places are not fresh.** They were kept out of the training, but Clear
Air was scored on them before, 24 of the 136 haze cases (pitch, reef, soil) were
looked at while One Vision was being developed, and all 136 were scored once,
with an early haze net and a method that gave only 6 of 40 frames to the net. So
this is the second scoring, and it is said wherever the result is quoted.

**How it is reported.** Mean, median, in how many cases it is better, and the
95 % interval over places or sequences. For haze and darkness two numbers: the
picture as shown, and after the tone curve that suits the truth best, which
nobody in the field can apply. A mark is met only by the mean named in
`MARKS.md`.

**Known weakness of the measure.** Haze, darkness, movers and the drifting
camera are computed over clear pictures. A good score proves the arithmetic and
the nets on that kind of picture. It does not prove real haze, real night,
detection in flight, or speed on the MacBook.

## Changed before the first run, 25 December, 07:41 UTC

**Haze is scored separately** (`.github/workflows/one-vision-exam-haze.yml`),
with the same 136 cases and the same settings. The haze net that came out of the
training was the best on the held-out photos (28.3 dB; Clear Air's measurement
24.1) and the worst on a real recording: at a barn half hidden by haze it took
out 18 % where Clear Air and an earlier net took out 45 to 49 %. Two reasons were
found. The recording shows another program's green frame and yellow lines, and
pure colours prove that no air is in front of them; without them the same net
says 56 %. And many training photos have some haze of their own far away that
was called clear. The haze net is therefore trained once more, with drawn lines,
frames and letters over the pictures and without photos that are hazy
themselves. Which net is taken is decided on held-out photos and that recording,
before its exam. The haze score may well come out lower for it.

Movement, zoom, darkness and the dim people do not use that net and are scored
now, once, with the final movement net (`fa9e6d79`) and zoom net (`7fcd5062`).

### Which haze measurement is taken, written 08:11 UTC, before the new nets were there

The recording holds a test with a real answer. The camera zooms from a wide view
in on a barn, about eleven times. The air in front of the barn is the same
before and after. In the close view every method says 55 to 65 %. In the wide
view, at the same place, Clear Air says 33 %, an early net 31 %, the net of the
last training 9 %.

A new net becomes the standard only if all three hold:

1. at the barn in the wide view it says at least the 33 % of Clear Air;
2. at least 1.0 dB better than Clear Air on the 384 new held-out pictures;
3. no violet woods: in the cleared close view of the barn the dark woods behind
   it are at most 0.05 more saturated than with Clear Air (0.12). The three
   nets there are so far give 0.22 to 0.31. The first form of this condition
   counted violet pixels and did not see what is plain to the eye; it was
   changed at 08:13 UTC, still before the new nets.

If several do, the one with the best held-out score. If none does, Clear Air's
own measurement is the standard in One Vision and the net can be chosen with
`--air net`. The exam scores both on the 136 cases, whichever was taken.

Added 08:36 UTC, still before the new nets: the violet woods had a cause outside
the nets. Clear Air has a rule that keeps shaded ground behind thick air from
turning violet or yellow, and One Vision skipped it whenever a net measured the
air. Both now share that rule (`veil_tint`); Clear Air's own measurement stayed
the same, byte for byte. With it the three nets there are so far give 0.09 to
0.15, so condition 3 now mostly guards against a new fault. Conditions 1 and 2
are untouched by it.

The times in this file were up to seven minutes later than the commits that hold
the text. They were set to the times of the commits on 25 December, 09:10 UTC,
after a check. The order of things is the same.

**The outcome, 10:05 UTC, before the haze exam.** Six candidates, one meets all
three conditions: `new-1`, trained from the beginning (33.2 % at the barn in the
wide view, Clear Air 32.5 %; 2.26 dB better; woods 0.07). It is the standard from
here on. It passes the first condition by little. All figures:
[haze_choice.txt](haze_choice.txt). The haze exam runs once, now, with this net
(`ac078fb3`) and with Clear Air's own measurement beside it.

**The haze exam, 10:33 UTC, run 51768448669.** 0.80 dB better than Clear Air,
closer than the untouched picture in 87.0 % of the comparisons: both marks
missed. It was run once and is not repeated. The net stays the standard, by the
rule above and because it is ahead of Clear Air in 14 of 17 places.
