# Experiment receipt: One Vision, three small nets for haze, movement and zoom in one window

Status: `DRAFT`. The nets are still in training. No row of the table of marks is filled in yet.

Date/time and timezone: 24 and 25 December 2026, UTC
Operator/agent: Claude Code
Objective: one system that does motion tracking, super zoom, sharper resolution, clear air and night vision together, using the Neural Engine and the GPU at the same time, measured against the present scripts.
Hypothesis: small nets that only decide how decoded pixels are weighted beat the hand-written rules in all lanes and still cannot invent anything.
Claim this run is allowed to support: how One Vision, Clear Air, Fable View, Motion Rev3 and Motion Sketch compare on computed haze, computed darkness, movers laid into public pictures and clips, and pictures photographed at half their resolution.
Claims explicitly out of scope: speed on the MacBook, the Neural Engine, real haze, real night, detection in flight.

## Marks

Written before the training: [MARKS.md](MARKS.md). What is measured and how often, written before the first exam run: [EXAM.md](EXAM.md).

| Lane | Mark | One Vision | Best other | Result |
| --- | --- | --- | --- | --- |
| Haze | 1.0 dB better than Clear Air | | | |
| Movement, found | at least as many as the best | | | |
| Movement, false | no more than the best that finds half | | | |
| Darkness | 1.0 dB better | | | |
| Zoom | 0.5 dB better | | | |
| Same answers in Core ML | within 3 % | | | |

## What was seen before the exam

Said here because it weakens the result:

- The 17 clips are the ones Clear Air was scored on. They were kept out of the training, but they are not new.
- 24 of the 136 haze cases (pitch, reef, soil) were looked at during development.
- All 136 were scored once before, with an early haze net and 6 of 40 frames given to it.
- Movement and zoom were developed on pictures held back from the training. None of the 214 exam pictures was used for that.

## Wrong turns

- The first haze training used a wrong brightness curve. It was thrown away and repeated.
- The first zoom training was stopped after 40 checking agents found faults in its data: the truth was one pixel off, and the clips stopped where the encoder was still settling.
- The movement net was trained twice for the second reason. The first one only served as the start of the second.
- Two ideas were measured and dropped: a further filter for the night (at most 0.3 dB, a perfect chooser 0.6) and holding on to the haze map between frames (0.0 to 0.1 dB).

## Runtime

Training, scoring and the Mac check ran on GitHub's free machines (`.github/workflows/one-vision-*.yml`, `apple-hardware-check.yml`). The trained nets came back as text in the job log and were checked by their SHA-256.
