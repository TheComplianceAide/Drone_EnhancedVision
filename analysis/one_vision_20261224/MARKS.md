# One Vision: pass marks, written before any net was trained

Written 2026-12-24, 17:15 UTC. At this time the three nets had random weights
(one haze net had run for four minutes and was thrown away). The marks are not
changed afterwards. What misses its mark is reported as missed.

All scoring is on places and pictures that were kept out of the training, sent
through H.264 at the rate of the live link, and every method gets the same
decoded frames.

| Lane | Measured on | Compared with | Mark |
| --- | --- | --- | --- |
| Haze | 17 public clips, computed haze (light, heavy, dim, smoke), wide and zoomed, 136 cases, as shown | Clear Air (commit 9bb42c6) and the untouched picture | at least 1.0 dB better than Clear Air on average, colour error no larger, and brighter-or-darker error smaller than untouched in at least 90 % of the comparisons |
| Movement, found | known objects laid into the 17 public clips (the six Gaussian spots Fable View is scored with), and movers in sequences made from held-out pictures | Fable View, Motion Rev3 (search and small-game) | confirms at least as many objects as the best of them |
| Movement, false | sequences made from held-out pictures in which nothing moves over the ground (still decoys, water, leaves, depth) | the same | no more false tracks per minute than the best of them that confirms at least half the objects |
| Darkness | the public clips darkened with calibrated noise | Fable View, unprocessed | at least 1.0 dB closer to the noise-free picture than the better of them |
| Zoom | held-out pictures photographed at half their resolution by a drifting camera | Fable View's zoom, Motion Sketch's, one frame enlarged (bicubic) | at least 0.5 dB closer to the sharp picture than the best of them |
| Same answers on Apple hardware | the nets in Core ML against PyTorch, on a Mac | PyTorch | largest difference 3 % of the range |

What cannot be measured here: the speed on the MacBook, and the Neural Engine
itself. The Mac machine that can be reached offers neither.
