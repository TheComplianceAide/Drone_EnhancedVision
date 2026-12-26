# What a new movement net has to meet

Written on 26 December 2026, before the first new net was scored. "Present" is
`one_vision_weights/watch.pt` of commit 6b80c44, SHA-256 starting `fa9e6d79`,
run through the same code on the same pictures. Every mark is scored on seeds
no earlier score used.

| | Where | Mark |
|---|---|---|
| 1 | The movement lane of `one_vision_validation.py`, new seeds: vehicles and people of 2 to 38 pixels by day | Found no less than present, other marks no more than present |
| 2 | Drawn animals laid into real wind and water (ten cuts of public clips), new seeds | A cue above 0.3 in at least 55 % of the frames in which an animal moves (31 % for present in the swarm's test), and at most 0.2 false marks per frame |
| 3 | Tiny movers, 2 to 6 pixels, 0.2 to 1 pixel per frame, new seeds, the usual look alone | At least 8 points more found than present, other tracks no more than present |
| 4 | Movers in the dark, 40 scenes, each also by day | At least 5 points more of those found by day are kept, other tracks no more than present |
| 5 | Averaging: the `calm` figure on the clips held back | No more than 1 % worse than present on any of the three held sets |
| 6 | The 17 public clips and the owner's recordings, every confirmed mark | No more than 10 % more marks than present that are nothing when looked at |

A new net replaces the present one only if marks 1, 5 and 6 hold and at least
one of 2, 3 and 4 does. If it does not, the present net stays and this
directory says so.

The training is `.github/workflows/one-vision-movers.yml`: 2 settings with 2
runs each, and one run without the new clips. Which of them is scored here is
decided by the clips held back, not by these marks.
