# Drone Enhanced Vision agent guide

## Scope and mission

This file applies to the entire repository. More specific rules in `recordings/AGENTS.md` and `analysis/AGENTS.md` add to these rules inside those directories.

The goal is field-reliable drone video tooling whose improvements are measurable on reusable footage, preserve source truth, stay responsive during live work, and leave an auditable receipt. A change is not done because it looks clever or produces a sharper screenshot.

## Operator review before flight

The owner wants to see how scripts actually behave while still on the ground, catch problems visually, and iterate quickly before flying. Make this the default delivery workflow for changes to detection, tracking, enhancement, or the operator interface:

- Run the actual candidate script on reusable recorded footage and deliver a short, playable demo video in the chat, alongside its saved evidence path. A code summary, test count, or still screenshot alone does not demonstrate motion or tracking behavior.
- Show the useful result and representative failure cases. For relevant changes include multiple moving objects, small targets, background clutter, camera movement, target loss/recovery, and the controls the operator will use. Do not hide missed targets, false cues, stale labels, or loss of lock by choosing only favorable footage.
- Keep an untouched raw comparison available. Clearly distinguish actual app output from analysis overlays or simulations, and recorded replay from a live aircraft feed. Never invent detections or enhanced detail for a demonstration.
- Make demos easy to review: mostly video, minimal text, a short explanation of what to watch and when, and a clear statement of remaining limitations. The solo operator is also flying the drone; diagnostics belong in the receipt or advanced view.
- For an observed bug, retain the failing baseline and replay the same source timestamps and selection/control sequence after the fix. Show the corrected behavior and preserve measured failures as well as improvements.
- Share the demo early enough for operator feedback to guide another iteration before flight. When the owner spots a problem, turn it into a reusable regression case and provide an updated demo after the repair.
- Record code/source hashes, decoded PTS, settings, device, commands, timing, warnings, and proof paths under the existing experiment protocol. State a blocked or incomplete demo honestly; do not replace it with a claim of flight readiness.

Operator review of a replay complements the existing checks; it does not establish native-flight recall, aircraft-link latency, or night-flight acceptance. Documentation-only changes do not require a new flight demo.

## Authoritative project surfaces

- Recommended field builds:
  - `_09_M5_Fable_MotionISR_Rev3.py --device mps --require-mps` (owner-selected GPU launcher path)
  - `_10_M5_Fable_ImageScout_Rev3.py`
  - `_11_M5_Fable_SuperRes_Rev4.py`
  - `_12_M5_NightVision_Max_Rev3.py`
- `_09_M5_Fable_MotionISR_Rev4.py` is experimental only. Its delta-8 support diagnostic passes, but the full acceptance validator still fails; do not feature or describe it as flight-recommended until the frozen gates pass.
- Historical Motion Rev3 MPS parity failed (mover-1 coverage `0.332 < 0.75`, false-positive rate `0.075 > 0.02`). The September 4 local fix clears the full self-test including MPS parity (all three coverages 1.0, false-positive rate 0). Native-flight annotation/acceptance remains open. The owner subsequently explicitly selected GPU operation for tonight. `m5_field_launch.py` now supplies `--device mps --require-mps`; unavailable/failed MPS must stop visibly. This configuration change does not claim native-flight recall is validated.
- Keep Rev1 implementations as controlled comparison baselines. Do not silently rewrite them to match Rev3.
- `app_Launcher_v2.py` is the field launcher. It discovers root `_*.py` scripts and also has an explicit featured-card list; new field apps may need both a label and a card.
- `testdata/flight_scenes/2026-07-14.json` is the canonical source/scene catalog. Do not create a second hardcoded scene list; use `m5_flight_catalog.py`.
- `analysis/flight_review_20260714/README.md` is the index of durable July 14 findings and canonical receipts.

## September 4 operator additions

- `m5_operator_view.py` owns spatial night display and raw/processed inspection. Its outputs must never feed detection or reconstruction.
- `m5_isr_evidence.py` owns bounded asynchronous track history. Preserve explicit write/overflow errors and distinguish requested from persisted snapshots.
- `OPERATOR_UPGRADES.md` documents controls and limitations. Digital ROI/inspection magnification is not improved physical resolution.
- `ops_window.py` uses CoreGraphics on macOS to avoid creating a second Tk GUI lifecycle in OpenCV apps. Exercise real window startup and shutdown after layout changes.
- New preview quality is measured with `m5_operator_view_validation.py`, using a frozen baseline directory and a new output directory. This is simulated low-light display evidence, not native night-flight acceptance.

## Runtime and environment

- Use the repository runtime: `.venv/bin/python` (currently Python 3.11). Bare `python3` may not have OpenCV or the required packages.
- Scripts use `venv_bootstrap.py`; set `DRONE_VISION_NO_RELAUNCH=1` for stdin/import probes that are already inside the venv.
- The launcher uses the pinned local Node Media Server 4.2.8 and publisher-heartbeat state. Do not restore `npx ...@latest` or decoder-based health polling.
- Default live source is `rtmp://127.0.0.1:1935/live/mavic3`. A local-file replay is not a live stream and must not inherit stream-only low-latency flags.

## Worktree safety

- Assume this is a dirty shared checkout. Inspect `git status` before editing and preserve unrelated user changes.
- Do not reset, revert, delete, rename, or reformat unrelated files.
- Do not stage or commit unless explicitly asked.
- Never bulk-stage `recordings/`, `analysis/`, `events/`, `snapshots/`, or generated validation output.

## Source truth: non-negotiable

- Raw recordings are immutable inputs. Never edit, normalize, repair, trim, rename, overwrite, or transcode them in place.
- Address recorded scenes by decoded source PTS, not frame-number arithmetic or nominal container FPS. The July 14 capture has damaged timing metadata and undecodable packets.
- Verify source byte size for normal replay and full SHA-256 before acceptance or benchmark work:

  ```bash
  .venv/bin/python m5_flight_catalog.py --verify-sources --hash
  ```

- Derived fixtures belong outside `recordings/`, preferably under `/tmp`. Label them as derived and retain source SHA, crop, PTS, duration, FFmpeg version, and command.
- Keep an untouched raw panel or source artifact beside every enhanced comparison. Never draw labels into the measured image pixels.
- ImageScout, SuperRes, and NightVision Max Rev3 are non-generative. Do not inpaint, synthesize, or imply recovery of clipped, occluded, or absent detail.

## Reusable flight corpus

- The canonical July 14 corpus is seven MP4 segments under `recordings/research_stream_20260714_191345/`, not one continuous “main video.”
- `recordings/research_stream_20260714_191351/` is an accidental short duplicate recorder. Use it only for recorder single-instance and stale-status regressions.
- List the canonical scenes with:

  ```bash
  .venv/bin/python m5_flight_catalog.py
  ```

- Add future scenes to the catalog with a source hash, source PTS, purpose, subsystem ownership, known limitations, and any ROI/landmark hash. Then consume the catalog from test code.

## Required experiment protocol

Every performance or quality experiment must record:

- baseline and candidate SHA-256;
- exact source SHA-256, scene ID, source PTS, ROI, and decoded frame count;
- full command, runtime/device, controls/profile, and environment assumptions;
- thresholds and all failures/warnings;
- timing distribution, not only a best-case FPS;
- proof paths and a concise honest conclusion.

Use the same decoded inputs for baseline and candidate. Alternate run order where timing matters. Write to a new hash/timestamp directory; never overwrite a frozen receipt.

## Validation lanes

Always start with compilation and the relevant built-in self-tests.

```bash
env DRONE_VISION_NO_RELAUNCH=1 \
  .venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

### Motion ISR and ImageScout

```bash
.venv/bin/python -m py_compile \
  _09_M5_Fable_MotionISR_Rev3.py \
  _10_M5_Fable_ImageScout_Rev3.py \
  m5_v3_imaging.py m5_v3_validation.py
.venv/bin/python _10_M5_Fable_ImageScout_Rev3.py --selftest
env DRONE_VISION_NO_RELAUNCH=1 \
  .venv/bin/python _09_M5_Fable_MotionISR_Rev3.py --selftest --device cpu
.venv/bin/python m5_v3_validation.py \
  --replay-frames 60 --require-recordings \
  --json-out /tmp/m5_v3_source_smoke.json
```

A validator run without candidate artifacts reports `PASS_NON_RELEASE` and is only a source/validator smoke test. `--require-candidate` also needs the missing ground-truth/transition inputs, repeatable `--code-file` arguments for candidate/baseline/core provenance, and automatically verified full source hashes; do not call it passing until those inputs exist and every gate passes.

The CPU command above is a comparison/self-test lane. The owner-selected launcher configuration now explicitly requires MPS. The September MPS implementation clears synthetic parity with corrected border/filter/interpolation semantics and a native Metal state kernel, but native-flight acceptance remains an open engineering lane. NightVision and SuperRes have separate fail-closed MPS evidence and are unaffected.

### SuperRes V4

```bash
.venv/bin/python -m py_compile \
  _11_M5_Fable_SuperRes_Rev3.py _11_M5_Fable_SuperRes_Rev4.py \
  m5_superres_v3_ibp.py m5_superres_perceptual.py m5_superres_mps.py \
  m5_superres_v4_mps.py \
  m5_superres_ab_validation.py m5_superres_v3_validation.py
.venv/bin/python _11_M5_Fable_SuperRes_Rev4.py --selftest
.venv/bin/python m5_superres_mps.py --selftest
.venv/bin/python m5_superres_ab_validation.py --selftest
.venv/bin/python m5_superres_ab_validation.py \
  --baseline _11_M5_Fable_SuperRes_Rev1.py \
  --candidate _11_M5_Fable_SuperRes_Rev4.py \
  --scenes all --max-frames 256 --proc-max-width 640 \
  --candidate-quality-device mps --require-mps \
  --output-dir /tmp/m5_superres_ab_current
.venv/bin/python m5_superres_v3_validation.py \
  --python .venv/bin/python \
  --candidate _11_M5_Fable_SuperRes_Rev4.py \
  --scenes all --milestones 4,8,16,32,64 --max-frames 256 \
  --candidate-quality-device mps --require-mps \
  --output-dir /tmp/superres_v3_validation_current
```

The field app defaults to `--quality-device auto`: it uses the MPS restoration bank when available and records an honest CPU fallback. Acceptance runs that are intended to prove Apple-GPU execution must instead use `--candidate-quality-device mps --require-mps`; that combination fails closed if the candidate does not report one MPS upload, synchronized GPU work, and no fallback. `m5_superres_mps.py --benchmark --quality-bank` measures the exact terminal-bank topology, but a speedup is not proof that the GPU is saturated.

The direct A/B and independent source-honesty validator are separate required lanes. The direct lane asks whether operator-facing CLEAR materially beats the actual Rev1 display on identical decoded inputs. The independent lane enforces absolute source-support, structure, novel-edge, milestone, and evidence-gain gates. Preserve and report both statuses; a direct A/B pass does not override an independent validator failure. The best successful automatic status is `PASS_METRICS_REVIEW_REQUIRED`. Both validators verify selected source hashes and embed code provenance. Inspect all comparison/contact-sheet images at original resolution. Real flight evidence currently covers three static 2x ROIs; 3x is implemented but not flight-validated.

The accepted immutable Rev4 package is `analysis/flight_review_20260714/superres_rev4_mps_ced59fb8_20260717/`. Rev4 layers a fail-closed source-coherent MPS terminal refinement over the preserved Rev3 foundation; it does not replace Rev1 or Rev3 comparison truth.

### NightVision Max Rev3

```bash
.venv/bin/python -m py_compile \
  _12_M5_NightVision_Max_Rev3.py m5_nightvision_rev3.py \
  m5_nightvision_rev3_validation.py
.venv/bin/python _12_M5_NightVision_Max_Rev3.py --selftest
.venv/bin/python m5_nightvision_rev3_validation.py \
  --candidate-device mps --require-mps \
  --frames 64 --truth-max-width 640 \
  --output-dir /tmp/m5_nightvision_rev3_current
```

The accepted immutable package is `analysis/flight_review_20260714/nightvision_rev3_mps_f8e8e789_20260717/`. It proves bounded MPS execution and two promotions on a deterministic flight-derived low-light proxy, not native night-flight range or detail recovery. The unsupported skyline trial correctly retained the Rev2 floor byte-for-byte.

## Performance without quality loss

- A performance-only change must not relax native-resolution processing, thresholds, registration, detection, tracking, confirmation, or artifact gates.
- Require matching input hashes and byte-identical timing-free outputs when the claimed change should be semantically neutral.
- If outputs drift, classify it as a quality/behavior change and run the full relevant acceptance suite.
- Keep latest-frame semantics for live work and expose source age/drop behavior. Do not add extra RTMP viewers or short-lived decoder probes.
- Expensive encoding, reconstruction, or labeling may move off the live path only with bounded queues, immutable job inputs, stale-generation rejection, and prompt quit behavior.

## Recording operations

- Never answer “recording” from `status.txt` alone. Verify the wrapper PID, FFmpeg child, and active file byte growth.
- To stop, disable/terminate the reconnecting wrapper first, send its FFmpeg child `SIGINT`, wait for the child and container to finalize, then `ffprobe` every completed segment.
- Preserve the final directory, file list, durations, sizes, decode errors, and stop receipt.
- The recorder still needs a proven single-instance lock and signal-safe completion receipt; do not claim those guarantees before implementation and validation.

## Claims discipline

Keep these statements distinct: visible in source, detected, tracked, confirmed, semantically labeled, and annotated ground truth.

Do not claim:

- whole-flight recall or “every frame watched” when some frames were undecodable or never arrived;
- preserved Motion recall without synchronized human ground truth;
- recovered physical resolution, readable text, or identifying detail from acutance proxies;
- “NASA-grade,” “superhuman,” or flight-ready based on branding or one favorable scene;
- that all recommended-build tests pass while documented Motion/ImageScout gates remain open;
- that the first MP4 is the whole flight or that a raw MP4 was produced by a vision script.

## Definition of done

A field-script change is done only when:

1. source and baseline provenance are fixed;
2. relevant self-tests and replay gates run;
3. failures and warnings are preserved, not explained away;
4. visual artifacts are inspected at original resolution when image quality is involved;
5. live latency/quit/reset behavior is checked when background work changes;
6. launcher integration is verified when a field app changes;
7. a new receipt and reusable command are saved without overwriting prior evidence;
8. documentation and the flight catalog remain consistent.
9. a playable demonstration of changed operator-visible behavior is delivered for preflight review, with failures and limitations stated and any requested iteration addressed.


## Capability follow-up runtime boundaries

- `m5_temporal_quality.py` owns opt-in eight-observation display fusion (`t`). It must not feed Motion detection or reconstruction acceptance. Preserve current raw comparisons and honest source timestamps.
- `m5_gpu_runtime.py` owns the shared reentrant GPU submission lock. SuperRes solves, NightVision updates/refinement and GPU temporal views use it; live GPU views never wait for a reconstruction lease. NightVision and SuperRes extra temporal previews use CPU so GPU reconstruction cannot starve them.
- `_09_M5_Fable_MotionISR_Rev5.py` / `m5_motionisr_rev5.py` are experimental. Controlled synthetic A/B does not clear frozen flight acceptance. Keep Rev4 unchanged and the featured Motion Rev3 GPU-required policy; never substitute Rev5 for the featured detector before its gates pass.
- `m5_motionisr_rev4_validation.py --candidate-core m5_motionisr_rev5.py --candidate-app _09_M5_Fable_MotionISR_Rev5.py` reuses all existing gates. Historical `rev4` result keys refer to the explicit candidate recorded in provenance. Do not substitute synthetic A/B success for this lane.
- Run `m5_temporal_quality_validation.py --baseline-dir <frozen baseline> --output-dir <new directory> --device mps` and the CPU lane for NightVision preview. Run `m5_micro_detection_ab_validation.py` separately for known-negative and injection-attributable point detection.

## Tonight GPU launcher policy

`m5_field_launch.py` is the single launch-argument policy for the current GPU missions. MotionRev3 uses `--device mps --require-mps`; NightVisionRev3 and SuperResRev4 use `--quality-device mps --require-mps`. CPU support remains a deliberate CLI option, never a silent fallback in these launcher modes. All night/zoom/history/temporal controls remain available. The local RTMP rehearsal is not aircraft/radio-link or native-night detection acceptance.

`rtmp_latest.open_latest_capture` scopes low-latency probe options to network capture construction and restores the environment afterward. Preserve explicit capture-option overrides and timeout parameters; do not fall back to an unbounded capture open. Validate actual decoded frames, source dimensions and frame progression, not just GUI exit0.

## Fable View boundaries

- `_FableView.py` / `fable_view_app.py` is the experimental one-window app (launcher name **Astra Fable View**). It is not a recommended field build and does not replace the featured Motion Rev3 policy until flight evidence exists. `m5_field_launch.py` gives it `--device mps --require-mps`.
- `fable_view_engine.py` owns the per-frame order: one registration (`fable_view_registration.py`), one resampling into the canvas, then night (`fable_view_night.py`), motion (`fable_view_motion.py`) and zoom (`fable_view_zoom.py`). Detection reads registered source luma only; no night, look or zoom picture may feed it.
- Night and zoom outputs are weighted means of decoded source pixels followed by a monotonic curve and, for the zoom, a bounded Richardson-Lucy step. Do not add learned or generative processing to these paths. Keep clipped and dead-black source pixels as decoded.
- A canvas re-key that is a pure translation must stay a whole-pixel move (16-pixel steps) so no state map is resampled; a resampling re-key clears accumulated evidence and re-learns the background before cues resume.
- Track confirmation subtracts what the camera's own travel explains (`FusionDetector._explain`): the slide of static texture around the cue, measured by the registration's tracked points over three to five frames (`Registration.field`), movement along the image flow while the scene shows depth, and a share of fast slews. Keep the allowance bounded by the camera's image motion so it stays zero in a hover, and keep the multi-frame measurement: a single frame's tracked-point error is mostly tracker noise and would suppress slow movers on compressed video.
- The Landscape-based looks carry Motion Sketch's `DuskPicture` (Metal only) exactly as `motion_sketch_desk.Desk` does: applied to the Landscape base with the camera frame as its guide. Natural stays the decoded picture.
- A followed target that is lost leaves the zoom on the ground where it was last seen, live, labelled **TARGET LOST**. Never show a held picture of the target beside a live frame of somewhere else.
- `fable_view_selftest.py` is the built-in numerical gate and `fable_view_validation.py` is the A/B lane against `night_preview`, `TemporalQuality`, Motion Rev3 and the Motion Sketch zoom. Both use generated scenes unless `--source` (objects injected into real frames) or `--night-source` (native low light, scored against held-out frames) is given. A pass on generated scenes is controlled evidence, never flight acceptance.
- Generated scenes hid every defect that real DJI recordings then exposed (daylight averaged into blur, a night sky lifted into coloured noise, posts and walls marked as movers from a travelling camera, a 4K zoom that never stacked). Run a vision change on real recordings before reporting it: a hover over water, a travelling camera over ground with trees or structures, native night, and a mast or other fine structure for the zoom.
- This repository is public. Media cut from personal recordings (rehearsal videos, comparison images, saved frames) stays out of version control unless the owner says otherwise; receipts, logs and numbers are tracked. The evidence directory carries a `.gitignore` for that.
- Validation commands: `.venv/bin/python _FableView.py --selftest --device mps --require-mps`, `env DRONE_VISION_NO_RELAUNCH=1 .venv/bin/python -m unittest discover -s tests -p 'test_fable_view.py'`, `.venv/bin/python fable_view_validation.py --device mps --require-mps --output-dir <new directory>`, and the same with `--no-procedural --source <recording>@<seconds> --night-source <night recording>@<seconds>`.

## Clear Air boundaries

- `_ClearAir.py` / `clear_air_app.py` is the experimental haze-removal app (launcher name **Astra Clear Air**). It is not a recommended field build and does not replace the featured Motion Rev3 policy. `m5_field_launch.py` gives it `--device mps --require-mps`. Its picture is a display: never feed it to detection, tracking or reconstruction.
- `clear_air_atmosphere.py` owns the measurement of the air (airlight, ground ramp, veil, sky), `clear_air_memory.py` the hover memory, `clear_air_engine.py` the picture, `clear_air_ops.py` every full-size step twice: `TorchOps` is the reference and `ShaderOps` the Metal kernels. Change both together. `verify` compares them at start-up and `tests/metal_on_host.py` compiles the kernels as C++ so they are checked without a Mac; that is no substitute for a run on Apple hardware.
- Everything remembered between frames must follow what the camera did before anything new is measured: motion moves the veil, the sky and the ground ramp, automatic exposure scales the airlight. The veil is carried as light added, not as a fraction. Breaking either rule brings back the flash or the dark picture during a zoom (`test_brightness_holds_through_an_exposure_change`, `test_the_ramp_moves_with_the_camera`).
- Only what dark and bright ground agree on is exposure (`exposure_change`). A two-parameter fit of exposure and air per frame drifts without bound over a minute of forward flight. `usual` follows clear exposure steps only. The ground ramp never thickens towards the camera (`fit_plane`), and the airlight is never below the haziest ground seen in two frames running (`haziest`).
- Sky is found in two steps: a skyline (`find_sky`) and the outline of what stands against it (`outline`). Check a change to either on clear footage with broken cloud as well as on hazy footage; the first version cut holes in clear-weather cloud.
- Smoke and thick haze have no skyline: there the airlight is read off the band where the ground is lost (`lost_in_air`). It must never fire on a smooth lake or lot at the top of the picture; what tells them apart is how slowly structure returns below it (`test_smooth_ground_at_the_top_is_not_taken_for_air`).
- The colour of the light the air adds comes from `veil_colour` (all windows' lines from mean through dark level meet in it) and `air_colour`, which weighs three explanations: daylight haze, other air, or the ground itself. Air runs from blue to brown and is never green or magenta. Do not shorten this to one measured colour: without the last two rules the error on places the method had not seen was five times that on the places it was built with (`test_ground_of_one_colour_does_not_colour_the_air`), and the scores on the known places did not show it.
- The best colour to take out is not the true colour of the air: the veil always carries some ground light, and `AS_SEEN` lets that go in its own colour. Measured by sliding the colour from the truth to what was seen and scoring each picture. A better estimate of the air is therefore no proof of a better picture; score the picture.
- The cleared ground is never shown brighter than it was decoded (`_measure_tone`), and behind thick air broad colour is shown only as far as it exceeds what a wrong air colour would cause (`COLOUR_DOUBT`).
- Nothing may assume an absolute brightness. The first guess of the airlight is a ratio in which the exposure cancels (`GROUND_SHARE`); a fixed daylight value turned smoke ochre in dark pictures (`test_smoke_in_a_dark_picture_keeps_its_colour`).
- Score with `--metered` as well, and read both PSNR columns. The first one is the picture as the operator sees it. The second one first gives every method the best tone curve fitted to the truth, which takes even haze out of the *untouched* picture for free. Without `--metered` the added haze makes the picture brighter than any camera with automatic exposure would leave it, and a cleared picture that is too dark goes unnoticed. Both mistakes were made here first.
- Detail may only be amplified as far as the evidence law allows (`FLOOR_LUMA`, `FLOOR_CHROMA`; refit with `clear_air_evidence.py`). Do not add learned or generative processing.
- Single-frame scores hid every temporal defect this app had. After a change to the air measurement, the memory or the exposure, render a real recording that contains a continuous zoom, a hover and a pan, and plot output brightness frame by frame before reporting it.
- A window recording keeps the clock's pace (`Recorder.write_at` in `fable_view_app.py`), so a stalled feed stays visible in it. Rehearse a change to the live path over RTMP with the publisher killed and restarted, and look at the recording.
- The controlled truth in `clear_air_validation.py` puts computed haze over clear footage. It follows the same law the app assumes, so it proves the arithmetic and the noise control, not the weather. The `dim` and `smoke` atmospheres break the app's expectations on purpose and are under-corrected; report them. Compare new clips with the old ones before calling them held out: two of the public clips used here turned out to be the same shot. Write the pass marks down before scoring new places, and include some of one colour (lawn, soil, gravel). A clip that has been scored once is training material from then on.
- Every method is given the recording's own times (`Clip.times` in `clear_air_validation.py`), never frame number / 30: the owner's recordings run at 15 frames a second. Every case writes to a file of its own (`tags`).
- Validation commands: `.venv/bin/python _ClearAir.py --selftest --device mps --require-mps`, `env DRONE_VISION_NO_RELAUNCH=1 .venv/bin/python -m unittest tests.test_clear_air`, `.venv/bin/python clear_air_validation.py --metered --clear <clear recording> --hover <hazy recording>@<seconds> --output-dir <new directory>`, `.venv/bin/python clear_air_evidence.py --clear <clear recording> --output-dir <new directory>`.

## One Vision boundaries

- `_OneVision.py` / `one_vision_app.py` is the experimental app with neural nets (launcher name **Astra One Vision**). It is not a recommended field build and does not replace the featured Motion Rev3 policy. `m5_field_launch.py` gives it `--device mps --require-mps`.
- A followed thing is first the tracker's business; only while that marks nothing does `_by_its_look` hold it by its picture. Its face is taken from marked frames only, never from its own matches, and only if the ground looked different before the thing came (`_face`). It grows until nothing beside it looks the same, and one that still fits is kept: a newer, smaller patch lost a boat in plain sight. A feed that stalls repeats its picture: take the speed from its places over the last second (`_pace`), never from this moment. A patch that stands on the ground for longer than a feed stalls is the ground's look and is given up. One boat that holds proves nothing: judge every change to the lock with `tools/one_vision/stalls.py`, on both feeds, and read the frames on a wrong place as well as the lost ones.
- The nets (`one_vision_air.py`, `one_vision_watch.py`, `one_vision_zoom.py`) decide, they never output a picture. What is shown is a weighted mean of decoded pixels, a filter whose weights add up to one and which is held to the range of its neighbours plus 35 %, then Clear Air's haze law or a brightness curve. Keep these limits in the code around the nets, where random nets can test them (`tests/test_one_vision.py`), not in the training. Do not add a net that outputs pixels.
- An older picture has no say where the newest one denies it by more than grain (`no_ghosts` in `one_vision_engine.py`, `agree` in `one_vision_zoom.py`). The net alone let a flash of one frame through at a seventh of its strength, and its average was worse than a single frame wherever something had passed (43.5 against 44.6 dB; 45.5 with the rule). Scores over whole pictures hid it; a real recording with a mouse pointer in it showed it.
- The movement net sees decoded, aligned frames only. Nothing that is displayed may reach it.
- The haze net corrects Clear Air's measurement of the same picture (`measured` in `one_vision_engine.py`). `tools/one_vision/make_air.py` writes that measurement down for the training, so a change to `clear_air_atmosphere.py` or to the tone rule means making the set and training again.
- What a net gets in the app must be what it was trained on: the same brightness curve, video-range luma, colour scale, frame spacing and alignment error. A curve mismatch made the first haze net look 5 dB better than Clear Air on the training measure while it was 2 dB worse on drone clips. Compare the two on the same decoded clip before a long training run.
- A haze net can win every computed test and lose on real footage. The third one was 4 dB better than Clear Air on computed haze and, on a real recording, saw a quarter of the air Clear Air sees. Causes found: lines and frames that another program had drawn over the video, training photos with haze of their own that were called clear (`tools/one_vision/hazy_pictures.txt`), and computed haze that never followed the outline of things (`Maker.stand`, `Maker.drawn` in `train_air.py`). Test every haze net with `tools/one_vision/same_air.py` on a real recording that zooms in: the air in front of a place is the same before and after. Agreement does not prove either right. A generated scene with lines drawn over it did not provoke the fault in the net that had it (0.95 of the haze still seen), so the self-test cannot stand in for this.
- Whatever measures the air, the local colour guard `veil_tint` (`clear_air_atmosphere.py`) has to follow it, or shaded woods behind thick air turn violet. Clear Air and One Vision share it. `--air measured` takes Clear Air's own measurement in One Vision.
- The light an automatic exposure held back for the haze is given back as it was, so white walls would burn out. `keep_lights` in `clear_air_engine.py` holds bright surroundings at white as a whole and keeps the small differences on them. On a real barn the wall kept 1.8 levels of detail without it, 6.0 with it and has 9.7 in the decoded picture; the haze scores moved by no more than 0.02 dB, so scores do not show this fault. Look at white buildings.
- The night look is a long memory (`one_vision_night.py`) that may not overrule the last five frames where the two differ by more than grain (`kept_apart` in `one_vision_engine.py`). A long average scores well in decibels and still wipes out somebody dim who walks: judge every change to it with `tools/one_vision/night_people.py`, which counts them, and not by decibels alone.
- The movement net looks at the same laid frames at three sizes (`one_vision_looks.py`): as they are, at a quarter for things of 40 pixels and more, and two quarters of the picture laid twice as large for things below 10 pixels. The present net alone hardly marks what is larger than 40 pixels, and no score showed it because every made scene ended at 38: a scene maker's largest and smallest thing are limits of what a score can say. The closer look rests while the camera travels (`SLOW`): with parallax it marks the ground. Two parts are the most (`PARTS` in `one_vision_app.py`): four found nothing more and more than doubled the false marks. Its input keeps the size of the usual look, so it needs no other Core ML model. A cue of the look at a quarter that is not sure (`SURE`) gives way to a surer usual one inside it (`one_each`): such guesses wiped out players that had been seen. Rules for joining the looks are chosen on clips that are not in the exam (`real_movers.py --only`).
- A track that only the closer look sees gets no cue while that looks elsewhere. That is no evidence against it (`parts` in `Tracker.update`), but once it was looked for and not seen its mark goes after `BLIND` seconds: a tiny thing that coasts is off its mark soon, and nobody would see that it is. `Marks` says which tracks are shown. Any mark goes `KEEP` seconds after its last cue, the track itself lives on and keeps its number: of real players such leftovers were 9 of 21 marks in a picture and 3.3 of the 3.9 on nothing. Of marks one above the other, the parts of one person, the largest stays; without `HOLD` and `LEAD` marks blink. What is followed is always shown. Where the finder and the decision net run they settle both, and `Marks` is not used. Otherwise whatever shows or scores marks goes through `Marks`, one for each picture stream, and a score never counts a track that coasts as seen.
- `Tracker.update` takes the net's map or rows. Everything that listens in on it (scores, rehearsals) has to accept `parts` too.
- "Not seen for N s" and the ring **last seen here** say where a followed mover was. Do not turn that ring into a forecast. Where a hidden car may be is `one_vision_hidden.py`'s business: an area without a sharp edge, labelled as a guess, shown in place of the ring. The ring stays a fact: on made scenes the best estimate of where a hidden vehicle comes out again was right in 7 scenes and wrong in 9 (`analysis/one_vision_20261226/README.md`).
- `tools/one_vision/second_pass.py` goes through a recording from the card after landing. It only reads the recording, writes its list before the review video, and refuses to write beside the recording or into this repository. Score a change to it with `tools/one_vision/card_score.py`.
- The feed meter (`one_vision_feed.py`) says what was measured and judges only while the camera moves: over still ground a good feed and a frozen one look alike.
- Made scenes say little about real people: the net that finds 72 of 81 movers there marks 62 of 100 moving people in four public recordings (84 in the best, 42 in the worst) and 51 on six moments nobody had looked at before (`second_places.txt`; score both), because everything that moved in its training was stiff. A net's curve on held-back clips picks a run and is no result: one that found 46 instead of 17 of 100 there gained 6 points of tiny movers on the screen and lost 3 of real people. Judge every movement net, tracker rule and threshold with `tools/one_vision/real_movers.py` as well, by size and with the marks on nothing beside it. The strict bar of the after-landing tool looked free on made scenes and cost 23 of 100 real players.
- What moves in a real recording cannot be had from picture differences alone: that counts shadows, leaves and single shoes, and made the net look twice as bad as it is. `tools/one_vision/outline.py` says what is a thing, the differences only whether it moves. Look at the outlines before using a score. The detector is a tool for exams and training sets; it is not part of the app.
- Real training scenes come from `tools/one_vision/make_true.py` (`true_train.txt`, `true_held.txt`). What the detector is unsure of, and what moves without being a thing, is written down without a step and is neither asked for nor held against the net. Look at the difference pictures of a new set: the ground has to vanish, or the camera maps are wrong.
- "What changed since last time" (`one_vision_changes.py`) is an aid for the eye. It compares decoded pictures beside the live path, marks what **looks different**, and may never say that nothing changed.
- Every picture used for training, held out or scored is listed with author, page and licence in `analysis/one_vision_20261224/TRAINING_PICTURES.csv`; add to the list before training on anything else. Places that are scored are never trained on. Choose between trained nets on the held-out photos and clips, not on the 136 haze cases the pass marks are set on.
- Every processor must give the reference answer on a realistic picture at start-up (`one_vision_run.py`), or it is not used. `apart` judges every net by what the app makes of its answer: the zoom net by its picture (limit 1 % of the range), the haze net by veil and numbers, the movement net channel by channel, each channel against its own range. A large channel hid a wrong small one before. The raw numbers of the zoom net do not count: in half precision on the processor path of Core ML those differ by up to 4 to 5 % while the picture differs by less than one grey level. Keep that check: wrong results of the Neural Engine have been reported for some chips.
- The workflows `one-vision-exam.yml` and `one-vision-exam-haze.yml` are the final scoring and start whenever their own file changes. Change them only for new nets, and write down first that and why.
- After training: `python tools/one_vision/pack.py --air <air.pt> --watch <watch.pt> --zoom <zoom.pt> --out one_vision_weights --coreml` (it writes `made.json`, which the self-test compares the nets with), then the workflow `apple-hardware-check.yml` runs the models, the self-test and the tests on a Mac. GitHub's Macs have a virtual GPU and no Neural Engine, so their times say little about the M5.
- Validation commands: `.venv/bin/python _OneVision.py --selftest --device mps --require-mps`, `env DRONE_VISION_NO_RELAUNCH=1 .venv/bin/python -m unittest tests.test_one_vision tests.test_one_vision_changes tests.test_one_vision_looks tests.test_one_vision_card tests.test_one_vision_feed` (the other groups `tests/test_one_vision_*.py` one at a time, from inside `tests`), `.venv/bin/python tools/one_vision/night_people.py --pictures <list>`, `.venv/bin/python one_vision_validation.py --clips <folder> --pictures <list> --output-dir <new directory>`, and `clear_air_validation.py --metered --methods decoded,clear_air,one_vision_net,one_vision_measured`.
- The whole app is scored on real people with `tools/one_vision/real_app.py`. The nets may be asked for more only if the movement net still sees every picture: resting every second one cost 8 of 73 marked movers.
- In the dark (`DIM` in `one_vision_engine.py`) the net `dark.pt` looks instead of `watch.pt`, at averages (`DARK` in `one_vision_watch.py`, `History.three`). The two are not interchangeable: each must be given what it learned from. By day nothing of this runs. Teaching it longer made it worse on the exam clips while the training score still rose, so score several stages of a training in the whole app.
- Whether a mark is believed is decided in `one_vision_trust.py`. Judge every change to it on real recordings where nothing moves as well as on movers laid in, and on one small thing alone in a quiet picture (`tests/test_one_vision_trust.py`): crowded training clips alone taught it to doubt that. It must be told how many marks there are in the whole picture, not how many were looked at.
- A naming net or finder in fewer bits has to be compared with the original on real cut-outs, small ones too, before it goes in. A likeness of 0.88 looked fine on large cars and left it blind to small ones. `one_vision_checks.npz` holds the answers every start is compared with; make it with `tools/one_vision/pack_checks.py`, on the graphics chip.
- The owner's recordings, and pictures cut from them, stay out of this repository, which is public.
