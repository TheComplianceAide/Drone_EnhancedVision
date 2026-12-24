# Astra Clear Air

Takes the haze out of the live drone picture. Open **Start_DroneVision_Ops.command**, choose **Astra Clear Air**, then **Launch**. Or run it directly:

```sh
.venv/bin/python _ClearAir.py --device mps --require-mps
.venv/bin/python _ClearAir.py --source "/path/to/recording.mp4"
```

The launcher requires the Apple GPU and stops visibly if it is missing. The default input is the local relay, `rtmp://127.0.0.1:1935/live/mavic3`. Recorded-file review needs FFmpeg for decoded timestamps.

Clear Air is an experimental flight-evaluation app. It has not flown. It has run on an Apple GPU only in GitHub's virtual Mac, where a 1920 x 1080 frame takes about 100 ms; its speed on the MacBook is not measured yet. The launcher's default mission is unchanged.

## What you do

Nothing. It measures the air by itself and keeps measuring as you fly, zoom and turn. There is no haze slider to find, no horizon to mark, no sky needed.

| Control | Key | What it does |
| --- | --- | --- |
| Untouched | Space | The decoded picture as it arrived. Again: back to clear. |
| Compare | C | Untouched picture on the left, clear picture on the right. Drag the line. |
| Less / Stronger | Down / Up, or `[` `]` | How much of the measured air is taken out. 100% is all of it. |
| Zoom | Z, or `+` `-` | Enlarges the picture. Click a spot to zoom in there, drag to move, click again to go back. |
| Save | S | The untouched frame, the clear frame, the air map and a receipt. |
| More | M | Steady picture, sharpness, air map (A), speed, picture size and measurements, pause (P), start over (R), quit (Q). |

The top left corner always says what you are looking at: **LIVE**, **REPLAY**, or, in red, what is wrong:

- how old the picture is when the feed stops (older than 1.5 seconds it is also dimmed),
- **PICTURE FROZEN** when the link keeps sending the same picture,
- **CLEARING FAILED, PICTURE UNTOUCHED** when Clear Air could not work on a frame. You then see the decoded picture, never an old or half-finished one, and the receipt counts it.

If the computer cannot keep up, Clear Air works on a smaller picture (1600, 1280, then 960 wide), says so, and stays live. **More** shows the size in use.

## What it is doing

Haze does two things to a picture: it adds its own light in front of the ground, and it dims the ground behind it. Both grow with distance and both follow one law (Koschmieder's), so if you know the colour of the air and how much of it is in front of each point, you can undo it exactly. The work is in finding those two things from the picture alone.

**How bright is the air?** With sky in view, the sky just above the skyline is the answer. A skyline has to be a real step: ground that only fades into thick haze is not taken for sky, and a sliver of sky over a near roof does not set the colour. Without sky, which is most zoomed views, Clear Air uses a fact about contrast. Air removes contrast in exact proportion to the light it adds. Ground seen from the air carries about the same contrast at every size, so at every distance. Plot contrast against added light over the whole picture and the points run down a straight line that hits zero contrast exactly at the brightness of the air. Where that line is hard to see, the ground's own light helps: seen from the air it is about a quarter as bright as the air itself, and that ratio does not change when the camera opens or closes.

Smoke and thick haze often have no skyline at all: the ground just fades until nothing is left. Where the last trace of ground is gone, what you see *is* the air, so its colour is read off there. A flat lake or parking lot at the top of the picture is not mistaken for that, because it starts at an edge, while ground lost in smoke comes back little by little.

**What colour is the air?** Zoomed in, there is often no air on its own to look at, only air over ground. The darkest thing in a patch shows the air plus a little of the ground's own light, and how much is not known. But the ground has a different colour in every patch, and the air has the same colour in all of them. So Clear Air draws a line, for every patch, from its average colour through its darkest colour and beyond; the lines meet in the colour of the air. How far beyond is found by where they meet best. Then it asks what explains that colour best: daylight haze, something else such as smoke (which runs from blue to brown and is never green), or the ground itself, because over a lawn or bare red soil every patch has the same colour and the lines meet in the wrong place. Where the picture cannot settle it, ordinary haze is assumed. The darkest thing in a patch is never quite black, so a little of the ground's own light is always taken out too; a third of the way it goes in the colour it was seen in, which leaves the ground its hue.

**How much air is in front of each point?** Every patch of ground has something nearly black in it, and what that black thing shows is the air alone. The distance to flat ground, seen by any camera at any tilt, makes a straight ramp in one over the haze. The two together give the haze at every point: a surface that fits under the dark level everywhere, bends only so fast, and cannot run far ahead of the ramp. The ramp may never get thicker towards the camera, which is what keeps open water from turning brown.

**Trees, masts and towers against the sky.** They are not on the ground ramp, and the sky behind them needs no clearing. Clear Air cuts them out by their outline (a step, where a cloud is soft), and each upright thing gets one veil from its own darkest parts.

**What may be amplified?** Undoing haze multiplies contrast, and would multiply the damage from the video link too. Measured on drone footage sent through H.264 at the link's rate, the share of a detail that is real depends almost only on how strong that detail is in the decoded picture. That gives one curve per detail size. Proven detail gets the full correction; unproven detail is left exactly as strong as it arrived.

**Colour far away.** Behind thick air, a small error in the colour of the air turns into a yellow or violet field. So the thicker the air, the less colour is shown: broad colour is kept as far as it is stronger than that error can be, and the rest is grey.

**Brightness.** Haze is bright, and the camera answers it by closing down. Once the haze is gone the ground would be too dark by just that much, so at least three quarters of the light the camera held back, in stops, is given back. Never more than all of it: the ground is not shown brighter than it arrived, so dusk still looks like dusk.

**Sharpness.** Aerial scenes carry about equal contrast from one size to the next. Lens, zoom, air and codec break that at the fine end. The shortfall is measured on the picture itself and only that much is restored, with a limit on how far an edge may overshoot.

**Steadiness.** In a hover, frames of the same ground are merged where they agree, so the clear picture does not shimmer. Anything that moves or changes restarts from the current frame. What counts as a change is measured against the coding noise of each part of the picture. When the camera pans, zooms or changes its exposure, everything Clear Air remembers is moved and scaled along, so the picture does not pulse. Exposure brightens dark and bright ground alike, less air does not; that is how the two are told apart. One damaged video frame is shown but not believed, and no frame is cleared of more light than it shows.

## What it will not do

- It cannot show what the air has hidden completely. Where less than about a tenth of the light gets through, the ground stays hazy.
- It adds no optical resolution and generates nothing. Every pixel comes from decoded pixels by a measured gain.
- Drifting fog banks are thinned, not removed.
- Smoke is cleared well when the ground fades out somewhere in the picture. Zoomed into smoke with no sky in view, the thickest part is only thinned. Over ground of a single colour, such as a plain lawn or bare red soil, the picture cannot tell smoke from haze; haze is assumed, so a lawn behind brown smoke comes out too green. Very dim haze is cleared less than ordinary haze.
- Ground with nothing black in it, such as light roofs, paving, gravel, a sports field or bare winter trees, can partly read as haze and come out too dark. Press Less.
- Deep shade in the distance can lean teal, and far shade can lean violet.
- In a very fast pan or zoom-out the picture can be a little too bright for a few frames while the air is measured again.
- On a wide view of open water the haze is somewhat over-estimated, so the water comes out darker than it was.
- Strong clearing also enlarges compression blocks that survive the evidence test. In thick haze at high zoom the picture can look painted.
- In a hover, a moving object no stronger than the coding noise (about 4 levels out of 255 over 4 pixels) can be averaged down. Switch **Steady picture** off when looking for one.
- A dark boat on open grey water can leave a soft false gradient around it.
- Colours in the hazy distance are an estimate. Do not identify a vehicle or clothing by colour through haze.
- It is a display. Nothing it draws feeds detection.

## How good is it?

On clear footage with computed haze the true scene is known, so the picture can be checked against it. The last check used five places Clear Air had never seen, with a camera that sets its own exposure. In 74 of 90 comparisons the cleared picture was closer to the true scene in brightness than the untouched one, by 3 dB on average. Its colour was closer in only 49 of 90: more often than not in the middle distance, about even close by and far away. It did not meet all the marks set beforehand. It loses most over pale gravel and plain sports fields seen wide. All numbers, including the losses: [the colour of the air, 24 December 2026](analysis/clear_air_colour_of_the_air_20261224_9bb42c6/README.md).

The comparison with other methods is older and was made with earlier code: the cleared picture was closer to the truth on average than the other methods tried, except at far distance in wide views, where the textbook dark-channel method was ahead, with stronger colour errors: [second receipt](analysis/clear_air_20261224_3542200d/README.md). Smoke in dark pictures: [third](analysis/clear_air_20261224_5243940/README.md) and [fourth](analysis/clear_air_dark_unseen_20261224_5669f4b/README.md).

It has not run on the MacBook's GPU yet. The first thing to do there:

```sh
.venv/bin/python _ClearAir.py --selftest --device mps --require-mps
```

It compares the GPU's picture with the reference and prints the time a frame takes.
