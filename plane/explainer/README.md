# explainer

Builds a narrated video about the technique behind `pretty_graph`: variables fed
into an arbitrary equation, evaluated at every point, making a picture that reacts
to music and develops over a track. Output is `pretty_graph_explained.mp4`,
146.39 seconds, 1080p30.

```bash
python3 narration.py            # Cedar TTS, one mp3 per section (cached)
python3 build.py                # render scenes, cut the finale, mux
```

Run `narration.py` first; it caches one mp3 per section, so later builds don't
regenerate speech you haven't changed.

While iterating:

```bash
python3 build.py --mux-only     # re-mux without re-rendering
python3 build.py 05_link        # rebuild one scene
python3 check.py scan pretty_graph_explained.mp4 20
```

## How it fits together

Narration is generated first and the animation is built to it. Each section gets
its own mp3 and each scene is rendered to exactly that length plus a pause, so
nothing drifts and no scene needs padding or trimming. Change a line of narration
and that scene's length follows.

Every field on screen is rendered by `pretty_graph.render` itself, at the same
pixel coordinates the tool uses. The mechanism scene reads its numbers back out of
the render rather than asserting them: `pic[50, 100]` really is `(150, 45, 195)`,
and there's an `assert` in the scene saying so. Nothing in the explainer can show
a state the real tool can't produce.

The palette is computed rather than chosen. Every accent is `pg(c)` for some c,
the exact color the renderer emits for that field value under the finale's channel
formula, `(c, c+85, c+170) mod 255`. Sampling the finished footage finds the same
three families back. Channels are states and always wear their own color; gold is
reserved for annotation and never stands for a value.

The finale is decoupled from the background bed. The bed sits at 0.09 and is
inaudible, so it's crossfaded out and the finale brought in from its own point in
the song, 86.8 s, the same instant the `psyral` preset's showcase begins. Footage
and finale audio are cut from the same offset so they stay in sync with each
other, and only the inaudible bed is discontinuous.

## The caveat scene is computed, not asserted

The link scene claims that grading a band against the rest of the spectrum in its
own frame is what stops the picture tracking the volume knob. That claim is
computed both ways from the real audio and shown side by side at the same scale.
Mean pairwise correlation between bands over time:

| | |
|---|---|
| graded against the frame | **−0.056** |
| graded against silence | **+0.321** |

Bass against treble specifically: +0.13 versus +0.60.

If you rebuild this scene, note that normalizing each band separately for the
"against silence" version takes the common loudness component straight back out.
It looks almost identical to the real thing and quietly disproves the point the
scene is making. One shared scale across all bands is what the claim means.

## Verification

`check.py` covers four things: `sheet` and `scan` for contact sheets, `audio` for
per-window RMS, and `streams` for video and audio durations separately. Check
those separately, because several of the failures below are invisible in a contact
sheet and only show up when you measure the audio. Flash safety is
`../../automata/wolfram/flashcheck.py`.

Current numbers: 6 transitions ≥ 0.10, peak 1 flash in any second against a limit
of 3, largest single-frame step 0.030, PASS. Narration sits about 19 dB above the
bed in every window it should occupy, the finale about 9 dB above the narration,
and the mix reaches digital silence by 145 s.

## If you edit the scenes

**Don't let the result scene and the finale start at the same timestamp.** Both
started at 86.8 s, so 3.4 seconds of footage played and then played again. The
dissolve now runs the footage up to the finale's start.

**A bright frame followed by a dark one is a flash.** The mechanism ended on a
full-frame plaid and `variations` faded that same image up from black: a one-frame
luminance step of 0.218, and two flashes inside one second. Making each join carry
its image across took the largest step to 0.030.

**Give the last movement time to arrive.** Its crossfade weight reaches 1 at
`secs = cut + tail`, so a finale that stops short of the song's tail cuts the
vortex off before it has fully formed; at 30.4 s it was still at 0.77. The finale
runs the whole 32.87 s left after the cut, and the end card is silent by design.
`apad` matters either way, or the audio stream stops when the song does and ends
short of the video.

**`amix` needs `duration=longest`.** With `duration=first` and a delayed narration
segment first, the mix silently ends early.

**Composite by blending with the canvas, not toward the background.** Fading a
source toward BG and pasting it erases what's underneath, which stays invisible
until two layers overlap.

**Anchor odd-width plates on one edge.** `W//2 - w//2` and `W//2 + w//2` span
`w-1`, not `w`, so `Image.blend` raises "images do not match".

**Use the tool's own variable names in labels.** The mono face has no theta, so
`sin(3θ + 11r)` rendered as `sin(30 + 11 r)`, which reads as the number thirty.

**Rule magnified pixels.** Neighboring pixels differ by (1, 2, 3) here, so a
zoomed block is a smooth gradient and "one pixel, magnified" reads as one flat
square unless the grid is drawn on.
