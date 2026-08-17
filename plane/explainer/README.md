# explainer

A ~2½ minute narrated video about the general technique behind `pretty-graph`:
variables fed into an arbitrary equation, evaluated at every point, to make a
picture that reacts to music and develops over a track.

```
python3 narration.py            # Cedar TTS, one mp3 per section (cached)
python3 build.py                # render scenes, cut the finale, mux
python3 build.py --mux-only     # re-mux without re-rendering
python3 build.py 05_link        # rebuild one scene
python3 check.py scan pretty_graph_explained.mp4 20    # verify
```

Output: `pretty_graph_explained.mp4`, 146.39 s, 1080p30.

## How it fits together

**Narration is generated first and the animation is built to it.** Each section
gets its own mp3; each scene is rendered to exactly that length plus a pause.
Nothing drifts and no scene has to be padded or trimmed.

**Every field on screen is rendered by `pretty_graph.render` itself**, at the
same pixel coordinates the tool uses. The mechanism scene reads its numbers
back out of the render rather than asserting them - `pic[50, 100]` really is
`(150, 45, 195)`, and there is an `assert` in the scene that says so. Nothing
in the explainer can show a state the real tool cannot produce.

**The palette is computed, not chosen.** Every accent is `pg(c)` for some c:
the exact color the renderer emits for that field value under the finale's
channel formula, `(c, c+85, c+170) mod 255`. Sampling the finished footage
finds the same three families back. Channels are states and always wear their
own color; gold is reserved for annotation and never stands for a value.

**The finale is decoupled from the bed.** The bed sits at 0.09 and is
inaudible, so it is crossfaded out and the finale brought in from its own point
in the song - 86.8 s, the same instant the `psyral` preset's showcase begins.
Footage and finale audio are cut from the same offset, so they stay in sync
with each other; only the inaudible bed is discontinuous.

## The caveat scene is measured, not asserted

The link scene claims that grading a band against the rest of the spectrum in
its own frame is what stops the picture tracking the volume knob. That claim is
computed both ways from the real audio and shown side by side at the same
scale. Mean pairwise correlation between bands over time:

| | |
|---|---|
| graded against the frame | **−0.056** |
| graded against silence | **+0.321** |

Bass against treble specifically: +0.13 versus +0.60.

The first attempt at the "against silence" version normalized each band
separately, which takes the common loudness component straight back out - it
looked almost identical to the real thing and quietly disproved the point the
scene was making. One shared scale across all bands is what the claim means.

## Mistakes worth keeping

* **The result scene and the finale both started at 86.8 s**, so 3.4 seconds of
  footage played, then played again. The dissolve now runs the footage *up to*
  the finale's start.

* **A bright frame followed by a dark one is a flash.** The mechanism ended on
  a full-frame plaid and `variations` faded that same image up from black: a
  one-frame luminance step of 0.218, and two flashes inside one second. Making
  each join carry its image across took the largest step to 0.030.

* **The last movement only arrives at the very end.** Its crossfade weight
  reaches 1 at `secs = cut + tail`, so a finale that stops short of the song's
  tail cuts the vortex off before it has fully formed - at 30.4 s it was still
  at 0.77. The finale now runs the whole 32.87 s left after the cut and the end
  card is silent by design, which the track's own ending makes unnoticeable.
  `apad` matters either way: without it the audio stream stops when the song
  does and ends short of the video.

* **`amix=duration=first` truncates the whole mix** to the first input's end.
  With a delayed narration segment first, that silently ends the audio early.
  Use `duration=longest`.

* **Composite by blending with the canvas**, not toward the background. Fading
  a source toward BG and pasting it erases what is underneath - invisible until
  two layers overlap.

* **Odd-width plates.** `W//2 - w//2` and `W//2 + w//2` span `w-1`, not `w`, so
  `Image.blend` raises "images do not match". Anchor the box on one edge.

* **The mono face has no theta.** `sin(3θ + 11r)` rendered as `sin(30 + 11 r)`,
  which reads as the number thirty. The labels use the tool's own variable name.

* **Magnified pixels need ruling.** Neighboring pixels differ by (1, 2, 3)
  here, so a zoomed block is a smooth gradient - the grid has to be drawn on or
  "one pixel, magnified" reads as one flat square.

## Verification

`check.py` covers all four: `sheet`/`scan` for contact sheets, `audio` for
per-window RMS, `streams` for video *and* audio durations separately. Flash
safety is `automata_visualizer/wolfram/flashcheck.py`.

Current numbers: 6 transitions ≥ 0.10, peak 1 flash in any second (limit 3),
largest single-frame step 0.030, PASS. Narration sits ~19 dB above the bed in
every window it should occupy; the finale is ~9 dB above the narration; the
mix reaches digital silence by 145 s.
