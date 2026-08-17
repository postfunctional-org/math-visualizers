# wolfram-vis

A music visualizer where the picture is an elementary cellular automaton and the
**rule the automaton is running is the spectrum of the moment**.

```
uv run wolfram_vis.py "Bells in the Void.mp3" -o out.mp4
```

## How it works

**FFT → rule.** Six log-spaced bands (40 Hz – 16 kHz) each own one bit of the
8-bit Wolfram rule number. A band graded above its own median sets its bit, so
the rule number is a live readout of spectral shape. Bands are graded against
the *frame's own mean* rather than absolute level — absolute band energy is
dominated by loudness, so every bit would flip together and the rule would just
track the volume envelope.

The two outer bits are pinned to zero:

- bit 0 (`000 → 0`) keeps vacuum empty; otherwise the whole plane strobes.
- bit 7 (`111 → 0`) stops solid blocks from growing.

That confines the automaton to the 64-rule family that contains essentially all
the interesting class-3/4 rules (18, 22, 30, 54, 60, 90, 102, 110, 122, 126 …)
and excludes the ones that just flood the frame with a solid diamond.

A rule change only commits on a beat, after a minimum hold, so patterns get time
to develop; a change is forced after `--max-hold` seconds so nothing stagnates.
If the automaton dies out or floods anyway, it falls back to a classic rule.

**Geometry.** Pixel `(dy, dx)` maps to ring `r = max(|dy|,|dx|)` and cell
`o = min(|dy|,|dx|)`. Every video frame the automaton steps once, the new
generation is drawn at `r = 0`, and every older generation moves one ring
outward. That gives four sectors radiating from the centre, plus a diagonal
mirror — an 8-fold mandala. The automaton's light cone expands at exactly the
ring rate, so the pattern fills the frame perfectly by construction.

Because `o ≤ r` always, cell `j` only becomes visible once the rings have carried
it out to radius `j`. All seeding therefore happens in the innermost cells and
the automaton carries it outward itself; seeding far out would appear `j` frames
late. On an onset the six band bits are injected directly as the seed, so the
spectrum is both the rule *and* the seed.

**Colour.** Each generation remembers the colour and brightness of the audio
frame that produced it, so the image is a literal timeline of the track
radiating outward — at the default 60 fps and `--scale 2` the frame holds the
last ~8 seconds. Hue comes from spectral centroid plus onset flux, with a slow
drift across the palette over the track; brightness comes from RMS, lifted on
beats and drops. Drops are found numerically as bass-envelope jumps over a local
average and get a wide random seed — a bright shockwave ring.

The whole frame is computed as one quadrant and mirrored, which is why it
renders at ~25 fps at 1080p.

**Flythrough (`--tunnel`).** Same automaton, different projection. Instead of one
ring per generation, age maps to screen radius as `r/R = (age/A)**power`, so
generations creep out of the vanishing point and then rush past the frame edge —
a corridor rather than a flat mandala. Inverting that curve gives age from
radius, which is the only thing the renderer needs.

Two things follow from it. The cell axis becomes a *normalised* position from the
axes (cell 0) to the diagonal (last cell), so every generation is drawn across
the whole ring and there is no light-cone crop — which means no seeding latency,
and each FFT band gets planted at its own spot on the wall, bass by the axes and
treble out at the diagonals. And since the last cell now sits on the frame
diagonal, which is a mirror line, the automaton reflects at *both* ends rather
than running off the corner.

**Ending.** When the audio runs out the automaton stops being fed and the rule
freezes, so the surviving pattern rides the rings outward and the centre opens
into black. After `--outro-clear` seconds the picture dips out and an end card
fades up, listing the rules that render actually used. The card needs the audio
padded with silence and an explicit output duration — `-shortest` would truncate
it.

## Options

| flag | default | |
|---|---|---|
| `--fps` | 60 | must divide 48000 |
| `--scale` | 2 | pixels per automaton cell; also sets how many seconds of history the frame holds |
| `--tunnel` | off | flythrough projection instead of the flat mandala |
| `--tunnel-depth` | 8.0 | seconds of history held in the corridor |
| `--tunnel-cells` | 256 | automaton cells across one octant of the wall |
| `--tunnel-power` | 1.8 | perspective curve; higher rushes the near wall past faster |
| `--band-thresh` | 0.5 | normalised band energy that sets a rule bit |
| `--min-hold` / `--max-hold` | 0.35 / 4.0 | seconds a rule survives before a beat may change it / before a change is forced |
| `--gain` | 1.9 | exposure into the soft-shoulder tonemap |
| `--floor` | 0.03 | background brightness |
| `--bloom` `--bloom-sigma` | 0.85 / 6.0 | glow |
| `--outro` | 7.0 | seconds after the audio ends; 0 disables the outro |
| `--outro-clear` / `--outro-fade` | 3.0 / 1.6 | seconds the draining pattern holds / length of the dip to the card |
| `--start` `--duration` | | render an excerpt |
| `--prefill` | off | start with the mandala already full instead of growing it out from the centre (~8 s) — useful for short test clips |
| `--no-hud` / `--no-title` | | drop the rule readout / the title card |

## flashcheck.py

Screens a rendered file for photosensitive-flash risk, counting flashes the way
the guidance defines them — a pair of *opposing* changes in relative luminance
of at least 10%, darker state below 0.80 — and reporting the worst one-second
window against the limit of three.

```
uv run flashcheck.py out.mp4            # exits non-zero if any file is over
```

It exists because measuring this by hand went wrong three ways at once, each of
which inflates the count, and together overstated a real render by ~5x:

- thresholding against the video's *own* luminance range rather than an
  absolute 10% — a dark video has a small range, so everything trips;
- counting single transitions instead of opposing pairs, so slow drift and
  monotonic decay ramps register as runs of phantom flashes;
- measuring gamma-encoded Y′ as if it were linear relative luminance, which
  badly overcounts in dark material — this one alone accounted for most of it.

It reads frame-average luminance, so it is a whole-frame proxy: a small element
strobing against a still background is under-reported, and full-frame changes
are measured about right. Red-flash is not covered.

## Notes

- Nothing here strobes: each ring holds the brightness it was born with and only
  the centre pulses, so there is no full-frame flashing.
- `--prefill` warms up on random noise and cycles rules by hand, since the
  warm-up would otherwise run on a single frozen audio frame and settle into a
  fixed point.
