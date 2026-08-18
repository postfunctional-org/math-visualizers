# wolfram-vis

A music visualizer where the picture is an elementary cellular automaton and the
spectrum of the moment decides which rule that automaton runs.

```bash
uv run wolfram_vis.py "your track.mp3" -o out.mp4
```

CPU only, around 25 fps at 1080p, so a three-minute track takes a few minutes.
This is the one project here that doesn't need a GPU.

## The two looks

By default you get a mandala: the automaton steps once per video frame, the new
generation is drawn at the centre, and every older generation moves one ring
outward. Four sectors radiate from the middle with a diagonal mirror, giving
eight-fold symmetry.

`--tunnel` keeps the same automaton and changes the projection. Age maps to
screen radius on a curve instead of one ring per generation, so generations
creep out of a vanishing point and then rush past the edge of frame. You're
flying down a corridor rather than looking at a flat disc.

```bash
uv run wolfram_vis.py "your track.mp3" --tunnel -o tunnel.mp4
```

The tunnel spreads each generation across the whole ring, which has a side
effect worth knowing: every FFT band gets planted at its own place on the wall,
bass near the axes and treble out toward the diagonals.

## Trying it quickly

Rendering a full track to check a setting is a waste of time. Render an excerpt:

```bash
uv run wolfram_vis.py "your track.mp3" --start 60 --duration 15 -o test.mp4
```

Add `--prefill` for short clips. Without it the mandala grows outward from the
centre and takes about eight seconds to fill the frame, so a fifteen-second test
spends half its length half-empty.

## What you're looking at

Six log-spaced bands between 40 Hz and 16 kHz each own one bit of the 8-bit rule
number, so the rule on screen is a live readout of spectral shape. The two outer
bits are pinned off: bit 0 keeps empty space empty, and bit 7 stops solid blocks
from growing. That confines the automaton to a 64-rule family which contains
essentially all the interesting class-3/4 rules (18, 22, 30, 54, 90, 110, 126
and so on) and excludes the ones that just flood the frame.

A rule change only commits on a beat and only after `--min-hold` seconds, so
patterns get time to develop, and one is forced after `--max-hold` so nothing
stagnates. If the automaton dies out or floods anyway it falls back to a classic
rule.

Colour is a timeline. Each generation keeps the colour and brightness of the
audio frame that produced it, so at the default 60 fps and `--scale 2` the frame
holds roughly the last eight seconds of the track radiating outward. Hue comes
from spectral centroid and onset flux, brightness from RMS, lifted on beats and
drops.

When the audio ends the rule freezes and the surviving pattern rides outward,
opening the centre into black. After `--outro-clear` seconds the picture dips
and an end card fades up listing the rules that render actually used.

## Tuning

If the picture changes too fast, raise `--min-hold` and `--max-hold`. This is
almost always the first thing to reach for. Each rule then gets long enough to
show its character.

If too few rules are firing, lower `--band-thresh` below 0.5. If the frame feels
saturated with rule changes, raise it.

`--scale` sets pixels per automaton cell, and it also decides how many seconds of
history the frame holds. Larger means chunkier cells and a shorter window.

`--gain` and `--floor` are exposure and background level. `--bloom` and
`--bloom-sigma` control the glow.

For the tunnel, `--tunnel-power` is the perspective curve, and raising it rushes
the near wall past faster. `--tunnel-depth` is how many seconds of history the
corridor holds.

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
| `--prefill` | off | start with the mandala already full instead of growing it out from the centre |
| `--no-hud` / `--no-title` | | drop the rule readout / the title card |

## flashcheck.py

This lives here but is used by all four automata projects, and by `plane/` and
`fourd/` too. It screens a rendered file for photosensitive-flash risk:

```bash
uv run flashcheck.py out.mp4            # exits non-zero if any file is over
```

It counts a flash the way the guidance defines one, a pair of opposing changes
in relative luminance of at least 10% with the darker state below 0.80, and
reports the worst one-second window against the limit of three.

Two limits to keep in mind when you read its output. It works from frame-average
luminance, so it's a whole-frame proxy: a small element strobing against a still
background is under-reported, while full-frame changes come out about right. And
it doesn't cover red-flash at all.

Nothing this project renders should trip it. Each ring holds the brightness it
was born with and only the centre pulses, so there's no full-frame flashing by
construction.
