# wolframvox

A genuinely three-dimensional Wolfram automaton, driven by music.

```
uv run wolframvox.py "Neon Cathedral.mp3" -o out.mp4
```

Needs an NVIDIA GPU reachable through headless EGL (the script clears `DISPLAY`
so moderngl doesn't take the GLX path and land on the display GPU).

## What makes this different from `../wolfram3d`

That project stacks a **2D** automaton's history into cubic shells — 3D geometry
over 2D dynamics, where the third axis is time. This one is a real 3D cellular
automaton: a cube of cells, each with 26 neighbours, stepping in place. Time is
animation rather than depth, so you are looking at one living object rather than
a record of its past.

## How it works

**Rule family.** With 27 possible neighbour counts an arbitrary outer-totalistic
rule is one of 2^54, and essentially all of them are dead or solid. The
tractable family — and the one 3D-life rules are conventionally written in — is
*range* rules: survive on Sl..Su live neighbours, born on Bl..Bu. Four small
integers instead of 54 bits.

Ranges are kept narrow (`--max-birth-width`, `--max-surv-width`). Density alone
does not select for structure: a wide survival range like `S9-11/B4` produces a
featureless blob at any density, and the conventional 3D-life rules are all
tight.

**Control.** The regulator from the 2D project carries over. Langton's lambda
weights each neighbour count by how many neighbourhoods produce it, which is
right only for maximum-entropy configurations; these patterns are sparse. So
lambda is weighted by the neighbourhood histogram the automaton actually
exhibits — built on the GPU during the counting pass — which makes it exactly
the live fraction the rule will produce next step.

Because the whole (Sl,Su,Bl,Bu) family is small, the rule isn't *projected*
toward a target as in 2D: every candidate is evaluated at once with two
cumulative sums and the best is taken. Measured against the simulation, the
prediction is exact (correlation 1.000, mean absolute error 0.00000) and the
search hits the requested density to within 0.0001.

**Two targets, deliberately.** The audio sets an absolute density target;
a slew limit bounds how fast that target may *move*, because lambda_eff is a
one-step prediction and demanding a tenfold drop in one frame is a request for a
single-frame collapse. The guard band that decides when to re-choose the rule
stays pinned to the **absolute** target, not the slewed one — deriving it from
the slewed value lets the band chase a runaway upward, and it never trips. That
one mistake was the difference between density oscillating 0.045%–28% and
holding 0.7%–1.9%.

**Colour is cell age**, not birth time. Turnover is fast, so nearly every live
cell was born within the last few steps and colouring by birth makes each frame
monochrome. Age separates the stable structures from the churning surface. Ages
cluster at 1–4, so the ramp offset is logarithmic — a linear shift is invisible.

**Brightness follows the audio**, not just colour. An earlier version let the
audio set only the palette index, which left the whole track at one luminance —
a 16-39 range where the sibling projects span 16-115. `--glow` is modulated by
rms, onset flux, beats and drops.

**Seeding fills the volume.** A blob at the centre can only ever grow a ball:
the rule is isotropic, so the result is a fuzzy sphere no matter which rule
runs. Filling the volume lets structure form everywhere at once.

**Rendering** is Amanatides–Woo voxel traversal (DDA): it steps exactly one cell
at a time and reports which face was crossed, so cube normals are exact and
free. Emission accumulates front-to-back with per-hit opacity — `--alpha` high
reads as a surface, low as a cloud. Two compute passes per frame: one counts
neighbours and builds the histogram, one applies the rule.

**Camera.** `--camera` picks how the volume is viewed, and it changes the result
more than any shading parameter:

- `orbit` — outside, circling. Safe, but the object is small in frame and most
  of the picture is black.
- `close` — the same orbit at roughly a third the radius. The object fills the
  frame and individual voxel structure reads clearly.
- `inside` — sits near the centre looking outward. A genuinely different,
  cavernous look, all slabs and planes, but it stops reading as *the automaton*
  and the shading (tuned for an exterior view) goes flat.
- `dive` — the default. Sweeps between a far and a close orbit, loudness pulling
  it inward, biased toward the close end since the far end is the least
  interesting place to dwell. It stops short of entering the material: a fixed
  interior position mostly stares down a void anyway (at ~1.4% density the mean
  free path is roughly 70 voxels against a 144 grid), and penetrating strobes
  badly — see below.

**Getting close is a photosensitivity problem, and that was not obvious.** From
a distance the object is small and the black background dilutes its flicker; the
orbit render measures zero qualifying flashes. Fill the frame and the
automaton's own frame-to-frame churn *becomes* full-frame flashing. The first
dive measured **28 flashes per second against a limit of 3**, with a half-scale
luminance jump in a single frame. Three things fixed it, in order of effect:

- **Slew-limit the exposure** (`--glow-slew`). `flux` is a per-frame onset
  spike, so that term alone produced single-frame brightness jumps.
- **Slow the camera** (`--dive-period` 44s). Less motion per frame is less
  change per frame, and unlike blurring it costs no detail — this is what let
  persistence come back down.
- **Frame persistence** (`--persist`). Exposure limiting cannot touch
  brightness changes that come from the geometry itself. A little blending
  damps those at the source; too much smears away the detail the AO work
  existed to reveal, so it is deliberately low.

Final: 2 flashes/sec, largest single-frame step 0.028–0.068, against 28/sec and
0.504 for the first attempt. **Re-run `flashcheck.py` after changing
`--dive-min`, `--dive-period`, `--glow-slew` or `--persist`** — this render is
the only one in the collection where the margin is not enormous.

## Options

| flag | default | |
|---|---|---|
| `--grid` | 144 | cells along each axis |
| `--ssaa` | 2 | supersampling factor |
| `--dens-target` | 0.014 | live fraction the chosen rule will produce next step |
| `--dens-swing` | 0.5 | how far the audio moves that target |
| `--dens-ceiling` `--dens-floor` | 3.0 / 0.33 | guard band (x target) before the rule is re-chosen |
| `--max-birth-width` `--max-surv-width` | 2 / 3 | how wide a range rule may be |
| `--pref-weight` | 0.01 | how strongly the audio's preferred ranges pull the search |
| `--hold-beats` `--min-hold` `--max-hold` | 4 / 2.0 / 12.0 | how long a rule lives |
| `--alpha` `--ambient` `--max-hits` | 0.42 / 0.22 / 13 | volumetric look |
| `--ao` `--ao-ref` | 0.68 / 10 | occlusion strength, and the neighbour count treated as fully occluded |
| `--fog` | 1.15 | depth falloff along the ray, from the camera |
| `--glow` `--gain` | 2.25 / 2.1 | emission (audio-modulated) and exposure |
| `--glow-slew` `--persist` | 0.025 / 0.38 | flash safety: max exposure change per frame, and frame blending |
| `--age-shift` `--age-spread` | 34 / 48 | how far up the ramp a long-lived cell moves |
| `--seed-density` | 0.06 | fraction of the volume filled when seeding |
| `--camera` | dive | `orbit` \| `close` \| `inside` \| `dive` |
| `--distance` `--close-distance` `--dive-min` | 1.5 / 1.05 / 0.80 | far, close-orbit and closest-approach radii |
| `--dive-period` `--dive-bias` `--dive-audio` | 44 / 0.7 / 0.35 | seconds per cycle, inward bias, loudness pull |
| `--dive-exposure` | 1.0 | how hard exposure stops down at closest approach |
| `--fov` `--orbit` `--elev` | 50 / 0.17 / 24 | camera |
| `--outro` `--outro-clear` `--outro-fade` | 7.0 / 3.0 / 1.6 | the ending |

## Notes

- Renders at roughly 3 fps at 1080p with 2x supersampling — a full track is
  ~40 minutes, considerably slower than `wolfram3d`, because a full volume means
  every ray traverses hundreds of voxels and hits many of them.
- Re-seeding must preserve the ages of cells already alive. Writing the age
  texture wholesale resets every cell to age 1, which flattens the age field to
  a constant and silently turns every frame monochrome.
- Symmetry is optional here (`--asymmetric` is off by default, so seeds are
  mirrored into eight octants), but unlike the 2D projects the organic
  asymmetric look is arguably the better one for a solid object.
