# wolfram3d

A 2D Life-like cellular automaton driven by FFT bands, with its generation
history stacked into nested cubic shells and raymarched on the GPU. The 3D
counterpart to [`../wolfram`](../wolfram): the geometry is three-dimensional,
the dynamics are two-dimensional, and the third axis is time.

```bash
uv run wolfram3d.py "your track.mp3" --shells 88 -o out.mp4
```

Around 18 fps at 1080p. You need an NVIDIA GPU reachable through headless EGL.
The script clears `DISPLAY` before creating its context; without that moderngl
takes the GLX path and either lands on the display GPU or fails outright.

## Set `--shells` first

This is the main quality knob and the one that most changes whether the result
reads at all. It sets how many generations of history are on screen, and it also
decides how many pixels each shell gets.

More shells is more history but a thinner shell. At 160 the object spanned under
2.5 pixels per shell and the nested structure never resolved, so it rendered as
fog. 88 is legible. The default of 112 sits between the two.

## Trying it quickly

```bash
uv run wolfram3d.py "your track.mp3" --start 60 --duration 15 --shells 88 -o test.mp4
```

## What you're looking at

Seven log-spaced bands drive the birth counts of an outer-totalistic rule, so a
cell is born if its live-neighbour count falls in set B and survives if it falls
in S. The rule reads as `B3/S23` rather than as a rule number. Birth on 0 and 1
is pinned off, because B0 ignites empty space everywhere and B1 makes every lone
cell spawn eight more.

Generation age maps to a cubic shell at `max(|x|, |y|, |z|)`. A Moore
neighbourhood spreads exactly one cell per generation in that metric and a cubic
shell grows one cell per frame, so the pattern fills the geometry without any
tuning. Each shell is a hollow surface showing one generation, so the object is a
set of nested cubes and you see the recent past through gaps in the present.

By default the newest generation is the outer shell and older ones nest inward.
`--outward` flips that. The default is the way round it is because a surface-like
render shows whichever shells a ray hits first, so putting the newest at the
centre would put a full shell-depth of audio lag, over a second, on everything
you actually see.

Seeds are mirror-symmetric unless you pass `--asymmetric`. Outer-totalistic rules
are isotropic, so a symmetric seed stays symmetric forever, and that's what makes
the object read as a designed mandala rather than as noise.

## Density, and the flags that control it

Most Life-like rules either die within a few generations or saturate the grid, so
the rule can't simply be handed to the audio. What gets regulated is the fraction
of cells that will be alive on the next step, and `--dens-target` is that
fraction directly. The rule is chosen knowing what it will produce, not corrected
afterwards from what it did.

`--dens-swing` is how far the audio moves the target. `--dens-ceiling` and
`--dens-floor` are a guard band around it, expressed as multiples of the target;
when density leaves that band a per-frame trim makes the smallest edit to the
rule that brings it back.

If the object keeps collapsing to a blob in the middle of each face, the rule
isn't propagating outward fast enough. Birth on 2 or 3 is what propagates, and
one of them is forced on when the pattern is nearly dead.

If output feels churny, raise `--hold-beats`, `--min-hold` and `--max-hold`.
Longer holds let each rule show its character: Maze grows corridors, Life throws
gliders. Drop toward `1` and `0.35` for restless behaviour.

## Options

| flag | default | |
|---|---|---|
| `--shells` | 112 | shells == generations of history; also sets how many pixels each shell gets |
| `--ssaa` | 2 | supersampling factor |
| `--outward` | off | newest generation at the centre instead of the surface |
| `--emission` `--extinct` `--fog` | 0.46 / 0.35 / 1.7 | volumetric look; high `--extinct` reads as a surface, low as an additive cloud |
| `--dens-target` | 0.045 | live fraction the rule is projected to produce next step |
| `--dens-swing` | 0.55 | how far the audio moves that target |
| `--dens-ceiling` `--dens-floor` | 1.3 / 0.5 | guard band (x target) before the safety trim acts |
| `--band-thresh` `--survive-slack` | 0.55 / 0.18 | birth bar, and how far below it survival sits |
| `--hold-beats` | 4 | only every Nth beat may change the rule (4 = once a bar) |
| `--min-hold` `--max-hold` | 2.0 / 12.0 | seconds before a beat may change the rule / before a change is forced |
| `--asymmetric` | off | seed without mirror symmetry |
| `--distance` `--fov` `--orbit` `--elev` | 3.05 / 52 / 0.16 / 22 | camera |
| `--gain` `--bloom` | 1.5 / 0.85 | exposure and glow |
| `--outro` `--outro-clear` `--outro-fade` | 7.0 / 3.0 / 1.6 | the ending |
| `--start` `--duration` | | render an excerpt |

## Notes

If you're reading density numbers out of this project, they're measured inside
the light cone rather than over the whole grid. Content can only have reached
radius `gen`, so a whole-grid mean is dominated by cells that aren't merely empty
but unreachable, and it reads near zero forever. There's a floor on the radius
too, so at generation 1 the cone is 3x3 and a single seed reads as 67% dense.

Rendering never builds a voxel volume. The shells are concentric axis-aligned
cubes, so a ray crosses shell `r` exactly twice at points that solve in closed
form. The shader samples two points per shell rather than marching through a 3D
texture, which is why this runs several times faster than the voxel projects next
door.
