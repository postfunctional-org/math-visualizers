# wolframvox

A fully three-dimensional Wolfram automaton driven by music. A cube of cells,
each with 26 neighbours, stepping in place.

```bash
uv run wolframvox.py "your track.mp3" -o out.mp4
```

Needs an NVIDIA GPU reachable through headless EGL. The script clears `DISPLAY`
so moderngl doesn't take the GLX path and land on the display GPU.

This is the slowest project in the repo: roughly 3 fps at 1080p with 2x
supersampling, so a full track runs about 40 minutes. Every ray traverses
hundreds of voxels and hits many of them.

## How it differs from `../wolfram3d`

That project stacks a 2D automaton's history into cubic shells, so the third
axis is time and you're looking at a record of the past. This one is a real 3D
automaton. Time is animation, so you're looking at a single living object.

If you want travelling waves rather than growing blobs, use
[`../cyclic3d`](../cyclic3d) instead. Amorphous growth is what this rule family
does, however you tune it.

## Read this before rendering something you'll publish

Getting the camera close to the object is a photosensitivity problem, and it
isn't obvious from a distant test render. From far away the object is small and
the black background dilutes its flicker, so an orbit render measures zero
qualifying flashes. Fill the frame and the automaton's own frame-to-frame churn
becomes full-frame flashing. The first close render here measured **28 flashes
per second against a limit of 3**, with a half-scale luminance jump inside a
single frame.

The shipped defaults measure 2 flashes per second with a largest single-frame
step of 0.028 to 0.068. Three flags hold that down, and if you change any of
them you need to re-run `flashcheck.py`:

- `--glow-slew` caps how fast exposure may change per frame. Onset flux is a
  per-frame spike, and that term alone produced single-frame brightness jumps.
- `--dive-period` sets how slowly the camera moves. Less motion per frame is
  less change per frame, and unlike blurring it costs no detail.
- `--persist` blends consecutive frames a little. Exposure limiting can't touch
  brightness changes that come from the geometry itself. Too much smears away
  the voxel detail, so it's deliberately low.

`--dive-min`, the closest approach radius, matters for the same reason.

```bash
cd ../wolfram && uv run flashcheck.py ../wolframvox/out.mp4
```

This is the one project here where the margin isn't large.

## Camera

`--camera` changes the result more than any shading parameter.

- `dive` is the default. It sweeps between a far and a close orbit with loudness
  pulling it inward, biased toward the close end. It stops short of entering the
  material.
- `close` is a fixed orbit at roughly a third the default radius. The object
  fills the frame and individual voxel structure reads clearly.
- `orbit` circles from outside. Safe and unexciting: the object is small in
  frame and most of the picture is black.
- `inside` sits near the centre looking outward. Cavernous, all slabs and
  planes, but it stops reading as an automaton and the shading goes flat because
  it's tuned for an exterior view.

## Tuning

`--dens-target` is the live fraction the chosen rule will produce on the next
step, and `--dens-swing` is how far the audio moves it. `--dens-ceiling` and
`--dens-floor` bound a guard band around the target; leaving it triggers a new
rule search.

Rules are range rules: survive on Sl..Su live neighbours, born on Bl..Bu. Keep
the ranges narrow. `--max-birth-width` and `--max-surv-width` enforce that, and
they matter more than density does. A wide survival range like `S9-11/B4`
produces a featureless blob at any density, and the conventional 3D-life rules
are all tight.

Colour is cell age rather than birth time, because turnover is fast enough that
colouring by birth makes every frame monochrome. Ages cluster at 1 to 4, so
`--age-shift` moves along a logarithmic ramp; a linear shift would be invisible.

`--alpha` high reads as a surface, low as a cloud. `--ao` is occlusion strength.
`--seed-density` is how much of the volume gets filled at seeding, and it should
stay high enough to fill it: a blob at the centre can only grow a ball, since the
rule is isotropic.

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

Seeds are mirrored into eight octants by default; `--asymmetric` turns that off.
Unlike the 2D projects, the asymmetric look is arguably the better one here,
since a solid object doesn't need symmetry to read as designed.

Rendering is Amanatides-Woo voxel traversal, which steps one cell at a time and
reports which face was crossed, so cube normals come out exact and free.
