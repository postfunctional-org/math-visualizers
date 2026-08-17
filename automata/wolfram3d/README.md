# wolfram3d

The 3D version of [`../wolfram`](../wolfram). A 2D Life-like cellular automaton
driven by FFT bands, with its generation history stacked into nested cubic
shells and raymarched on the GPU.

```
uv run wolfram3d.py "Bells in the Void.mp3" --shells 88 -o out.mp4
```

Needs an NVIDIA GPU reachable through headless EGL. The script clears `DISPLAY`
before creating the context — otherwise moderngl takes the GLX path and either
lands on the display GPU or fails outright.

## How it works

**FFT → rule.** The 1D elementary automaton becomes an outer-totalistic
("Life-like") 2D one: a cell is born if its live-neighbour count is in set B,
survives if in S. Seven log-spaced bands drive birth counts 2..8 directly, so
the rule is still a live readout of the spectrum — now written `B3/S23` rather
than as a rule number. Survival counts 1..7 come from the same bands at a lower
bar. Counts 0 and 1 are pinned off for birth: B0 ignites vacuum everywhere, and
B1 makes every lone cell spawn eight more.

**Effective lambda is what makes this survivable.** In 1D, pinning two bits left
a 64-rule family that is almost entirely watchable, so the audio could pick
freely. There is no such family in 2D — the overwhelming majority of Life-like
rules either die within a few generations or saturate the grid. The regulator
is lambda, the fraction of the rule table mapping to the live state, because
that is a property of the *rule* rather than of the pattern it produces: it
steers rather than chases.

Langton's lambda alone does not work here. It weights each neighbour count k by
C(8,k), which is correct only for maximum-entropy configurations, and these
patterns are sparse — cells almost never have 6-8 live neighbours, so the
classical measure is dominated by table entries the pattern never exercises.
Measured directly, `B2/S67` scores lambda 0.125 while sitting at 21% density:
ordered by the classical number, explosive in fact.

So lambda is weighted by the neighbourhood histogram the pattern actually
shows. With `D_k` dead cells and `L_k` live cells having exactly k live
neighbours,

    lambda_eff = sum(D_k for k in B) + sum(L_k for k in S)

which is *exactly* the live fraction the rule produces on the next step —
verified against the simulation at correlation 1.000, mean absolute error
0.0000. It reduces to Langton's lambda when D and L are binomial, i.e. at
maximum entropy. That makes the control feedforward: the rule is chosen knowing
what it will do, rather than corrected afterwards from what it did.

**Two jobs, kept separate.** The audio picks the rule and holds it; a per-frame
`safety_trim` makes the smallest edit that keeps lambda_eff inside a guard band.
Re-deriving the whole rule every frame is what churned it originally, but
holding it untouched lets an explosive rule run free for a whole rescue
cooldown — ample to go from 4% to 40%. Measured over a 60s excerpt:

| | density median | p95 | max | rule changes | mean edit |
|---|---|---|---|---|---|
| with trim | 4.30% | 5.62% | 25.2% | 14.4% of frames | 2.08 counts |
| without | 2.43% | 25.9% | 71.3% | 2.1% of frames | 6.64 counts |

The trim cuts p95 density 4.6x. It touches the rule more often, but each touch
is a two-count tweak out of sixteen rather than a wholesale swap, so counting
distinct rule *strings* overstates the churn considerably.

A collapse still drops onto a curated rule (Life, Maze, HighLife, …) for a
second, and a pattern below a fraction of target gets re-seeded: birth needs two
or more live neighbours, so a dust of isolated cells offers no rule any lever.

**How long a rule lives.** Every Nth beat is a candidate boundary
(`--hold-beats`), a commit additionally needs `--min-hold` seconds elapsed, and
`--max-hold` forces one; drops always qualify. Raise them to let each rule show
its character — Maze grows corridors, Life throws gliders — or drop towards
`1 / 0.35` for restless behaviour.

The holds only mean anything because the rule is *not* re-derived every frame.
An earlier version recomputed it continuously from the held snapshot plus a
drifting threshold bias, which flipped birth/survival bits with no commit
involved and took a full track past 300 distinct rules. Only the safety trim
touches the rule between commits now, and only by the minimum edit.

**Expansion guarantee.** Shell `r` only shows cells within radius `r`, so a rule
that can't push the pattern outward at roughly one cell per generation leaves
every large shell dark and the object collapses to a blob in the middle of each
face. Birth on 2 or 3 is what propagates, so if the spectrum picked neither, one
of them is forced on — 2 only for a nearly dead pattern, since it is far more
explosive. The guarantee is released once density is above target: held
unconditionally it puts a hard floor under the achievable density, and the trim
cannot bring a runaway back down.

**Geometry.** In 2D, generation age mapped to a square ring `r = max(|dy|,|dx|)`.
Here it maps to a cubic shell `r = max(|x|,|y|,|z|)`. A Moore neighbourhood
spreads exactly one cell per generation in the Chebyshev metric and a cubic
shell grows one cell per frame, so the light cone still matches the geometry
exactly — the same trick, one dimension up. Each shell is a hollow surface
showing one generation, so the object is a set of nested cubes and you see the
recent past through the gaps in the present.

Outer-totalistic rules are isotropic, so a mirror-symmetric seed stays
mirror-symmetric forever. Seeds are symmetrised (`--asymmetric` to disable),
which is what makes the object read as a designed mandala rather than as noise.

**Which way the shells run.** By default the newest generation is the *outer*
shell and older ones nest inward (`--outward` flips it). That is the opposite of
the 2D version, for a concrete reason: a surface-like render shows whichever
shells a ray hits first, so putting the newest at the centre puts a full
shell-depth of audio lag — over a second — on everything you actually see.

**Rendering never builds a voxel volume.** The shells are concentric
axis-aligned cubes, so a ray crosses shell `r` exactly twice at points that
solve in closed form from the slab test. The shader samples 2 points per shell
instead of marching blindly through a 3D texture — exact, no step-size aliasing,
no missed shells, and about two orders of magnitude cheaper. Front faces run
outermost-inward and back faces innermost-outward, which is already correct
front-to-back order, so compositing needs no sorting.

Only the automaton's generation history lives on the GPU, as a 3D texture with
one generation per slice — one slice is uploaded per frame. Emission accumulates
with extinction (`--extinct` high reads as a surface, low as an additive cloud),
then the frame is resolved down from `--ssaa` and handed to the CPU for bloom,
tonemap and overlays.

## Options

| flag | default | |
|---|---|---|
| `--shells` | 112 | shells == generations of history; also sets how many pixels each shell gets |
| `--ssaa` | 2 | supersampling factor |
| `--outward` | off | newest generation at the centre instead of the surface |
| `--emission` `--extinct` `--fog` | 0.46 / 0.35 / 1.7 | volumetric look |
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

- `--shells` is the main quality knob and it cuts both ways: more shells is more
  history, but each shell gets fewer pixels. At 160 the object spanned under
  2.5 px per shell and the nested structure was never resolvable — it rendered
  as fog. 88 is legible.
- Density and the histograms are measured inside the light cone, not over the
  whole grid. Content can only have reached radius `gen`, so a whole-grid mean is
  dominated by cells that are not merely empty but *unreachable*; it reads near
  zero forever. There is a floor on the radius too — at generation 1 the cone is
  3x3 and a single seed reads as 67% dense.
- The expansion guarantee (birth on 2 or 3, so the pattern reaches the outer
  shells) is released once density is above target. Held unconditionally it puts
  a hard floor under the achievable density — at 17% live, `D_3` alone exceeds
  the ceiling — and the trim simply cannot bring the pattern back down.
