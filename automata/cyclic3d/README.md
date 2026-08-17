# cyclic3d

A 3D excitable medium as a music visualizer — waves instead of blobs.

```
uv run cyclic3d.py "Neon Cathedral.mp3" -o out.mp4
```

Needs an NVIDIA GPU reachable through headless EGL.

## Why not another outer-totalistic automaton

[`../wolframvox`](../wolframvox) runs a genuinely 3D Life-like automaton and,
however it is tuned, produces amorphous growth. That is not a tuning failure.
With 26 neighbours the live-count distribution is sharply peaked, so a range
threshold behaves like a smooth density filter and growth comes out isotropic
almost regardless of the rule. Blobs are what the family does.

Measured on `wolframvox`: over 150 steps the live count held constant to within
1.5% and the pattern's radius stayed pinned at the seed boundary. The object was
a cube of statistically uniform noise — partly because the density regulator was
holding it there, and partly because the seed was a cube.

## The model

Greenberg–Hastings. Each cell is at **rest**, **excited**, or somewhere in a
**refractory** recovery. A resting cell fires when at least `--threshold` of its
26 neighbours are excited; every other cell walks one step further through its
refractory states and eventually returns to rest.

The refractory tail is the whole point. It stops excitation propagating back
into where it came from, so activity travels as a *front* rather than filling
space. Fronts collide and annihilate, and where one breaks against a refractory
region it curls into a rotating scroll wave.

Three consequences make this a better fit for music:

- **Self-limiting.** Refractoriness bounds the excited fraction, so there is no
  density servo, no lambda search, and nothing to run away — which is most of
  the machinery the two Life-like projects needed.
- **Robust.** The whole parameter region produces waves. There is no rare island
  of interesting rules to search for.
- **Onsets have somewhere obvious to go.** Each transient nucleates a wave
  source, so a drum hit is literally a front expanding through the volume for
  seconds afterwards. The structure is *generated* by the music rather than
  tinted by it.

**Nucleating spirals, not just rings.** A plain excited blob emits a spherical
front. Pairing it with a refractory patch on one side blocks the front in that
direction, and a broken front is what curls into a scroll — so sparks are
seeded as an excited ball with a refractory half.

**State is colour.** The front is hot and comparatively opaque; the tail cools
along the palette and fades with `(1-phase)^gamma`; rest is invisible. Nothing
extra needs storing.

**The propagation window is narrow, and it was measured.** Sweeping the firing
threshold with refractory 6 and three sparks, over 120 steps:

| threshold | active at step 120 | |
|---|---|---|
| 1–2 | 0.000% | everything fires at once, all goes refractory together, dies |
| **3** | **87.4%** | sustains, saturating |
| **4** | **27.9%** | sustains, porous |
| 5–8 | 0.000% | a front cannot propagate at all |

Only 3 and 4 sustain waves. An earlier default of 3–7 spent most of a track in
the dead zone, and the render came out almost entirely empty — long stretches at
0.04% active with nothing but a few isolated sparks. The mapping is also
inverted, since a *lower* threshold propagates more readily: loud and bright
gives the denser medium.

**The audio sets the medium's three parameters** — firing threshold, refractory
length, excited width — held between commits, because changing the state count
reinterprets every cell's phase at once and wants to land on a musical boundary.

## Making it visible

This took the most work and is the least obvious part.

A saturated medium is **opaque from every angle**. Active fraction reaches 90%+,
and with ~80 refractory voxels along a ray even an alpha of 0.045 compounds into
a solid wall — so the volume reads as a block and all you see is the (admittedly
beautiful) wave pattern painted on its outside face. Two things fix it:

- The refractory tail is rendered nearly invisible (`--alpha-tail` 0.004) and the
  front is drawn at low alpha over many hits, so fronts glow through each other
  and depth reads.
- `--cutaway` carves one octant out of the cube. For a medium that fills its
  volume this is the only way to see the scroll waves inside it.

Rendering is Amanatides–Woo voxel traversal, which steps one cell at a time and
reports the face crossed, so cube normals are exact and free.

## Options

| flag | default | |
|---|---|---|
| `--grid` | 120 | cells along each axis |
| `--ssaa` | 2 | supersampling factor |
| `--thresh-lo` `--thresh-hi` | 3 / 4.4 | firing threshold range (inverted: loud = lower = denser) |
| `--refr-lo` `--refr-hi` | 3 / 8 | refractory length range (sets wave spacing) |
| `--seed-sparks` `--drop-sparks` | 3 / 3 | wave sources at start, and per drop |
| `--spark-radius` | 4 | size of a nucleation site |
| `--spark-ceiling` | 0.30 | active fraction above which new sources are withheld |
| `--revive-below` | 0.004 | active fraction under which sources are forced |
| `--cutaway` | 0.5 | fraction of the cube carved from one corner; 0 disables |
| `--alpha-front` `--alpha-tail` | 0.22 / 0.004 | opacity of front and tail |
| `--front-shift` `--tail-shift` | 85 / 110 | palette offset of front and tail |
| `--max-hits` `--ambient` `--fog` | 18 / 0.28 / 0.8 | volumetric look |
| `--glow` `--gain` | 1.05 / 1.5 | emission (audio-modulated) and exposure |
| `--hold-beats` `--min-hold` `--max-hold` | 4 / 2.0 / 10.0 | how long the parameters live |
| `--distance` `--fov` `--orbit` `--elev` | 1.75 / 50 / 0.16 / 22 | camera |

## Notes

- Renders at roughly 3 fps at 1080p with 2x supersampling.
- Long refractory saturates the medium: if wave spacing is shorter than the
  refractory length, the tails overlap and the volume never rests. Shorter
  `--refr-hi` keeps it porous.
- `read_state` must return a copy — `np.frombuffer` views the read buffer
  read-only, and sparks write into it.
