# cyclic3d

A 3D excitable medium as a music visualizer. You get travelling wavefronts and
rotating scroll spirals rather than the growing blobs the Life-like projects
produce.

```bash
uv run cyclic3d.py "your track.mp3" -o out.mp4
```

Needs an NVIDIA GPU reachable through headless EGL. Around 3 fps at 1080p with
2x supersampling.

## Why pick this over `../wolframvox`

It's the easier of the two voxel projects to get a good result from. The whole
parameter region produces waves, so there's no rare island of interesting rules
to search for and nothing that can run away. Refractoriness bounds the excited
fraction on its own, which removes the density servo and the rule search that
`wolframvox` needs.

It also gives onsets somewhere obvious to go. Each transient nucleates a wave
source, so a drum hit becomes a front expanding through the volume for seconds
afterwards.

## The model

Greenberg-Hastings. Every cell is at rest, excited, or somewhere in a refractory
recovery. A resting cell fires when at least `--threshold` of its 26 neighbours
are excited. Every other cell walks one step further through its refractory
states and eventually returns to rest.

The refractory tail is what makes this work: it stops excitation propagating back
into where it came from, so activity travels as a front instead of filling space.
Fronts collide and annihilate, and where one breaks against a refractory region
it curls into a scroll wave.

Colour is state directly. The front is hot and comparatively opaque, the tail
cools along the palette and fades, and cells at rest are invisible.

## The firing threshold is narrow, so set it carefully

`--thresh-lo` and `--thresh-hi` bound the range the audio moves through, and the
usable window is only about one unit wide. Sweeping the threshold with refractory
6 and three sparks, over 120 steps:

| threshold | active at step 120 | |
|---|---|---|
| 1-2 | 0.000% | everything fires at once, all goes refractory together, dies |
| **3** | **87.4%** | sustains, saturating |
| **4** | **27.9%** | sustains, porous |
| 5-8 | 0.000% | a front cannot propagate at all |

Only 3 and 4 sustain waves. A range of 3 to 7 spends most of a track in the dead
zone and renders almost entirely empty, long stretches at 0.04% active with a few
isolated sparks. The defaults of 3 and 4.4 sit inside the window on purpose.

The mapping is inverted, because a lower threshold propagates more readily. Loud
and bright gives you the denser medium.

## Seeing inside it

A saturated medium is opaque from every angle. Active fraction reaches 90% or
more, and with around 80 refractory voxels along a ray even an alpha of 0.045
compounds into a solid wall, so the volume reads as a block with the wave pattern
painted on its outside face.

Two things open it up, and you want both:

`--cutaway` carves one octant out of the cube. For a medium that fills its volume
this is the only way to see the scroll waves inside. It defaults to 0.5; set it
to 0 to disable.

`--alpha-tail` keeps the refractory tail nearly invisible at 0.004, while the
front is drawn at low alpha over many hits, so fronts glow through each other and
depth reads.

## Tuning

`--refr-lo` and `--refr-hi` set the refractory length range, which is what
decides wave spacing. Keep `--refr-hi` short enough that the medium stays porous:
if wave spacing is shorter than the refractory length the tails overlap and the
volume never rests.

`--seed-sparks` and `--drop-sparks` are how many wave sources you get at the
start and on each drop. `--spark-radius` is how big a nucleation site is.
`--spark-ceiling` withholds new sources above a given active fraction, and
`--revive-below` forces them when the medium goes quiet.

Sparks are seeded as an excited ball with a refractory half rather than a plain
blob. A plain blob emits a spherical front; blocking one side breaks the front,
and a broken front is what curls into a scroll.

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

The audio sets the firing threshold, refractory length and excited width, and
holds them between commits. Changing the state count reinterprets every cell's
phase at once, so it wants to land on a musical boundary.

## Notes

Rendering is Amanatides-Woo voxel traversal, which steps one cell at a time and
reports the face crossed, so cube normals are exact and free.

If you're modifying the code: `read_state` has to return a copy.
`np.frombuffer` gives you a read-only view of the read buffer, and sparks write
into it.
