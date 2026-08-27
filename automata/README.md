# automata

Four music visualizers built on cellular automata. In all of them the audio
picks the rule the automaton is running, so the music changes the law the cells
obey rather than the colors they get drawn in.

Each one is a self-contained [uv](https://docs.astral.sh/uv/) project. Install
uv, then work from inside whichever directory you want:

```bash
cd wolfram
uv run wolfram_vis.py "your track.mp3" -o out.mp4
```

uv reads the `pyproject.toml` there and builds the environment on first run, so
there's nothing to install by hand.

## Which one to use

| | what you see | hardware | speed at 1080p |
|---|---|---|---|
| [`wolfram/`](wolfram) | a 1D automaton radiating as an 8-fold mandala, or a flythrough down a corridor | CPU | ~25 fps |
| [`wolfram3d/`](wolfram3d) | a 2D Life-like automaton with its history stacked into nested cubic shells | NVIDIA GPU | ~18 fps |
| [`wolframvox/`](wolframvox) | a fully 3D automaton: a cube of cells with 26 neighbours each, stepping in place | NVIDIA GPU | ~3 fps |
| [`cyclic3d/`](cyclic3d) | a 3D excitable medium, which gives you travelling waves and scroll spirals instead of blobs | NVIDIA GPU | ~3 fps |

Start with `wolfram/`. It's the only one that runs without a GPU, it renders
roughly eight times faster than the voxel projects, and the mandala reads
clearly at any size.

The three GPU projects need an NVIDIA card reachable through headless EGL. Each
script clears `DISPLAY` before creating its context; without that, moderngl
takes the GLX path and either picks the display GPU or fails outright. If you
get a context error, that's the first thing to check.

Between the two voxel projects, `wolframvox/` gives you a solid object that
grows and churns, and `cyclic3d/` gives you fronts moving through a medium.
`cyclic3d/` is the easier one to get a good result from, because every setting
in its range produces waves, while `wolframvox/` has to search for a rule worth
watching and regulate it once it finds one.

## The explainer

[`explainer/`](explainer) builds a narrated video that walks through what an
elementary automaton is, how the FFT picks its rule, and ends on a `wolfram/`
render of the same song. It is the quickest way to see the idea before reading
any of the flags below.

[`release/`](release) holds the upload packages for that video and for the
renders themselves: title, description, tags and a thumbnail per video, plus
the exact command that reproduces each one.

## What the audio actually drives

The FFT bands become the rule, in whatever form that project's automaton takes.
In `wolfram/` six bands each own one bit of the 8-bit rule number, the two outer
bits being pinned. In `wolfram3d/` seven bands set the birth counts of a
Life-like `B/S` rule. In `wolframvox/` and `cyclic3d/` they set the bounds of a
range rule and the parameters of the medium.

Bands are graded against the current frame's own spectral mean, not against an
absolute level. This matters if you're changing the analysis: absolute band
energy is dominated by loudness, so thresholding it directly makes every band
cross at once, all the rule bits flip together, and the picture degenerates into
a volume meter.

Rule changes only commit on a beat, after a minimum hold, and are forced after a
maximum one. Every project exposes this as `--min-hold` / `--max-hold`, and
raising them is the single most effective change if the output feels frantic:
each rule gets long enough to show what it does.

## Checking a render before you publish it

`wolfram/flashcheck.py` screens a finished file for photosensitive-flash risk
and is shared by all four projects:

```bash
cd wolfram
uv run flashcheck.py out.mp4
```

It counts flashes the way the guidance defines them, a pair of opposing changes
in relative luminance of at least 10% with the darker state below 0.80, and
reports the worst one-second window against the limit of three. It exits
non-zero if any file is over.

It reads frame-average luminance, so treat it as a whole-frame proxy: a small
element strobing against a still background gets under-reported, while
full-frame changes are measured about right. Red-flash is not covered.

`wolframvox/` is the one project here where the margin is not large, and its
README lists the flags to re-check after changing.
