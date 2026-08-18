# 4D music visualizer

An offline renderer that produces a widescreen mp4 of a four-dimensional object
reacting to an audio track. Frames are computed one at a time, written to disk,
and encoded at the end.

In 4D, rotation happens in a plane rather than around an axis, and there are six
of them: `xy`, `xz` and `yz` are ordinary 3D rotations, while `xw`, `yw` and `zw`
have no 3D analogue. Under those three the object appears to shrink and inflate,
surfaces pass through each other, and cells turn inside out. The audio drives the
w-planes.

## Before you start

This is the heaviest project here. Budget for it:

- **CUDA is required.** There's no CPU fallback.
- **Disk.** Frames land at roughly 2.4 MB each, so a three-minute track is about
  27 GB of intermediate PNGs before encoding.
- **Time.** Around 4.7 hours of rendering for a three-minute track, plus about an
  hour to grade and encode.

```bash
pip install -r requirements.txt
```

The repo ships two tracks so you have something to run against immediately.

## Quick start

```bash
./analyze.py "Glassy Bell.mp3" --zoom 40 52     # features + diagnostic plots
./mapplot.py "Glassy Bell.mp3" --zoom 60 80     # rotation timeline plot
./render.py  "Glassy Bell.mp3" --preview        # quarter res, every 4th frame
./render.py  "Glassy Bell.mp3" --range 140 150  # one 10-second window
./render.py  "Glassy Bell.mp3" --jobs 0         # full track, all cores
./grade.py   out/Glassy_Bell_march              # re-grade without re-rendering
./tests/run_all.py                              # every acceptance test
```

Work in that order. `--preview` at quarter resolution tells you whether the
mapping is doing anything interesting, `--range` gives you a real-quality look at
one passage, and only then is a full render worth starting.

Learn `grade.py` early. Frames are kept scene-linear and the
look is applied afterwards, so changing the grade costs minutes rather than
re-rendering for hours.

## Pipeline

```
audio ──► analyze.py ──────────────────────────► timeline_<hash>.npz
           demucs stems (cached wav)              36 feature series @ 960 Hz
           kick/snare/hat classified + de-leaked  beats, downbeats, segments
                              │
                              ▼
                        mapping.build ─────────► rotation_<hash>.npz
                          damped oscillators      angles, omega, d_w, w_slice
                          anticipation ramps      isoclinic windows
                              │
                              ▼
                        render.py ─────────────► frames/frame_%06d.png
                          CUDA raymarcher          scene-linear, 16-bit
                          16-subframe motion blur
                              │
                              ▼
                        grade.py ──────────────► final mp4
                          ACES + bloom + grain
```

Every stage is cached and keyed by a hash of the audio and the relevant config,
so analysis runs once per track and the expensive stages are never repeated by
accident.

Rendering is a pure function of the frame index. All rotation state is integrated
in a single pass before frame zero and every random value is seeded from
`(frame, subframe, sample, pixel)`, which is what makes a killed render safe to
resume and frame-parallelism free rather than delicate. You can interrupt a run
and restart it, or throw more processes at it with `--jobs`, and get the same
bytes either way.

## Configuration

Everything tunable lives in `config/default.toml`, and a copy is written next to
every render as `config.json`.

```bash
./render.py "track.mp3" --config my.toml
```

Values are deep-merged over the defaults, so your file only needs the keys you're
changing.

Resuming a render whose config hash differs from the existing frames is refused
rather than allowed to produce a video with a seam in it. If you've changed
config and want to continue, render to a new output directory.

## Objects

Five 4D distance functions, selected with `render6.object`, or cycled at segment
boundaries with `switch_on_segments`:

| | |
|---|---|
| `duocylinder` | built from `√(x²+y²)` and `√(z²+w²)`; intrinsically 4D, no 3D analogue |
| `clifford` | the flat torus on the 3-sphere, Hopf fibration territory |
| `gyroid` | isosurface of a trigonometric field in four variables; slices change genus constantly |
| `tesseract` | the shape people recognise, useful as an anchor |
| `metaballs` | centres driven by chroma |

Start with `tesseract` if you're checking that a mapping reads, and move to
`duocylinder` or `clifford` once you trust it.

## What the audio does

Each w-plane carries a damped harmonic oscillator that the audio hits, and its
displacement modulates that plane's angular velocity. A kick produces an
acceleration with a visible ring-out rather than an instantaneous jump, so nothing
is mapped straight onto an angle.

The three w-planes are driven by separate instruments, which is most of what the
analysis stage is doing. Band-splitting a drums stem isn't enough on its own,
because a kick's attack is broadband.

Analysis is non-causal and global. Smoothing is zero-phase so envelope peaks sit
on the transients that caused them, and normalization uses percentiles over the
whole track rather than a rolling window. The beat grid and segment boundaries are
known before frame zero, so the object can anticipate: an envelope ramps up over
the eight bars preceding a high-energy boundary and releases at it.

## Reading a 4D rotation

The eye can't tell correct 4D rotation from arbitrary morphing, since both look
like wobbling. Four things in the render exist to make it legible, and it's worth
knowing they're there:

1. `w` has its own colour channel. The surface is tinted by the w-coordinate of
   the point on the unrotated object, carried through the transform, so `w` is
   visible as data rather than inferable from silhouette changes.
2. A fixed 4D cell texture in object space gives regions a persistent identity, so
   you can track one as it passes through another.
3. A plain torus rotating only in `xy` sits in frame as a control, giving you a
   baseline for what ordinary rotation looks like.
4. A thin low-contrast bar reads out the current slice depth against the object's
   w extent.

## Performance

Measured on an RTX 4070 Ti SUPER at 2560x1080, 128 spp, 16 motion-blur subframes,
320 march steps, with AO and soft shadows:

| | |
|---|---|
| render | ~1.5 s/frame, so ~4.7 h for a 3-minute track |
| frames on disk | ~2.4 MB each, so ~27 GB for 11,211 frames |
| separation | ~11 s (htdemucs, CUDA), cached |
| analysis | ~85 s, cached |
| grade + encode | ~3 fps, so ~60 min for a full track |

Quality settings are chosen for how they look rather than how long they take.
There's no frame budget, so if you need this faster, lower the sample count and
march steps in your own config rather than expecting a fast preset.

## Tests

```bash
./tests/run_all.py
```

A fresh clone passes 5 of the 6 suites. The sixth needs a cached analysis, so run
`./analyze.py "Glassy Bell.mp3"` first and it will pass too.

`tests/test_determinism.py` is the one that matters if you're changing the
renderer: it renders a range twice, kills a run partway through, and compares
against a 4-process run, checking all of them byte-for-byte.
