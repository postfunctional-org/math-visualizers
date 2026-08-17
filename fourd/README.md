# 4D music visualizer

An offline renderer that produces a widescreen mp4 of a **four-dimensional**
object reacting to an audio track. Frames are computed one at a time, written
to disk, and encoded at the end.

In 4D, rotation happens in a *plane*, not around an axis. There are six:
`xy`, `xz`, `yz` (ordinary 3D rotations) and `xw`, `yw`, `zw` (motion with no
3D analogue — the object appears to shrink and inflate, surfaces pass through
each other, cells turn inside out). **The audio drives the w-planes.**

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

Every stage is cached and keyed by a hash of (audio, relevant config), so
analysis runs once per track and the expensive parts are never repeated by
accident.

## Why it is built this way

**Frame rendering is a pure function of the frame index.** All rotation state
is integrated in a single pass before frame zero, and every random value is
seeded from `(frame, subframe, sample, pixel)`. That is what makes resume
reproducible and frame-parallelism free rather than delicate — verified by
`tests/test_determinism.py`, which renders a range twice, kills a run partway,
and compares against a 4-process run, all byte-for-byte.

**Nothing is mapped directly onto an angle.** Each w-plane carries a damped
harmonic oscillator that the audio *hits*; its displacement modulates the
plane's angular velocity. A kick therefore produces an acceleration with a
visible ring-out, not an instantaneous jump.

**The three w-planes are driven by genuinely separate instruments.** Getting
this right was most of the work — see `NOTES.md`. Band-splitting the drums
stem is not enough, because a kick's attack is broadband and 78% of detected
"snare" onsets were really kicks bleeding through.

**Analysis is non-causal and global.** Smoothing is zero-phase, so envelope
peaks sit on the transients that caused them; normalization uses percentiles
over the whole track, never a rolling window. The beat grid and segment
boundaries are known before frame zero, so the object can *anticipate* — an
envelope ramps up over the 8 bars preceding a high-energy boundary and releases
at it.

**The look is never baked into a frame.** Frames stay scene-linear; grading
reads them and writes the video, so a look change costs minutes, not days.

## Legibility

The eye cannot distinguish correct 4D rotation from arbitrary morphing — both
look like wobbling. Four things teach it:

1. **`w` has its own channel.** The surface is tinted by the w-coordinate of
   the point on the unrotated object, carried through the transform, so `w` is
   visible as data rather than inferable only from silhouette changes.
2. **Persistent identity.** A fixed 4D cell texture in object space, so a
   region can be tracked as it passes through another.
3. **A 3D control object.** A plain torus rotating only in `xy`, giving a
   baseline for what ordinary rotation looks like.
4. **A `w`-extent readout.** A thin low-contrast bar showing the current slice
   depth against the object's w extent.

## Configuration

Everything tunable lives in `config/default.toml` and is copied next to every
render as `config.json`. A resume whose config hash differs from the existing
frames is **refused**, rather than producing a video with a seam in it.

Pass `--config my.toml` to override; values are deep-merged over the defaults.

## Objects

Five 4D distance functions, selectable via `render6.object`, or cycled at
segment boundaries with `switch_on_segments`:

| | |
|---|---|
| `duocylinder` | built from `√(x²+y²)` and `√(z²+w²)`; intrinsically 4D, no 3D analogue |
| `clifford` | the flat torus on the 3-sphere — Hopf fibration territory |
| `gyroid` | isosurface of a trigonometric field in four variables; slices change genus constantly |
| `tesseract` | a legibility anchor, the shape people recognise |
| `metaballs` | centres driven by chroma |

## Performance

Measured on an RTX 4070 Ti SUPER at 2560×1080, 128 spp, 16 motion-blur
subframes, 320 march steps, AO and soft shadows:

| | |
|---|---|
| render | ~1.5 s/frame → **~4.7 h** for a 3-minute track |
| frames on disk | ~2.4 MB each → **~27 GB** for 11,211 frames |
| separation | ~11 s (htdemucs, CUDA), cached |
| analysis | ~85 s, cached |
| grade + encode | ~3 fps → ~60 min for a full track |

Quality settings are chosen for how they look, not for how long they take;
there is no frame budget.
