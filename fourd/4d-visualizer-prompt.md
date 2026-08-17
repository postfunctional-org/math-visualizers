# Build an offline 4D music visualizer that renders to mp4

Build a Python pipeline that takes an audio file and produces a widescreen mp4 of a **four-dimensional** object reacting to it. This is an offline renderer, not a realtime visualizer. Frames are computed one at a time, written to disk, and encoded at the end.

**I am explicitly trading time for quality.** A render taking hours or days is fine. Never choose a cheaper algorithm to hit a frame budget — there is no frame budget. If something looks better with 64 samples per pixel and 16 motion-blur subframes, do that. The only hard constraint is that a run must be resumable and deterministic, because a multi-day render will get interrupted.

**Do not assume a stack beyond ffmpeg and Python.** Phase 0 surveys my machine and you propose the rest against the stated requirements. Work through the phases in order and stop at each checkpoint.

## The core thesis

In 4D, rotation happens in a *plane*, not around an axis. There are six planes: `xy`, `xz`, `yz`, `xw`, `yw`, `zw`.

The first three are ordinary 3D rotations — animating those produces a normal visualizer wearing a costume. The three involving `w` produce motion with no 3D analogue: the object appears to shrink and inflate, surfaces pass through each other, cells turn inside out.

**Audio must drive the w-planes.** If the only thing reacting to sound is `xy`/`xz`/`yz`, the project has failed regardless of how good it looks.

## What offline buys us

Worth stating up front, because it should shape every decision downstream:

- **The whole track is known before frame zero renders.** Analysis can be non-causal. Filters can be zero-phase, so envelopes align exactly with the transients that caused them instead of lagging. Normalization can use true global percentiles rather than a rolling window.
- **The visual can anticipate.** A realtime visualizer can only react. This one knows a drop arrives at 1:47 and can begin building at 1:39.
- **Analysis can be expensive.** Full-track dynamic-programming beat tracking, structural segmentation via self-similarity, and — the big one — **source separation into stems**, so `xw` is driven by an actually isolated kick rather than a frequency-band proxy for one. This single change does more for the quality of the reaction than any amount of mapping tuning.
- **Rendering can be expensive.** Raymarched surfaces with real lighting and ambient occlusion, temporal supersampling for true motion blur, high-sample antialiasing, depth of field. All impossible at 60fps, all straightforward at 40 seconds per frame.

## Phase 0 — Survey the machine, then propose a stack

Inspect the environment and report back before writing application code.

**Find out:**

- OS, architecture, Python version, whether I'm in a virtualenv or you should create one, and whether you can install system packages or only Python-level ones.
- `ffmpeg`: present or not, version, and which encoders are compiled in — specifically `libx264`, `libx265`, and any hardware encoder. Also confirm `ffprobe`.
- GPU: vendor, model, VRAM, driver. Whether a compute path (CUDA, ROCm, Metal, or a cross-platform compute shader route) is actually usable, not just theoretically present. This determines whether the Phase 6 raymarcher runs on GPU or on vectorized CPU.
- CPU core count and RAM. Frame-parallel rendering across processes is the simplest big speedup available.
- Free disk space. A 4-minute track at 60fps is 14,400 frames; at 2560×1080 in 16-bit PNG that's roughly 100–150 GB of intermediates. If the disk can't hold it, we need a different intermediate strategy and I'd rather know now.

**Requirements to propose against:**

| Layer | Must be able to |
|---|---|
| Audio decode | Load arbitrary formats to float samples at a known rate. ffmpeg can do this if nothing else is available. |
| DSP | FFT, mel/log-spaced filterbanks, zero-phase filtering, percentiles over large arrays |
| Music analysis | Beat and downbeat tracking, onset detection, structural segmentation |
| Source separation | Split a mix into drums/bass/other/vocals. Expensive, run once, cached. Check whether the GPU makes this practical or whether CPU separation is tolerable — it's a one-time cost per track, so even 20 minutes is acceptable. |
| Numerics | Vectorized array math over large arrays; ideally a JIT or GPU path for the raymarcher |
| Image I/O | Write 16-bit or float images; read them back for the encode |
| Encoding | ffmpeg, driven by subprocess |

Present a table of choices with reasons and fallbacks, state what changes if the GPU is unusable, and wait for my approval before installing.

> **Checkpoint 0:** environment report and an approved stack.

## Phase 1 — The analysis pipeline

No rendering in this phase at all. The output is a cached feature timeline and a set of static plots I can inspect.

Build `analyze.py`, which takes an audio path and produces a timeline file keyed by a hash of the audio, so it's computed once and reused forever.

**Sample the timeline at `fps × subframes`,** not at `fps`. Phase 6 needs feature values at intermediate times between output frames to do motion blur properly, and interpolating them afterwards is not the same thing.

Extract:

- **Stems**, via source separation. Cache these as audio files — they're the expensive step and you'll want them for debugging.
- **Per-stem RMS envelopes** and per-stem onset envelopes. This replaces the frequency-band proxies a realtime version would be stuck with.
- **Band energies** over 5 log-spaced bands anyway, as a fallback for tracks where separation does poorly.
- **Spectral centroid**, mapped to log-frequency.
- **Spectral flatness**.
- **Beat grid**: beat times, estimated downbeats, and a tempo curve. Full-track dynamic programming, not a running estimate.
- **Structural segments**: a self-similarity matrix over chroma/MFCC, a novelty curve, and boundary times. Label segments coarsely by energy so the mapping can distinguish a verse from a drop.
- **Chroma**, 12 bins.

**All smoothing must be zero-phase.** Filter forward and backward so the envelope peak sits exactly on the transient. Causal smoothing is a realtime compromise and there's no reason to inherit it.

**Normalize globally.** Map each feature's 2nd–98th percentile across the entire track to `[0, 1]`. No rolling windows.

Then produce a diagnostic PNG: waveform on top, every feature stacked beneath it on a shared time axis, with beat and segment boundaries marked as vertical lines. Look at it against a track you know before continuing. If the kick onsets don't land on the kicks, nothing downstream can save it.

> **Checkpoint 1:** a diagnostic plot where the features visibly and correctly track a real song.

## Phase 2 — 4D math + tests

Rotation in plane `(a, b)` by angle θ is the 4×4 identity with four entries replaced:

```
M[a][a] =  cos θ    M[a][b] = -sin θ
M[b][a] =  sin θ    M[b][b] =  cos θ
```

Keep this in a module with no rendering or audio imports. Tests:

- Every rotation matrix satisfies `MᵀM = I` and `det(M) = 1`.
- Composition is associative; compose-then-invert returns to identity.
- A rotation purely in `xy` leaves every point's `w` unchanged; a rotation in `xw` changes it.
- After 10,000 composed random rotations, orthogonality still holds. If this fails, switch from matrix accumulation to geometric-algebra rotors, which renormalize cleanly. **This matters more here than in a realtime version** — a 4-minute render at 60fps with 16 subframes composes about 230,000 rotations, and drift that's invisible in a 30-second demo will visibly deform the object by the end of a track.

> **Checkpoint 2:** tests green, including the drift test at 10⁵ compositions.

## Phase 3 — End-to-end skeleton with correct sync

Get the *whole pipeline* working with a deliberately ugly renderer, because sync bugs are much cheaper to find now than after Phase 6.

Render a wireframe tesseract: 16 vertices at every `(±1, ±1, ±1, ±1)`, 32 edges joining pairs differing in one coordinate. Project 4D→3D with w-perspective, which is structurally identical to ordinary 3D perspective:

```
scale = d_w / (d_w - w)      # d_w ≈ 2.5 for a unit-radius object
(x, y, z) → (x, y, z) * scale
```

Then an ordinary 3D camera to 2D. Draw lines. It can look bad.

**Frame timing, exactly:**

- Output frame `n` represents time `t_n = n / fps`.
- Total frames = `round(duration × fps)`. Compute duration from the decoded sample count divided by sample rate, not from container metadata, which lies.
- Write to `frames/frame_%06d.png`.

**Encoding:** ffmpeg reads the image sequence with `-framerate {fps}`, takes the original audio as a second input, and muxes. Use `-c:a aac -b:a 320k` or copy the source stream. Do **not** re-time or resample the audio.

**Then verify sync empirically.** Generate a test file: a click every second over silence. Render it with a mapping that flashes the frame white on kick onset. Step through the output in a frame-accurate player and confirm the flash lands on the frame containing the click, not one or two frames after. Off-by-one here is the kind of bug that survives to the final render and ruins it.

Default output: 2560×1080 (21:9). Support 3840×1620 and 1920×1080 as flags.

> **Checkpoint 3:** an ugly but correctly synced mp4 of the whole track, with the click test verified.

## Phase 4 — The mapping layer

**Do not map a feature directly to a rotation angle, and do not map overall amplitude to anything important.** Direct mapping is what makes visualizers feel cheap — the object jitters in lockstep with the waveform instead of moving like a physical thing.

Give each w-plane a damped harmonic oscillator that onsets *kick*:

```
ẍ = −k·x − c·ẋ + impulse
ω_plane = ω_base + gain · x
θ_plane += ω_plane · dt
```

Start around `k = 40`, `c = 6`, and tune by feel. Integrate at the subframe rate with a fixed `dt`, in a single pass over the whole timeline **before any frame renders**. The result is an array of rotation state per subframe, cached alongside the features. Frame rendering then becomes a pure function of frame index, which is what makes resumability and frame-parallelism trivial.

Mapping:

- `xw` ← kick stem onsets
- `yw` ← snare stem onsets, or mid-band as fallback
- `zw` ← hi-hat / high-frequency transient content
- `d_w` ← spectral centroid. Brighter timbre pulls the projection point closer, exaggerating perspective. Clamp so it can never approach the object's maximum `w` — that's a division by zero and a visual explosion.
- `xy`/`xz`/`yz` ← slow drift, **attenuated in proportion to total w-plane excitation.** When the fourth dimension is active, quiet the ordinary rotation. If everything moves at once, the 4D motion reads as noise.
- Segment boundaries ← discrete changes: palette shift, camera reposition, a switch of which 4D object is being rendered.

**Use the look-ahead.** Because the beat grid and segment boundaries are known in advance, add an anticipation term: an envelope that ramps up over the 8 bars preceding a high-energy segment boundary and releases at the boundary. Route it to `ω_base` on the w-planes so the object is already accelerating into the drop rather than responding after it. This is the single clearest thing offline rendering can do that realtime cannot, and it reads immediately as intentional rather than reactive.

### The isoclinic moment

A general 4D rotation has two independent invariant planes with angles θ₁ and θ₂. When `|θ₁| = |θ₂|` the rotation becomes **isoclinic**: every point moves through the same angle and the object glides along Hopf fibers with a uniformity that has no 3D counterpart.

Offline, you don't have to wait for this to happen by chance — scan the precomputed rotation timeline, find every window where `|ω_xw|` and `|ω_zw|` fall within 3% for over 200ms, and log the timestamps. Mark them visually with a subtle shift in the color ramp, not a flash. If they never occur naturally on a given track, add a weak coupling that pulls the two rates toward each other when they're already close, so the state becomes reachable without being forced.

> **Checkpoint 4:** the cached rotation timeline plotted against the waveform, with isoclinic windows and anticipation ramps marked.

## Phase 5 — Preview and iteration tooling

Given multi-hour renders, this phase pays for itself immediately. Build before Phase 6, not after.

- `--preview`: quarter resolution, every 4th frame, motion blur off, cheap shading. Should turn a full track around in a few minutes. Encode at `fps/4` so it plays at the right speed.
- `--range START END`: render only a time window. Most iteration should happen on one 10-second section.
- **Contact sheet**: render 24 frames spread evenly across the track into a single grid image. Fastest way to see whether the visual has variety or whether the whole track looks the same.
- **Parameter sweep**: render the same short range N times with one parameter varied, tiled side by side into one video. This is how the oscillator constants actually get tuned.
- **Config in a file, not in code.** Every tunable — oscillator constants, gains, palette, camera path, `d_w` range, subframe count, samples per pixel — lives in a config file that's read at startup and **copied into the output directory alongside the render**. Six hours in, you will want to know exactly what produced a given file.

> **Checkpoint 5:** a preview of a full track in under five minutes, and a working parameter sweep.

## Phase 6 — The real renderer

Replace the wireframe with something worth waiting for. The approach: **raymarch a 3D slice of a rotated 4D signed distance field.**

For each output frame:

1. Take the 4D rotation matrix `R` for this moment from the cached timeline.
2. For each camera ray, march a point `p3`. Lift it to 4D as `p4 = R · (p3.x, p3.y, p3.z, w_slice)`, where `w_slice` comes from the audio.
3. Evaluate the 4D distance function `f(p4)`. That value is the distance in the sliced 3D field — march on it as normal.
4. Compute normals by central differences in 3D on the sliced field, not in 4D.

This gives a genuinely 4D object rendered as a solid, lit, shaded surface, and as `R` and `w_slice` change, the surface **changes topology** — handles appear from nothing, components merge, holes close. That's the thing that no amount of wireframe rotation conveys.

Distance functions worth implementing, in rough order of interest:

- **Duocylinder**: built from `√(x²+y²)` and `√(z²+w²)`. Intrinsically 4D, no 3D analogue, and its slices are strange in a way a hypersphere's aren't.
- **Clifford torus** on the 3-sphere, which puts you directly in Hopf fibration territory.
- **4D gyroid**, an isosurface of a trigonometric field in four variables. Slices are richly connected and change genus constantly.
- **Tesseract** as an SDF, mostly as a legibility anchor since it's the shape people recognize.
- **4D metaballs**, with centers driven by chroma.

**Motion blur via temporal supersampling.** For output frame `n`, render `S` subframes at times `t_n + (s + 0.5)/(S · fps)` for `s` in `0..S-1`, using the rotation state cached at each subframe, and accumulate **in linear light** before tonemapping. `S = 16` as a starting point, higher if fast w-rotation still strobes. Do not fake this with a post-process directional blur — the whole point is that the smeared arcs follow the actual 4D motion, which a screen-space blur cannot know about.

**Legibility.** The eye cannot distinguish correct 4D rotation from arbitrary morphing — both look like wobbling. Teach it:

1. **Give `w` its own channel.** Tint the surface by the `w`-coordinate of the point on the *unrotated* object, carried through the transform. `w` should be visible as data, not inferable only from silhouette changes.
2. **Persistent identity.** Give the object a fixed 4D texture or cell tint so a viewer can track one region and watch it pass through another.
3. **A 3D control object.** A simple form nearby rotating only in `xy`, giving a baseline for what ordinary rotation looks like. Makes the 4D object's behavior contrastive rather than absolute.
4. **A `w`-extent readout.** A thin bar showing the current slice depth against the object's `w` extent. Small, in a corner, low contrast.

Render to 16-bit or float. Tonemap and grade in Phase 8, not here — baking a look into the frames means re-rendering to change it.

> **Checkpoint 6:** a 10-second range rendered at full quality that I want to watch twice.

## Phase 7 — Render management

Make a multi-day run survivable.

- **Resume**: on startup, scan the output directory and skip any frame already written. Write to a temp filename and rename atomically, so an interrupted write never leaves a half-frame that gets skipped.
- **Determinism**: seed all randomness from the frame index and subframe index. Never use a global RNG whose state depends on how many frames were rendered before it — that breaks resume reproducibility silently, and the seam is visible.
- **Frame parallelism**: distribute frames across processes. Because frame rendering is a pure function of index, this needs no coordination beyond a work queue. Leave a core free.
- **Progress and ETA**: frames done, rate, projected finish, disk used and remaining. Log to a file, not just stdout.
- **Checkpoint the config hash.** If the config changed since the existing frames were rendered, refuse to resume and say why rather than producing a video with a seam in it.

> **Checkpoint 7:** kill a render at 30%, restart it, and confirm the result is bit-identical to an uninterrupted run of the same range.

## Phase 8 — Grade and final encode

Tonemap from linear to display, apply the grade, encode.

- Keep the frames as rendered; grading reads them and writes the final video. A look change should cost minutes, not days.
- `libx264 -crf 16 -preset slower` for a shareable master, or `-crf 12` if it's an intermediate. At high bitrate the smooth gradients on raymarched surfaces will band — add a very small amount of dithered noise before encoding if you see it.
- `-pix_fmt yuv420p` for compatibility.
- Mux the original audio without re-encoding where possible.
- Write a sidecar text file with the config, the git commit, the render duration, and the isoclinic timestamps.

## Anti-patterns

- Amplitude → rotation angle. The laziest mapping and it looks it.
- Animating only `xy`/`xz`/`yz` and calling it 4D.
- Causal smoothing or rolling-window normalization. Both are realtime compromises with no place here.
- Re-running analysis on every invocation instead of caching it.
- Rendering straight to mp4 from the frame loop. Kills resume, kills re-grading, kills frame parallelism.
- Post-process directional blur standing in for temporal supersampling.
- Any use of a global RNG.
- Baking the grade into the rendered frames.
- Choosing a cheaper algorithm to make frames render faster. There is no frame budget. If it looks better slower, do it slower.
- Iterating at full resolution. Phase 5 exists precisely so this never happens.

## Acceptance tests

- **Sync**: click-track test flash lands on the correct frame.
- **Determinism**: render frames 1000–1010 twice, byte-identical output.
- **Resume**: interrupted run matches uninterrupted run exactly.
- **Silence** → object nearly still, only drift.
- **Isolated kick loop** → clear `xw` response with visible ring-out, near-zero `zw` response. **Isolated hi-hat loop** → the inverse.
- **Sine sweep 100Hz → 10kHz** → `d_w` moves monotonically.
- Math tests pass including drift at 10⁵ compositions.
- Total frame count in the mp4 equals `round(duration × fps)`, and audio and video durations match within one frame.

## How to work

Commit at each checkpoint. Ask before adding dependencies beyond what we agreed in Phase 0. If the features look wrong at Phase 1 or sync is off at Phase 3, stop and fix it there — everything downstream inherits those bugs, and finding them after a two-day render is a genuinely bad afternoon.
