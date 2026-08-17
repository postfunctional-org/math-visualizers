# automata_visualizer

Music visualizers built on cellular automata, where the **rule the automaton is
running is derived from the spectrum**. Four experiments, each a self-contained
`uv` project, in the order they were built.

| | what it is | |
|---|---|---|
| [`wolfram/`](wolfram) | 1D elementary automaton, radiating as an 8-fold mandala or a perspective flythrough | CPU, ~25 fps at 1080p |
| [`wolfram3d/`](wolfram3d) | 2D Life-like automaton, history stacked into nested cubic shells | GPU raymarch, ~18 fps |
| [`wolframvox/`](wolframvox) | a genuinely 3D automaton — 26 neighbours, stepping in place | GPU compute + DDA, ~3 fps |
| [`cyclic3d/`](cyclic3d) | 3D excitable medium — scroll waves instead of blobs | GPU compute + DDA |

Each directory has its own README with the design and the mistakes worth
knowing about. `wolfram/flashcheck.py` screens any rendered file for
photosensitive-flash risk and is shared across all of them.

## The thread running through them

**The rule is the spectrum.** In 1D, seven FFT bands each own one bit of the
8-bit Wolfram rule number. In 2D they drive the birth counts of a Life-like
`B/S` rule. In 3D they set the bounds of a range rule. Bands are always graded
against the frame's own mean rather than absolute level — absolute band energy
is dominated by loudness, so every bit would flip together and the rule would
just track the volume envelope.

**Most rules are not worth watching, and the fix does not generalise.** In 1D,
pinning two bits (`000→0` so vacuum stays empty, `111→0` so solid blocks do not
grow) leaves a 64-rule family that is almost entirely interesting, and the audio
can pick freely within it. No such family exists in 2D or 3D, so those projects
regulate instead — see `wolfram3d`'s effective-lambda note, which is the most
transferable idea here.

**Geometry that matches the automaton's light cone.** The 1D mandala maps
generation age to a square ring `max(|dy|,|dx|)`; `wolfram3d` maps it to a cubic
shell `max(|x|,|y|,|z|)`. A Moore neighbourhood spreads exactly one cell per
generation in the Chebyshev metric and those rings and shells grow one cell per
frame, so the pattern fills the frame by construction rather than by tuning.

**Every claim in these READMEs was measured**, usually after being wrong first.
The commit messages carry the failures, which are generally more useful than the
final settings.
