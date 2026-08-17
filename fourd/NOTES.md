# Build notes

## Phase 1 — analysis

Findings that shaped the code, kept because they are not recoverable from
reading it:

- **Butterworth `filtfilt` is wrong for envelope following.** It overshoots on
  impulsive input, and an envelope follower's input is nothing but impulses:
  measured 4.9 spurious peaks per snare hit, 3.0 per kick. Replaced with a
  symmetric gaussian FIR (exactly zero phase, cannot ring). Now 1.01 and 1.21.

- **Envelope bandwidth must be capped at band_lo/3.** Rectifying a 30 Hz band
  produces ripple from 60 Hz up, and a 28 Hz smoother leaves ~20% of it
  through, which reads as extra onsets.

- **Band-splitting the drums stem does not give independent drivers.** A kick's
  attack is broadband; 78% of "snare" onsets were kicks bleeding into
  180-900 Hz. Driving xw and yw from those would collapse the two planes into
  one pulse.

- **Correlation is the wrong metric for driver independence.** A backbeat snare
  is a *subset* of a four-on-the-floor kick's beats, so even perfect drivers
  give corr = sqrt(172/344) ~ 0.71. Chasing corr -> 0 with exclusive argmax
  assignment did decorrelate, by handing half the kicks to the snare - i.e. by
  falsifying the music. The real criterion is the brief's own: an isolated kick
  loop must drive yw/zw to nothing.

- **Leakage must be measured in absolute units.** Normalizing each band by its
  own percentile first destroys the needed information: a band containing only
  leakage has its percentile set *by* that leakage, so every measured
  coefficient came out at 1.0.

- **Measure energy rise from the raw band signals.** The envelope's derivative
  is not comparable across bands (a sharp click is steep everywhere), and the
  smoothed envelopes are not either, because each band's follower runs at a
  different cutoff — inside a 25 ms window the kick had barely risen while the
  snare and hat had fully risen, so the kick was under-measured and the
  subtraction inverted its dynamics.

- **The leakage bound is a hypothesis test, not a clamp.** Genuine bleed
  measures 0.03-0.30; genuine co-occurrence measures 0.64-1.0. Above the bound
  the leakage model does not apply, so nothing is subtracted. Clamping instead
  still tore 0.35 of the snare out of the kick on the loudest beats.

- **Beware verification windows that start at the beat.** Beat times are
  quantized to the STFT hop and hits are not exactly on the grid, so a forward
  window silently drops anything landing early. This made a correct kick driver
  look anti-correlated with its own band for several iterations.

Validated against the track's own metadata: the kick driver is empty until
16.7 s, matching "[Intro: filtered bass only, no drums]", and the low-energy
segment at 104-122 s matches "[Breakdown]".

## Phases 2-8

- **Matrix drift is a non-issue in float64.** After 100,000 composed random
  rotations the orthogonality error is 1.8e-14, so geometric-algebra rotors are
  not needed. The renderer sidesteps the question entirely by accumulating
  *scalar angles* and rebuilding R from them each subframe, which makes drift
  structurally impossible rather than merely small.

- **The onset peak is one sigma early.** Zero-phase smoothing puts the
  *envelope* peak exactly on the transient, but the derivative used to detect
  events peaks about one sigma before it, because a symmetric smoother spreads
  energy backwards in time. At 13 ms on the kick band that is a whole frame at
  60 fps, and the click test showed it as every flash landing one frame early.
  Fixed by snapping each impulse to its own band's envelope peak.

- **Snapping to the *summed* envelope was much worse.** It is dominated by the
  loudest band, so every band's events collapsed onto the kick's peaks and
  per-band identity was destroyed. The correction has to be per-band.

- **`find_peaks` cannot report a peak at index 0.** A transient on the first
  sample is invisible to it. Pad both ends before searching.

- **The drive constant needs calibrating, not guessing.** Uncalibrated, a unit
  onset moved the oscillator by 0.07, so `omega_gain * x` contributed 0.13 rad/s
  against an anticipation term of 0.85 and all three w-planes just tracked the
  anticipation ramp in unison. Now `drive_gain` means peak displacement per unit
  onset, derived from the driver's measured impulse area.

- **Do not fall back to band proxies per-plane on emptiness.** On an isolated
  kick loop the snare and hat drivers are empty *because there is no snare and
  no hi-hat*; substituting mid/high band proxies handed the kick's own broadband
  click straight back to yw and zw. Fall back only on a global failure.

- **Per-band peak normalization amplifies nothing into something.** A band
  holding two negligible residual events got scaled to full amplitude like any
  other. Gate out bands carrying under 3% of the loudest band's energy.

- **`powf` with a float exponent on a negative base is NaN in CUDA.** A
  central-difference normal is only unit length to within rounding, so
  `1 - dot(n, -dir)` can go slightly negative; that produced a few dead pixels
  at the exact centre of the object.

- **d_w must clear the *object's* w extent.** Clamping against a nominal unit
  radius was wrong for the tesseract, whose vertices are at (+-1,+-1,+-1,+-1)
  and whose |w| reaches 2 after rotation. `d_w - w` went negative, the
  projection flipped, and coordinates overflowed the line rasteriser - it killed
  a full-track render at frame 9401.

- **This opencv build has `OpenEXR: NO`.** Frames are kept scene-linear in
  16-bit PNG through an explicit invertible transfer curve with 8 stops of
  highlight headroom (round-trip error < 1e-4). No tonemap is ever baked in.

- **The reference object must live in camera space.** Anchored to the world it
  swung with the per-segment camera orbit and by the last minute filled a third
  of the frame - the opposite of a quiet baseline. The orbit is now a bounded
  oscillation rather than an accumulating step, too.

- **The grade was blowing out the one channel that carries data.** At exposure
  1.35 the object sat at 0.78 mean with colour spread collapsing to 0.18, which
  washes out the w-tint. 0.58 keeps the blue-to-gold gradient legible.
