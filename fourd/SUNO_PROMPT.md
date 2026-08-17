# Suno prompt — psychedelic EDM, shaped for this visualizer

Choices below are driven by what was actually measured on "Glassy Bell", not by
taste alone. See NOTES.md for the measurements.

## Style box

```
Psychedelic progressive trance, 126 BPM. Rolling offbeat 16th acid bass, punchy
four-on-the-floor kick with a tight click, crisp clap on 2 and 4, shimmering
16th hi-hats that open and close. Long resonant filter sweeps, detuned supersaw
pads, tape-delay ping-pong stabs, hypnotic arpeggio. Analog warmth. Instrumental,
no vocals.
```

## Lyrics / structure box

```
[Intro: filtered pad and sub bass only, no drums, 16 bars]
[Beat enters: kick and closed hats only, no clap]
[Build: filter sweep opens, snare roll rising over 8 bars]
[Drop: full kick, clap on 2 and 4, rolling acid bass, hats wide open]
[Percussion break: hi-hats and shakers only, no kick, no bass]
[Verse: kick and muted 16th bass, clap drops out]
[Build two: long resonant sweep, rising noise, 8 bars]
[Second drop: everything, acid lead doubled an octave up]
[Breakdown: sub bass and long reverb tails only, almost silent]
[Final drop: full arrangement, hats wide open, filter fully open]
[Outro: filter closes, kick drops out, pad fades to nothing]
```

## Why these specific choices

**126 BPM.** The w-plane oscillators ring at 1.01 Hz with a decay constant of
0.33 s. At 126 BPM beats are 0.476 s apart, so a kick's ring-out is visibly
complete before the next kick re-excites it. Above ~140 BPM the oscillator gets
hit again mid-ring and the motion turns into a buzz instead of a series of
struck impulses.

**Kick on every beat, clap on 2 and 4, hats on 16ths.** This is the single most
important line in the prompt. The three w-planes are driven by kick, snare and
hat, and they only read as *independent* rotations if those three play
*different rhythms*. On "Glassy Bell" this exact arrangement gave a kick driver
correlating +0.863 with its own band and a clean 0.34/1.00/0.43/0.98 backbeat
for the snare. A track where kick and snare always land together collapses xw
and yw into one pulse, and the fourth dimension stops reading.

**"No drums" intro and an "almost silent" breakdown.** Verified behaviour: with
no drum onsets the object settles to pure drift. Those sections are the contrast
that makes the drops land.

**"Kick and closed hats only, no clap"** and **"hi-hats only, no kick"**. These
solo individual w-planes — yw goes quiet while xw and zw keep turning, then xw
goes quiet while zw carries it alone. Nothing else in the arrangement shows the
planes are genuinely separate quite as plainly.

**Long resonant filter sweeps.** Spectral centroid drives `d_w`, the projection
distance, so a sweep makes the object inflate and contract in a way that has no
3D analogue. The sine-sweep acceptance test confirms `d_w` tracks centroid
monotonically. Static timbre means a static `d_w`.

**Two explicit builds.** The anticipation ramp only fires into segments the
analysis labels "high" energy, ramping over the preceding 8 bars. Clear builds
into clear drops are what make that visible.

**Eleven sections.** Structural boundaries drive object switches, palette shifts
and camera repositions. "Glassy Bell" segmented into 11 and that gave the
3-minute render its variety.

## Before rendering

```
./analyze.py "new.mp3" --zoom 40 52
```

~90 s. Check the diagnostic plot: the kick onsets must land on the kicks, and
the kick/snare/hat rows must look like three *different* rhythms. If they look
alike, the track will not carry the 4D read no matter how good the render is.
