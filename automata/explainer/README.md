# explainer

A ~2 minute narrated video explaining what a Wolfram automaton is, how the FFT
link works, and ending on the music video itself.

```
uv run python narration.py     # Cedar TTS, one mp3 per section (cached)
uv run python build.py         # render scenes, cut the finale, mux
uv run python build.py --mux-only            # re-mux without re-rendering
uv run python build.py --scenes 02_rule      # rebuild one scene
```

Output: `wolfram_explained.mp4`, 132.2 s, 1080p60.

The ending gives the music 30 s: one continuous mandala clip, running through
the song's last drop, then a fade to black with the music fading under the end
card. Cutting to the tunnel variant on the 112.78 s drop was tried and dropped —
between two visuals this busy the switch reads as harsh rather than as variety.

`prompt.txt` is a fill-in-the-blanks brief for making one of these for a
different project. It carries the recipe and, more usefully, the mistakes —
so they don't get rediscovered.

## How it fits together

**Narration is generated first, and the animation is built to it.** Each
section gets its own mp3 and each scene is rendered to exactly that length plus
a pause, so nothing drifts and no scene has to be padded or cut.

**The finale is decoupled from the bed.** It used to be cut at whatever song
position the bed had reached, which kept one continuous track but chained the
length of the music to the length of the explanation — every second added to
the narration came straight out of the ending. Since the bed sits at 0.09 and
is barely audible, it is now crossfaded out over 1.2 s and the finale brought
in from its own point in the song. Footage and finale audio are cut from the
same offset so they stay in sync with each other; only the inaudible bed is
discontinuous.

## Six bands, not seven or eight

A rule has eight bits, but the visualizer does not drive all eight. Two are
pinned: bit 0 (`000 -> 0`) keeps vacuum empty, or the whole plane strobes, and
bit 7 (`111 -> 0`) stops solid blocks growing, which is what separates the
interesting rules from the ones that flood the frame. That leaves six free
bits, and `wolfram_vis.py` uses `N_BANDS = 6`.

The explainer originally said *seven*, copied from `wolfram3d`'s convention
(seven bands driving birth counts 2..8) rather than the 1D visualizer it
actually ends on. It also shifted into bit 7, so it displayed rules the real
visualizer can never produce — RULE 240 and RULE 198 both appeared, and both
have bit 7 set. `band j -> bit j+1` now matches `wolfram_vis.py` exactly, and
the emitted rule set is checked against that constraint rather than eyeballed.

## Things that bit, and are worth not repeating

- **`amix=duration=first` truncated the audio to 12.7 s.** The first input is
  the hook narration, delayed to 5.25 s and 7.4 s long, so the whole mix ended
  when it did. It needs `duration=longest`. This is invisible in a contact
  sheet and only shows up if you measure the audio.
- **Compositing has to blend with the canvas, not the background.** An early
  `paste_array` faded the *source* toward BG, which silently erased whatever
  was underneath. Fine until two layers overlapped — then the full-frame
  mandala at 10% opacity wiped out the strip it was supposed to be dissolving
  from.
- **Rule 110 cannot be used for the radial scene.** It propagates leftward, so
  seeded at cell 0 against the reflecting boundary it never spreads and the
  mandala collapses to its axes. Rule 22 spreads and sits near 35% density,
  which shows structure. Rules were checked by measuring reach and fill rather
  than by eye.
