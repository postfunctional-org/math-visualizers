# explainer

Builds a narrated video explaining what a Wolfram automaton is, how the FFT link
works, and ending on the music video itself. Output is
`wolfram_explained.mp4`, 140 seconds, 1080p60.

```bash
export ELEVENLABS_API_KEY=...
uv run python narration.py     # one mp3 per section, plus its word timings
uv run python build.py         # render scenes, cut the finale, mux
```

Run `narration.py` first. It caches, so later builds don't regenerate speech
you haven't changed, and `build.py` reads the lengths and timings it wrote.

`build.py` also wants the song and the rendered music video in `../wolfram/`:
`Bells in the Void.mp3` and `Bells in the Void - wolfram.mp4`. Neither is in
the repo. Re-render the second with `wolfram_vis.py` if you don't have it.

While you're iterating, rebuild only what you need:

```bash
uv run python build.py --mux-only            # re-mux without re-rendering
uv run python build.py --scenes 02_rule      # rebuild one scene
uv run python narration.py --cues-only       # re-derive timings, no API calls
```

## Changing the voice

`MATHVIZ_VOICE` takes an ElevenLabs voice ID. The default is Mid-Narrative,
which is a voice built in this workspace rather than a stock one, so it will
not resolve from someone else's account. `narration.py` names two stock voices
that suit the same script if you need one.

Delivery is shaped by `SETTINGS` in that file rather than by a prose
instruction, because this API has nowhere to put one, and where a line needs
room before a reveal the pause goes in the script text as a
`<break time="0.4s" />` tag.

Changing voice means regenerating everything: `narration.py --force`, then a
full `build.py`. Section lengths move, so scenes are re-rendered to fit.

## How it fits together

Narration is generated first and the animation is built to it. Each section
gets its own mp3, and each scene is rendered to exactly that length plus a
pause, so nothing drifts and no scene has to be padded or cut.

Three scenes also have to change what they're showing partway through, on a
particular clause. Those moments are read out of the word timings the TTS
returns alongside the audio: `narration.py` looks up the phrase each cue has to
land on, writes the times to `audio/cues.json`, and `build.py` passes them in.
Edit a line of narration and both the scene's length and its internal timing
follow.

The ending gives the music 30 seconds: one continuous mandala clip running
through the end of the song, then a fade to black and a silent end card.

The finale is decoupled from the background bed. The bed sits at 0.09 and is
barely audible, so it's crossfaded out over 1.2 seconds and the finale is
brought in from its own point in the song. Footage and finale audio are cut
from the same offset so they stay in sync with each other, and only the
inaudible bed is discontinuous. This is what stops the length of the ending
being chained to the length of the explanation.

## Making one of these for another project

`prompt.txt` is a fill-in-the-blanks brief for building an explainer like this
one somewhere else. It carries the recipe and, more usefully, the mistakes, so
they don't have to be rediscovered.

## If you edit the scenes

**Six bands, not seven or eight.** A rule has eight bits but the visualizer
doesn't drive all of them. Bit 0 keeps empty space empty and bit 7 stops solid
blocks growing, so both are pinned and six bits are free.
`wolfram_vis.py` sets `N_BANDS = 6` and maps band `j` to bit `j+1`. Anything the
explainer displays has to respect that. An earlier version used seven, copied
from `wolfram3d`'s convention, and displayed rules the real visualizer can never
produce: RULE 240 and RULE 198 both appeared and both have bit 7 set. The emitted
rule set is now checked against the constraint rather than eyeballed.

**Cue times belong in `narration.py`, not in the scene.** They used to be
constants like `P1, P2 = 6.4, 11.6` sitting in `scenes.py`, tuned by eye. That
is wrong the moment the voice or the script changes, and two of them were a
clause out to begin with: the link scene asked "are you loud?" while the
narration was still explaining which bits are pinned. Name the words instead
and the answer comes from the alignment. A phrase that isn't found exactly once
is an error, not a fallback.

**Rule 110 doesn't work for the radial scene.** It propagates leftward, so seeded
at cell 0 against the reflecting boundary it never spreads and the mandala
collapses to its axes. Rule 22 spreads and sits near 35% density, which shows
structure. Check a rule by measuring reach and fill rather than by looking at it.

**`amix` needs `duration=longest`.** With `duration=first` the mix ends when the
first input does. The hook narration is delayed to 5.25 seconds and is 7.3 seconds
long, which truncated the whole audio track to 12.6 seconds. This is invisible in
a contact sheet and only shows up if you measure the audio.

**Compositing has to blend with the canvas, not the background.** Fading a source
toward BG and pasting it erases whatever was underneath. That stays invisible
until two layers overlap, at which point a full-frame mandala at 10% opacity
wipes out the strip it was supposed to be dissolving from.
