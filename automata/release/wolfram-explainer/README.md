# wolfram-explainer

The upload package for `../../explainer/wolfram_explained.mp4` (2:19, 1080p60).
Each file goes straight into the matching field.

| file | field |
| --- | --- |
| `title.txt` | Title |
| `description.txt` | Description; chapters are in it, and the first is 0:00 so YouTube builds the bar |
| `tags.txt` | Tags |
| `thumbnail.png` | Thumbnail; 1280x720, 1107 KB, under the 2 MB limit |

## Title

> **One Line of Cells Made This Entire Music Video**

46 characters, so nothing truncates on a phone. The claim is specific and the
video answers it, which is the whole job of a title.

Alternates, if the first underperforms:

* The Music Picks the Rule, Not the Colors
* Six Frequency Bands Decide What This Automaton Does
* This Whole Video Is One Row of Cells
* I Let a Song Choose the Laws of Physics

## The chapters rot

They are computed from the narration, which is generated. Change a line of
script and every boundary after it moves. `../../explainer/build.py` prints
the timeline on every run:

```
timeline 139.65s | finale at 106.05 (30.0s of music, song 99.2-129.2) | end card 136.05
```

Those scene starts are the chapter marks. Recompute them whenever the cut
changes, because nothing will tell you they are wrong.

## The moment the description points at

1:23, the one frame that contains the whole claim: six bars, six digits, an
eight bit number with its two ends dimmed, and the rule that falls out of it.

The description used to name the rule as well, and said 100. It is 100 at
83.5 s and 6 at 83.0, because the link scene recomputes the rule from the bars
every frame with none of the hold the real visualizer applies. Naming a rule
number at a named second was checkable and wrong. The claim now names what is
on screen for the whole section instead, which is the dimmed ends and where
the number comes from.

If you point at a timestamp, someone will check it. Pull the frame first.

## Thumbnail

Frame at 133.0 s, which is inside the finale, so it is the actual visualizer
rather than an explainer diagram. The type carries the promise the picture
cannot: **THE MUSIC** over **PICKS THE RULE**.

The first attempt used the frame at 127.0 s. At full size it looked better.
At 168 across it was a thin bright cross on a mostly black field and read as
nothing at all. Judge these at 168, never at 1280.
