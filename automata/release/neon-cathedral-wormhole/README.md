# neon-cathedral-wormhole

The upload package for `Neon Cathedral - wolfram tunnel.mp4` (2:17, 1080p60).

| file | field |
| --- | --- |
| `title.txt` | Title |
| `description.txt` | Description |
| `tags.txt` | Tags |
| `thumbnail.png` | Thumbnail; 1280x720, 1648 KB, under the 2 MB limit |

## Title

> **Neon Cathedral // Flying Through the Automaton**

Alternates:

* Inside a Cellular Automaton, at 144 BPM
* Neon Cathedral // The Corridor Version
* Eight Seconds of History, Rushing Past You

## Reproducing it

```bash
cd ../../wolfram
uv run wolfram_vis.py "Neon Cathedral.mp3" --tunnel \
  -o "Neon Cathedral - wolfram tunnel.mp4"
```

`--tunnel` is the only change from the mandala cut. Everything else is default:
8 seconds of history in the corridor, 256 cells across an octant of the wall,
perspective curve 1.8. The rng is seeded, so this reproduces exactly.

## The moment the description points at

1:38 to 1:43, where the readout runs 10, 102, 114, 26 and the corridor walls go
from packed magenta to dark blue chevrons to thin teal ribs on black. Read off
frames at 98, 100, 101.5, 103 and 105 seconds.

The description used to open by comparing this to the mandala cut of the same
track, and spent its first two lines, the only ones a viewer sees before
tapping "more", on that comparison. Someone arriving here cold has not seen the
other video and does not know what "the flat version" means. It now describes
the corridor on its own terms.

The comparison is still true and still worth knowing when scheduling the two:
frames pulled from both files at 98, 100, 101.5 and 103 seconds read the same
four rules, the two renders share 40 of the 41 rules the flat cut produces, and
the vertical shorts cut from the same passage of each print the same 19 rules
in the same order. That belongs here, not in a description.

## It is a 1.6 GB file

About 100 Mbps, against roughly 5.5 for the mandala cut of the same track at
the same CRF. That is not a broken render. It decodes clean end to end, and
the corridor simply fills every pixel with structure where the mandala leaves
black margins, so there is far more for x264 to keep.

YouTube re-encodes anything it is given, so uploading the high bitrate master
is the right move. If it needs to be smaller for some other destination,
transcode it rather than re-rendering at a higher CRF, so the master stays.

## Thumbnail

Frame at 68.26 s, chosen over 84.70 because it reads as a corridor at 168
across rather than as more nested squares. The flat cut of the same track is
also nested squares, and two thumbnails for one song have to be told apart in
a feed.
