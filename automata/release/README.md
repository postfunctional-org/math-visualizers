# release

Upload packages, one folder per video. Each field is its own file so nothing
has to be retyped into a box, and the mp4 sits with its fields so a folder is
the whole upload.

Every long video has a short cut from the same material, so they post as pairs.

`description.txt` and `tags.txt` are not hard wrapped. They get pasted into a
box that wraps on its own, so a break at column 80 lands in the middle of a
sentence and stays there. One line per paragraph, one line for the whole tag
list, and a line of its own only where the destination needs one: each chapter,
the separator, the link, the hashtags. The README files in here are ordinary
prose and stay wrapped like the rest of the repo.

| folder | video | length |
| --- | --- | --- |
| [`wolfram-explainer/`](wolfram-explainer) | the narrated explainer, built by `../explainer` | 2:19, 1080p60 |
| [`wolfram-explainer-short/`](wolfram-explainer-short) | its link scene, letterboxed | 0:18, 1080x1920 |
| [`bells-in-the-void/`](bells-in-the-void) | the mandala render the explainer ends on | 2:16, 1080p60 |
| [`bells-in-the-void-short/`](bells-in-the-void-short) | one cell growing to a full frame | 0:18, 1080x1920 |
| [`neon-cathedral/`](neon-cathedral) | the same visualizer, second track | 2:17, 1080p60 |
| [`neon-cathedral-short/`](neon-cathedral-short) | its brightest 18 seconds | 0:18, 1080x1920 |
| [`neon-cathedral-wormhole/`](neon-cathedral-wormhole) | the same track as a corridor, `--tunnel` | 2:17, 1080p60 |
| [`neon-cathedral-wormhole-short/`](neon-cathedral-wormhole-short) | the corridor, vertical | 0:18, 1080x1920 |

The mp4s are gitignored. The three long visualizer files are symlinks into
`../explainer` and `../wolfram` so they follow a rebuild; the shorts are real
files because each is its own render. This folder is a staging area, not a
commit.

## Two ways a short gets made

Three of the four re-render natively at 1080x1920. The mandala and the corridor
are procedural, so a tall frame costs nothing and fills properly: the rings run
out to a Chebyshev radius of 959 either way, so 1080x1920 gets the same 480
cells per generation that 1920x1080 does. Cropping 9:16 out of the wide file
would keep a third of the width and then upscale it, losing the composition and
the sharpness together.

The explainer short cannot do that. Its layout is horizontal by design, six
bars in a row with a label at each end, so it is letterboxed instead, with the
margins cropped first so the type survives the scale. See its README.

## Rebuilding

```bash
cd ../explainer && uv run python narration.py && uv run python build.py
cd ../wolfram   && uv run wolfram_vis.py "Neon Cathedral.mp3" --tunnel \
                     -o "Neon Cathedral - wolfram tunnel.mp4"
python3 thumbnail.py --check     # all eight, each from a real frame
```

Each package README carries the exact command for its own video. The rng is
seeded, so a re-render reproduces the same file.

## Thumbnails

`thumbnail.py` builds all eight from a named frame of the file each one
advertises. Nothing is generated: for work that is itself the picture, a made
up image promises something the video does not deliver.

`--check` also writes each one at 168 across, which is the size a phone shows
in a feed and the only size worth judging them at. It has caught three things
so far. A thirty character second line at 44px was unreadable. The frame first
picked for the explainer was mostly black. And the wormhole's first frame read
as more nested squares, indistinguishable from the flat cut of the same track,
so it moved to one with visible perspective.

## Verified

Every file decodes clean end to end (`ffmpeg -v error -i FILE -f null -`),
video and audio stream lengths were checked separately, and all eight pass
`../wolfram/flashcheck.py` against a limit of 3 flashes in any one second.

| video | worst second |
| --- | --- |
| explainer | 1 |
| explainer short | 0 |
| Bells in the Void | 0 |
| Bells short | 0 |
| Neon Cathedral | 0 |
| Neon short | 0 |
| Neon wormhole | 1 |
| Neon wormhole short | 0 |

The wormhole file is 1.6 GB, about 100 Mbps against roughly 5.5 for the mandala
cut of the same track at the same CRF. It is not a broken render; the corridor
fills every pixel where the mandala leaves black margins. Its README has the
detail.
