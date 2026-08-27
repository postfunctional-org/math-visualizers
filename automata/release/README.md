# release

Upload packages, one folder per video. Each field is its own file so nothing
has to be retyped into a box, and the mp4 sits with its fields so a folder is
the whole upload.

| folder | video | length |
| --- | --- | --- |
| [`wolfram-explainer/`](wolfram-explainer) | the narrated explainer, built by `../explainer` | 2:19, 1080p60 |
| [`bells-in-the-void/`](bells-in-the-void) | the mandala render the explainer ends on | 2:16, 1080p60 |
| [`neon-cathedral/`](neon-cathedral) | the same visualizer, second track | 2:17, 1080p60 |
| [`wolfram-short/`](wolfram-short) | a vertical cut, one cell growing to a full frame | 0:18, 1080x1920 |

The mp4s are gitignored. Three of them are symlinks into `../explainer` and
`../wolfram`, so they follow a rebuild; the short is a real file because it is
its own render. This folder is a staging area, not a commit.

## Rebuilding

```bash
cd ../explainer && uv run python narration.py && uv run python build.py
cd ../wolfram   && uv run wolfram_vis.py "Bells in the Void.mp3" \
                     -o "Bells in the Void - wolfram.mp4"
python3 thumbnail.py --check     # every thumbnail, from a real frame
```

The short is the one cut that is not just a copy of something else:

```bash
cd ../wolfram
uv run wolfram_vis.py "Bells in the Void.mp3" \
  --width 1080 --height 1920 --start 110 --duration 18 \
  --no-title --no-hud --outro 0 -o ../release/wolfram-short/one-cell.mp4
```

## Thumbnails

`thumbnail.py` builds all four from a named frame of the file each one
advertises. Nothing is generated: for work that is itself the picture, a made
up image promises something the video does not deliver.

`--check` also writes each one at 168 across, which is the size a phone shows
in a feed and the only size worth judging them at. The first pass failed there.
A thirty character second line set at 44px was unreadable, and the frame chosen
for the explainer was mostly black. Both were fixed by looking at the small
version, not the large one.

## Verified

Every file decodes clean end to end (`ffmpeg -v error -i FILE -f null -`),
video and audio stream lengths were checked separately, and all four pass
`../wolfram/flashcheck.py`.

| video | flashes, worst second | limit |
| --- | --- | --- |
| explainer | 1 | 3 |
| Bells in the Void | 0 | 3 |
| Neon Cathedral | 0 | 3 |
| short | 0 | 3 |
