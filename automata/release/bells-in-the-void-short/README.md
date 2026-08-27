# bells-in-the-void-short

The upload package for `one-cell.mp4` (0:18, 1080x1920, 60fps), cut from the track in
`../bells-in-the-void`.

| file | field |
| --- | --- |
| `title.txt` | Title |
| `description.txt` | Description |
| `tags.txt` | Tags |
| `thumbnail.png` | Thumbnail; 1080x1920, 854 KB |

## The cut

Song position 110 to 128 seconds of Bells in the Void, rendered fresh:

```bash
cd ../../wolfram
uv run wolfram_vis.py "Bells in the Void.mp3" \
  --width 1080 --height 1920 --start 110 --duration 18 \
  --no-title --no-hud --outro 0 -o ../release/wolfram-short/one-cell.mp4
```

Rendered vertical, not cropped. A 9:16 crop of the wide version keeps a third
of the width and then upscales it, which loses the composition and the
sharpness in one move. The mandala is procedural, so asking for a tall frame
costs nothing and fills it properly: the rings run out to a Chebyshev radius of
959 either way, so a 1080x1920 frame gets the same 480 cells per generation
that 1920x1080 does.

`--start` does not prefill the automaton, so the row begins as one live cell
and grows. That is the hook, and it is the same sentence the explainer opens
with. A recognisable mandala is on screen by 3.5 seconds and the structure
reaches the top and bottom edges by 13.

If it needs to open already full instead, add `--prefill` and start around
115. That trades the growth for an immediate picture. The growth is the better
hook for this subject, but it does mean the first half second is nearly black,
which is the one real risk in a feed.

## The rules the doc gets right

* `--no-hud` because the readout sits bottom left, and YouTube draws its own
  handle, title and subscribe controls over the bottom fifth of a short.
  Nothing of ours is down there now.
* No URL on screen. Not clickable in a feed, and overlaid promo text reads as
  reposted content. The link is in the description and on the long form end
  card.
* It does not loop back to its own first frame. It ends full and restarts
  empty, which for an automaton reads as the thing starting over rather than
  as a bad cut.

## Thumbnail

Frame at 15.0 s, where the structure has filled the frame. The band sits in
the top fifth rather than the bottom, because the bottom is where the platform
puts its own controls.
