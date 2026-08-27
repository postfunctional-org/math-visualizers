# neon-cathedral-short

The upload package for `neon-mandala.mp4` (0:18, 1080x1920, 60fps).

| file | field |
| --- | --- |
| `title.txt` | Title |
| `description.txt` | Description |
| `tags.txt` | Tags |
| `thumbnail.png` | Thumbnail; 1080x1920, 1574 KB |

## The cut

```bash
cd ../../wolfram
uv run wolfram_vis.py "Neon Cathedral.mp3" --width 1080 --height 1920 \
  --start 78 --duration 18 --prefill --no-title --no-hud --outro 0 \
  -o ../release/neon-cathedral-short/neon-mandala.mp4
```

Rendered vertical, not cropped. `--prefill` runs the automaton 480 generations
against the first audio frame before recording, so the frame is already full
when it starts, which is the opposite choice from the Bells short and
deliberate: two shorts that both open on one growing cell would read as the
same clip twice.

Song position 78 to 96 seconds. The first cut was 96 to 114, which contains
the better story, a collapse and a recovery. It opened dark, and a dark first
second in a feed is the one thing a short cannot afford. 78 opens bright.

19 distinct rules over the 18 seconds, printed by the render.

## Thumbnail

Frame at 10.0 s. Band across the top fifth, because the bottom fifth is where
YouTube draws its own handle, title and subscribe controls.
