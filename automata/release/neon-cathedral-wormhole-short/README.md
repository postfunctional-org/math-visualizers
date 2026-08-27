# neon-cathedral-wormhole-short

The upload package for `neon-wormhole.mp4` (0:18, 1080x1920, 60fps).

| file | field |
| --- | --- |
| `title.txt` | Title |
| `description.txt` | Description |
| `tags.txt` | Tags |
| `thumbnail.png` | Thumbnail; 1080x1920, 1122 KB |

## The cut

```bash
cd ../../wolfram
uv run wolfram_vis.py "Neon Cathedral.mp3" --tunnel --width 1080 --height 1920 \
  --start 78 --duration 18 --prefill --no-title --no-hud --outro 0 \
  -o ../release/neon-cathedral-wormhole-short/neon-wormhole.mp4
```

The same 18 seconds of the track as `../neon-cathedral-short`, and the render
prints the same 19 rules in the same order for both. Only `--tunnel` differs.
That makes the pair worth posting close together: the same music, the same
automaton, the same rules, and a viewer can see that the geometry is the only
variable.

A corridor is the one shape that gains from a tall frame rather than merely
surviving one, so this is the strongest of the four shorts in the format.

134 MB for 18 seconds, which is the same high bitrate as the long form and for
the same reason: the corridor fills every pixel.

## Thumbnail

Frame at 10.0 s, with the band in the top fifth to stay clear of the platform
controls.
