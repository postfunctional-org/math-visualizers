# wolfram-explainer-short

The upload package for `bits-to-rule.mp4` (0:18, 1080x1920, 60fps), cut from
`../wolfram-explainer`.

| file | field |
| --- | --- |
| `title.txt` | Title |
| `description.txt` | Description |
| `tags.txt` | Tags |
| `thumbnail.png` | Thumbnail; 1080x1920, 450 KB |

## The cut

76 to 94 seconds of the explainer, which is the link scene: six bars, a digit
under each, the eight bit number they assemble into, and the row of cells
obeying it.

```bash
ffmpeg -y -ss 76 -t 18 -i ../../explainer/wolfram_explained.mp4 -filter_complex "\
[0:v]split=2[bg][fg];\
[bg]crop=1500:1080:210:0,scale=1080:1920:force_original_aspect_ratio=increase,\
crop=1080:1920,gblur=sigma=42,eq=brightness=-0.10:saturation=0.7[bgb];\
[fg]crop=1500:1080:210:0,scale=1080:-2[fgs];\
[bgb][fgs]overlay=(W-w)/2:(H-h)/2,format=yuv420p[v]" \
-map "[v]" -map 0:a -c:v libx264 -preset medium -crf 18 -c:a aac -b:a 192k \
-movflags +faststart bits-to-rule.mp4
```

## Why this one is letterboxed and the others are not

The three visualizer shorts re-render at 1080x1920 natively, because the
mandala and the corridor are procedural and a tall frame costs nothing. This
scene cannot do that. Its layout is horizontal by design: six bars in a row, a
label at each end of them, and a strip of cells running the full width. Crop it
to 9:16 and you cut the row in half.

So it is letterboxed, which is what the recipe reserves for exactly this case.
Two details matter:

**Crop the dead margins before scaling.** Squeezing the full 1920 into 1080 is
a factor of 0.5625, which takes the 44px headings to 25px. Cropping to the
1500 that actually holds content first makes it 0.72, and 32px is readable on
a phone. The strip loses its outermost pixels, which is a texture and does not
matter.

**Fill, do not bar.** Above and below is a blurred, darkened copy of the frame,
not flat black. The first attempt darkened it by 0.30, and against a
background that is already (8, 6, 16) that crushed to something
indistinguishable from black bars. At 0.10 the blurred bars and the blurred
strip are visible, which is the point of filling at all.

## Thumbnail

Frame at 14.0 s, where the eight bit number and its rule are both on screen.
