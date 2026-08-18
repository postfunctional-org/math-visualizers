# plane

The `pretty_graph` renderer. You give it a function of `x` and `y`, and every
pixel gets a color derived from its own coordinates and the function's value
there. Output is 1920x1080 by default.

```bash
python3 pretty_graph.py -e "x + y" --range wrap -o out.png
```

That paints:

```
red   = x mod 256
green = y mod 256
blue  = (x + y) mod 256
```

one pixel at a time, without a Python loop anywhere in it.

Needs `numpy` and `Pillow`. `ffmpeg` on `PATH` for anything with music or video
in it, which is the only non-Python dependency. `matplotlib` is optional and only
used for `-c mpl:*`.

| file | |
| --- | --- |
| `pretty_graph.py` | the renderer and the CLI |
| `audio.py` | music file to per-frame FFT band levels in `[0, 1]` |
| `video.py` | frame loop, piping raw RGB to ffmpeg |
| `overlay.py` | title cards and the live equation readout |
| `lyrics.py` | an SRT to glyph masks the compositor can use as a subject |
| `presets.py` | ready-made pictures, doubling as worked examples |
| `explainer/` | a narrated video about the technique |

## Giving it a function

Three ways, in increasing order of power.

**An expression** in `x` and `y`, evaluated over the whole grid at once:

```bash
python3 pretty_graph.py -e "sin(x/40) * cos(y/40)" --range auto
```

**Three expressions**, one per channel, each in 0-255:

```bash
python3 pretty_graph.py -e "x%256" -e "y%256" -e "(x*y)%256"
```

**A callable** from a file, for anything an expression can't say, such as
iteration, complex arithmetic, or loops over wave sources:

```bash
python3 pretty_graph.py --func example_function.py:swirl -m map -c candy --range auto -d -3 3
```

The callable is handed whichever variables it names in its signature, so
`def f(x, y)` and `def f(r, theta)` both work. Return either one array for a
scalar field, or a `(3, H, W)` array to supply RGB directly. It receives numpy
arrays rather than scalars, so write it vectorized.

## Coloring the function's value (`--rgb`)

One function decides the shape and three short expressions decide the color.
Inside them, `c` is the value of `-e` or `--func` at that pixel:

```bash
python3 pretty_graph.py -e "x + y" --rgb "c%255" "2*c%255" "3*c%255"
```

The channels see `c` raw, untouched by `--range`, so what you write is what lands
in the image. They can mix in `x`, `y`, `r` and `theta` freely, as in
`--rgb "c%255" "y%255" "r/4"`.

`%255` and `%256` are not interchangeable. Mod 256 cycles through every byte
value; mod 255 skips one step per cycle, so the ramp never quite reaches white and
slowly drifts.

## Color modes (`-m`)

- **`xyc`** (default): red is `x`, green is `y`, blue is your function. The
  coordinates carry two channels and the function carries the third.
- **`map`**: your function is a scalar field, run through a colormap (`-c`).
- **`rgb`**: your function supplies all three channels itself.

Built-in colormaps are `gray`, `fire`, `ice`, `hue`, `spectrum`, `bone`, `candy`
and `terrain`. Any matplotlib colormap works as `-c mpl:magma`.

## Fitting values into 0-255 (`--range`)

Channel expressions are in byte space, so a raw `sin()` in the range -1..1 would
come out almost entirely black. Pick how values get squeezed to fit:

- `clip` (default) clamps to 0..255. Use it when you've already written `%256` or
  `127 + 127*sin(...)`.
- `wrap` takes mod 256. Bands and repeats, the classic look.
- `auto` stretches the image's actual min..max across the full range. Use it for
  plain math like `sin(x) + cos(y)`.

## Color space (`--hsv`)

The three channels are red, green and blue by default. `--hsv` reads them as hue,
saturation and value instead, which changes what `%` means:

```bash
python3 pretty_graph.py -e "x" --rgb "c%255" "200" "230" --hsv
```

Hue is a circle, so the wrap this whole tool is built on becomes continuous. The
same `c % 255` that puts a hard seam through every RGB channel is an endless
smooth cycle through the spectrum here. Measured on neighboring pixels either side
of a wrap, the color step is 254 in RGB and 5 in HSV. Reach for `--hsv` when you
want the wrap to stop being a cliff, not when you want a nicer palette.

Hue therefore always wraps whatever `--range` says, while saturation and value
follow the policy. `hsv_to_rgb` is exported if you want it directly.

## Music (`{1}`, `{2}`, … and `--audio`)

`{n}` in any expression is the level of FFT band *n* in the current frame, a
number in `[0, 1]`. `{1}` is the lowest band and `{0}` is overall loudness. The
spectrum is split into as many bands as the highest `{n}` you mention, so this
asks for eight and lets the bass steepen the stripes while the treble rotates
them:

```bash
python3 pretty_graph.py \
  -e "({1}+{2}+{3}+{4})x + ({5}+{6}+{7}+{8})y" \
  --rgb "c%255" "2*c%255" "3*c%255" \
  --audio "song.mp3" -o "song.mp4"
```

Name a video file with `-o` and you get the whole track rendered and muxed with
the music. Name an image instead and you get a still of one frame, with `--at 150`
picking the moment, band values and `t` included. That's the quick way to check an
expression before committing to a long render. `{n}` works in `--rgb` channels
too, and without `--audio` every band sits at `0.5` so a still still means
something.

Juxtaposition means multiplication, so `({1}+{2})x` is a product, and so are `2x`
and `2(x+y)`, while `sin(x)` stays a function call. That's why the expression
above needs no `*` after the parentheses.

**How the bands are derived.** One STFT frame per video frame, geometric band
edges from 40 Hz to 16 kHz, then each band is graded against the frame's own
spectral mean rather than against an absolute level. This matters if you're
changing it: absolute band energy is dominated by loudness, so every band would
rise and fall together and the picture would just track the volume envelope.
Grading against the mean turns the numbers into spectral shape, which is what
actually varies moment to moment. A little loudness is mixed back in so quiet
passages still read as quiet, and `--smooth` applies a fast-attack slow-release
envelope so the picture doesn't strobe between frames.

## Moving through the track

`t` runs from `0` at the first frame to `1` at the last, so an expression can
develop over the length of a song rather than only reacting frame to frame.
`-e "({1}+{2})x + ({3}+{4})y + 3000t"` slides the whole pattern across as the
track plays, and `(1-t)` is a fade.

There are two kinds of time here and the difference bites. With `--start` and
`--duration`, `t` spans the rendered clip, while `secs` is song time. A preset
gated on the track's own structure therefore still lines up when you render a
fifteen-second excerpt from the middle. In a still image `t` is `0`, since a still
is the first frame of a video that was never made. `secs` and `frame` are there
when you want real units.

## Giving the frame a center

A field is the same everywhere, which is why it reads as a background: no figure,
no ground, nothing that covers anything else. Two options fix that, and they work
best together.

**`--fold N`** folds the plane into N mirrored wedges before the field is
evaluated. One coordinate transform, and any picture in the file becomes an N-fold
mandala.

```bash
python3 pretty_graph.py --preset dunes --fold 6
```

`--fold-turn` rotates the axis, and it may be an expression, so
`--fold-turn "0.15 secs"` turns the mandala as the track plays.

**`--sdf EXPR`** draws a signed-distance shape over the field, negative inside,
which supplies the three things a field hasn't got: a boundary, an interior shaded
differently, and something that occludes what's behind it.

```bash
python3 pretty_graph.py --preset dunes --fold 6 --sdf "r - 0.75 - 0.1 sin(5 theta)"
```

By default the interior is the field held back to 42% with a bright rim, giving
you a silhouette. `--sdf-fill A B C` replaces it with three channel expressions,
which also see `d`, the distance. Filling with a phase-shifted copy of the same
field, as in `"(c+128)%255" "(c+30)%255" "(c+210)%255"`, makes the shape read as a
window onto the same pattern in another color.

The shape is evaluated in unfolded coordinates, so under `--fold` it stays one
object in the middle instead of being kaleidoscoped into one copy per wedge. Edges
antialias against the pixel size in field units, so nothing needs tuning per
resolution, and the fill clips rather than following `--range`.

One thing to watch: a subject and a background at equal contrast give two focal
areas and read busier, not clearer. The `medallion` preset handles this by having
its field fall away from the middle so the subject wins.

## Title cards and the live readout

A rendered video can carry titles and an on-screen readout of the equation driving
it:

```bash
python3 pretty_graph.py --preset inverted --audio song.mp3 -o song.mp4 \
  --title "INVERTED SYMPHONY" --subtitle "DOMAIN WARPING - HUE AS A CIRCLE" \
  --end-title "PRETTY GRAPH" --credit "pretty_graph.py --preset inverted"
```

The cards sit over the footage rather than cutting to black, the title with a soft
band scrim behind it and the end card with the field dimmed under it, so the music
never plays against a dead frame. `--no-hud` drops the readout a preset asks for.

The readout is the spectrum as bars, the equation, and the live scalars, over a
gradient scrim along the bottom, plus a hairline for `t` across the very edge. A
preset supplies it as an `overlay` block. If you're writing one, `values` should
call the same helper the field calls, so the numbers on screen are the numbers
that were used rather than a second implementation of them. `presets.warp_params`
is shared exactly that way.

Everything is authored against 1080p and scaled from the output width, so the same
design holds at any size.

Audio options: `--fps 30`, `--bands N`, `--start SEC`, `--duration SEC`,
`--at SEC` (which frame a still shows), `--smooth SEC` (release time, 0 for raw),
`--no-overlay`, `--crf`, `--enc-preset`.

## Variables and functions in scope

| name | meaning |
| --- | --- |
| `x`, `y` | pixel coordinates, or math coordinates under `-d` |
| `r`, `theta` | polar coordinates measured from the center of the image |
| `c` | the scalar function's value here; inside `--rgb` expressions only |
| `{n}` | FFT band *n*, in `[0, 1]`; `{0}` is overall loudness |
| `bands` | callables only: the same values as an array, `bands[0]` the level |
| `t` | position in the track: `0` at the start, `0.5` halfway, `1` at the end |
| `secs`, `frame` | elapsed seconds and frame number |
| `w`, `h` | image width and height |
| `cx`, `cy` | center of the coordinate range |

Every numpy ufunc is available unqualified (`sin`, `exp`, `hypot`, `arctan2`,
`bitwise_xor`, `floor`, …), plus `np` itself, `pi`, `e`, `tau`, `phi`, `clip`,
`where`, `lerp(a, b, t)` and `smoothstep(t)`.

Expressions go through `eval`, so treat one like a line of Python you're about to
run.

## Other flags

```
-s 3840x2160        image size (default 1920x1080)
-d -8 8             math coordinates instead of pixels; y is derived from the
-d -8 8 -4.5 4.5    aspect ratio if you only give the x range. +y points up.
--ss 2              render 2x2 samples per pixel and average (antialiasing)
--invert            invert the final colors
--preset NAME       render a named preset from presets.py
--list-presets      show them all
```

## Presets

`presets.py` doubles as a worked-example file, since each entry is just the
keyword arguments `render()` takes. Rendered copies of all of them are in
`gallery/`.

| preset | what it is |
| --- | --- |
| `plaid` | the classic `(x%256, y%256, (x+y)%256)` |
| `medallion` | an 8-fold mandala with a pulsing subject at its center |
| `inverted` | domain-warped liquid in HSV; needs `--audio` |
| `bloom` | eight bands as angular harmonics, entering one by one; needs `--audio` |
| `psyral` | a calm bed, a cut on the beat, then a 33s showcase; needs `--audio` |
| `bandlines` | eight FFT bands steering the stripes; needs `--audio` |
| `harmonics` | `x+y` colored as `(c%255, 2c%255, 3c%255)` |
| `product` | `x*y` in the blue channel |
| `xor` | bitwise XOR / AND / OR of the coordinates, one per channel |
| `moire` | two ring gratings beating against each other |
| `ripples` | `sin(x) + cos(y)` through the spectrum colormap |
| `vortex` | angle and radius braided into a spiral |
| `dunes` | layered sine ridges read as terrain |
| `embers` | interference from seven ring sources |
| `mandelbrot` | smooth-shaded Mandelbrot set |
| `seahorse` | a deep zoom into seahorse valley |
| `poles` | domain coloring of `(z^3 - 1) / (z^2 + 1)` |

Flags override a preset, so `--preset vortex -c ice --ss 4` works, as does
borrowing a preset's styling for your own expression:
`--preset dunes -e "sin(x*y)"`.

The audio-driven presets carry the section times measured from their own track, so
each of these reproduces a finished music video exactly:

| | command |
| --- | --- |
| Everywhere at Once | `--preset everywhere --audio "Everywhere at Once.mp3"` |
| Inverted Symphony | `--preset inverted --audio "Inverted Symphony.mp3"` |
| Psyral | `--preset psyral --audio Psyral.mp3` |
| Celtic Screams | `--preset bandlines --audio "Celtic Screams.mp3"` |

## Using it as a library

```python
import numpy as np
from pretty_graph import render, save

rgb = render(lambda x, y: np.sin(x) * np.cos(y),
             mode="map", cmap="fire", range_policy="auto",
             domain=[-6, 6, -3.375, 3.375], supersample=2)
save(rgb, "out.png")          # rgb is a plain (1080, 1920, 3) uint8 array
```

## Tests

```bash
python3 test_pretty_graph.py
```

28 of them. The interesting ones assert properties rather than pixels:
that `--fold N` makes an image match its own rotation by 360/N while the unfolded
field does not, that an SDF subject stays one object under a fold instead of
appearing once per wedge, and that the same `%` expression seams in RGB and
doesn't in HSV.

## Troubleshooting

**A solid `--sdf-fill` comes out black.** `--range auto` normalizes a constant to
zero. Color is already in byte space and isn't a field that needs fitting, so the
fill clips instead of following the field's policy.

**A seeked render starts with a silent frame.** ffmpeg's input-side `-ss` returns
decoder-priming zeros. The accurate seek goes after `-i`.

**A preview of one moment looks nothing like the video.** Percentile
normalization is relative to the analyzed span, so previewing through a
one-second window renormalizes that moment into something the full render never
shows. Preview a longer span.

**A seam runs down the −x axis.** A bare `theta` term seams there unless its
coefficient makes the 2π jump a whole number of 255s. A crossfade weight
multiplies that coefficient, so the seam can appear for exactly as long as a
transition lasts.

**A hard cross through the middle of the frame.** `x·y` has perfectly straight
zero contours, so its wrap lands as one.

**Crossfades surge in brightness.** Weights have to sum to exactly 1.
`smoothstep(u) + smoothstep(1-u) == 1`, which is what lets `suite` hand over
between five geometries without the picture getting brighter or busier at every
transition.

**A cut flashes.** A bright frame followed by a dark one is a flash. Carrying an
image across a scene join rather than fading up from black took the explainer's
worst single-frame step from 0.218 to 0.030. Check finished files with
`../automata/wolfram/flashcheck.py`.
