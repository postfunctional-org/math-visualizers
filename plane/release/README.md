# release

Upload package for `explainer/pretty_graph_explained.mp4` (2:26, 1080p30).

| file | field it goes in |
| --- | --- |
| `title.txt` | Title |
| `description.txt` | Description - chapters included, first timestamp is 0:00 so YouTube builds them |
| `tags.txt` | Tags |
| `thumbnail.png` | Thumbnail - 1280x720, 945KB, under the 2MB limit |

## Title

> **One Equation Made This Entire Music Video**

41 characters, so nothing truncates on mobile. It front-loads the claim and
leaves the obvious question ("how?") as the reason to click, which the video
then answers rather than withholding.

Alternates, if the first underperforms:

* This Whole Music Video Is One Equation
* Every Pixel From One Equation
* No 3D. No Editor. One Equation.
* I Made a Music Video Out of One Line of Math

## Thumbnail

Composed from a real frame - Psyral at 89.5s - rather than generated. For work
that *is* the visual, a made-up image would misrepresent what a click gets,
and the actual renders are stronger than anything a prompt would return. The
only thing bought in is the type.

The hook is the gap between the two lines: **ONE EQUATION** over `c = x + y`,
with a frame of what that produces underneath. Trivial input, absurd output,
and the viewer has to click to find out how one becomes the other.

Both lines were sized by checking them at **168x94** - the size a phone
actually shows - not at full resolution. The first attempt failed there: the
type collided and a soft gradient scrim vanished entirely, so the scrim is now
a definite dark band and the sizes are fixed rather than auto-fitted.

## If you cut a short

The strongest 30 seconds for a vertical clip is **39.3-41.5s of Everywhere at
Once**, where the plane folds into a mandala on the word "fold". It is the one
moment where the picture visibly does what the lyric says, and it lands inside
three seconds - which is about all a short gets.

## The four music videos

If they go up separately, each has its own preset and reproduces exactly:

| title | command |
| --- | --- |
| Everywhere at Once | `--preset everywhere --audio "Everywhere at Once.mp3"` |
| Inverted Symphony | `--preset inverted --audio "Inverted Symphony.mp3"` |
| Psyral | `--preset psyral --audio Psyral.mp3` |
| Celtic Screams | `--preset bandlines --audio "Celtic Screams.mp3"` |
