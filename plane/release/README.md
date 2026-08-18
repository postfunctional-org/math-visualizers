# release

The upload package for `explainer/pretty_graph_explained.mp4` (2:26, 1080p30).
Each file goes straight into the matching field.

| file | field |
| --- | --- |
| `title.txt` | Title |
| `description.txt` | Description; chapters are included, and the first timestamp is 0:00 so YouTube builds them |
| `tags.txt` | Tags |
| `thumbnail.png` | Thumbnail; 1280x720, 945 KB, under the 2 MB limit |

## Title

> **One Equation Made This Entire Music Video**

41 characters, so nothing truncates on mobile. It front-loads the claim and leaves
the obvious question as the reason to click, which the video then answers.

Alternates, if the first underperforms:

* This Whole Music Video Is One Equation
* Every Pixel From One Equation
* No 3D. No Editor. One Equation.
* I Made a Music Video Out of One Line of Math

## Thumbnail

Composed from a real frame, Psyral at 89.5 s, rather than generated. For work that
is itself the visual, a made-up image misrepresents what a click gets, and the
actual renders are stronger than anything a prompt returns. The only thing bought
in is the type.

The hook is the gap between the two lines: **ONE EQUATION** over `c = x + y`, with
a frame of what that produces underneath.

If you re-cut it, size the type by checking it at **168x94**, the size a phone
actually shows, not at full resolution. The first attempt failed there: the type
collided and a soft gradient scrim vanished entirely. The scrim is now a definite
dark band and the sizes are fixed rather than auto-fitted.

## If you cut a short

The strongest 30 seconds for a vertical clip is **39.3-41.5 s of Everywhere at
Once**, where the plane folds into a mandala on the word "fold". It's the one
moment where the picture visibly does what the lyric says, and it lands inside
three seconds, which is about all a short gets.

## The four music videos

If they go up separately, each has its own preset and reproduces exactly:

| title | command |
| --- | --- |
| Everywhere at Once | `--preset everywhere --audio "Everywhere at Once.mp3"` |
| Inverted Symphony | `--preset inverted --audio "Inverted Symphony.mp3"` |
| Psyral | `--preset psyral --audio Psyral.mp3` |
| Celtic Screams | `--preset bandlines --audio "Celtic Screams.mp3"` |
