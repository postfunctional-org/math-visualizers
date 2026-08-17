# math-visualizers

Three renderers that turn a mathematical object into a picture, and let a piece
of music decide what the math does. They were built separately, in the order
`automata`, `plane`, `fourd`, and they converged on the same approach hard
enough to be worth keeping in one place.

| | what it draws | what the audio controls |
| --- | --- | --- |
| [`automata/`](automata) | cellular automata, 1D through genuinely 3D | the **rule number** the automaton is running |
| [`fourd/`](fourd) | a four-dimensional solid, raymarched | the **three w-rotation planes**, one per instrument |
| [`plane/`](plane) | every pixel colored by `f(x, y)` | the **parameters of the function** |

<p align="center">
  <img src="plane/gallery/seahorse.png" width="32%" alt="seahorse">
  <img src="plane/gallery/moire.png" width="32%" alt="moire">
  <img src="plane/gallery/vortex.png" width="32%" alt="vortex">
</p>

Each directory has its own README with the design, the measurements, and the
mistakes worth knowing about.

## The thread running through them

**Drive the math, not the picture.** The obvious way to build a music
visualizer is to pick a look and modulate it: scale this, brighten that, shake
the camera on the kick. All three of these do something else. The audio sets a
term inside the mathematics, and the picture is whatever that mathematics then
produces. In `automata/` seven FFT bands each own one bit of the 8-bit Wolfram
rule number, so a change in the spectrum changes the law the cells obey. In
`fourd/` the drum stems drive damped oscillators whose displacement modulates
angular velocity in the `xw`, `yw` and `zw` planes. In `plane/` the bands land
in the expression itself. Nothing is ever mapped straight onto brightness.

**Bands are graded against the frame's own mean, never against absolute level.**
This is the single most reusable finding here, and all three depend on it.
Absolute band energy is dominated by loudness, so if you threshold it directly
every band crosses at once: the rule bits all flip together and the visual
collapses into a volume meter. Grading each band relative to the current frame
lets the spectrum's *shape* do the work, which is the thing that actually
changes when the music changes.

**Legibility has to be built, not hoped for.** The eye cannot tell correct 4D
rotation from arbitrary wobbling, and it cannot tell an interesting automaton
rule from a boring one. Both projects ended up spending most of their effort
there: `fourd/` gives `w` its own color channel and a 3D control object to
compare against, and `automata/` pins two bits of the rule so the audio can
only ever pick from a family that is worth watching.

**Every claim in these READMEs was measured**, usually after being wrong first.
The commit messages of the original projects carry the failures, which are
generally more useful than the final settings. A representative one: 78% of
detected "snare" onsets in `fourd/` turned out to be kicks bleeding through,
which is why band-splitting a drums stem is not enough to get independent
drivers.

**Rendered output is screened for photosensitive-flash risk.**
[`automata/wolfram/flashcheck.py`](automata/wolfram/flashcheck.py) is shared
across all three. Everything published passes, the worst at 1 flash in any
second against a limit of 3.

## Layout

```
automata/   wolfram, wolfram3d, wolframvox, cyclic3d + an explainer video
            four self-contained uv projects, CPU and CUDA
fourd/      analyze -> map -> render -> grade, cached and resumable
            offline CUDA raymarcher, deterministic per frame
plane/      pretty_graph.py and its CLI, presets, gallery, explainer
            numpy + Pillow, no GPU needed
```

The three do not share code, on purpose. They share findings, and where one
borrows a technique from another it says so in a comment.

## Running any of it

Requirements differ per project and are declared per project: `automata/` uses
[uv](https://docs.astral.sh/uv/) (`uv run` inside each subdirectory), `fourd/`
has a `requirements.txt` and needs CUDA, and `plane/` needs only `numpy` and
`Pillow`, plus `ffmpeg` on `PATH` for anything with sound in it.

The quickest thing that works anywhere:

```bash
cd plane
python3 pretty_graph.py -e "x + y" --range wrap -o out.png
```

**Fonts.** The display faces used in the finished videos are not
redistributable, so they are not in the repo. Set `MATHVIZ_FONTS` to a
directory containing them to reproduce the exact titles; without it everything
falls back to a system sans and still renders.

**Media.** Source tracks and finished videos are mostly kept out, being large
and regenerable. The exception is `fourd/`, which ships the two tracks its
acceptance tests analyze. A fresh clone runs 5 of 6 `fourd/` suites; the sixth
wants a cached analysis, so run `./analyze.py "Glassy Bell.mp3"` first.

## License

[MIT](LICENSE). Free to use, modify and redistribute, including commercially,
provided the copyright notice and license text go with it.

The images in `plane/gallery/` and any rendered video are covered by the same
terms. The music used to drive the demos is the author's own and is not
licensed for redistribution on its own.
