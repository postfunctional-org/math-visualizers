# math-visualizers

Three music visualizers. In each one the audio changes the mathematics, and the
picture is whatever that mathematics then produces. Nothing is mapped onto
brightness or camera shake.

| | what it draws | what the music controls |
| --- | --- | --- |
| [`plane/`](plane) | every pixel colored by `f(x, y)` | the numbers inside the expression |
| [`automata/`](automata) | cellular automata, 1D through fully 3D | which rule the automaton runs |
| [`fourd/`](fourd) | a raymarched four-dimensional solid | its three w-rotation planes |

<p align="center">
  <img src="plane/gallery/seahorse.png" width="32%" alt="seahorse">
  <img src="plane/gallery/moire.png" width="32%" alt="moire">
  <img src="plane/gallery/vortex.png" width="32%" alt="vortex">
</p>

## Start here

Try `plane/` first. It needs only numpy and Pillow, runs on any machine, and
gives you an image in about a second:

```bash
cd plane
python3 pretty_graph.py -e "x + y" --range wrap -o out.png
```

Point the same expression at a track, ask for an mp4, and you get a video with
the music muxed in. The `{1}`, `{2}` … are FFT band levels for the current
frame, so here the bass steepens the stripes and the treble rotates them:

```bash
python3 pretty_graph.py -e "({1}+{2}+{3}+{4})x + ({5}+{6}+{7}+{8})y" \
  --rgb "c%255" "2*c%255" "3*c%255" --audio song.mp3 -o song.mp4
```

From there, [`plane/README.md`](plane) is the deepest of the three and doubles
as the reference for expressions, presets and flags.

## Picking a project

**[`plane/`](plane)** is a general tool. You hand it any function of `x` and
`y` and it colors the plane with it. CPU only, fast enough to iterate on, and
the only one where you can sensibly make something new in five minutes.

**[`automata/`](automata)** is four separate visualizers built on cellular
automata, from a flat 1D mandala that runs on the CPU up to a 3D excitable
medium that needs a GPU. Pick by what you want to look at; the automata README
compares them.

**[`fourd/`](fourd)** renders a four-dimensional object offline. It is by far
the heaviest: it needs CUDA, separates the track into stems, and takes hours to
produce a finished video. Use it when you specifically want 4D rotation.

## Setup

The three projects don't share code and don't share an environment. Install
whichever one you're using.

| project | install | needs |
| --- | --- | --- |
| `plane/` | `pip install numpy Pillow` | ffmpeg on `PATH` for audio or video |
| `automata/` | [uv](https://docs.astral.sh/uv/), then `uv run` inside a subdirectory | an NVIDIA GPU for all but `wolfram/` |
| `fourd/` | `pip install -r fourd/requirements.txt` | CUDA, and a lot of disk |

`ffmpeg` is the only non-Python dependency anywhere, and every project that
writes a video needs it.

## Supplying music

Bring your own audio. Source tracks and finished videos are mostly kept out of
the repo, being large and regenerable.

The exception is `fourd/`, which ships the two tracks its acceptance tests
analyze. A fresh clone passes 5 of its 6 suites; the sixth wants a cached
analysis, so run `./analyze.py "Glassy Bell.mp3"` first.

## Fonts

The display faces used in the finished videos aren't redistributable, so they
aren't here. Everything falls back to a system sans and still renders. To match
the original titles, put the faces in a directory and point `MATHVIZ_FONTS` at
it.

## Flash safety

Anything you render should be checked before you publish it, especially from
`automata/`. [`automata/wolfram/flashcheck.py`](automata/wolfram/flashcheck.py)
counts photosensitive-risk flashes in a finished file and exits non-zero if one
is over the limit of three per second:

```bash
uv run flashcheck.py out.mp4
```

It's shared across all three projects. `automata/wolframvox/` is the one where
the margin is not large, and its README says which flags to re-check after you
change them.

## License

[MIT](LICENSE). Free to use, modify and redistribute, including commercially,
provided the copyright notice and license text go with it.

The images in `plane/gallery/` and any rendered video are covered by the same
terms. The music used to drive the demos is the author's own and is not
licensed for redistribution on its own.
