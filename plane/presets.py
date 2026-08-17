"""Ready-made pictures for `pretty_graph.py --preset <name>`.

Each entry is the keyword arguments `render()` takes, plus an `about` line for
`--list-presets`.  A preset supplies either `exprs` (one expression for a
scalar field, or three for R/G/B) or `func` (any callable).
"""

from functools import partial
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# callables, for the things one expression cannot say
# --------------------------------------------------------------------------

def mandelbrot(x, y, iters=200, bail=256.0):
    """Smooth escape time -- a scalar field, so render it with mode='map'."""
    c = x + 1j * y
    z = np.zeros_like(c)
    escaped_at = np.zeros(c.shape)  # points that never escape stay at 0 (black)
    alive = np.ones(c.shape, dtype=bool)
    for i in range(iters):
        z[alive] = z[alive] ** 2 + c[alive]
        just_left = alive & (np.abs(z) > bail)
        # the log-log term turns the integer iteration count into a continuous
        # one, which is what keeps the bands from stair-stepping
        escaped_at[just_left] = i - np.log2(np.log(np.abs(z[just_left])) / np.log(bail))
        alive &= ~just_left
        if not alive.any():
            break
    # most points escape early, so spread the low end out over the colormap
    return np.sqrt(np.maximum(escaped_at, 0.0))


def domain_coloring(x, y):
    """Color the complex plane by f(z) = (z^3 - 1) / (z^2 + 1).

    Hue is the argument, lightness steps at each power of two of the modulus,
    so zeros read as dark rosettes and poles as bright ones.  Returns three
    channels, so render it with mode='rgb'.
    """
    z = x + 1j * y
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (z ** 3 - 1) / (z ** 2 + 1)
    mag = np.abs(f)

    hue = (np.angle(f) / (2 * np.pi)) % 1.0
    # sawtooth on log2|f| -> contour bands at every doubling of the modulus
    band = np.log2(np.where(mag > 0, mag, 1e-300))
    value = 0.55 + 0.35 * (band - np.floor(band))

    sector = np.floor(hue * 6.0).astype(np.int64) % 6
    frac = hue * 6.0 - np.floor(hue * 6.0)
    p, q, t, one = np.zeros_like(frac), 1 - frac, frac, np.ones_like(frac)
    rgb = np.stack(
        [
            np.choose(sector, [one, q, p, p, t, one]),
            np.choose(sector, [t, one, one, q, p, p]),
            np.choose(sector, [p, p, t, one, one, q]),
        ],
        axis=0,
    )
    return np.nan_to_num(rgb * value * 255.0, nan=255.0, posinf=255.0)


def interference(x, y, sources=7):
    """Sum of circular waves from sources on a ring -- a scalar field."""
    total = np.zeros_like(x)
    for k in range(sources):
        a = 2 * np.pi * k / sources
        d = np.hypot(x - 0.8 * np.cos(a), y - 0.8 * np.sin(a))
        total += np.sin(18 * d - 1.3 * k) / (1 + 0.9 * d)
    return total


# --------------------------------------------------------------------------
# the presets
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# bloom: the spectrum as angular harmonics, the song as structure
# --------------------------------------------------------------------------
# Band k deforms the k-th angular harmonic, so each band owns a distinct shape
# -- one lobe, two, three -- rather than every band pulling on the same knob.
# Amplitude falls as 1/k so the high harmonics detail the edge instead of
# shredding it, and smoothstep(3r) fades them out at the center, where sin(k
# theta) would otherwise cycle several times inside one pixel.
#
# t decides which harmonics exist yet: clip(16t - (k-1), 0, 1) lets band k in
# one sixteenth of the way apart, so the picture is a single breathing lobe at
# the start, has its whole vocabulary by the halfway point, and tightens for
# the rest of the track as the radial term scales with (1 + 0.8t).
_BLOOM = " + ".join(
    f"clip(16t - {k - 1}, 0, 1) {{{k}}} {170 // k} sin({k}theta + 2r + 5t)"
    for k in range(1, 9)
)

# --------------------------------------------------------------------------
# suite: five geometries, crossfaded across the length of the track
# --------------------------------------------------------------------------
# The simple version of this is (1-t) A + t B. Generalising it to n parts:
# put part i at t = i/(n-1) and weight it smoothstep(1 - |(n-1)t - i|), so
# only two are ever alive and the pair sums to exactly 1 -- smoothstep(u) +
# smoothstep(1-u) == 1 -- which is what stops the picture surging brighter or
# busier through every transition.
#
# The parts are deliberately different *geometries* rather than variations on
# one: circles, then stripes, then frame-aligned rectangles, then confocal
# ellipses, then spiral arms. Each is still band-driven, so the music plays
# through whichever shape the track has reached.
#
# Two things ruled out the obvious candidates. A bare `theta` term draws a
# seam down the -x axis unless its coefficient makes the 2pi jump a whole
# number of 255s -- and a crossfade weight multiplies that coefficient, so it
# is only seamless while the weight is exactly 1. And `x y` has perfectly
# straight zero contours, so its wrap lands as a hard cross through the frame.
# Everything below is periodic in theta or has curved contours.
_MOVEMENTS = [
    # circles, with the two lowest bands denting the rim
    "420 r + smoothstep(3r) (130{1} sin(3theta + 6t) + 90{2} sin(5theta - 4t))",
    # stripes, the bandlines idea: mids as multipliers on the axes
    "(110 + 190{3}) x + (110 + 190{4}) y",
    # nested rectangles, aligned to the 16:9 frame
    "900 max(0.56 abs(x), abs(y)) + smoothstep(3r) 130{7} sin(6theta)",
    # confocal ellipses -- sum of the distances to two foci -- breathing
    "620 (hypot(x - 0.8, y) + hypot(x + 0.8, y)) (0.7 + 0.35{5} + 0.25{8})",
    # spiral arms, winding tighter with radius and turning over the track
    "480 r + smoothstep(3r) 240 (0.4 + {6}) sin(2theta + 9r - 6t)",
]
_SUITE = " + ".join(
    f"smoothstep(1 - abs({len(_MOVEMENTS) - 1}t - {i})) ({m})"
    for i, m in enumerate(_MOVEMENTS)
)

# --------------------------------------------------------------------------
# inverted: domain warping, in HSV
# --------------------------------------------------------------------------
# Everything above evaluates its field at (x, y). This one evaluates it
# somewhere else: at (x, y) displaced by a second field, which is itself
# displaced by a third. Two rounds of that turn smooth waves into something
# that flows and folds like liquid, and it is the whole reason the picture
# looks nothing like the rest of the file despite being the same three
# trigonometric layers underneath.
#
# It renders in HSV, which is what makes the wrap work for it rather than
# against it: hue is a circle, so the mod that puts a hard seam through every
# RGB channel is here an endless smooth cycle. Value carries the light and
# shade, so the structure reads as depth instead of as flat color bands.
#
# The spectrum drives the warp, and `secs` gates the arrangement against
# Inverted Symphony's own shape: it opens simple, thickens as the track
# builds, goes dark and deep through the breakdown at 79.3s, and bursts at
# 101.5s when the track comes back.

def _lobes(x, y, k, ph):
    """One smooth band-limited layer: cheap, and continuous everywhere."""
    return (np.sin(k * x + ph) * np.cos(k * 0.83 * y - 0.6 * ph)
            + 0.55 * np.sin(k * 1.6 * (0.7 * x + 0.7 * y) + 1.7 * ph))


def _step(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def warp_params(secs, bands):
    """The scalars the warp runs on.

    Shared with the on-screen readout, so what it shows is what was used
    rather than a second implementation of the same arithmetic.
    """
    lo = bands[1] + bands[2] + bands[3]
    hi = bands[6] + bands[7] + bands[8]
    quiet = _step((secs - 79.3) / 2.5) * (1 - _step((secs - 101.5) / 1.5))
    big = _step((secs - 101.5) / 1.5)
    rise = _step((secs - 8) / 40)
    w1 = 0.16 + 0.62 * rise + 0.22 * lo + 0.62 * big - 0.34 * quiet
    return dict(lo=lo, hi=hi, lvl=bands[0], quiet=quiet, big=big,
                w1=w1, w2=0.45 * w1 + 0.25 * hi)


def warped(x, y, secs, bands, t):
    """Two rounds of domain warping, returning H, S and V."""
    p = warp_params(secs, bands)
    hi, lvl, quiet, warp = p["hi"], p["lvl"], p["quiet"], p["w1"]

    qx = _lobes(x, y, 1.30, 0.31 * secs)
    qy = _lobes(y, x, 1.10, -0.24 * secs + 2.0)
    px, py = x + warp * qx, y + warp * qy          # first displacement
    rx = _lobes(px, py, 2.10, 0.18 * secs + 1.1)
    ry = _lobes(py, px, 1.90, -0.15 * secs + 4.2)
    ux, uy = px + p["w2"] * rx, py + p["w2"] * ry   # second, on the first

    field = _lobes(ux, uy, 1.70, 0.09 * secs)
    detail = _lobes(3.1 * ux, 3.1 * uy, 1.0, -0.40 * secs)

    hue = 140 * field + 30 * detail * hi + 15 * secs + 200 * t
    sat = np.full_like(field, 158 + 62 * lvl + 40 * quiet)
    val = ((44 + 128 * (0.5 + 0.5 * np.sin(2.3 * field + 1.1 * detail))
            + 46 * lvl) * (1 - 0.55 * quiet))
    return np.stack([hue, sat, val])


# --------------------------------------------------------------------------
# everywhere: a lyric video whose picture does what the words say
# --------------------------------------------------------------------------
# The fold is blended in on the word "fold" (39.3s, and again on the second
# chorus at 80.0s) and released for the verse between, so the plane visibly
# folds in on itself as it is sung and "Every mirror says the same" only ever
# appears while the mirror is actually there.
#
# The rest is gated on this track's own shape, measured from it: an intro
# with no vocals to 20s, choruses at 39-52 and 80-92, and a real breakdown at
# 70-75 where the level drops to 0.19, which is where the field goes dark and
# slow under "A circle has no seam".
EVERYWHERE_FOLD = ("clip(smoothstep((secs - 39.3) / 1.4)"
                   " - smoothstep((secs - 52.5) / 2.5)"
                   " + smoothstep((secs - 80.0) / 1.2), 0, 1)")


def everywhere(x, y, secs, bands, t):
    """Domain-warped field, gated against Everywhere at Once."""
    lo = bands[1] + bands[2] + bands[3]
    hi = bands[6] + bands[7] + bands[8]
    lvl = bands[0]
    rise = _step((secs - 4) / 26)
    ch1 = _step((secs - 39.3) / 2) * (1 - _step((secs - 52) / 3))
    quiet = _step((secs - 69.8) / 2) * (1 - _step((secs - 75.5) / 2))
    ch2 = _step((secs - 80.0) / 1.5)

    warp = 0.14 + 0.46 * rise + 0.20 * lo + 0.34 * (ch1 + ch2) - 0.30 * quiet
    qx = _lobes(x, y, 1.25, 0.27 * secs)
    qy = _lobes(y, x, 1.05, -0.21 * secs + 2.0)
    px, py = x + warp * qx, y + warp * qy
    rx = _lobes(px, py, 2.0, 0.16 * secs + 1.1)
    ry = _lobes(py, px, 1.8, -0.13 * secs + 4.2)
    w2 = 0.42 * warp + 0.22 * hi
    ux, uy = px + w2 * rx, py + w2 * ry

    field = _lobes(ux, uy, 1.6, 0.08 * secs)
    detail = _lobes(2.9 * ux, 2.9 * uy, 1.0, -0.34 * secs)

    hue = 130 * field + 26 * detail * hi + 13 * secs + 170 * t
    sat = np.full_like(field, 150 + 60 * lvl + 45 * quiet)
    val = ((40 + 122 * (0.5 + 0.5 * np.sin(2.2 * field + 1.0 * detail))
            + 44 * lvl) * (1 - 0.58 * quiet))
    return np.stack([hue, sat, val])


class _LazyLyrics:
    """Defer parsing the SRT until the preset is actually rendered.

    presets.py is imported just to list names, and a missing lyric file
    should not stop that -- but it should fail loudly if the preset is used.
    """

    def __init__(self, *args, **kw):
        self._args, self._kw, self._obj = args, kw, None

    def _lyr(self):
        if self._obj is None:
            import lyrics
            self._obj = lyrics.Lyrics(*self._args, **self._kw)
        return self._obj

    def mask(self, x, secs):
        return self._lyr().mask(x, secs)

    def edge(self, x, secs):
        return self._lyr().edge(x, secs)


_EW_LYRICS = _LazyLyrics(
    Path(__file__).with_name("Everywhere at Once.srt"),
    # "tares" is a transcription slip; "fall" in the second chorus is sung
    fixes={"Nothing tares": "Nothing tears"},
    height=0.105, stroke=0.05, y=0.19)


def _inverted_values(v):
    """Live scalars for the readout, from the same call the field makes."""
    p = warp_params(float(v["secs"]), np.asarray(v["bands"], float))
    return [("w", f"{p['w1']:.2f}"), ("w'", f"{p['w2']:.2f}"),
            ("t", f"{float(v['t']):.2f}")]


# --------------------------------------------------------------------------
# two_act: a calm bed for narration, a hard cut, then a showcase
# --------------------------------------------------------------------------
# Built for a video that is talked over and then handed to the music. It gates
# on `secs` rather than `t` so the change lands on the bar it was written for
# instead of on a fraction of whatever the track's length happens to be.
#
# Before the cut: two soft geometries crossfading across the whole opening,
# with the ring center slowly wandering and the palette rotating as one -- all
# three channels drift at the same rate, so the hues turn without the offsets
# ever converging into gray, which is what happens if they drift at different
# rates. Wide bands, few contours, nothing that competes with a voice.
#
# After it: five distinct geometries in the tail, ending on a vortex that
# tightens and turns as it goes, with a floor under its amplitude so the last
# seconds still read after the music has stopped feeding it.

_CALM = [
    "250 hypot(x - 0.75 sin(0.15 secs), y - 0.42 cos(0.11 secs)) (1 + 0.35{0})"
    " + smoothstep(2r) 70{1} sin(2theta + 0.25 secs)",
    "200 (hypot(x - 0.9, y - 0.3 sin(0.09 secs)) + hypot(x + 0.9, y + 0.3 sin(0.09 secs)))"
    " (1 + 0.3{0}) + smoothstep(2r) 60{2} sin(3theta - 0.18 secs)",
]
_SHOW = [
    "700 max(0.56 abs(x), abs(y)) + smoothstep(3r) 200{7} sin(8theta)",   # the hit
    "(150 + 240{3}) x + (150 + 240{4}) y",                               # stripes
    "520 (hypot(x - 0.8, y) + hypot(x + 0.8, y)) (0.8 + 0.5{5})",        # ellipses
    "430 r + smoothstep(3r) 250 (0.4 + {6}) sin(3theta + 11r)",          # spiral
    # the finish: arms tighten and turn, and 0.5 keeps it alive through silence
    "660 r + smoothstep(3r) 320 (0.5 + 0.7{8})"
    " sin(9theta + (15 + 7 smoothstep((secs - 113) / 6)) r - 3 secs)",
]


def _blend(parts, phase):
    """Crossfade `parts` as `phase` runs 0..len(parts)-1. Weights sum to 1."""
    return " + ".join(
        f"smoothstep(1 - abs({phase} - {i})) ({p})" for i, p in enumerate(parts))


def two_act(cut: float, tail: float):
    """Expression and channels for a bed-then-showcase video.

    `cut` is when the music turns, in seconds; `tail` is how long the
    showcase after it runs.
    """
    sh = f"smoothstep((secs - {cut}) / 1.2)"
    calm = _blend(_CALM, f"clip(secs / {cut}, 0, 1)")
    show = _blend(_SHOW, f"({len(_SHOW) - 1} clip((secs - {cut}) / {tail}, 0, 1))")
    return dict(
        exprs=f"(1 - {sh}) ({calm}) + {sh} ({show})",
        channels=[
            "c % 255",
            f"((1 - {sh})(c + 85 + 1.6 secs) + {sh}(2c + 128{{0}})) % 255",
            f"((1 - {sh})(c + 170 + 1.6 secs) + {sh}(3c + 90 secs)) % 255",
        ],
        domain=[-1.78, 1.78, -1.0, 1.0],
    )


PRESETS = {
    "plaid": dict(
        about="the classic: (x%256, y%256, (x+y)%256)",
        exprs="x + y",
        mode="xyc",
        range_policy="wrap",
    ),
    "product": dict(
        about="x*y in the blue channel -- hyperbolic banding",
        exprs="x * y",
        mode="xyc",
        range_policy="wrap",
    ),
    "everywhere": dict(
        about="lyric video: the fold arrives on the word (needs --audio)",
        func=everywhere,
        n_bands=8,
        mode="rgb",
        space="hsv",
        domain=[-2.7, 2.7, -1.52, 1.52],
        fold=6,
        fold_turn="0.09 secs",
        fold_blend=EVERYWHERE_FOLD,
        subject=dict(mask=_EW_LYRICS.mask, edge=_EW_LYRICS.edge,
                     # white letters, dark rim, in the lower third: centerd
                     # type covers the mandala's center, and dark letters
                     # disappear into the field's own dark regions
                     fill=["0", "0", "250"], rim=(10, 8, 20), rim_alpha=1.0),
        overlay=dict(
            title="EVERYWHERE AT ONCE",
            subtitle="ONE EQUATION - EVALUATED AT EVERY POINT",
            title_in=1.5, title_hold=10.0, title_out=2.0,
            end_title="PRETTY GRAPH",
            end_subtitle="EVERYWHERE AT ONCE",
            credit="pretty_graph.py --preset everywhere",
            end_len=11.0,
            hud=False,      # the readout would fight the lyrics
        ),
    ),
    "medallion": dict(
        # The fold gives the frame a center; the subject gives it something to
        # BE. Either alone still reads as pattern -- the pair is what turns a
        # background into a composition.
        about="an 8-fold mandala with a pulsing subject at its center",
        exprs="430 r + 190{2} sin(5 theta + 3t) + 120{5} sin(9 theta - 2t)",
        # the field falls away from the middle: a subject and a background at
        # equal contrast give two focal areas and read busier, not clearer
        channels=[f"({c}) (1 - 0.5 smoothstep(1.1 r - 0.55))"
                  for c in ("c % 255", "(c + 85) % 255", "(c + 170) % 255")],
        domain=[-2.6, 2.6, -1.46, 1.46],
        fold=8,
        n_bands=8,
        subject=dict(
            # evaluated unfolded, so it stays one object in the middle
            d="r - 0.54 - 0.13{1} - 0.04 sin(6 theta + 4t)",
            fill=["(c + 128) % 255", "(c + 30) % 255", "(c + 210) % 255"],
            rim_width=0.014,
        ),
    ),
    "inverted": dict(
        about="domain-warped liquid in HSV -- built for Inverted Symphony.mp3",
        func=warped,
        n_bands=8,
        mode="rgb",
        space="hsv",
        domain=[-2.9, 2.9, -1.63, 1.63],
        overlay=dict(
            title="INVERTED SYMPHONY",
            subtitle="DOMAIN WARPING - EIGHT BANDS - HUE AS A CIRCLE",
            end_title="PRETTY GRAPH",
            end_subtitle="AN EQUATION, EVALUATED AT EVERY POINT",
            credit="pretty_graph.py --preset inverted --audio 'Inverted Symphony.mp3'",
            lines=["u = p + w L(p)",
                   "v = u + w' L(u)",
                   "H = 140 L(v) + 15 secs + 200 t"],
            values=_inverted_values,
        ),
    ),
    "psyral": dict(
        about="calm bed to 1:27, then a 33s showcase -- built for Psyral.mp3",
        **two_act(cut=86.8, tail=33.0),
    ),
    "suite": dict(
        about="five geometries crossfading across the track (needs --audio)",
        exprs=_SUITE,
        channels=["c % 255", "(2c + 128{0}) % 255", "(3c + 400t) % 255"],
        domain=[-1.78, 1.78, -1.0, 1.0],
    ),
    "bloom": dict(
        about="eight bands as angular harmonics, entering one by one (needs --audio)",
        exprs=f"300 r (1 + 0.8t) + smoothstep(3r) ({_BLOOM})",
        channels=["c % 255", "(2c + 128{0}) % 255", "(3c + 400t) % 255"],
        domain=[-1.78, 1.78, -1.0, 1.0],
    ),
    "bandlines": dict(
        about="bass steepens the stripes, treble rotates them (needs --audio)",
        exprs="({1} + {2} + {3} + {4})x + ({5} + {6} + {7} + {8})y",
        channels=["c % 255", "2 * c % 255", "3 * c % 255"],
    ),
    "harmonics": dict(
        about="one field, three channels running at 1x, 2x and 3x its value",
        exprs="x + y",
        channels=["c % 255", "2 * c % 255", "3 * c % 255"],
    ),
    "xor": dict(
        about="bitwise XOR of the coordinates, one per channel",
        exprs=["bitwise_xor(x.astype(int), y.astype(int)) % 256",
               "bitwise_and(x.astype(int), y.astype(int)) % 256",
               "bitwise_or(x.astype(int), y.astype(int)) % 256"],
        mode="rgb",
    ),
    "moire": dict(
        about="two ring gratings beating against each other",
        exprs=["127 + 127 * sin(hypot(x - 700, y - 540) / 6)",
               "127 + 127 * sin(hypot(x - 1220, y - 540) / 6)",
               "127 + 127 * sin(r / 9)"],
        mode="rgb",
        supersample=2,
    ),
    "ripples": dict(
        about="sin(x) + cos(y) through the spectrum colormap",
        exprs="sin(x) + cos(y)",
        mode="map",
        cmap="spectrum",
        range_policy="auto",
        domain=[-9.6, 9.6, -5.4, 5.4],
    ),
    "vortex": dict(
        about="angle and radius braided into a spiral",
        exprs="sin(8 * theta + 14 * log(r + 1))",
        mode="map",
        cmap="candy",
        range_policy="auto",
        domain=[-6, 6, -3.375, 3.375],
        supersample=2,
    ),
    "dunes": dict(
        about="layered sine ridges read as terrain",
        exprs="sin(x) + 0.5 * sin(2.3 * x + 1.7 * y) + 0.25 * cos(4.1 * y - x)",
        mode="map",
        cmap="terrain",
        range_policy="auto",
        domain=[-8, 8, -4.5, 4.5],
        supersample=2,
    ),
    "embers": dict(
        about="interference from seven ring sources, in fire",
        func=interference,
        mode="map",
        cmap="fire",
        range_policy="auto",
        domain=[-1.78, 1.78, -1.0, 1.0],
        supersample=2,
    ),
    "mandelbrot": dict(
        about="smooth-shaded Mandelbrot set",
        func=mandelbrot,
        mode="map",
        cmap="ice",
        range_policy="auto",
        domain=[-2.25, 0.85, -0.87, 0.87],
        supersample=2,
    ),
    "seahorse": dict(
        about="Mandelbrot, deep in seahorse valley, in bone",
        func=partial(mandelbrot, iters=800),  # a deep zoom needs the iterations
        mode="map",
        cmap="bone",
        range_policy="auto",
        domain=[-0.749428, -0.741428, 0.110759, 0.115259],
        supersample=2,
    ),
    "poles": dict(
        about="domain coloring of (z^3 - 1) / (z^2 + 1)",
        func=domain_coloring,
        mode="rgb",
        range_policy="clip",
        domain=[-2.67, 2.67, -1.5, 1.5],
        supersample=2,
    ),
}
