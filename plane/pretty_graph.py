#!/usr/bin/env python3
"""Color the plane with a function of x and y.

The core idea: you supply f(x, y) and every pixel of the image gets a color
derived from its coordinates and that function's value there.  The default
color mode is the "third value is the color" one:

    red   = x mod 256
    green = y mod 256
    blue  = f(x, y)

so `pretty_graph.py -e "x+y"` paints (x%256, y%256, (x+y)%256).

Expressions can also carry `{n}` placeholders, which become FFT band levels
from a music track, one value per video frame -- see audio.py and video.py.

Everything is vectorized with numpy, so expressions are evaluated once over
the whole 1920x1080 grid rather than per pixel.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import io
import keyword
import math
import re
import tokenize
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = ["render", "save", "compile_expr", "load_func", "hsv_to_rgb",
           "COLORMAPS", "MODES", "SPACES"]

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov", ".webm", ".avi")


# --------------------------------------------------------------------------
# expression environment
# --------------------------------------------------------------------------

def _build_env() -> dict:
    """Names visible inside user expressions: all of numpy's ufuncs plus friends."""
    env = {
        name: getattr(np, name)
        for name in dir(np)
        if isinstance(getattr(np, name), np.ufunc)
    }
    env.update(
        np=np,
        pi=math.pi,
        e=math.e,
        tau=math.tau,
        phi=(1 + 5 ** 0.5) / 2,
        abs=np.abs,
        int=np.int64,
        float=np.float64,
        round=np.round,
        min=np.minimum,
        max=np.maximum,
        clip=np.clip,
        where=np.where,
        sum=np.sum,
        norm=np.hypot,
        atan2=np.arctan2,
        # a couple of handy non-ufunc shapers
        lerp=lambda a, b, t: a + (b - a) * t,
        smoothstep=lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1)),
    )
    return env


EXPR_ENV = _build_env()


BAND_RE = re.compile(r"\{(\d+)\}")

# names that hold a value rather than a function, so `r(1+t)` is a product
# while `sin(x)` stays a call
VARIABLE_NAMES = frozenset(
    "x y r theta w h cx cy c t secs frame pi e tau phi".split())


def _is_variable(name: str) -> bool:
    return name in VARIABLE_NAMES or name.startswith("_band")


def expand_bands(expr: str) -> tuple[str, set[int]]:
    """`{3}` -> `(_band3)`, the level of FFT band 3 in this frame.

    Bands are numbered from 1 (lowest frequency); `{0}` is the overall
    loudness. Parenthesising the substitution keeps `{1}(x+y)` reading as a
    product rather than a call once implicit multiplication runs.
    """
    used: set[int] = set()

    def sub(m):
        used.add(int(m.group(1)))
        return f"(_band{int(m.group(1))})"

    return BAND_RE.sub(sub, expr), used


def implicit_multiplication(expr: str) -> str:
    """Let juxtaposition mean multiplication, the way math on paper does.

    `2x`, `(a+b)y` and `{1}(x)` all become products. Tokenising rather than
    pattern-matching is what keeps `sin(x)` a call, `1e5` a single number and
    `(a)if b else c` legal.
    """
    opens = {"(", "["}
    closes = {")", "]"}
    out: list[str] = []
    prev = None
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(expr).readline))
    except (tokenize.TokenError, IndentationError) as exc:
        raise SystemExit(f"cannot parse expression {expr!r}: {exc}")

    for tok in toks:
        if tok.type in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER,
                        tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT):
            continue
        s = tok.string
        if prev is not None:
            p, pt = prev
            left = pt == tokenize.NUMBER or p in closes or (
                pt == tokenize.NAME and not keyword.iskeyword(p))
            right = (tok.type == tokenize.NUMBER
                     or (tok.type == tokenize.NAME and not keyword.iskeyword(s))
                     or s in opens)
            # `sin(` is a call; `r(` can only be a product
            call = pt == tokenize.NAME and s in opens and not _is_variable(p)
            if left and right and not call:
                out.append("*")
        out.append(s)
        prev = (s, tok.type)
    return " ".join(out)


def compile_expr(expr: str):
    """Turn a source string into a callable of the coordinate variables.

    The expression sees x, y, r, theta, w, h, cx, cy, any `{n}` band values
    and the numpy namespace. This is a plain eval() -- it is not a sandbox,
    so don't feed it strings from anywhere you wouldn't accept `python -c`.
    """
    source, bands = expand_bands(expr)
    code = compile(implicit_multiplication(source), "<expr>", "eval")

    def f(**vars_):
        # division by zero and friends are legitimate here -- they become inf
        # or nan, and render() maps those onto the ends of the range
        with np.errstate(all="ignore"):
            return eval(code, {"__builtins__": __builtins__}, {**EXPR_ENV, **vars_})

    f.source = expr
    f.bands = bands
    return f


def load_func(spec: str):
    """Load a callable from `path/to/file.py:name` (or `module:name`)."""
    if ":" in spec:
        target, name = spec.rsplit(":", 1)
    else:
        target, name = spec, "f"

    path = Path(target)
    if path.exists():
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    try:
        return getattr(module, name)
    except AttributeError:
        raise SystemExit(f"{spec}: no attribute {name!r} in {target}")


# --------------------------------------------------------------------------
# colormaps
# --------------------------------------------------------------------------

def _gradient(*stops):
    """Build a colormap from evenly spaced RGB stops (0-255 each)."""
    table = np.array(stops, dtype=np.float64)

    def cmap(t):  # t in [0, 1]
        pos = np.clip(t, 0, 1) * (len(table) - 1)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, len(table) - 1)
        frac = (pos - lo)[..., None]
        return table[lo] * (1 - frac) + table[hi] * frac

    return cmap


def _hsv_cmap(t):
    """t in [0,1] -> full-saturation hue sweep."""
    h = (np.clip(t, 0, 1) * 6.0) % 6.0
    i = np.floor(h).astype(np.int64)
    f = h - i
    p, q = np.zeros_like(f), 1 - f
    rgb = np.stack(
        [
            np.choose(i, [np.ones_like(f), q, p, p, f, np.ones_like(f)]),
            np.choose(i, [f, np.ones_like(f), np.ones_like(f), q, p, p]),
            np.choose(i, [p, p, f, np.ones_like(f), np.ones_like(f), q]),
        ],
        axis=-1,
    )
    return rgb * 255.0


COLORMAPS = {
    "gray": _gradient((0, 0, 0), (255, 255, 255)),
    "fire": _gradient((0, 0, 0), (140, 0, 0), (255, 90, 0), (255, 210, 60), (255, 255, 235)),
    "ice": _gradient((2, 4, 20), (12, 60, 120), (60, 160, 210), (190, 240, 255)),
    "hue": _hsv_cmap,
    "spectrum": _gradient(
        (30, 0, 60), (0, 60, 180), (0, 180, 170), (150, 220, 60), (255, 200, 40), (230, 60, 60)
    ),
    "bone": _gradient((10, 10, 18), (90, 100, 130), (180, 195, 210), (255, 255, 250)),
    "candy": _gradient((25, 10, 45), (120, 40, 160), (235, 80, 150), (255, 190, 120), (255, 250, 210)),
    "terrain": _gradient((16, 40, 90), (30, 110, 170), (200, 200, 140), (60, 130, 60), (120, 90, 60), (250, 250, 250)),
}


def resolve_cmap(name: str):
    """Built-in colormap, or `mpl:<name>` to borrow one from matplotlib."""
    if name.startswith("mpl:"):
        import matplotlib  # optional dependency

        base = matplotlib.colormaps[name[4:]]
        return lambda t: base(np.clip(t, 0, 1))[..., :3] * 255.0
    if name not in COLORMAPS:
        raise SystemExit(f"unknown colormap {name!r} (have: {', '.join(COLORMAPS)}, or mpl:<name>)")
    return COLORMAPS[name]


MODES = ("xyc", "map", "rgb")
SPACES = ("rgb", "hsv")


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Read three byte-space channels as hue, saturation and value.

    Hue is a circle, so `c % 255` -- the wrap this whole tool is built on --
    is *continuous* here. The same expression that puts a hard seam in every
    RGB channel comes back as an endless smooth cycle through the spectrum,
    which is the reason to reach for this space rather than a nicer palette.
    """
    h = np.mod(hsv[..., 0], 255.0) * (6.0 / 255.0)
    s = np.clip(hsv[..., 1], 0.0, 255.0) / 255.0
    v = np.clip(hsv[..., 2], 0.0, 255.0) / 255.0
    i = np.floor(h).astype(np.int64) % 6
    f = h - np.floor(h)
    p, q, w = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return np.stack([np.choose(i, [v, q, p, p, w, v]),
                     np.choose(i, [w, v, v, q, p, p]),
                     np.choose(i, [p, p, w, v, v, q])], axis=-1) * 255.0


# --------------------------------------------------------------------------
# range policies -- everything lives in byte space (0..255) before packing
# --------------------------------------------------------------------------

def apply_range(a: np.ndarray, policy: str) -> np.ndarray:
    if policy == "wrap":
        return np.mod(a, 256.0)
    if policy == "clip":
        return np.clip(a, 0.0, 255.0)
    if policy == "auto":
        lo, hi = np.nanmin(a), np.nanmax(a)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
            return np.zeros_like(a)
        return (a - lo) / (hi - lo) * 255.0
    raise SystemExit(f"unknown range policy {policy!r}")


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

_GRID_CACHE: dict = {}


def grid_vars(width, height, domain, ss) -> dict:
    """The coordinate variables, cached -- video reuses them every frame.

    r and theta cost more than the whole rest of a frame, and none of these
    change while only the band values move, so one entry is kept alive.
    """
    key = (width, height, tuple(domain) if domain else None, ss)
    hit = _GRID_CACHE.get(key)
    if hit is None:
        x, y = _coords(width, height, domain, ss)
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
        hit = dict(x=x, y=y, w=float(width), h=float(height), cx=cx, cy=cy,
                   r=np.hypot(x - cx, y - cy), theta=np.arctan2(y - cy, x - cx))
        _GRID_CACHE.clear()  # ~130MB at 1080p; one is plenty
        _GRID_CACHE[key] = hit
    return dict(hit)


def fold_coords(vars_: dict, n: int, turn: float = 0.0, blend=1.0) -> dict:
    """Fold the plane into one mirrored wedge of 2pi/n -- a kaleidoscope.

    Everything downstream is unchanged: the field is simply evaluated at the
    folded coordinates, so any picture in the file becomes an n-fold mandala
    for the cost of one coordinate transform. Symmetry is what manufactures a
    center; without it a field is the same everywhere and reads as wallpaper.

    Derived from the cached base grid rather than rebuilt, so an animated
    `turn` costs two trig passes instead of a whole grid.
    """
    if not n or n < 1:
        return vars_
    w = 2.0 * math.pi / n
    turn = np.asarray(turn, dtype=np.float64)
    th = np.mod(vars_["theta"] - turn + w / 2, w) - w / 2
    th = np.abs(th) + turn          # mirror inside the wedge, then rotate back
    r = vars_["r"]
    fx = vars_["cx"] + r * np.cos(th)
    fy = vars_["cy"] + r * np.sin(th)

    # `blend` morphs between the plain plane and the folded one, so a mandala
    # can arrive rather than switch on. Interpolating position rather than
    # angle keeps it well behaved: lerping theta would have to cross the
    # branch cut, and points would swing the long way round.
    out = dict(vars_)
    blend = np.asarray(blend, dtype=np.float64)
    if np.all(blend >= 0.999):
        out["x"], out["y"], out["theta"] = fx, fy, th
        return out
    x = vars_["x"] + (fx - vars_["x"]) * blend
    y = vars_["y"] + (fy - vars_["y"]) * blend
    out["x"], out["y"] = x, y
    out["r"] = np.hypot(x - vars_["cx"], y - vars_["cy"])
    out["theta"] = np.arctan2(y - vars_["cy"], x - vars_["cx"])
    return out


def _coords(width, height, domain, ss):
    """Coordinate grids of shape (height*ss, width*ss)."""
    W, H = width * ss, height * ss
    if domain is None:
        # x is the pixel index; supersamples straddle it symmetrically, so
        # ss=1 lands exactly on the integer coordinate
        off = (ss - 1) / (2 * ss)
        xs = np.arange(W, dtype=np.float64) / ss - off
        ys = np.arange(H, dtype=np.float64) / ss - off
    else:
        x0, x1, y0, y1 = domain
        # sample pixel centers, and put +y at the top like a math plot
        xs = x0 + (np.arange(W) + 0.5) * (x1 - x0) / W
        ys = y1 - (np.arange(H) + 0.5) * (y1 - y0) / H
    return np.meshgrid(xs, ys)


def _composite_subject(rgb, subject, base, kwargs, call, space,
                       domain, width, ss):
    """Lay a signed-distance shape over the field: interior, edge, occlusion.

    A field alone has no figure and no ground -- it is the same everywhere,
    which is what makes it read as a background. An SDF gives the frame the
    three things it is missing at once: a boundary, an inside that is shaded
    differently, and something that *covers* what is behind it.

    The shape is evaluated in unfolded coordinates, so it stays one object at
    the center of a mandala instead of being kaleidoscoped along with the
    field.
    """
    cfg = subject if isinstance(subject, dict) else {"d": subject}

    # `call` closes over kwargs, so swap the coordinates under it: the subject
    # is evaluated unfolded while everything else it can see stays put
    inner = dict(base)
    inner.update({k: v for k, v in kwargs.items()
                  if k not in ("x", "y", "r", "theta")})
    kwargs.clear()
    kwargs.update(inner)

    def step(u):
        u = np.clip(u, 0.0, 1.0)
        return u * u * (3 - 2 * u)

    # one pixel in the field's own units, so edges antialias without tuning
    px = ((domain[1] - domain[0]) / (width * ss)) if domain else 1.0
    soft = float(cfg.get("soft", 1.6 * px))
    rim_w = float(cfg.get("rim_width", 3.0 * px))

    if cfg.get("mask") is not None:
        # a coverage mask straight from a rasteriser -- glyphs arrive this way,
        # already antialiased and with a stroked outline, which beats sampling
        # a distance field finely enough to keep their corners
        inside = np.broadcast_to(np.asarray(call(cfg["mask"]), np.float64),
                                 base["x"].shape)
        edge_cov = cfg.get("edge")
        edge = (np.broadcast_to(np.asarray(call(edge_cov), np.float64),
                                base["x"].shape)
                if edge_cov is not None else None)
        d = 0.5 - inside          # a usable gradient for `d`-shaded fills
    else:
        d_src = cfg["d"]
        d_fn = compile_expr(d_src) if isinstance(d_src, str) else d_src
        d = np.broadcast_to(np.asarray(call(d_fn), dtype=np.float64),
                            base["x"].shape)
        inside = step(0.5 - d / max(soft, 1e-9))
        edge = None
    kwargs["d"] = d

    fill = cfg.get("fill")
    if fill:
        chans = [compile_expr(c) if isinstance(c, str) else c for c in fill]
        # the fill is written as color, not as a field, so it clips rather
        # than following --range: `auto` would normalize a constant channel
        # to zero and paint every solid fill black
        pol = ("wrap", "clip", "clip") if space == "hsv" else ("clip",) * 3
        body = np.stack(
            [apply_range(np.broadcast_to(call(c), base["x"].shape), pol[i])
             for i, c in enumerate(chans)], axis=-1)
        if space == "hsv":
            body = hsv_to_rgb(body)
    else:  # a plain silhouette: the field, held back so the shape reads
        body = rgb * float(cfg.get("dim", 0.42))

    out = rgb + (body - rgb) * inside[..., None]

    rim = cfg.get("rim", (255, 255, 255))
    if rim is not None:
        if edge is None and rim_w > 0:
            edge = step(0.5 + (rim_w - np.abs(d)) / max(soft, 1e-9))
        if edge is not None:
            edge = edge * float(cfg.get("rim_alpha", 0.9))
            out = out + (np.asarray(rim, np.float64) - out) * edge[..., None]
    return out


def render(
    func=None,
    *,
    exprs=None,
    channels=None,
    variables=None,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    mode="xyc",
    space="rgb",
    cmap="fire",
    range_policy="clip",
    domain=None,
    fold=None,
    fold_turn=0.0,
    fold_blend=1.0,
    subject=None,
    supersample=1,
    invert=False,
):
    """Evaluate a function over the plane and return an (H, W, 3) uint8 array.

    Exactly one of `func` (a callable, or list of three callables) or `exprs`
    (a source string, or list of three source strings) should be given.

    `channels` is three expressions (or callables) for red, green and blue,
    each written in terms of `c` -- the value of the scalar function at that
    pixel -- so f decides the shape and these decide the color.

    `variables` adds names to the expression namespace: the `_band<n>` values
    behind `{n}`, and `t` (0..1 across the clip), `secs` and `frame` while
    rendering video. A still gets t = secs = frame = 0.

    mode:
      xyc  -- red = x mod 256, green = y mod 256, blue = f(x, y)
      map  -- f(x, y) run through a colormap
      rgb  -- f returns three channels (or three expressions were given)

    space is "rgb" or "hsv"; under hsv the three channels are hue, saturation
    and value, and hue always wraps because it is circular.
    """
    if space not in SPACES:
        raise SystemExit(f"unknown color space {space!r} (rgb or hsv)")
    if exprs is not None:
        if isinstance(exprs, str):
            exprs = [exprs]
        func = [compile_expr(s) for s in exprs]
        if len(func) == 1:
            func = func[0]
        elif len(func) == 3:
            mode = "rgb"
        else:
            raise SystemExit("give 1 expression (a scalar field) or 3 (one per channel)")
    if func is None:
        raise SystemExit("nothing to render: pass a function or an expression")
    if channels is not None:
        if len(channels) != 3:
            raise SystemExit("--rgb takes exactly three expressions: red, green, blue")
        if isinstance(func, (list, tuple)):
            raise SystemExit("--rgb needs a single scalar function to feed it, not three")
        channels = [compile_expr(ch) if isinstance(ch, str) else ch for ch in channels]

    ss = max(1, int(supersample))
    kwargs = grid_vars(width, height, domain, ss)
    if variables:
        kwargs.update(variables)
    base = kwargs                       # unfolded, for the subject to sit in
    if fold:
        # the turn may be an expression, so a video can rotate the mandala:
        # it is evaluated after the frame's variables are in scope
        turn, blend = fold_turn, fold_blend
        if isinstance(turn, str):
            turn = compile_expr(turn)(**kwargs)
        if isinstance(blend, str):
            blend = compile_expr(blend)(**kwargs)
        kwargs = fold_coords(kwargs, int(fold), turn, blend)
    x, y = kwargs["x"], kwargs["y"]
    # a still is the first frame of a video that was never made: it sits at
    # the start of the track, and without audio every band sits at 0.5, which
    # is about where a normalized band averages out over one
    kwargs.setdefault("t", 0.0)
    kwargs.setdefault("secs", 0.0)
    kwargs.setdefault("frame", 0.0)
    for fn in [func, *(func if isinstance(func, (list, tuple)) else []), *(channels or [])]:
        for i in getattr(fn, "bands", ()):
            kwargs.setdefault(f"_band{i}", 0.5)
    # `{n}` is the expression spelling; a callable that wants to loop over the
    # spectrum takes `bands` instead, indexed the same way -- bands[0] is the
    # overall level, bands[1] the lowest band
    if "bands" not in kwargs:
        idx = sorted(int(k[5:]) for k in kwargs if k.startswith("_band"))
        kwargs["bands"] = np.array(
            [kwargs.get(f"_band{i}", 0.5) for i in range(max(idx, default=0) + 1)]
            if idx else [], dtype=np.float64)

    def call(fn):
        # hand each callable only the variables it actually asks for, so a
        # plain `def f(x, y)` works as well as one that wants r and theta
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return np.asarray(fn(x, y), dtype=np.float64)
        if any(p.kind is p.VAR_KEYWORD for p in params.values()):
            return np.asarray(fn(**kwargs), dtype=np.float64)
        if any(p.kind is p.POSITIONAL_ONLY for p in params.values()):
            return np.asarray(fn(x, y), dtype=np.float64)
        return np.asarray(fn(**{k: v for k, v in kwargs.items() if k in params}),
                          dtype=np.float64)

    # under hsv the first channel is a hue, which is circular: it wraps rather
    # than clipping whatever the policy says, or the seam the space exists to
    # avoid comes straight back
    policies = (("wrap", range_policy, range_policy) if space == "hsv"
                else (range_policy,) * 3)

    def to_grid(a, ch=0):
        # a constant expression like "128" evaluates to a scalar; fan it out
        return apply_range(np.broadcast_to(a, x.shape), policies[ch])

    if channels is not None:
        # the scalar field reaches the channel expressions raw, as `c`, so
        # that they -- not the range policy -- decide how it becomes color
        kwargs["c"] = np.broadcast_to(call(func), x.shape)
        rgb = np.stack([to_grid(call(ch), i) for i, ch in enumerate(channels)],
                       axis=-1)
    elif isinstance(func, (list, tuple)):
        rgb = np.stack([to_grid(call(fn), i) for i, fn in enumerate(func)],
                       axis=-1)
    else:
        out = call(func)
        channels_first = out.ndim == 3 and out.shape[0] == 3
        channels_last = out.ndim == 3 and out.shape[-1] == 3
        if channels_first or channels_last:  # the callable produced RGB itself
            planes = out if channels_first else np.moveaxis(out, -1, 0)
            rgb = np.stack([to_grid(p, i) for i, p in enumerate(planes)], axis=-1)
        elif mode == "map":
            # a colormap already emits RGB, so the space does not apply
            rgb = resolve_cmap(cmap)(to_grid(out, 2) / 255.0)
            space = "rgb"
        else:  # xyc: the coordinates are the first two channels
            rgb = np.stack([np.mod(x, 256.0), np.mod(y, 256.0),
                            to_grid(out, 2)], axis=-1)

    if space == "hsv":
        rgb = hsv_to_rgb(rgb)

    if subject:
        rgb = _composite_subject(rgb, subject, base, kwargs, call,
                                 space, domain, width, ss)

    if invert:
        rgb = 255.0 - rgb

    if ss > 1:  # box-filter the supersampled buffer back down
        rgb = rgb.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))

    rgb = np.nan_to_num(rgb, nan=0.0, posinf=255.0, neginf=0.0).clip(0, 255)
    return np.rint(rgb).astype(np.uint8)


def save(rgb: np.ndarray, path) -> Path:
    path = Path(path)
    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(path)
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

EPILOG = """\
examples:
  # the (x%256, y%256, (x+y)%256) plane
  pretty_graph.py -e "x+y"

  # one expression per channel
  pretty_graph.py -e "x%256" -e "y%256" -e "(x*y)%256"

  # one field, colored by three expressions in its value c
  pretty_graph.py -e "x+y" --rgb "c%255" "2*c%255" "3*c%255"

  # a scalar field through a colormap, on a math domain
  pretty_graph.py -e "sin(x)+cos(y)" -m map -c spectrum -d -8 8 --range auto

  # a callable from a file: `def f(x, y): ...`
  pretty_graph.py --func example_function.py:swirl -m map -c candy -d -3 3 --range auto

  # one of the ready-made pictures, at 4K
  pretty_graph.py --preset poles -s 3840x2160 --ss 2

  # hue is circular, so the mod that seams in rgb is smooth here
  pretty_graph.py -e "500 r" --rgb "c%255" "210" "240" --hsv -d -3 3

  # a music video: eight FFT bands steering the multipliers on x and y
  pretty_graph.py -e "({1}+{2}+{3}+{4})x + ({5}+{6}+{7}+{8})y" \\
      --rgb "c%255" "2*c%255" "3*c%255" --audio song.mp3 -o song.mp4
"""


def _overlay(cfg):
    """Build an Overlay if anything was asked for, else None."""
    if not cfg:
        return None
    import overlay as overlay_mod

    return overlay_mod.Overlay(**cfg)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="pretty_graph.py",
        description="Color the whole plane with a function of x and y.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-e", "--expr", action="append", metavar="EXPR",
                   help="expression in x and y; give once for a scalar field, "
                        "or three times for R, G, B")
    p.add_argument("--rgb", nargs=3, metavar=("R", "G", "B"),
                   help="three expressions in c -- the value of -e/--func at that "
                        "pixel -- giving the red, green and blue channels")
    p.add_argument("--func", metavar="FILE.py:NAME",
                   help="import a callable f(x, y) instead of using -e")
    p.add_argument("-o", "--out", default="out.png", help="output image (default: out.png)")
    p.add_argument("-s", "--size", default=f"{DEFAULT_WIDTH}x{DEFAULT_HEIGHT}",
                   metavar="WxH", help="image size (default: 1920x1080)")
    p.add_argument("-m", "--mode", choices=MODES,
                   help="xyc: (x%%256, y%%256, f); map: f through a colormap; "
                        "rgb: f gives three channels (default: xyc)")
    p.add_argument("--hsv", action="store_const", const="hsv", dest="space",
                   help="read the three channels as hue, saturation and value; "
                        "hue is circular, so %% wraps seamlessly instead of "
                        "putting a hard seam in every channel")
    p.add_argument("-c", "--cmap",
                   help=f"colormap for -m map: {', '.join(COLORMAPS)}, or mpl:<name>")
    p.add_argument("--range", dest="range_policy",
                   choices=("clip", "wrap", "auto"),
                   help="how to fit values into 0-255: clip, wrap (mod 256), "
                        "or auto (stretch min..max) (default: clip)")
    p.add_argument("-d", "--domain", nargs="+", type=float, metavar="V",
                   help="math coordinates instead of pixel coordinates: "
                        "XMIN XMAX [YMIN YMAX] (y derived from aspect if omitted)")
    p.add_argument("--fold", type=int, metavar="N",
                   help="fold the plane into N mirrored wedges: any picture "
                        "in the file becomes an N-fold mandala")
    p.add_argument("--fold-turn", default=None, metavar="RAD",
                   help="rotate the fold's axis; may be an expression, "
                        "so `0.15 secs` turns the mandala as it plays")
    p.add_argument("--fold-blend", default=None, metavar="K",
                   help="0 is the plain plane, 1 fully folded; may be an "
                        "expression, so the mandala can arrive on a beat")
    p.add_argument("--sdf", metavar="EXPR",
                   help="a signed-distance expression, negative inside: draws "
                        "a shape over the field with an edge and an interior")
    p.add_argument("--sdf-fill", nargs=3, metavar=("A", "B", "C"),
                   help="three channel expressions for inside the shape; they "
                        "also see `d`, the distance")
    p.add_argument("--sdf-rim", type=float, metavar="W",
                   help="rim width in field units (0 for no edge)")
    p.add_argument("--ss", "--supersample", dest="ss", type=int, metavar="N",
                   help="render NxN samples per pixel and average (antialiasing)")
    p.add_argument("--invert", action="store_true", help="invert the final colors")

    snd = p.add_argument_group(
        "music",
        "with --audio, {1}, {2}, ... in any expression become FFT band levels "
        "in 0..1 ({1} lowest, {0} overall loudness). If -o names a video file "
        "the whole track is rendered; otherwise you get a still of one frame.")
    snd.add_argument("--audio", metavar="FILE", help="music to drive the bands")
    snd.add_argument("--fps", type=int, default=30, help="video frame rate (default: 30)")
    snd.add_argument("--bands", type=int, metavar="N",
                     help="how many bands to split the spectrum into "
                          "(default: the highest {n} used)")
    snd.add_argument("--start", type=float, default=0.0, metavar="SEC",
                     help="skip this far into the track")
    snd.add_argument("--duration", type=float, metavar="SEC",
                     help="render only this many seconds")
    snd.add_argument("--at", type=float, metavar="SEC",
                     help="for a still: which moment of the clip to show, "
                          "including where t has got to (default: its start)")
    snd.add_argument("--smooth", type=float, default=0.12, metavar="SEC",
                     help="band release time; 0 is raw and jittery (default: 0.12)")
    snd.add_argument("--title", help="title card text, over the opening footage")
    snd.add_argument("--subtitle", help="second line of the title card")
    snd.add_argument("--end-title", help="end card text, over the closing footage")
    snd.add_argument("--end-subtitle", help="second line of the end card")
    snd.add_argument("--credit", help="small line under the end card")
    snd.add_argument("--no-overlay", action="store_true",
                     help="drop the cards and readout a preset asks for")
    snd.add_argument("--no-hud", action="store_true",
                     help="drop the equation/values readout a preset asks for")
    snd.add_argument("--crf", type=int, default=18, help="x264 quality, lower is better")
    snd.add_argument("--enc-preset", default="medium", help="x264 speed preset")
    p.add_argument("--preset", help="render a named preset from presets.py")
    p.add_argument("--list-presets", action="store_true", help="list the presets and exit")
    args = p.parse_args(argv)

    if args.list_presets:
        from presets import PRESETS
        width = max(len(k) for k in PRESETS)
        for name, cfg in PRESETS.items():
            print(f"{name:<{width}}  {cfg.get('about', '')}")
        return 0

    try:
        width, height = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        p.error(f"bad --size {args.size!r}, want e.g. 1920x1080")

    # preset values fill in first, then anything named explicitly on the command
    # line overrides them, then the built-in defaults cover what is left.
    opts = dict(width=width, height=height, invert=args.invert)
    func = exprs = None
    preset_bands = None
    ov_cfg: dict = {}

    if args.preset:
        from presets import PRESETS

        if args.preset not in PRESETS:
            p.error(f"unknown preset {args.preset!r} (try --list-presets)")
        cfg = dict(PRESETS[args.preset])
        cfg.pop("about", None)
        exprs = cfg.pop("exprs", None)
        func = cfg.pop("func", None)
        # a callable has no {n} placeholders to count, so a preset built round
        # one has to say how much spectrum it wants
        preset_bands = cfg.pop("n_bands", None)
        ov_cfg = dict(cfg.pop("overlay", None) or {})
        opts.update(cfg)
        if args.expr:  # -e alongside --preset borrows the preset's styling
            exprs, func = args.expr, None
    elif args.func:
        func = load_func(args.func)
    elif args.expr:
        exprs = args.expr
    else:
        p.error("give -e/--expr, --func, or --preset")

    for key, value in (("mode", args.mode), ("cmap", args.cmap),
                       ("space", args.space),
                       ("range_policy", args.range_policy),
                       ("supersample", args.ss), ("channels", args.rgb),
                       ("fold", args.fold), ("fold_turn", args.fold_turn),
                       ("fold_blend", args.fold_blend)):
        if value is not None:
            opts[key] = value

    if args.sdf:
        sub = dict(opts.get("subject") or {})
        sub["d"] = args.sdf
        if args.sdf_fill:
            sub["fill"] = list(args.sdf_fill)
        if args.sdf_rim is not None:
            sub["rim_width"] = args.sdf_rim
        opts["subject"] = sub

    if args.domain:
        d = args.domain
        if len(d) == 2:
            span = (d[1] - d[0]) * height / width / 2
            d = [d[0], d[1], -span, span]
        elif len(d) != 4:
            p.error("--domain takes 2 values (XMIN XMAX) or 4 (XMIN XMAX YMIN YMAX)")
        opts["domain"] = d

    # how many bands to split the spectrum into: enough for the highest {n}
    sources = list(exprs or []) if not isinstance(exprs, str) else [exprs]
    sources += list(opts.get("channels") or [])
    used = set()
    for s in sources:
        if isinstance(s, str):
            used |= expand_bands(s)[1]
    top = max(used, default=0)
    n_bands = args.bands or preset_bands or max(top, 1)
    if top > n_bands:
        p.error(f"expression uses {{{top}}} but --bands is {n_bands}")

    is_video = Path(args.out).suffix.lower() in VIDEO_SUFFIXES
    if is_video and not args.audio:
        p.error(f"{args.out} is a video, which needs --audio to set its length")

    for key, value in (("title", args.title), ("subtitle", args.subtitle),
                       ("end_title", args.end_title),
                       ("end_subtitle", args.end_subtitle),
                       ("credit", args.credit)):
        if value is not None:
            ov_cfg[key] = value
    if args.no_overlay:
        ov_cfg = {}
    if args.no_hud:
        ov_cfg["hud"] = False

    if is_video:
        import video as video_mod

        video_mod.render_video(args.out, args.audio, fps=args.fps, n_bands=n_bands,
                               start=args.start, duration=args.duration,
                               smooth=args.smooth, crf=args.crf,
                               enc_preset=args.enc_preset,
                               overlay=_overlay(ov_cfg),
                               func=func, exprs=exprs, **opts)
        print(f"{args.out}")
        return 0

    if args.audio:  # a still is one frame of the video, rendered the same way
        import audio as audio_mod
        import video as video_mod

        # analyzed over the same span the video would use -- band levels are
        # percentile-normalized against the track, so a short window would
        # rescale them into something the video never shows
        a = audio_mod.analyze(args.audio, fps=args.fps, n_bands=n_bands,
                              offset=args.start, duration=args.duration,
                              smooth=args.smooth)
        i = 0 if args.at is None else round((args.at - args.start) * args.fps)
        i = max(0, min(i, a.n_frames - 1))
        opts["variables"] = video_mod.frame_variables(a, i)
        print(f"frame {i} at {args.start + i / args.fps:.1f}s   "
              + "  ".join(f"{{{k}}}={v:.2f}" for k, v in enumerate(a.bands[:, i], 1))
              + f"   t={opts['variables']['t']:.2f}")
    elif used:
        print("no --audio, so every {n} sits at 0.5 and t at 0")

    rgb = render(func, exprs=exprs, **opts)
    path = save(rgb, args.out)
    ss = opts.get("supersample", 1)
    print(f"{path}  {width}x{height}" + (f"  ({ss}x supersampled)" if ss > 1 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
