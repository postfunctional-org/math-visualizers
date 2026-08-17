#!/usr/bin/env python3
"""Sanity checks: `python3 test_pretty_graph.py` (also runs under pytest)."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from pretty_graph import (DEFAULT_HEIGHT, DEFAULT_WIDTH, apply_range, expand_bands,
                          implicit_multiplication, load_func, render)


def test_default_size_is_1080p():
    assert render(exprs="x + y").shape == (DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)


def test_xyc_matches_the_formula_by_hand():
    w, h = 64, 32
    got = render(exprs="x + y", width=w, height=h, mode="xyc", range_policy="wrap")
    x, y = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    want = np.stack([x % 256, y % 256, (x + y) % 256], axis=-1).astype(np.uint8)
    assert np.array_equal(got, want)


def test_range_policies():
    a = np.array([-10.0, 0.0, 128.0, 300.0])
    assert np.array_equal(apply_range(a, "clip"), [0, 0, 128, 255])
    assert np.array_equal(apply_range(a, "wrap"), [246, 0, 128, 44])
    stretched = apply_range(a, "auto")
    assert stretched[0] == 0 and stretched[-1] == 255
    # a flat field has no min..max to stretch, and must not divide by zero
    assert np.array_equal(apply_range(np.full(4, 7.0), "auto"), np.zeros(4))


def test_three_expressions_fill_three_channels():
    img = render(exprs=["0", "128", "255"], width=8, height=4)
    assert img.shape == (4, 8, 3)
    assert np.array_equal(np.unique(img.reshape(-1, 3), axis=0), [[0, 128, 255]])


def test_rgb_channels_are_written_in_terms_of_c():
    w, h = 64, 32
    got = render(exprs="x + y", channels=["c % 255", "2 * c % 255", "3 * c % 255"],
                 width=w, height=h)
    x, y = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    c = x + y
    want = np.stack([c % 255, (2 * c) % 255, (3 * c) % 255], axis=-1).astype(np.uint8)
    assert np.array_equal(got, want)


def test_rgb_channels_see_the_raw_field_not_the_range_policy():
    # c reaches the channel expressions untouched, so clipping at 255 is the
    # channels' business -- here they wrap it themselves
    flat = render(exprs="1000", channels=["c % 7", "0", "0"], width=4, height=2,
                  range_policy="clip")
    assert flat[0, 0, 0] == 1000 % 7


def test_rgb_channels_may_also_use_the_coordinates():
    img = render(exprs="x", channels=["c", "y", "0"], width=8, height=4)
    assert img[2, 5, 0] == 5 and img[2, 5, 1] == 2


def test_callable_gets_only_the_variables_it_names():
    plain = render(lambda x, y: x * 0 + 200, width=8, height=4, mode="map", cmap="gray")

    def polar(r, theta):  # keyword-only from the renderer's point of view
        return r * 0 + 200

    assert np.array_equal(plain, render(polar, width=8, height=4, mode="map", cmap="gray"))
    assert plain[0, 0, 0] == plain[0, 0, 1] == plain[0, 0, 2] == 200


def test_callable_may_return_three_channels():
    def rgb(x, y):
        return np.stack([x * 0, x * 0 + 128, x * 0 + 255])

    img = render(rgb, width=8, height=4, mode="rgb")
    assert np.array_equal(np.unique(img.reshape(-1, 3), axis=0), [[0, 128, 255]])


def test_domain_puts_positive_y_at_the_top():
    img = render(exprs="y", width=8, height=4, mode="map", cmap="gray",
                 range_policy="auto", domain=[-1, 1, -1, 1])
    assert img[0, 0, 0] == 255 and img[-1, 0, 0] == 0


def test_supersampling_keeps_the_output_size_and_averages():
    # hard-edged stripes 0.7px wide, so most pixels straddle an edge
    opts = dict(exprs="255 * (floor(x / 0.7) % 2)", width=16, height=4,
                mode="map", cmap="gray", domain=[0, 16, 0, 4])
    sharp = render(**opts)
    soft = render(**opts, supersample=4)
    assert sharp.shape == soft.shape == (4, 16, 3)
    assert set(np.unique(sharp)) == {0, 255}      # point sampling: on or off
    assert 0 < soft[0, :, 0].min() or soft[0, :, 0].max() < 255  # some gray


def test_nonfinite_values_do_not_blow_up():
    img = render(exprs="1 / (x - x)", width=8, height=4, mode="map", cmap="fire")
    assert np.isfinite(img).all()


def test_invert():
    assert render(exprs="0", width=4, height=2, mode="map", cmap="gray", invert=True).min() == 255


def test_load_func_from_file():
    f = load_func("example_function.py:swirl")
    out = f(np.array([[1.0, 2.0]]), np.array([[0.0, 0.5]]))
    assert out.shape == (1, 2) and np.isfinite(out).all()


def test_band_placeholders_become_variables():
    src, used = expand_bands("({1}+{2})x + {10}y")
    assert used == {1, 2, 10}
    assert "_band1" in src and "_band10" in src and "{" not in src
    # a placeholder is a value, so juxtaposition after it multiplies
    assert implicit_multiplication(expand_bands("{1}(x)")[0]) == "( _band1 ) * ( x )"


def test_implicit_multiplication_only_where_it_is_unambiguous():
    same = {
        "2x": "2 * x",
        "(a+b)y": "( a + b ) * y",
        "2(x+y)": "2 * ( x + y )",
        "x y": "x * y",
        "r(1+t)": "r * ( 1 + t )",   # a variable before a paren is a product
    }
    for src, want in same.items():
        assert implicit_multiplication(src) == want, src
    # calls stay calls, keywords stay keywords, numbers stay whole: nothing
    # here should gain a multiplication it did not already have
    for src in ["sin(x)", "x.astype(int)", "(x)if x>1 else(y)", "1e5*x",
                "clip(x,0,1)", "2*x**3"]:
        assert implicit_multiplication(src).count("*") == src.count("*"), src


def test_bands_default_to_a_half_without_audio():
    got = render(exprs="{1} + {2}", mode="map", cmap="gray", width=4, height=2)
    assert got[0, 0, 0] == 1  # (0.5 + 0.5) clipped into byte space


def test_band_values_reach_both_the_field_and_the_channels():
    img = render(exprs="{1} * 100", channels=["c", "{2} * 200", "0"],
                 width=4, height=2, variables={"_band1": 2.0, "_band2": 1.0})
    assert img[0, 0, 0] == 200 and img[0, 0, 1] == 200


def _square(**kw):
    """A square render centerd on the origin, so rotations are comparable."""
    return render(width=256, height=256, domain=[-2, 2, -2, 2], **kw)


def test_fold_makes_the_picture_n_fold_symmetric():
    from PIL import Image

    opts = dict(exprs="300 r + 200 sin(3 theta)", mode="map", cmap="spectrum",
                range_policy="auto")
    for n in (4, 6):
        img = Image.fromarray(_square(fold=n, **opts))
        turned = img.rotate(360.0 / n, resample=Image.BILINEAR)
        a = np.asarray(img, float)[40:216, 40:216]      # skip the edges
        b = np.asarray(turned, float)[40:216, 40:216]
        assert np.abs(a - b).mean() < 6.0, (n, np.abs(a - b).mean())
    # and without the fold that same field is nothing like its own rotation
    img = Image.fromarray(_square(**opts))
    a = np.asarray(img, float)[40:216, 40:216]
    b = np.asarray(img.rotate(90, resample=Image.BILINEAR), float)[40:216, 40:216]
    assert np.abs(a - b).mean() > 20.0


def test_subject_covers_its_inside_and_leaves_the_rest_alone():
    opts = dict(exprs="300 r", mode="map", cmap="spectrum", range_policy="auto")
    plain = _square(**opts)
    with_sub = _square(subject={"d": "r - 0.8", "fill": ["255", "0", "0"]},
                       **opts)
    h, w = plain.shape[:2]
    assert np.array_equal(plain[4, 4], with_sub[4, 4])          # corner: field
    assert tuple(with_sub[h // 2, w // 2]) == (255, 0, 0)       # center: fill
    # the boundary is antialiased rather than a hard staircase
    row = with_sub[h // 2]
    assert len(np.unique(row[:, 0])) > 8


def test_subject_stays_one_object_under_a_fold():
    # the shape is evaluated unfolded, so a mandala has one center piece and
    # not one copy per wedge
    img = _square(exprs="300 r + 200 sin(3 theta)", mode="map", cmap="gray",
                  range_policy="auto", fold=6,
                  subject={"d": "r - 0.5", "fill": ["255", "0", "0"]})
    red = (img[..., 0] > 200) & (img[..., 1] < 60)
    area = red.sum()
    expected = np.pi * (0.5 / 4 * 256) ** 2      # one disc of that radius
    assert 0.8 * expected < area < 1.25 * expected, (area, expected)


def test_hsv_primaries():
    from pretty_graph import hsv_to_rgb

    got = hsv_to_rgb(np.array([[0.0, 255, 255], [85.0, 255, 255],
                               [170.0, 255, 255], [0.0, 0, 255]]))
    assert np.allclose(got, [[255, 0, 0], [0, 255, 0], [0, 0, 255],
                             [255, 255, 255]], atol=1.5)


def test_hue_wraps_where_rgb_seams():
    # the same expression, both spaces: in rgb the mod is a cliff, in hsv it
    # is continuous, which is the whole reason the space is here
    def biggest_step(space):
        a = render(exprs="x", channels=["c % 255", "200", "230"],
                   width=520, height=8, space=space).astype(int)
        return int(np.abs(np.diff(a[4], axis=0)).sum(axis=1).max())

    assert biggest_step("rgb") > 200
    assert biggest_step("hsv") < 20


def test_hsv_hue_wraps_whatever_the_range_policy_says():
    flat = render(exprs="0", channels=["300", "255", "255"], width=4, height=2,
                  space="hsv", range_policy="clip")
    # 300 clipped would be 255 (red); wrapped it is 45 -> orange-yellow
    assert flat[0, 0, 1] > 100 and flat[0, 0, 2] < 60


def test_callables_get_the_band_array():
    def f(x, bands):
        return x * 0 + bands[1] * 100 + bands[0] * 10

    img = render(f, mode="map", cmap="gray", width=4, height=2,
                 variables={"_band1": 2.0, "_band0": 1.0})
    assert img[0, 0, 0] == 210


def test_t_runs_zero_to_one_across_the_clip():
    import audio
    import video

    a = audio.Analysis(fps=30, n_frames=101, bands=np.zeros((2, 101), np.float32),
                       level=np.zeros(101, np.float32))
    assert video.frame_variables(a, 0)["t"] == 0.0
    assert video.frame_variables(a, 50)["t"] == 0.5
    assert video.frame_variables(a, 100)["t"] == 1.0
    assert video.frame_variables(a, 30)["secs"] == 1.0
    # a single-frame clip must not divide by zero
    one = audio.Analysis(fps=30, n_frames=1, bands=np.zeros((2, 1), np.float32),
                         level=np.zeros(1, np.float32))
    assert video.frame_variables(one, 0)["t"] == 0.0


def test_stills_sit_at_the_start_of_the_track():
    img = render(exprs="t * 255 + 10", mode="map", cmap="gray", width=4, height=2)
    assert img[0, 0, 0] == 10


def _tone(path: Path) -> bool:
    """A 3-second test tone: bass for 1s, then treble. Needs ffmpeg."""
    if not shutil.which("ffmpeg"):
        return False
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-t", "1.5",
         "-i", "sine=frequency=60:sample_rate=48000", "-f", "lavfi", "-t", "1.5",
         "-i", "sine=frequency=9000:sample_rate=48000",
         "-filter_complex", "[0][1]concat=n=2:v=0:a=1", str(path)],
        check=True)
    return True


def test_audio_bands_separate_bass_from_treble():
    import audio

    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "tone.wav"
        if not _tone(wav):
            print("  (skipped: no ffmpeg)", end="")
            return
        a = audio.analyze(wav, fps=30, n_bands=4, smooth=0.0)
        assert a.n_bands == 4 and 80 <= a.n_frames <= 92
        first, second = a.n_frames // 4, 3 * a.n_frames // 4
        # band 1 owns the 60Hz half, band 4 the 9kHz half
        assert a.bands[0, first] > a.bands[3, first]
        assert a.bands[3, second] > a.bands[0, second]
        assert a.bands.min() >= 0.0 and a.bands.max() <= 1.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(tests)} passed")
