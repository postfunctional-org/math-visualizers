"""Render every scene, cut the finale, concat, then mux narration + music.

The finale is deliberately decoupled from the narration: the bed under the
explanation sits at 0.09 and is inaudible, so it is crossfaded out and the
finale brought in from its own point in the song. Footage and finale audio are
cut from the SAME offset, so they stay in sync with each other -- and every
second added to the script comes out of the middle, not out of the ending.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import scenes
from common import FPS, Writer

HERE = Path(__file__).resolve().parent
# Source track and rendered footage are not in the repo (big and regenerable);
# drop them alongside pretty_graph.py, or re-render with `--preset psyral`.
ROOT = HERE.parent
SONG = ROOT / "Psyral.mp3"
FOOTAGE = ROOT / "Psyral - pretty graph.mp4"
BUILD = HERE / "build"
AUDIO = HERE / "audio"
OUT = HERE / "pretty_graph_explained.mp4"

PAUSE = {"01_hook": 0.8, "02_mechanism": 0.9, "03_variations": 0.8,
         "04_sound": 0.8, "05_link": 0.9, "06_result": 0.5}
TITLE_D, END_D = 4.6, 3.2

# The music turns at 86.8s -- the same instant the preset's showcase begins --
# so the finale is cut there and runs to the end of the track.
FIN_SONG_AT = 86.8
FINALE_D = 32.8
SHOW_TAIL = 33.0      # the preset's showcase window, for the label weights
TAIL_FADE = 1.2       # footage fades to black under the end card
XFADE = 1.2           # bed out / finale in
LEAD = 0.25           # narration starts this far into its scene
BED = 0.09


def analyze(start, seconds, fps, n_spec=48, n_band=8):
    """Band levels from the real audio.py, plus the naive version for contrast."""
    sys.path.insert(0, str(ROOT))
    import audio as A

    y = A.decode(SONG, A.SR, start, seconds)
    hop = A.SR // fps
    n = max(1, len(y) // hop)
    S = A._stft(y, hop, n)
    freqs = np.fft.rfftfreq(A.N_FFT, 1.0 / A.SR)
    peak = float(S.max())

    def bandify(nb):
        edges = np.geomspace(A.BAND_LO, A.BAND_HI, nb + 1)
        out = np.empty((nb, n), np.float32)
        for i in range(nb):
            m = (freqs >= edges[i]) & (freqs < edges[i + 1])
            if not m.any():
                m = np.zeros_like(freqs, bool)
                m[np.argmin(np.abs(freqs - edges[i]))] = True
            out[i] = A._db(S[m].mean(axis=0), peak)
        return out

    raw = bandify(n_band)
    shape = raw - raw.mean(axis=0, keepdims=True)
    loud = raw.mean(axis=0)
    bands = np.stack([A._norm(0.78 * shape[i] + 0.22 * loud)
                      for i in range(n_band)])
    bands = A._envelope(bands.astype(np.float32), fps, 0.12)
    # The same bands graded against silence: absolute level on ONE shared
    # scale, so loudness is left in. Normalizing each band separately would
    # take the common component straight back out and quietly disprove the
    # caveat the scene is making.
    glo, ghi = np.percentile(raw, 8), np.percentile(raw, 97)
    naive = np.clip((raw - glo) / max(ghi - glo, 1e-9), 0, 1)
    naive = A._envelope(naive.astype(np.float32), fps, 0.12)

    spec = np.stack([A._norm(r) for r in bandify(n_spec)])
    seg = y[:A.SR * 3]
    seg = seg / max(float(np.abs(seg).max()), 1e-9)
    return {"bands": bands.T, "naive": naive.T, "spec": spec.T,
            "wave": seg[::14][:900]}


def render_scenes(durs, only):
    BUILD.mkdir(exist_ok=True)
    aud = analyze(44.0, 46.0, FPS)          # an active stretch of the track
    jobs = [
        ("00_title", TITLE_D, lambda w, d: scenes.title(w, d, FPS)),
        ("01_hook", durs["01_hook"], lambda w, d: scenes.hook(w, d, FPS)),
        ("02_mechanism", durs["02_mechanism"],
         lambda w, d: scenes.mechanism(w, d, FPS)),
        ("03_variations", durs["03_variations"],
         lambda w, d: scenes.variations(w, d, FPS)),
        ("04_sound", durs["04_sound"], lambda w, d: scenes.sound(w, d, FPS, aud)),
        ("05_link", durs["05_link"], lambda w, d: scenes.link(w, d, FPS, aud)),
        # the dissolve runs the footage up TO the finale's start, so the two
        # scenes are continuous instead of replaying the same seconds twice
        ("06_result", durs["06_result"],
         lambda w, d: scenes.result(w, d, FPS, aud, FOOTAGE,
                                    FIN_SONG_AT - scenes.RESULT_DISSOLVE)),
        ("07_finale", FINALE_D,
         lambda w, d: scenes.finale(w, d, FPS, FOOTAGE, FIN_SONG_AT,
                                    TAIL_FADE, FIN_SONG_AT, SHOW_TAIL)),
        ("08_end", END_D, lambda w, d: scenes.endcard(w, d, FPS)),
    ]
    for name, dur, fn in jobs:
        if only and name not in only:
            continue
        print(f"  {name:14s} {dur:5.2f}s ...", end="", flush=True)
        wr = Writer(BUILD / f"{name}.mp4")
        fn(wr, dur)
        wr.close()
        print(" done", flush=True)


def main():
    meta = json.loads((AUDIO / "durations.json").read_text())
    durs = {k: meta[k] + PAUSE[k] for k in PAUSE}
    order = ["00_title", "01_hook", "02_mechanism", "03_variations",
             "04_sound", "05_link", "06_result", "07_finale", "08_end"]
    length = {"00_title": TITLE_D, "07_finale": FINALE_D, "08_end": END_D}
    length.update(durs)
    starts, acc = {}, 0.0
    for k in order:
        starts[k] = acc
        acc += length[k]
    total = acc
    finale_at = starts["07_finale"]
    print(f"timeline {total:.2f}s | finale at {finale_at:.2f}s "
          f"(song {FIN_SONG_AT:.1f}-{FIN_SONG_AT + FINALE_D:.1f}) "
          f"| end card {starts['08_end']:.2f}s")
    for k in order:
        print(f"    {k:14s} {starts[k]:7.2f} +{length[k]:6.2f}")

    if "--mux-only" not in sys.argv:
        only = [a for a in sys.argv[1:] if not a.startswith("--")]
        print("rendering scenes:")
        render_scenes(durs, only)

    lst = BUILD / "concat.txt"
    lst.write_text("".join(f"file '{(BUILD / (k + '.mp4')).resolve()}'\n"
                           for k in order))
    print("concatenating...", flush=True)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(BUILD / "silent.mp4")], check=True)

    ins, filts, mixes = [], [], []
    for i, k in enumerate(PAUSE):
        ins += ["-i", str(AUDIO / f"{k}.mp3")]
        ms = int((starts[k] + LEAD) * 1000)
        filts.append(f"[{i + 1}:a]adelay={ms}|{ms},volume=1.35[n{i}]")
        mixes.append(f"[n{i}]")

    ins += ["-i", str(SONG)]
    bed = len(PAUSE) + 1
    filts.append(f"[{bed}:a]volume={BED},"
                 f"afade=t=out:st={finale_at - XFADE:.2f}:d={XFADE:.2f}[bed]")
    mixes.append("[bed]")

    ins += ["-ss", f"{FIN_SONG_AT - XFADE:.3f}", "-i", str(SONG)]
    fin = bed + 1
    fdelay = int((finale_at - XFADE) * 1000)
    # The finale now runs the song's whole tail (32.87s from the cut), which
    # is what the last movement needs -- its crossfade weight only reaches 1
    # at the very end, so stopping short cuts the vortex off before it fully
    # arrives. The end card is silent by design; the track has already gone
    # quiet by then anyway.
    fade_out_at = FINALE_D + XFADE - 0.8
    filts.append(
        f"[{fin}:a]atrim=0:{FINALE_D + XFADE:.3f},asetpts=PTS-STARTPTS,"
        f"volume=0.92,afade=t=in:st=0:d={XFADE:.2f},"
        f"afade=t=out:st={fade_out_at:.2f}:d=0.80,"
        f"adelay={fdelay}|{fdelay}[fin]")
    mixes.append("[fin]")
    # duration=longest: with a delayed narration segment as the first input,
    # duration=first truncates the entire mix to where that segment ends.
    # duration=longest, and apad so the audio stream runs the full length of
    # the video instead of stopping when the song does
    filts.append("".join(mixes) +
                 f"amix=inputs={len(mixes)}:duration=longest:normalize=0,"
                 f"apad[a]")

    print("muxing...", flush=True)
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(BUILD / "silent.mp4"), *ins,
         "-filter_complex", ";".join(filts),
         "-map", "0:v", "-map", "[a]",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-t", f"{total:.3f}", "-movflags", "+faststart", str(OUT)], check=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
