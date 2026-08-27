"""Render every scene, then mux narration + music into the finished explainer.

The finale used to be cut at whatever song position the bed had reached, which
kept one continuous audio track but chained the length of the music to the
length of the explanation -- every second added to the narration came straight
out of the ending. The bed sits at 0.09 under the narration and is barely
audible, so it is now crossfaded out and the finale brought in from a chosen
point in the song. Footage and finale audio are cut from the same offset, so
they stay in sync with each other; only the inaudible bed is discontinuous.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import scenes
from common import FPS, Writer

# Source track and rendered footage are not in the repo (big and regenerable);
# drop them in ../wolfram/, or re-render there with wolfram_vis.py.
WOLFRAM = Path(__file__).resolve().parent.parent / "wolfram"
SONG = WOLFRAM / "Bells in the Void.mp3"
FOOTAGE = WOLFRAM / "Bells in the Void - wolfram.mp4"
BUILD = Path("build")
AUDIO = Path("audio")

PAUSE = {"01_hook": 1.0, "02_rule": 1.0, "03_zoo": 0.9, "04_fft": 0.9,
         "05_link": 0.9, "06_result": 0.5}
TITLE_D, END_D = 5.0, 3.6
# One continuous clip. Cutting to the tunnel variant on the 112.78 drop was
# tried and dropped: between two visuals this busy the switch reads as harsh
# rather than as variety.
FIN_SONG_AT = 99.17   # where in the song the finale picks up
FINALE_D = 30.0       # song has 30.56s left from there, and the last drop
                      # (127.93) lands inside it
TAIL_FADE = 1.3       # footage fades to black into the end card
XFADE = 1.2           # bed out / finale in
LEAD = 0.25  # narration starts this far into its scene
NARR_PEAK = 0.90      # loudest the narration may reach before the bed goes on


def analyse(start, seconds, fps, nb_spec=48, nb_band=6):
    import librosa
    sr = 48000
    hop = sr // fps
    y, _ = librosa.load(SONG, sr=sr, mono=True, offset=start, duration=seconds)
    n = int(len(y) // hop)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop, center=True))[:, :n]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    def bandify(nb, lo=40.0, hi=16000.0):
        edges = np.geomspace(lo, hi, nb + 1)
        out = np.empty((nb, n))
        for i in range(nb):
            m = (freqs >= edges[i]) & (freqs < edges[i + 1])
            if not m.any():
                m = np.zeros_like(freqs, bool)
                m[np.argmin(np.abs(freqs - edges[i]))] = True
            out[i] = librosa.amplitude_to_db(S[m].mean(axis=0), ref=np.max)
        return out

    def norm(x, lo=8, hi=97):
        a, b = np.percentile(x, lo), np.percentile(x, hi)
        return np.clip((x - a) / max(b - a, 1e-9), 0, 1)

    spec = np.stack([norm(r) for r in bandify(nb_spec)]).T
    raw = bandify(nb_band)
    shape = raw - raw.mean(axis=0, keepdims=True)
    loud = raw.mean(axis=0)
    bands = np.stack([norm(0.78 * shape[i] + 0.22 * loud)
                      for i in range(nb_band)]).T

    # a short, smooth waveform excerpt for the "sound is a wave" panel
    seg = y[int(0.5 * sr): int(0.5 * sr) + sr * 3]
    seg = seg / max(np.abs(seg).max(), 1e-9)
    wave = seg[::12]
    return {"spec": spec, "bands": bands, "wave": wave}


def narration_gain():
    """One gain for every section, measured rather than guessed.

    This was `volume=1.35`, a number that suited the first narrator. A louder
    voice put the sum 1.2 dB over full scale, which the aac encoder quietly
    absorbed and nothing in a contact sheet or a duration check would show.
    Scaling off the measured peak keeps the balance against the music and
    leaves the headroom no matter who reads it.
    """
    peak = 0.0
    for k in PAUSE:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(AUDIO / f"{k}.mp3"),
             "-map", "a:0", "-ac", "1", "-f", "f32le", "-"],
            capture_output=True).stdout
        peak = max(peak, float(np.abs(np.frombuffer(raw, "<f4")).max()))
    return NARR_PEAK / max(peak, 1e-6)


def render_scenes(durs, cues):
    BUILD.mkdir(exist_ok=True)
    aud = analyse(62.0, 40.0, FPS)

    jobs = [
        ("00_title", TITLE_D, lambda w, d: scenes.title(w, d, FPS)),
        ("01_hook", durs["01_hook"], lambda w, d: scenes.hook(w, d, FPS)),
        ("02_rule", durs["02_rule"],
         lambda w, d: scenes.rule_scene(w, d, FPS, 30, cues.get("02_rule"))),
        ("03_zoo", durs["03_zoo"], lambda w, d: scenes.zoo(w, d, FPS)),
        ("04_fft", durs["04_fft"],
         lambda w, d: scenes.fft_scene(w, d, FPS, aud, cues.get("04_fft"))),
        ("05_link", durs["05_link"],
         lambda w, d: scenes.link_scene(w, d, FPS, aud, cues.get("05_link"))),
        ("06_result", durs["06_result"],
         lambda w, d: scenes.result_scene(w, d, FPS, aud)),
        ("08_end", END_D, lambda w, d: scenes.endcard(w, d, FPS)),
    ]
    only = sys.argv[2:] if len(sys.argv) > 2 else None
    for name, dur, fn in jobs:
        if only and name not in only:
            continue
        out = BUILD / f"{name}.mp4"
        print(f"  {name:10s} {dur:5.2f}s ...", end="", flush=True)
        wr = Writer(out)
        fn(wr, dur)
        wr.close()
        print(" done", flush=True)


def main():
    meta = json.loads((AUDIO / "durations.json").read_text())
    durs = {k: meta[k] + PAUSE[k] for k in PAUSE}
    # narration.py measures these off the speech; they are in narration time,
    # and the narration starts LEAD into its scene
    cf = AUDIO / "cues.json"
    cues = {k: [t + LEAD for t in v]
            for k, v in json.loads(cf.read_text()).items()} if cf.exists() else {}
    if not cues:
        print("no cues.json; scenes fall back to their built-in timings")

    # scene start times, in order
    order = ["00_title", "01_hook", "02_rule", "03_zoo", "04_fft", "05_link",
             "06_result", "07_finale", "08_end"]
    pre = TITLE_D + sum(durs[k] for k in
                        ["01_hook", "02_rule", "03_zoo", "04_fft", "05_link",
                         "06_result"])
    length = {"00_title": TITLE_D, "08_end": END_D, "07_finale": FINALE_D}
    length.update(durs)
    starts, acc = {}, 0.0
    for k in order:
        starts[k] = acc
        acc += length[k]
    total = acc
    finale_at = starts["07_finale"]
    print(f"timeline {total:.2f}s | finale at {finale_at:.2f} "
          f"({FINALE_D:.1f}s of music, song {FIN_SONG_AT:.1f}-"
          f"{FIN_SONG_AT + FINALE_D:.1f}) | end card {starts['08_end']:.2f}")

    if "--mux-only" not in sys.argv:
        print("rendering scenes:")
        render_scenes(durs, cues)

    # Footage and finale audio are both cut from FIN_SONG_AT, so they stay in
    # sync with each other however long the explanation in front of them runs.
    print("cutting finale...", flush=True)
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-ss", f"{FIN_SONG_AT:.3f}", "-i", str(FOOTAGE),
         "-t", f"{FINALE_D:.3f}", "-an",
         "-vf", f"fps={FPS},fade=t=out:"
                f"st={FINALE_D - TAIL_FADE:.3f}:d={TAIL_FADE:.3f}",
         "-c:v", "libx264", "-preset", "medium", "-crf", "16",
         "-pix_fmt", "yuv420p", str(BUILD / "07_finale.mp4")], check=True)

    lst = BUILD / "concat.txt"
    lst.write_text("".join(f"file '{(BUILD / (k + '.mp4')).resolve()}'\n"
                           for k in order))
    print("concatenating...", flush=True)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(BUILD / "silent.mp4")], check=True)

    # audio: narration at its scene offset, over a music bed that swells for
    # the finale
    gain = narration_gain()
    print(f"narration gain {gain:.3f}", flush=True)
    ins, filts, mixes = [], [], []
    for i, k in enumerate(PAUSE):
        ins += ["-i", str(AUDIO / f"{k}.mp3")]
        ms = int((starts[k] + LEAD) * 1000)
        filts.append(f"[{i + 1}:a]adelay={ms}|{ms},volume={gain:.3f}[n{i}]")
        mixes.append(f"[n{i}]")
    # quiet bed under the narration, faded out as the finale arrives
    ins += ["-i", str(SONG)]
    bed = len(PAUSE) + 1
    filts.append(f"[{bed}:a]volume=0.09,"
                 f"afade=t=out:st={finale_at - XFADE:.2f}:d={XFADE:.2f}[bed]")
    mixes.append("[bed]")

    # the finale itself, from its own point in the song
    ins += ["-ss", f"{FIN_SONG_AT - XFADE:.3f}", "-i", str(SONG)]
    fin = bed + 1
    fdelay = int((finale_at - XFADE) * 1000)
    filts.append(
        f"[{fin}:a]atrim=0:{FINALE_D + XFADE:.3f},asetpts=PTS-STARTPTS,"
        f"volume=0.89,afade=t=in:st=0:d={XFADE:.2f},"
        f"afade=t=out:st={FINALE_D + XFADE - 2.6:.2f}:d=2.6,"
        f"adelay={fdelay}|{fdelay}[fin]")
    mixes.append("[fin]")
    filts.append("".join(mixes) +
                 f"amix=inputs={len(mixes)}:duration=longest:normalize=0[a]")

    print("muxing...", flush=True)
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(BUILD / "silent.mp4"), *ins,
         "-filter_complex", ";".join(filts),
         "-map", "0:v", "-map", "[a]",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-t", f"{total:.3f}", "-movflags", "+faststart",
         "wolfram_explained.mp4"], check=True)
    print("wrote wolfram_explained.mp4")


if __name__ == "__main__":
    main()
