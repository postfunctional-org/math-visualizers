"""Phase 3 checkpoint: does the flash land on the frame containing the click?

Off-by-one here is the kind of bug that survives to the final render and ruins
it, so this checks the whole chain end to end - synthesis, decode, analysis,
frame timing, render, encode - and then reads the *encoded mp4* back frame by
frame rather than trusting the frame files.

Frame n represents the exposure window [n/fps, (n+1)/fps). A click at exactly
t = 1.0 s with fps = 60 therefore belongs to frame 60, and nowhere else.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fourd import audio as A
from fourd import config as C
from fourd import synth

DUR = 8.0
PERIOD = 1.0
SR = 48000


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    scratch = root / "work" / "_sync_test"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)

    wav = scratch / "clicks.wav"
    A.write_wav(wav, synth.click_track(DUR, SR, PERIOD), SR)
    print(f"click track: {DUR}s, one click every {PERIOD}s -> {wav}")

    cfg_path = scratch / "click.toml"
    cfg_path.write_text(
        "[separation]\nenabled = false\n"
        "[analysis.segments]\nmin_segment_s = 2.0\n")

    out = scratch / "out"
    r = subprocess.run(
        [sys.executable, str(root / "render.py"), str(wav),
         "--config", str(cfg_path), "--out", str(out),
         "--renderer", "wire", "--flash", "--width", "320", "--height", "136"],
        cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        return 1

    mp4 = next((out / "clicks_wire_flash").glob("*.mp4"))
    print(f"rendered -> {mp4}")

    # Read the encoded video back as raw luma, one value per frame.
    fps = int(C.load()["render"]["fps"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mp4), "-map", "0:v:0",
         "-vf", "scale=8:8", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True).stdout
    lum = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 64).mean(axis=1)
    print(f"decoded {len(lum)} frames from the mp4")

    flashed = np.where(lum > 200)[0]
    expected = [int(round(t * fps)) for t in synth.click_times(DUR, PERIOD)
                if t * fps < len(lum)]

    print(f"\n  {'click t':>9s} {'expected':>9s} {'flashed':>9s} {'offset':>7s}")
    ok = True
    used = set()
    for t, exp in zip(synth.click_times(DUR, PERIOD), expected):
        near = [f for f in flashed if abs(f - exp) <= 4]
        got = min(near, key=lambda f: abs(f - exp)) if near else None
        off = "-" if got is None else f"{got - exp:+d}"
        good = got is not None and got == exp
        ok &= good
        if got is not None:
            used.add(got)
        print(f"  {t:9.3f} {exp:9d} {str(got):>9s} {off:>7s}  "
              f"{'OK' if good else 'MISMATCH'}")

    spurious = [int(f) for f in flashed if f not in used]
    print(f"\n  frames flashed: {len(flashed)}, clicks: {len(expected)}, "
          f"spurious: {len(spurious)}{spurious[:10] if spurious else ''}")
    ok &= len(spurious) == 0

    # Frame count and duration must line up too.
    from fourd import encode as E
    info = E.probe_durations(mp4)
    n_expect = int(round(DUR * fps))
    count_ok = abs(info["n_frames"] - n_expect) <= 1
    dur_ok = abs(info["video_duration"] - info["audio_duration"]) <= 1.0 / fps
    print(f"  frames in mp4: {info['n_frames']} (expected {n_expect}) "
          f"{'OK' if count_ok else 'MISMATCH'}")
    print(f"  video {info['video_duration']:.4f}s vs audio "
          f"{info['audio_duration']:.4f}s, delta "
          f"{abs(info['video_duration'] - info['audio_duration']) * 1000:.1f} ms "
          f"{'OK' if dur_ok else 'MISMATCH'}")
    ok &= count_ok and dur_ok

    print(f"\n{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
