"""ffmpeg muxing.

The audio input is the canonical wav produced at analysis time, not the
original file. That matters: this track's mp3 reports start_time = 0.023021 s
(1.4 frames at 60 fps) and carries an attached MJPEG cover-art stream, either
of which can shift or confuse a naive `-i track.mp3` mux. Decoding once, up
front, means video frame 0 and audio sample 0 refer to the same instant by
construction, and the click test verifies it empirically.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def _ffmpeg() -> str:
    p = shutil.which("ffmpeg")
    if p is None:
        raise RuntimeError("ffmpeg not found")
    return p


def encode(frames_dir: Path, audio: Path, out: Path, fps: float,
           ext: str = "png", crf: int = 16, preset: str = "slower",
           start_number: int = 0, audio_codec: str = "aac",
           extra_vf: str | None = None, dither: bool = True) -> Path:
    """Encode an image sequence plus audio to mp4."""
    vf = []
    if dither:
        # Raymarched surfaces are smooth gradients, which band at any bitrate.
        # A trace of noise before quantization costs nothing and removes it.
        vf.append("noise=alls=1:allf=t+u")
    if extra_vf:
        vf.append(extra_vf)
    vf.append("format=yuv420p")

    cmd = [
        _ffmpeg(), "-y", "-v", "error", "-stats", "-nostdin",
        "-framerate", f"{fps}",
        "-start_number", str(start_number),
        "-i", str(frames_dir / f"frame_%06d.{ext}"),
        "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
        "-vf", ",".join(vf),
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-movflags", "+faststart",
        "-shortest",
    ]
    if audio_codec == "copy":
        cmd += ["-c:a", "copy"]
    else:
        cmd += ["-c:a", audio_codec, "-b:a", "320k"]
    cmd.append(str(out))

    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return out


def probe_durations(path: Path) -> dict[str, float]:
    """Video and audio duration, plus frame count, for the acceptance test."""
    import json

    ff = shutil.which("ffprobe")
    js = json.loads(subprocess.run(
        [ff, "-v", "error", "-print_format", "json", "-show_streams",
         "-count_frames", "-select_streams", "v:0", str(path)],
        capture_output=True, check=True, text=True).stdout)
    v = js["streams"][0]
    js2 = json.loads(subprocess.run(
        [ff, "-v", "error", "-print_format", "json", "-show_streams",
         "-select_streams", "a:0", str(path)],
        capture_output=True, check=True, text=True).stdout)
    a = js2["streams"][0] if js2.get("streams") else {}
    return {
        "n_frames": int(v.get("nb_read_frames", v.get("nb_frames", 0))),
        "video_duration": float(v.get("duration", 0.0)),
        "audio_duration": float(a.get("duration", 0.0)),
        "fps": eval(v.get("r_frame_rate", "0/1")),  # noqa: S307 - "60/1"
    }
