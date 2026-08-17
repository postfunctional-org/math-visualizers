#!/usr/bin/env python
"""Render a 4D visualizer to mp4.

    ./render.py "Glassy Bell.mp3"                    # full track
    ./render.py "Glassy Bell.mp3" --preview          # quarter res, every 4th frame
    ./render.py "Glassy Bell.mp3" --range 40 50      # one 10-second window
    ./render.py "Glassy Bell.mp3" --renderer wire    # the Phase 3 skeleton

Frame `n` represents time n/fps. Total frames = round(duration * fps), with
duration taken from the decoded sample count, never from container metadata.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from fourd import config as C
from fourd import encode, frames, mapping
from fourd.analyze import analyze, cache_paths


def build_rotation(tl, cfg, work: Path, key: str, force: bool = False):
    path = work / f"rotation_{C.hash_of(cfg['mapping'], key)}.npz"
    if path.exists() and not force:
        print(f"rotation: cached -> {path}")
        return mapping.RotationTimeline.load(path)
    print("building rotation timeline")
    t0 = time.time()
    rot = mapping.build(tl, cfg)
    rot.save(path)
    print(f"  saved {path} ({time.time() - t0:.1f}s)")
    return rot


_W: dict = {}


def _worker_init(audio, cfg_json, renderer, rot_path, width, height, ext, linear):
    """One-time per-process setup for frame-parallel rendering.

    Because a frame is a pure function of its index, workers need no
    coordination beyond the queue: no locks, no shared state, no ordering.
    """
    import json as _json

    from fourd import config as _C
    from fourd import mapping as _M
    from fourd.analyze import analyze as _analyze

    cfg = _C.Config(_json.loads(cfg_json))
    tl = _analyze(Path(audio), cfg)
    _W.update(cfg=cfg, tl=tl, rot=_M.RotationTimeline.load(rot_path),
              width=width, height=height, ext=ext, linear=linear)
    if renderer == "wire":
        from fourd import wire as R
    else:
        from fourd import march as R
    _W["R"] = R


def _worker_frame(job):
    n, frames_dir = job
    img = _W["R"].render(n, _W["rot"], _W["tl"], _W["cfg"],
                         _W["width"], _W["height"])
    frames.write(frames.frame_path(Path(frames_dir), n, _W["ext"]), img,
                 linear=_W["linear"])
    return n


def disk_usage(path: Path) -> tuple[float, float]:
    """GB used by the frame directory, and GB free on its filesystem."""
    import shutil as sh

    used = sum(p.stat().st_size for p in path.glob("frame_*")) / 2**30
    return used, sh.disk_usage(path).free / 2**30


def frame_list(tl, cfg, args) -> list[int]:
    n_total = tl.n_frames
    lo, hi = 0, n_total
    if args.range:
        lo = max(0, int(np.floor(args.range[0] * tl.fps)))
        hi = min(n_total, int(np.ceil(args.range[1] * tl.fps)))
    step = 4 if args.preview else 1
    return list(range(lo, hi, step))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--name", default=None, help="output basename")
    ap.add_argument("--renderer", default="wire", choices=["wire", "march"])
    ap.add_argument("--range", nargs=2, type=float, metavar=("T0", "T1"))
    ap.add_argument("--preview", action="store_true",
                    help="quarter resolution, every 4th frame, cheap shading")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--flash", action="store_true",
                    help="sync probe: flash white on kick onset")
    ap.add_argument("--no-encode", action="store_true")
    ap.add_argument("--force-analysis", action="store_true")
    ap.add_argument("--jobs", type=int, default=1,
                    help="render frames across N processes (0 = cores - 1)")
    ap.add_argument("--contact-sheet", action="store_true",
                    help="render 24 frames spread across the track into one grid")
    ap.add_argument("--sweep", nargs="+", metavar=("PARAM", "VALUE"),
                    help="vary one config parameter and tile the results")
    args = ap.parse_args()

    cfg = C.load(args.config)
    for k, v in (("width", args.width), ("height", args.height), ("fps", args.fps)):
        if v is not None:
            cfg["render"][k] = v

    tl = analyze(args.audio, cfg, force=args.force_analysis)
    work, _, key = cache_paths(args.audio, cfg)
    rot = build_rotation(tl, cfg, work, key)

    width = int(cfg["render"]["width"])
    height = int(cfg["render"]["height"])
    if args.preview:
        width, height = width // 4 // 2 * 2, height // 4 // 2 * 2

    name = args.name or args.audio.stem.replace(" ", "_")
    tag = f"{name}_{args.renderer}" + ("_preview" if args.preview else "")
    if args.range:
        tag += f"_{args.range[0]:.0f}-{args.range[1]:.0f}"
    if args.flash:
        tag += "_flash"
    out_dir = args.out / tag
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Copy the config next to the render, and refuse to resume across a change.
    cfg_path = out_dir / "config.json"
    cfg_hash = C.hash_of(dict(cfg))
    # Hash the renderer source too, not just the config.
    #
    # The config hash would not have noticed an edit to kernel.cu, so a resume
    # after a geometry fix would have silently mixed old and new frames and
    # produced exactly the seam this guard exists to prevent.
    import hashlib as _hl
    src_hash = _hl.sha256()
    for f in sorted((Path(__file__).parent / "fourd").glob("*.cu")):
        src_hash.update(f.read_bytes())
    for f in ("march.py", "wire.py", "mapping.py"):
        src_hash.update((Path(__file__).parent / "fourd" / f).read_bytes())
    src_hash = src_hash.hexdigest()[:16]

    linear_flag = (bool(cfg["render"].get("linear_frames", False))
                   and args.renderer != "wire")
    stamp = {"config_hash": cfg_hash, "renderer": args.renderer,
             "width": width, "height": height, "preview": bool(args.preview),
             "flash": bool(args.flash), "linear": linear_flag,
             "renderer_src": src_hash}
    stamp_path = out_dir / "render.json"
    if stamp_path.exists():
        old = json.loads(stamp_path.read_text())
        if old != stamp and frames.existing(frames_dir):
            print("refusing to resume: settings changed since the existing frames")
            for k in stamp:
                if old.get(k) != stamp[k]:
                    print(f"  {k}: {old.get(k)!r} -> {stamp[k]!r}")
            print(f"delete {frames_dir} to start over")
            return 2
    stamp_path.write_text(json.dumps(stamp, indent=2))
    cfg_path.write_text(json.dumps(dict(cfg), indent=2, sort_keys=True))

    if args.contact_sheet:
        from fourd import tools
        if args.renderer == "wire":
            from fourd import wire as RR
        else:
            from fourd import march as RR
        p = tools.contact_sheet(RR.render, tl, rot, cfg,
                                args.out / f"{tag}_contact.png",
                                t0=args.range[0] if args.range else None,
                                t1=args.range[1] if args.range else None)
        print(f"contact sheet -> {p}")
        return 0

    if args.sweep:
        from fourd import tools
        if args.renderer == "wire":
            from fourd import wire as RR
        else:
            from fourd import march as RR
        param, *vals = args.sweep
        values = [float(v) if "." in v or v.replace("-", "").isdigit() else v
                  for v in vals]
        r0, r1 = (args.range if args.range else (30.0, 40.0))
        tools.parameter_sweep(RR.render, lambda t, c: mapping.build(t, c, verbose=False),
                              tl, cfg, param, values, out_dir, r0, r1,
                              audio=work / "audio.wav")
        return 0

    todo = frame_list(tl, cfg, args)
    removed = frames.cleanup_temp(frames_dir)
    have = frames.existing(frames_dir)
    pending = [n for n in todo if n not in have]
    print(f"render: {len(todo)} frames at {width}x{height}"
          + (f", {len(todo) - len(pending)} already done" if have else "")
          + (f", {removed} temp files cleaned" if removed else ""))

    if args.renderer == "wire":
        from fourd import wire as R
    else:
        from fourd import march as R

    flash = False
    if args.flash:
        from fourd.wire import flash_frames
        flash = flash_frames(tl)
        print(f"  sync probe: {len(flash)} frames carry a kick onset peak")

    linear = linear_flag
    ext = "png"   # linear frames use the transfer curve in fourd.frames
    log = out_dir / "render.log"

    def note(msg: str) -> None:
        with open(log, "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")

    note(f"start: {len(pending)} pending of {len(todo)} at {width}x{height} "
         f"renderer={args.renderer} config={cfg_hash}")

    jobs = args.jobs
    if jobs == 0:
        import os as _os
        jobs = max(1, (_os.cpu_count() or 2) - 1)   # leave a core free

    t0 = time.time()
    done = 0
    if jobs > 1 and not args.flash:
        import multiprocessing as mp

        rot_path = work / f"rotation_{C.hash_of(cfg['mapping'], key)}.npz"
        ctx = mp.get_context("spawn")
        print(f"  frame-parallel across {jobs} processes")
        with ctx.Pool(jobs, initializer=_worker_init,
                      initargs=(str(args.audio), json.dumps(dict(cfg)),
                                args.renderer, str(rot_path), width, height,
                                ext, linear)) as pool:
            for _n in pool.imap_unordered(
                    _worker_frame, [(n, str(frames_dir)) for n in pending],
                    chunksize=4):
                done += 1
                if done % 50 == 0 or done == len(pending):
                    el = time.time() - t0
                    rate = done / max(el, 1e-9)
                    eta = (len(pending) - done) / max(rate, 1e-9)
                    used, free = disk_usage(frames_dir)
                    line = (f"{done}/{len(pending)}  {rate:.2f} fps  "
                            f"elapsed {el / 60:.1f}m  eta {eta / 60:.1f}m  "
                            f"finish {time.strftime('%H:%M', time.localtime(time.time() + eta))}  "
                            f"disk {used:.1f}G used / {free:.1f}G free")
                    print(f"\r  {line}", end="", flush=True)
                    if done % 500 == 0 or done == len(pending):
                        note(line)
        if pending:
            print()
        note(f"done: {done} frames in {(time.time() - t0) / 60:.1f}m")
        pending = []

    for n in pending:
        img = R.render(n, rot, tl, cfg, width, height, flash=flash)
        frames.write(frames.frame_path(frames_dir, n, ext), img, linear=linear)
        done += 1
        if done % 50 == 0 or done == len(pending):
            el = time.time() - t0
            rate = done / max(el, 1e-9)
            eta = (len(pending) - done) / max(rate, 1e-9)
            used, free = disk_usage(frames_dir)
            line = (f"{done}/{len(pending)}  {rate:.2f} fps  "
                    f"elapsed {el / 60:.1f}m  eta {eta / 60:.1f}m  "
                    f"finish {time.strftime('%H:%M', time.localtime(time.time() + eta))}  "
                    f"disk {used:.1f}G used / {free:.1f}G free")
            print(f"\r  {line}", end="", flush=True)
            if done % 500 == 0 or done == len(pending):
                note(line)
    if pending:
        print()
    note(f"done: {done} frames in {(time.time() - t0) / 60:.1f}m")

    if args.no_encode:
        return 0

    # Encoding needs a contiguous, zero-based sequence. Preview and range
    # renders are neither, so link them into a numbering ffmpeg can read.
    seq_dir = frames_dir
    start = todo[0] if todo else 0
    if args.preview or args.range:
        seq_dir = out_dir / "seq"
        if seq_dir.exists():
            shutil.rmtree(seq_dir)
        seq_dir.mkdir(parents=True)
        for i, n in enumerate(todo):
            src = frames.frame_path(frames_dir, n)
            if src.exists():
                (seq_dir / f"frame_{i:06d}.png").symlink_to(src.resolve())
        start = 0

    audio_wav = work / "audio.wav"
    fps_out = tl.fps / 4 if args.preview else tl.fps
    mp4 = out_dir / f"{tag}.mp4"

    trimmed = audio_wav
    if args.range:
        trimmed = out_dir / "audio_range.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(audio_wav),
                        "-ss", f"{args.range[0]}", "-to", f"{args.range[1]}",
                        "-c", "copy", str(trimmed)], check=True)

    if linear:
        # Linear frames are stored through a transfer curve, so they must be
        # decoded and graded rather than fed to the encoder as-is. Frames in
        # this directory are already exactly the ones wanted, in order, so the
        # symlinked sequence is unnecessary here.
        from fourd import grade as GR
        GR.grade_to_video(frames_dir, trimmed, mp4, fps_out,
                          dict(cfg["grade"]), linear=True,
                          crf=int(cfg["grade"]["crf"]),
                          preset=str(cfg["grade"]["preset"]))
    else:
        print(f"encoding -> {mp4}")
        encode.encode(seq_dir, trimmed, mp4, fps_out, start_number=start,
                      dither=not args.flash)
    info = encode.probe_durations(mp4)
    print(f"  {info['n_frames']} frames, video {info['video_duration']:.3f}s, "
          f"audio {info['audio_duration']:.3f}s")

    sidecar = out_dir / f"{tag}.txt"
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except Exception:
        commit = "unknown"
    sidecar.write_text(
        f"source: {args.audio}\nrenderer: {args.renderer}\n"
        f"resolution: {width}x{height}\nfps: {fps_out}\n"
        f"frames: {info['n_frames']}\ncommit: {commit}\n"
        f"config_hash: {cfg_hash}\n"
        f"render_seconds: {time.time() - t0:.1f}\n"
        f"isoclinic_windows: {rot.meta['iso_count']} "
        f"({rot.meta['iso_total_s']:.2f}s)\n"
        + "".join(f"  {a:.3f} - {b:.3f}\n" for a, b in rot.iso_windows[:60]))
    print(f"  sidecar -> {sidecar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
