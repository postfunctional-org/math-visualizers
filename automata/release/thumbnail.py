"""Build every thumbnail in this folder from a real frame of the real render.

A generated image promises a picture the video does not deliver, so each one
here is a frame pulled straight out of the file it advertises, with type set
over a solid band.

Sizes are fixed, not fitted. Auto-fitting makes a long line small and a short
line large, which is invisible at full resolution and obvious at the 168x94 a
phone actually shows. Run with --check to write that size out and look at it.
"""
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WOLFRAM = HERE.parent / "wolfram"
EXPLAINER = HERE.parent / "explainer"

# the explainer's palette, so package and video look like one thing
BG = (8, 6, 16)
INK = (238, 236, 248)
CYAN = (24, 208, 214)
GOLD = (255, 206, 92)

_FDIR = Path(os.environ.get("MATHVIZ_FONTS",
                            "~/Music/_asv/Ronald/fonts")).expanduser()
_SANS = Path("/usr/share/fonts/noto/NotoSans-Regular.ttf")


def font(kind, size):
    path = {"title": _FDIR / "styled" / "Anton-Regular.ttf",
            "head": _FDIR / "styled" / "Montserrat-ExtraBold.ttf"}[kind]
    if not path.exists():
        path = _SANS
    return ImageFont.truetype(str(path), size)


# folder, source video, timestamp, the two lines of type, output size
JOBS = [
    ("wolfram-explainer", EXPLAINER / "wolfram_explained.mp4", 133.0,
     "THE MUSIC", "PICKS THE RULE", (1280, 720)),
    ("wolfram-explainer-short", HERE / "wolfram-explainer-short" / "bits-to-rule.mp4",
     14.0, "SIX BANDS", "ONE RULE NUMBER", (1080, 1920)),

    ("bells-in-the-void", WOLFRAM / "Bells in the Void - wolfram.mp4", 46.35,
     "BELLS IN THE VOID", "CHOSEN BY THE MUSIC", (1280, 720)),
    ("bells-in-the-void-short", HERE / "bells-in-the-void-short" / "one-cell.mp4",
     15.0, "ONE CELL", "ONE RULE", (1080, 1920)),

    ("neon-cathedral", WOLFRAM / "Neon Cathedral - wolfram.mp4", 79.22,
     "NEON CATHEDRAL", "CHOSEN BY THE MUSIC", (1280, 720)),
    ("neon-cathedral-short", HERE / "neon-cathedral-short" / "neon-mandala.mp4",
     10.0, "NEON CATHEDRAL", "ONE RULE AT A TIME", (1080, 1920)),

    ("neon-cathedral-wormhole", WOLFRAM / "Neon Cathedral - wolfram tunnel.mp4",
     68.26, "INSIDE THE RULE", "NEON CATHEDRAL", (1280, 720)),
    ("neon-cathedral-wormhole-short",
     HERE / "neon-cathedral-wormhole-short" / "neon-wormhole.mp4",
     10.0, "INSIDE", "THE RULE", (1080, 1920)),
]


def grab(video, at, size):
    """One frame, scaled to cover and centre-cropped."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{at}", "-i", str(video),
         "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, check=True).stdout
    src = Image.open(__import__("io").BytesIO(raw)).convert("RGB")
    w, h = size
    scale = max(w / src.width, h / src.height)
    src = src.resize((round(src.width * scale), round(src.height * scale)),
                     Image.LANCZOS)
    x = (src.width - w) // 2
    y = (src.height - h) // 2
    return src.crop((x, y, x + w, y + h))


def compose(img, l1, l2, vertical):
    w, h = img.size
    # a definite band, not a gradient: a soft scrim disappears entirely at
    # thumbnail size and takes the contrast with it
    band_h = int(h * (0.21 if vertical else 0.36))
    top = int(h * 0.06) if vertical else h - band_h
    band = Image.new("RGB", (w, band_h), BG)
    img.paste(Image.blend(img.crop((0, top, w, top + band_h)), band, 0.88),
              (0, top))
    d = ImageDraw.Draw(img)
    d.rectangle([0, top, w, top + 4], fill=CYAN)

    # second line set big enough to read at 168 across. The first pass used
    # a thirty-character line at 44px, which vanished at that size.
    s1, s2 = (150, 64) if vertical else (128, 58)
    f1, f2 = font("title", s1), font("head", s2)
    d.text((w // 2, top + band_h * 0.40), l1, font=f1, fill=INK, anchor="mm")
    d.text((w // 2, top + band_h * 0.76), l2, font=f2, fill=GOLD, anchor="mm")
    for line, f in ((l1, f1), (l2, f2)):
        if d.textlength(line, font=f) > w - 60:
            print(f"  WARNING: {line!r} is wider than the frame; drop the size")
    return img


def main():
    check = "--check" in sys.argv
    for folder, video, at, l1, l2, size in JOBS:
        out = HERE / folder / "thumbnail.png"
        if not video.exists():
            print(f"  skip {folder}: {video.name} not here")
            continue
        img = compose(grab(video, at, size), l1, l2, size[1] > size[0])
        img.save(out, optimize=True)
        kb = out.stat().st_size / 1024
        if kb > 2000:  # YouTube rejects anything over 2 MB
            img.convert("P", palette=Image.ADAPTIVE, colors=256).save(
                out, optimize=True)
            kb = out.stat().st_size / 1024
        flag = "  OVER 2MB" if kb > 2000 else ""
        print(f"  {folder:18s} {size[0]}x{size[1]}  {kb:6.0f} KB  from "
              f"{video.name} at {at}s{flag}")
        if check:
            small = (168, 298) if size[1] > size[0] else (168, 94)
            img.resize(small, Image.LANCZOS).save(HERE / f"{folder}-168.png")


if __name__ == "__main__":
    main()
