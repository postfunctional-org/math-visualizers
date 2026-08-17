"""Generate the narration with OpenAI TTS (Cedar), one file per section.

Sections are separate files so each scene can be built to the exact length of
the line it illustrates, instead of guessing timings and drifting.
"""
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

VOICE, MODEL = "cedar", "gpt-4o-mini-tts"
DIRECTION = ("Warm, curious, unhurried science-documentary narration. "
             "Confident and clear. Let the short sentences land; "
             "small pause before a reveal. Never breathless.")

SCRIPT = [
 ("01_hook",
  "Every point on this screen knows two numbers. Where it is. "
  "Hand those two numbers to an equation, and let the answer be a color."),
 ("02_mechanism",
  "Take one pixel. It has an x, and a y. Here, x is one hundred. Y is fifty. "
  "The equation says: add them. One hundred and fifty. "
  "Now that answer becomes a color. One fifty for red. Twice it for green. "
  "Three times for blue. Each one wrapping around at two hundred and fifty "
  "five. That is one color, for one point. "
  "Do it for two million points, and the equation has drawn itself."),
 ("03_variations",
  "Change the equation, and you change everything. Multiply instead of add. "
  "Measure the distance from the center. Fold an angle into it, and the rings "
  "become a spiral. None of this is drawn. It is arithmetic, evaluated "
  "everywhere at once."),
 ("04_sound",
  "Now the other half. A Fourier transform takes a slice of sound, and "
  "reports how much of each frequency is in it. Split that into eight bands, "
  "bass to treble. Each band is one number, between zero and one, thirty "
  "times a second."),
 ("05_link",
  "Here is the link. Those are just numbers. So put them in the equation. "
  "Let the low bands set the coefficient on x, and the high bands set the "
  "coefficient on y. The picture moves with the music, because the music is "
  "inside the arithmetic. One detail earns its keep. Each band is graded "
  "against the rest of the spectrum in that same frame. Measure it against "
  "silence instead, and every band rises together, and all you have drawn is "
  "the volume."),
 ("06_result",
  "One more variable. How far through the song we are. Zero at the start. "
  "One at the end. Feed that in, and the picture stops merely reacting. "
  "It starts to develop."),
]


def tts(text, path):
    req = urllib.request.Request(
        "https://api.openai.com/v1/audio/speech",
        data=json.dumps({"model": MODEL, "voice": VOICE, "input": text,
                         "instructions": DIRECTION,
                         "response_format": "mp3"}).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        path.write_bytes(r.read())


def dur(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout.strip()
    return float(out)


def main():
    out = Path(__file__).parent / "audio"
    out.mkdir(exist_ok=True)
    cache = out / "texts.json"
    seen = json.loads(cache.read_text()) if cache.exists() else {}
    total, meta = 0.0, {}
    for name, text in SCRIPT:
        p = out / f"{name}.mp3"
        if not p.exists() or seen.get(name) != text or "--force" in sys.argv:
            print(f"generating {name}...", flush=True)
            tts(text, p)
            seen[name] = text
        d = dur(p)
        meta[name] = d
        total += d
        print(f"  {name:14s} {d:6.2f}s  {len(text.split()):3d} words")
    cache.write_text(json.dumps(seen, indent=1))
    (out / "durations.json").write_text(json.dumps(meta, indent=1))
    print(f"total narration {total:.1f}s")


if __name__ == "__main__":
    main()
