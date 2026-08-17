"""Generate the narration with OpenAI TTS (Cedar), one file per section.

Sections are generated separately so each animation can be built to the exact
length of the line it illustrates, rather than guessing and drifting.
"""
import json, os, subprocess, sys, urllib.request
from pathlib import Path

VOICE, MODEL = "cedar", "gpt-4o-mini-tts"
DIRECTION = ("Warm, curious, unhurried science-documentary narration. "
             "Confident and clear. Let the short sentences land; "
             "small pause before a reveal. Never breathless.")

SCRIPT = [
 ("01_hook",
  "A single black cell, in a row of white ones. One rule, applied over and "
  "over. That is all this is."),
 ("02_rule",
  "The rule looks at three cells: a cell, and its two neighbours. Three cells "
  "have eight possible arrangements. For each one, the rule answers a single "
  "question. Is the cell below it black, or white? Eight answers. Write them "
  "as eight bits, read them as a number, and you get something between zero "
  "and two hundred and fifty five. That number is the rule. This one is "
  "Rule thirty."),
 ("03_zoo",
  "Change the number, and you change the universe. Rule ninety draws a "
  "perfect Sierpinski triangle. Rule one eighty four models traffic. Rule one "
  "ten is Turing complete. Given the right starting row, it can compute "
  "anything."),
 ("04_fft",
  "Now, sound. Any waveform is a sum of pure tones. A Fourier transform takes "
  "a slice of audio, and reports how much of each frequency is inside it. "
  "Bass on the left, treble on the right. Sixty times a second."),
 ("05_link",
  "Here is the link. Two of the eight answers are pinned, so that empty space "
  "stays empty, and solid blocks never swallow the screen. That leaves six. "
  "So take six frequency bands, and ask each one the same question. Are you "
  "loud, right now? Six answers. Six bits. And those bits are the rule "
  "number. The music is not decorating the automaton. The music is choosing "
  "its rule."),
 ("06_result",
  "Each new generation is drawn as a ring, pushing out from the centre, "
  "mirrored eight ways. Every ring is one moment of the song. And all of it "
  "is still just one line of cells, following a number the music is writing."),
]


def tts(text, path):
    req = urllib.request.Request(
        "https://api.openai.com/v1/audio/speech",
        data=json.dumps({"model": MODEL, "voice": VOICE, "input": text,
                         "instructions": DIRECTION, "response_format": "mp3"}).encode(),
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
    out = Path("audio"); out.mkdir(exist_ok=True)
    total, meta = 0.0, {}
    for name, text in SCRIPT:
        p = out / f"{name}.mp3"
        if not p.exists() or "--force" in sys.argv:
            print(f"generating {name}...", flush=True)
            tts(text, p)
        d = dur(p)
        meta[name] = d
        total += d
        print(f"  {name:12s} {d:6.2f}s  {len(text.split()):3d} words")
    Path("audio/durations.json").write_text(json.dumps(meta, indent=1))
    print(f"total narration {total:.1f}s")


if __name__ == "__main__":
    main()
