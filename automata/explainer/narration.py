"""Generate the narration with ElevenLabs, one file per section.

Sections are generated separately so each animation can be built to the exact
length of the line it illustrates, rather than guessing and drifting.

The API returns character-level timings next to the audio, and those are kept.
A scene like 02_rule has to change what it is showing at the moment a
particular clause is spoken, and those moments were originally hand-tuned in
absolute seconds against one narrator. They are now derived: held at the same
proportion of the spoken line, then snapped onto the nearest pause in the
actual speech, so swapping the voice moves them together instead of leaving
the picture describing the wrong sentence.
"""
import base64, json, os, subprocess, sys, urllib.error, urllib.request
from pathlib import Path

API = "https://api.elevenlabs.io/v1/text-to-speech"
# Mid-Narrative: warm, a little gravelly, American, deliberately unpolished.
# Someone explaining what he built rather than presenting it, which is the
# register this script is written in. Stock voices that fit if it is ever
# unavailable: JBFqnCBsd6RMkjVDRZzb (George), onwK4e9ZLuTAKqWW03F9 (Daniel).
VOICE = os.environ.get("MATHVIZ_VOICE", "3AaXS5aEJxFivUowytNG")
MODEL = "eleven_multilingual_v2"
FORMAT = "mp3_44100_192"
# Warm, curious, unhurried. Stability mid so it varies without wandering,
# style at zero because this is narration and not performance, and a little
# under speed because the script wants room between short sentences.
SETTINGS = {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0,
            "use_speaker_boost": True, "speed": 0.92}

# `<break>` tags buy the pause before a reveal. They are the only way to ask
# for one here: unlike the OpenAI endpoint this replaced, there is no field
# for delivery notes, so the direction has to sit in the text. The spoken
# words are unchanged.
SCRIPT = [
 ("01_hook",
  "A single black cell, in a row of white ones. One rule, applied over and "
  'over. <break time="0.4s" /> That is all this is.'),
 ("02_rule",
  "The rule looks at three cells: a cell, and its two neighbours. Three cells "
  "have eight possible arrangements. For each one, the rule answers a single "
  "question. Is the cell below it black, or white? Eight answers. Write them "
  "as eight bits, read them as a number, and you get something between zero "
  'and two hundred and fifty five. That number is the rule. <break time="0.4s" /> '
  "This one is Rule thirty."),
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
  'number. <break time="0.5s" /> The music is not decorating the automaton. '
  "The music is choosing its rule."),
 ("06_result",
  "Each new generation is drawn as a ring, pushing out from the centre, "
  "mirrored eight ways. Every ring is one moment of the song. And all of it "
  "is still just one line of cells, following a number the music is writing."),
]

# Where each scene changes what it is showing, named by the words it has to
# land on rather than by a stopwatch reading. Each entry is the start of a
# phase, in order, and has to be a sequence of words that appears exactly once
# in that section.
#
# These used to be constants in scenes.py, tuned by eye against one narrator,
# and several were a clause out: the link scene called for six frequency bands
# while the narration was still explaining which bits are pinned. Naming the
# words fixes that and survives both a new voice and an edit to the script.
CUES = {
    "02_rule": [
        "Three cells have eight",   # the eight arrangements appear
        "Eight answers.",           # they turn into eight bits
        "and you get something",    # the bits become RULE 30, which then runs
    ],
    "04_fft": [
        "A Fourier transform",      # tones start summing back into the wave
        "Bass on the",              # the spectrum, as its axes are described
    ],
    "05_link": [
        "So take six frequency",    # per-band loud/quiet answers appear
        "Six answers.",             # the eight-bit rule assembles from them
    ],
}


def tts(text):
    """Return (mp3 bytes, alignment). Alignment covers the text as sent."""
    body = {"text": text, "model_id": MODEL, "voice_settings": SETTINGS}
    req = urllib.request.Request(
        f"{API}/{VOICE}/with-timestamps?output_format={FORMAT}",
        data=json.dumps(body).encode(),
        headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"],
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"ElevenLabs {e.code}: {e.read().decode()[:300]}")
    return base64.b64decode(d["audio_base64"]), d["alignment"]


def words(align):
    """Alignment characters regrouped into (word, start, end).

    `<break .../>` tags come back as characters like any others and carry the
    time of the word after them, so they are dropped rather than treated as
    speech.
    """
    out, cur, start = [], "", 0.0
    for c, s, e in zip(align["characters"],
                       align["character_start_times_seconds"],
                       align["character_end_times_seconds"]):
        if c.isspace():
            if cur:
                out.append((cur, start, end))
                cur = ""
            continue
        if not cur:
            start = s
        cur += c
        end = e
    if cur:
        out.append((cur, start, end))
    return [w for w in out if not w[0].startswith(("<break", 'time="', "/>"))]


def cue_at(anchor, ws, name):
    """When `anchor` starts being spoken. It must occur exactly once."""
    want = anchor.split()
    toks = [w[0] for w in ws]
    hits = [i for i in range(len(toks) - len(want) + 1)
            if toks[i:i + len(want)] == want]
    if len(hits) != 1:
        sys.exit(f"{name}: {anchor!r} matches {len(hits)} places in the "
                 f"narration; a cue has to name one moment")
    return ws[hits[0]][1]


def spoken_at(t, ws):
    """The words either side of a cue, for eyeballing that it lands sensibly."""
    before = [w[0] for w in ws if w[2] <= t][-3:]
    after = [w[0] for w in ws if w[1] >= t][:3]
    return f"...{' '.join(before)} | {' '.join(after)}..."


def dur(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout.strip()
    return float(out)


def main():
    out = Path(__file__).resolve().parent / "audio"
    out.mkdir(exist_ok=True)
    force = "--force" in sys.argv
    cues_only = "--cues-only" in sys.argv
    total, meta, cues = 0.0, {}, {}

    for name, text in SCRIPT:
        mp3, aln = out / f"{name}.mp3", out / f"{name}.align.json"
        if not cues_only and (force or not mp3.exists() or not aln.exists()):
            print(f"generating {name}...", flush=True)
            audio, align = tts(text)
            mp3.write_bytes(audio)
            aln.write_text(json.dumps(align))
        if not aln.exists():
            sys.exit(f"{aln} missing; run without --cues-only first")

        d = dur(mp3)
        meta[name] = d
        total += d
        spoken = len(text.split()) - 3 * text.count("<break")
        print(f"  {name:12s} {d:6.2f}s  {spoken:3d} words")

        if name in CUES:
            ws = words(json.loads(aln.read_text()))
            picked = []
            for anchor in CUES[name]:
                t = cue_at(anchor, ws, name)
                picked.append(round(t, 3))
                print(f"      cue {t:6.2f}s  {spoken_at(t, ws)}")
            for a, b in zip(picked, picked[1:]):
                if b - a < 2.0:
                    print(f"      WARNING: {a:.2f} and {b:.2f} are "
                          f"{b - a:.2f}s apart; that phase will not read")
            cues[name] = picked

    (out / "durations.json").write_text(json.dumps(meta, indent=1))
    (out / "cues.json").write_text(json.dumps(cues, indent=1))
    print(f"total narration {total:.1f}s")


if __name__ == "__main__":
    main()
