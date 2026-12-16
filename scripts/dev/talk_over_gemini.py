"""How well the Gemini Link listener hears "Freefall, ..." said over Gemini's voice.

In Gemini voice mode you often interrupt Gemini while it is still answering
through the speakers, so the microphone hears both voices. This mixes a
computer voice saying a Freefall request into another voice reading a Gemini
answer, at several loudness levels, runs the real listener with the real
on-device speech model (Parakeet), and counts tasks heard and false alarms.

Setup: as in scripts/dev/real_listen.py (sherpa-onnx, Parakeet, two Piper
voices in one models folder), then:

    /tmp/asr/bin/python scripts/dev/talk_over_gemini.py /tmp/asr/models

Results (Dec 2026, CPU, three runs), 16 tries per row:
  Gemini at 1/3 of your loudness, stops 0.4 s after you start: 12-15/16 (0/16 before)
  Gemini at 2/3 of your loudness: 3-4/16;  as loud as you: 1-5/16 (0/16 before)
  false alarms on sentences without the wake word: 0/15
  Headphones (Gemini not in the microphone) avoid the problem entirely.
"""

import asyncio
import collections
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
_src = HERE.with_name("real_listen.py").read_text().split("total_ok = total = 0")[0]
g: dict = {"__file__": str(HERE.with_name("real_listen.py"))}
exec(compile(_src, "real_listen", "exec"), g)  # the models and helpers, not its run

from freefall import gemini_link as gl  # noqa: E402

amy = g["tts"]("vits-piper-en_US-amy-low")
alan = g["tts"]("vits-piper-en_GB-alan-low")
rng = np.random.default_rng(1)
GEMINI = (
    "Sure. The weather in Paris tomorrow looks mild, around eighteen degrees with some light rain "
    "in the afternoon, so you might want an umbrella."
)
CASES = [
    ("Freefall, open Safari.", "open Safari"),
    ("Freefall, open Notes and write a shopping list.", "open Notes and write a shopping list"),
    ("Freefall, mute the volume.", "mute the volume"),
    ("Freefall, take a screenshot.", "take a screenshot"),
]
NOT = [
    "Hey Gemini, what's the capital of Australia and how big is it?",
    "I was reading about free fall in physics class today and it was fascinating.",
    "Can you tell me a joke about cats and then another one about dogs?",
    "Freefall is a really cool project that I have been building lately.",
    "Recall the meeting notes from yesterday and summarize them for me.",
]


def wav(tts, text, gain):
    a = tts.generate(text, sid=0, speed=1.0)
    x = np.asarray(a.samples, dtype=np.float32)
    if a.sample_rate != 16000:
        x = np.interp(np.arange(0, len(x), a.sample_rate / 16000), np.arange(len(x)), x)
    return x * gain


def barge(text, gemini_gain, user_at, stop_after=0.4):
    """Gemini talking; you start at user_at seconds; Gemini stops stop_after later."""
    gm = wav(alan, GEMINI, gemini_gain)[: int((user_at + stop_after) * 16000)]
    u = wav(amy, text, 0.8)
    s = int(user_at * 16000)
    x = np.zeros(max(len(gm), s + len(u)) + 24000, dtype=np.float32)
    x[: len(gm)] += gm
    x[s : s + len(u)] += u
    x += rng.normal(0, 0.003, len(x)).astype(np.float32)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()


async def listen(pcm):
    got = []

    async def offer(t):
        got.append(t.task)

    mic = gl.MicTriggers(g["Parakeet"](), gl.TriggerParser(), offer, say=lambda m: None, cue=lambda k: None)

    async def chunks():
        for i in range(0, len(pcm), 960):
            yield pcm[i : i + 960], 16000

    await mic.run(chunks())
    return got


hits = collections.Counter()
for gain in (0.25, 0.5, 0.7):
    for _trial in range(2):
        for at in (2.0, 3.0):
            for text, want in CASES:
                got = asyncio.run(listen(barge(text, gain, at)))
                hits[gain] += any(want.lower() in t.lower() for t in got)
    print(f"Gemini at {gain / 0.8:.0%} of your loudness: {hits[gain]}/16 heard")
false = sum(bool(asyncio.run(listen(barge(t, gain, 3.0)))) for t in NOT for gain in (0.25, 0.5, 0.7))
print(f"false alarms: {false}/{len(NOT) * 3}")
