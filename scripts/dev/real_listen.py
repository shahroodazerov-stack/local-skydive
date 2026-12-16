# ruff: noqa: B023  (each closure runs inside its own loop iteration, through asyncio.run)
"""Real speech through Gemini Link's microphone path: TTS -> VAD -> Parakeet -> parser.

Speaks wake-word requests and ordinary sentences with two Piper voices at two
speeds, cuts them with Freefall's energy VAD, transcribes each with Parakeet
TDT 0.6B v3 (the listener's default model, here in sherpa-onnx's packaging)
and checks that every request, and nothing else, becomes a task.

    python -m venv /tmp/asr && /tmp/asr/bin/pip install "sherpa-onnx<1.13" numpy httpx
    mkdir models && cd models
    B=https://github.com/k2-fsa/sherpa-onnx/releases/download
    curl -L $B/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2 | tar -xj
    curl -L $B/tts-models/vits-piper-en_US-amy-low.tar.bz2 | tar -xj
    curl -L $B/tts-models/vits-piper-en_GB-alan-low.tar.bz2 | tar -xj
    cd .. && /tmp/asr/bin/python scripts/dev/real_listen.py models

Results on Linux, 4 CPU threads (the voices vary a little between runs): 43 to
44 of 44 requests caught, including "Freefall." or "Hey Freefall." said alone
with the request as the next sentence, 0 of 40 other sentences fired,
transcription about 150 ms per sentence. (Before the wake word could be said
alone and "Three fall" was read as a misheard "Freefall": 29 to 32 of 32.)
"""

import asyncio
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from freefall.gemini_link import MicTriggers, TriggerParser  # noqa: E402

M = (sys.argv[1] if len(sys.argv) > 1 else "models").rstrip("/") + "/"
P = M + "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/"
asr = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=P + "encoder.int8.onnx",
    decoder=P + "decoder.int8.onnx",
    joiner=P + "joiner.int8.onnx",
    tokens=P + "tokens.txt",
    model_type="nemo_transducer",
    num_threads=4,
)


def tts(voice):
    d = M + voice + "/"
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=d + voice.replace("vits-piper-", "") + ".onnx",
                tokens=d + "tokens.txt",
                data_dir=d + "espeak-ng-data",
            ),
            num_threads=4,
        )
    )
    return sherpa_onnx.OfflineTts(cfg)


PHRASES = [
    ("Freefall, open Safari and search for the weather in Paris.", "open Safari and search for the weather in Paris"),
    ("Freefall, stop.", "stop"),
    ("Hey Gemini, what's the capital of Australia?", None),
    ("Freefall, open Notes and write a shopping list.", "open Notes and write a shopping list"),
    ("Freefall open the downloads folder.", "open the downloads folder"),
    ("I was reading about free fall in physics class today.", None),
    ("Freefall, mute the volume.", "mute the volume"),
    ("Skydive, scroll down.", "scroll down"),
    ("Can you tell me a joke about cats?", None),
    ("Freefall, close this tab.", "close this tab"),
    ("Freefall is a really cool project.", None),
    ("Free fall is the motion of a body under gravity.", None),
    ("Freely available tools are great.", None),
    ("Skyline views from the hotel were amazing.", None),
    ("Freefall can you open the calendar?", "can you open the calendar"),
    ("Okay Freefall, take a screenshot.", "take a screenshot"),
    # The wake word alone, then the request as the next sentence (Gemini voice mode).
    ("Freefall.", None),
    ("Open the calendar.", "open the calendar"),
    ("What's the weather like tomorrow?", None),
    ("Hey Freefall.", None),
    ("Mute the volume please.", "mute the volume please"),
]


class Parakeet:
    name = "parakeet-v3 (sherpa-onnx)"
    ms = []

    async def transcribe(self, pcm, rate):
        t = time.perf_counter()
        s = asr.create_stream()
        s.accept_waveform(rate, np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768)
        asr.decode_stream(s)
        Parakeet.ms.append((time.perf_counter() - t) * 1000)
        return s.result.text


def to16k(samples, sr):
    x = np.asarray(samples, dtype=np.float32)
    if sr != 16000:
        x = np.interp(np.arange(0, len(x), sr / 16000), np.arange(len(x)), x)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()


total_ok = total = 0
for voice, speed in (
    ("vits-piper-en_US-amy-low", 1.0),
    ("vits-piper-en_GB-alan-low", 1.0),
    ("vits-piper-en_US-amy-low", 1.35),
    ("vits-piper-en_GB-alan-low", 1.35),
):
    engine = tts(voice)
    pcm = bytes(16000)
    for text, _ in PHRASES:
        a = engine.generate(text, sid=0, speed=speed)
        pcm += to16k(a.samples, a.sample_rate) + bytes(32000)
    got, texts = [], []
    stt = Parakeet()

    async def offer(t):
        got.append(t)

    mic = MicTriggers(stt, TriggerParser(), offer)
    orig = mic.utterance

    async def spy(p, r):
        out = await orig(p, r)
        texts.append(mic.last_text)
        return out

    mic.utterance = spy

    async def chunks():
        for i in range(0, len(pcm), 960):
            yield pcm[i : i + 960], 16000

    asyncio.run(mic.run(chunks()))
    want = [w for _, w in PHRASES if w]
    print(f"\n== {voice} x{speed}: {len(texts)} utterances")
    for t in texts:
        print("   heard:", t)
    print("   tasks:", [("STOP" if g.stop else g.task) for g in got])
    ok = [("STOP" if g.stop else g.task.rstrip(".?")).lower() for g in got] == [
        ("STOP" if w == "stop" else w).lower() for w in want
    ]
    print("   all wake sentences caught, nothing else:", ok)
    total += 1
    total_ok += ok
ms = sorted(Parakeet.ms)
print(f"\nParakeet transcription per utterance on this CPU: median {ms[len(ms) // 2]:.0f} ms, max {ms[-1]:.0f} ms")
