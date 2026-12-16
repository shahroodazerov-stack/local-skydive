"""Gemini Link's microphone listener: "Freefall, ..." said to Gemini voice mode."""

import array
import asyncio
import math
import types

import pytest

from freefall import gemini_link as gl
from freefall.gemini_link import MIC_SOURCE, GeminiLink, MicTriggers, Trigger, TriggerParser

RATE = 16000
CHUNK = RATE * 30 // 1000  # 30 ms, like the real microphone source


def tone(seconds: float, amp: int = 9000) -> bytes:
    n = int(RATE * seconds)
    return array.array("h", (int(amp * math.sin(2 * math.pi * 220 * i / RATE)) for i in range(n))).tobytes()


def silence(seconds: float) -> bytes:
    return bytes(int(RATE * seconds) * 2)


def chunks_of(pcm: bytes):
    async def gen():
        for i in range(0, len(pcm), CHUNK * 2):
            yield pcm[i : i + CHUNK * 2], RATE

    return gen()


def speech(n: int) -> bytes:
    """n separate utterances: 0.6 s of 'voice' each, with a second of quiet around them."""
    return silence(0.5) + (tone(0.6) + silence(1.0)) * n


class ScriptedSTT:
    name = "fake:scripted"

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = 0

    async def transcribe(self, pcm, rate):
        self.calls += 1
        item = self.texts.pop(0) if self.texts else ""
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class NoReader:
    name = "none"

    def available(self):
        return "not open"

    def read(self):
        return []


class ListReader:
    name = "list"

    def __init__(self, frames):
        self.frames = list(frames)

    def available(self):
        return None

    def read(self):
        return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]


def make_link(reader=None, clock=None):
    submitted, stops, said = [], [], []

    async def submit(task):
        submitted.append(task)
        return {"task_id": len(submitted)}

    async def stop():
        stops.append(True)

    async def nosleep(_):
        return None

    link = GeminiLink(
        reader or NoReader(),
        submit,
        stop,
        clock=clock or Clock(),
        sleep=nosleep,
        say=said.append,
        settle_s=0.0,
    )
    return link, submitted, stops, said


@pytest.fixture(autouse=True)
def _quiet_cues(monkeypatch):
    cues: list[str] = []
    monkeypatch.setattr(gl, "play_cue", cues.append)
    return cues


def test_only_wake_word_utterances_become_tasks():
    link, submitted, _, said = make_link()
    stt = ScriptedSTT("What's the weather like in Paris?", "Freefall, open Safari.", "[BLANK_AUDIO]")
    mic = MicTriggers(stt, TriggerParser(), link.offer, say=said.append)
    asyncio.run(mic.run(chunks_of(speech(3))))
    assert stt.calls == 3 and mic.transcribed == 3
    assert submitted == ["open Safari"]
    assert any("(heard)" in s for s in said)


def test_silence_is_never_transcribed():
    link, submitted, _, _ = make_link()
    stt = ScriptedSTT("Freefall, open Safari")
    mic = MicTriggers(stt, TriggerParser(), link.offer)
    asyncio.run(mic.run(chunks_of(silence(3.0))))
    assert stt.calls == 0 and submitted == []
    # A clip the VAD hands over but which holds no speech is dropped before the model.
    assert asyncio.run(mic.utterance(silence(0.5), RATE)) is None and stt.calls == 0


def test_spoken_stop_stops_at_once():
    link, submitted, stops, _ = make_link()
    mic = MicTriggers(ScriptedSTT("Freefall, stop!"), TriggerParser(), link.offer)
    trig = asyncio.run(mic.utterance(tone(0.5), RATE))
    assert trig == Trigger("stop", stop=True, source=MIC_SOURCE)
    assert stops == [True] and submitted == []


def test_a_transcription_error_is_reported_once_and_listening_goes_on():
    link, submitted, _, said = make_link()
    stt = ScriptedSTT(RuntimeError("model crashed"), RuntimeError("model crashed"), "Freefall, open Notes")
    mic = MicTriggers(stt, TriggerParser(), link.offer, say=said.append)
    asyncio.run(mic.run(chunks_of(speech(3))))
    assert sum("could not transcribe" in s for s in said) == 1
    assert submitted == ["open Notes"]


def test_the_trailing_utterance_is_flushed_when_the_stream_ends():
    link, submitted, _, _ = make_link()
    mic = MicTriggers(ScriptedSTT("Freefall, open Mail"), TriggerParser(), link.offer)
    asyncio.run(mic.run(chunks_of(silence(0.5) + tone(0.6))))
    assert submitted == ["open Mail"]


def test_heard_and_shown_copies_of_one_request_run_once():
    clock = Clock()
    reader = ListReader([[], ["Freefall, open Safari"]])
    link, submitted, _, _ = make_link(reader, clock)

    async def go():
        await link.step()  # history
        await link.offer(Trigger("open Safari", source=MIC_SOURCE))
        clock.t += 1.0
        await link.step()  # Gemini's transcript shows the same words
        clock.t += 1.0
        await link.step()

    asyncio.run(go())
    assert submitted == ["open Safari"]


def test_gemini_reading_the_task_aloud_is_not_a_second_task():
    clock = Clock()
    link, submitted, _, _ = make_link(clock=clock)

    async def go():
        await link.offer(Trigger("open Safari", source=MIC_SOURCE))
        clock.t += 2.0  # the speakers say it back; the mic hears it
        await link.offer(Trigger("open Safari", source=MIC_SOURCE))
        clock.t += 20.0  # asked again later: that is a new request
        await link.offer(Trigger("open Safari", source=MIC_SOURCE))

    asyncio.run(go())
    assert submitted == ["open Safari", "open Safari"]


def test_mic_and_poller_never_submit_one_task_twice():
    started = []
    gate = asyncio.Event

    async def go():
        release = gate()

        async def submit(task):
            started.append(task)
            await release.wait()
            return {}

        async def stop():
            return None

        link = GeminiLink(NoReader(), submit, stop, say=lambda m: None)
        first = asyncio.create_task(link.offer(Trigger("open Safari", source=MIC_SOURCE)))
        await asyncio.sleep(0)
        second = asyncio.create_task(link.offer(Trigger("open Notes", source=MIC_SOURCE)))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(first, second)

    asyncio.run(go())
    assert started == ["open Safari", "open Notes"]


def cfg(**kw):
    base = {"stt": "openai:gpt-4o-mini-transcribe", "gemini_link_stt": "", "stt_language": ""}
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_listener_refuses_speech_to_text_that_leaves_the_mac():
    spec, why = gl.listen_stt(cfg(gemini_link_stt="openai:gpt-4o-mini-transcribe"))
    assert spec.startswith("openai:") and "only uses a speech model on this Mac" in why


def test_listener_defaults_to_an_on_device_model(monkeypatch):
    from freefall.audio import local_speech

    monkeypatch.setattr(local_speech, "problem", lambda spec: None)
    assert gl.listen_stt(cfg()) == ("parakeet:v3", None)
    assert gl.listen_stt(cfg(stt="whisper:small")) == ("whisper:small", None)
    assert gl.listen_stt(cfg(stt="whisper-local")) == ("whisper-local", None)
    assert gl.listen_stt(cfg(gemini_link_stt="canary:180m-flash")) == ("canary:180m-flash", None)
    monkeypatch.setattr(local_speech, "problem", lambda spec: f"{spec} is not downloaded")
    assert gl.listen_stt(cfg()) == ("parakeet:v3", "parakeet:v3 is not downloaded")


def test_run_listener_explains_why_it_is_not_listening():
    link, _, _, said = make_link()
    out = asyncio.run(gl.run_listener(link, cfg(gemini_link_stt="openai:x"), TriggerParser(), say=said.append))
    assert out is None and "not listening" in said[0]


def test_run_listener_survives_a_broken_microphone():
    link, _, _, said = make_link()

    async def broken():
        raise RuntimeError("no input device")
        yield  # pragma: no cover

    stt = ScriptedSTT()
    asyncio.run(gl.run_listener(link, cfg(), TriggerParser(), say=said.append, chunks=broken(), stt=stt))
    assert "listening for" in said[0] and "no input device" in said[-1]


def test_run_listener_builds_the_configured_model(monkeypatch):
    link, submitted, _, _ = make_link()
    from freefall.audio import sources

    monkeypatch.setattr(sources, "mic_chunks", lambda rate: chunks_of(speech(1)))
    mic = asyncio.run(
        gl.run_listener(link, cfg(gemini_link_stt="fake:Freefall, open Finder"), TriggerParser(), say=lambda m: None)
    )
    assert mic is not None and submitted == ["open Finder"]


def test_brain_starts_listening_before_gemini_can_be_read(monkeypatch):
    started = []

    async def fake_listener(link, cfg, parser, *, say):
        started.append(cfg.gemini_link_listen)
        await link.offer(Trigger("open Safari", source=MIC_SOURCE))

    monkeypatch.setattr(gl, "run_listener", fake_listener)
    calls = []

    async def call(op, **args):
        calls.append((op, args))
        return {}

    class Stop(Exception):
        pass

    sleeps = {"n": 0}

    async def sleep(_):
        sleeps["n"] += 1
        await asyncio.sleep(0)
        if sleeps["n"] > 3:
            raise Stop

    config = types.SimpleNamespace(
        gemini_link_wake="", gemini_link_source="auto", gemini_link_refocus=False, gemini_link_listen=True
    )
    with pytest.raises(Stop):
        asyncio.run(gl.run_in_brain(call, config, reader=NoReader(), say=lambda m: None, sleep=sleep))
    assert started == [True] and calls == [("run_task", {"text": "open Safari"})]


def test_cli_listen_runs_on_the_microphone_alone(monkeypatch, capsys):
    from freefall.audio import sources
    from freefall.cli import main

    monkeypatch.setattr(gl, "make_reader", lambda source: NoReader())
    monkeypatch.setattr(sources, "mic_chunks", lambda rate: chunks_of(speech(1)))
    assert main(["gemini-link", "--listen", "--stt", "fake:Freefall, open Safari", "--print-only"]) == 0
    captured = capsys.readouterr()
    assert "TASK open Safari" in captured.out and "microphone only" in captured.err


def test_cli_listen_refuses_cloud_speech(monkeypatch, capsys):
    from freefall.cli import main

    monkeypatch.setattr(gl, "make_reader", lambda source: NoReader())
    assert main(["gemini-link", "--listen", "--stt", "openai:gpt-4o-mini-transcribe"]) == 1
    assert "cannot listen" in capsys.readouterr().err


def test_setup_listen_saves_and_checks(tmp_path, monkeypatch, capsys):
    from freefall.audio import local_speech
    from freefall.cli import main

    monkeypatch.setattr(local_speech, "problem", lambda spec: None)
    path = tmp_path / "config.toml"
    main(["setup", "--planner", "", "--listen", "--no-download", "--config", str(path)])
    out = capsys.readouterr().out
    assert "gemini_link_listen = true" in path.read_text()
    assert "Listening" in out and "parakeet:v3" in out


def test_doctor_line_reports_listening(monkeypatch):
    from freefall.audio import local_speech
    from freefall.cli import gemini_link_line

    monkeypatch.setattr(gl.sys, "platform", "linux")
    monkeypatch.setattr(local_speech, "problem", lambda spec: None)
    on = cfg(gemini_link=True, gemini_link_listen=True)
    assert "listening with parakeet:v3" in gemini_link_line(on)
    cloud = cfg(gemini_link=True, gemini_link_listen=True, gemini_link_stt="openai:x")
    assert "not listening" in gemini_link_line(cloud)


def test_real_recordings_are_cut_into_one_utterance_each():
    from pathlib import Path

    from freefall.audio.sources import read_wav, resample

    voice = Path(__file__).parent / "fixtures" / "voice"
    pcm = b""
    for name in ("en_open_type", "cough", "en_fast", "en_stop", "silence"):
        clip, rate = read_wav(voice / f"{name}.wav")
        pcm += (resample(clip, rate, RATE) if rate != RATE else clip) + silence(1.0)
    link, submitted, stops, _ = make_link()
    # What a speech model would say for each clip, in order; the silence yields no clip.
    stt = ScriptedSTT("Freefall, open TextEdit and type hello.", "(coughs)", "What time is it?", "Freefall, stop.")
    mic = MicTriggers(stt, TriggerParser(), link.offer)
    asyncio.run(mic.run(chunks_of(pcm)))
    assert stt.calls == 4 and mic.fired == 2
    assert submitted == ["open TextEdit and type hello"] and stops == [True]


# Transcripts Parakeet v3 actually produced for synthetic speech (two voices,
# two speeds; scripts/dev/real_listen.py). Commas come and go, the wake word
# is misheard, and prose that starts with it must not run.
@pytest.mark.parametrize(
    "heard,task",
    [
        (
            "Free Fall, open safari and search for the weather in Paris.",
            "open safari and search for the weather in Paris",
        ),
        ("Free fall stop.", "stop"),
        ("Freeful stop.", "stop"),
        ("Free fall open the downloads folder.", "open the downloads folder"),
        ("Freefall open the downloads folder.", "open the downloads folder"),
        ("Freeful open the Downloads folder.", "open the Downloads folder"),
        ("Freefall mute the volume.", "mute the volume"),
        ("Skydive scroll down.", "scroll down"),
        ("Free Fall can you open the calendar?", "can you open the calendar?"),
        ("Freeful, can you open the calendar?", "can you open the calendar?"),
        ("Okay Freefall, take a screenshot.", "take a screenshot"),
    ],
)
def test_real_transcripts_with_the_wake_word_run(heard, task):
    trig = TriggerParser().parse_spoken(heard)
    assert trig is not None
    assert ("stop" if trig.stop else trig.task) == task


@pytest.mark.parametrize(
    "heard",
    [
        "Hey Gemini, what's the capital of Australia?",
        "I was reading about free fall in physics class today.",
        "Can you tell me a joke about cats?",
        "Free Fall is a really cool project.",
        "Freefall is a really cool project.",
        "Freeful is a really cool project.",
        "Free fall is the motion of a body under gravity.",
        "Free four is the motion of a body under gravity.",
        "3 4 is the motion of a body under gravity.",
        "Freely available tools are great.",
        "Skyline views from the hotel were amazing.",
        "Freefall was slow yesterday.",
        "Freefall",
    ],
)
def test_real_transcripts_without_a_request_do_not_run(heard):
    assert TriggerParser().parse_spoken(heard) is None


def test_typed_text_still_needs_the_separator():
    # On screen, "Freefall open Notes" with no comma stays prose; only the mic is lenient.
    assert TriggerParser().parse_line("Freefall open the downloads folder") is None
    assert TriggerParser().parse_line("Freeful, open Notes") is None


# ------------------------------------------- "Freefall" ... then the request
def test_wake_word_alone_then_the_request(_quiet_cues):
    link, submitted, _, said = make_link()
    stt = ScriptedSTT("Freefall.", "Open Safari and search for the weather.")
    mic = MicTriggers(stt, TriggerParser(), link.offer, say=said.append)
    asyncio.run(mic.run(chunks_of(speech(2))))
    assert submitted == ["Open Safari and search for the weather"]
    assert _quiet_cues == ["armed", "accepted"]
    assert any('heard "Freefall"' in s for s in said)


@pytest.mark.parametrize("wake", ["Freefall.", "Hey Freefall", "Free fall?", "Freeful.", "Okay, Freefall!", "Skydive."])
def test_misheard_or_greeted_wake_word_alone_arms_the_listener(wake):
    assert TriggerParser().is_wake_only(wake)


@pytest.mark.parametrize("text", ["Free", "Freefall is great", "Football.", "Hey there", "", "Fall."])
def test_other_short_sentences_do_not_arm_it(text):
    assert not TriggerParser().is_wake_only(text)


def test_the_follow_up_window_closes():
    link, submitted, _, _ = make_link()
    t = Clock()
    mic = MicTriggers(ScriptedSTT(), TriggerParser(), link.offer, clock=t, say=lambda m: None)

    async def go():
        mic.stt.texts = ["Freefall.", "What's for dinner tonight?"]
        t.t = 0.0
        await mic.utterance(tone(0.6), RATE)
        t.t = 9.0  # after LISTEN_FOLLOW_UP_S
        await mic.utterance(tone(0.6), RATE)
        mic.stt.texts = ["Freefall", "open Notes", "and also open Mail"]
        t.t = 20.0
        await mic.utterance(tone(0.6), RATE)
        t.t = 22.0
        await mic.utterance(tone(0.6), RATE)
        t.t = 23.0  # the window closed with the task: this is talk to Gemini
        await mic.utterance(tone(0.6), RATE)

    asyncio.run(go())
    assert submitted == ["open Notes"]


def test_stop_after_the_wake_word_stops():
    link, submitted, stops, _ = make_link()
    mic = MicTriggers(ScriptedSTT("Freefall.", "Stop."), TriggerParser(), link.offer, say=lambda m: None)
    asyncio.run(mic.run(chunks_of(speech(2))))
    assert stops and not submitted


def test_serve_gemini_voice_turns_on_the_link_and_the_microphone(tmp_path):
    import argparse

    from freefall.cli import _config_from_args

    args = argparse.Namespace(config=str(tmp_path / "none.toml"), gemini_voice=True)
    (tmp_path / "none.toml").write_text("")
    cfg = _config_from_args(args)
    assert cfg.gemini_link is True and cfg.gemini_link_listen is True
    args.gemini_voice = False
    assert _config_from_args(args).gemini_link_listen is False


@pytest.mark.parametrize(
    "heard,task",
    [("Three fall stop.", "stop"), ("Three fall, open Mail.", "open Mail"), ("Tree fall open Notes", "open Notes")],
)
def test_a_misheard_first_half_with_a_clear_fall_still_counts(heard, task):
    trig = TriggerParser().parse_spoken(heard)
    assert trig is not None and (trig.stop if task == "stop" else trig.task == task)


@pytest.mark.parametrize(
    "text",
    ["Three fall is coming", "Free for all tonight", "The tree fell down", "Three falls in a row", "Three ball game"],
)
def test_near_misses_that_are_ordinary_speech_do_not_count(text):
    assert TriggerParser().parse_spoken(text) is None


def test_a_microphone_that_gives_only_zeros_is_reported_once():
    link, submitted, _, said = make_link()
    mic = MicTriggers(ScriptedSTT(), TriggerParser(), link.offer, say=said.append)
    asyncio.run(mic.run(chunks_of(silence(12.0))))
    assert [s for s in said if "only silence" in s] == [gl.MIC_SILENT_MESSAGE]
    assert "Privacy & Security > Microphone" in gl.MIC_SILENT_MESSAGE


def test_a_quiet_room_is_not_reported():
    # Real microphones always carry a little noise: never exact zeros.
    import random

    rng = random.Random(1)
    noise = array.array("h", (rng.randint(-3, 3) for _ in range(RATE * 12))).tobytes()
    link, _, _, said = make_link()
    mic = MicTriggers(ScriptedSTT(), TriggerParser(), link.offer, say=said.append)
    asyncio.run(mic.run(chunks_of(noise)))
    assert not any("only silence" in s for s in said)


def _voice_check(pcm, *texts, seconds=30.0):
    lines = []
    cfg = types.SimpleNamespace(gemini_link_wake="")
    code = asyncio.run(
        gl.voice_check(cfg, seconds=seconds, out=lines.append, chunks=chunks_of(pcm), stt=ScriptedSTT(*texts))
    )
    return code, "\n".join(lines)


def test_voice_check_reports_the_task_it_would_run():
    code, text = _voice_check(speech(2), "Freefall.", "Open Safari.")
    assert code == 0
    assert 'heard: "Freefall." -> wake word, waiting' in text
    assert "would run: Open Safari" in text


def test_voice_check_explains_a_silent_microphone():
    code, text = _voice_check(silence(6), seconds=6)
    assert code == 1
    assert text.count("only silence") == 1 and "Privacy & Security > Microphone" in text


def test_voice_check_explains_a_missing_wake_word():
    code, text = _voice_check(speech(1), "Open Safari.")
    assert code == 1
    assert 'heard: "Open Safari." -> ignored' in text
    assert 'no sentence started with "Freefall"' in text


def test_voice_check_needs_an_on_device_speech_model():
    lines = []
    cfg = types.SimpleNamespace(gemini_link_wake="", stt="openai:whisper-1", gemini_link_stt="openai:whisper-1")
    assert asyncio.run(gl.voice_check(cfg, out=lines.append)) == 1
    assert "cannot listen" in lines[0]


def test_onsets_find_a_louder_voice_starting_over_a_quieter_one():
    pcm = tone(3.0, amp=2500) + tone(2.0, amp=12000) + silence(0.5)
    starts = gl.speech_onsets(pcm, RATE)
    assert any(abs(b / 2 / RATE - 2.9) < 0.15 for b in starts)
    assert gl.speech_onsets(tone(4.0, amp=6000), RATE) == []  # steady sound: nothing starts


def test_talking_over_gemini_is_heard_on_a_second_listen():
    # Gemini answering softly, then you over it: the model first writes down
    # Gemini, and on a second listen from where your voice starts, a garbled wake word.
    got = []

    async def offer(t):
        got.append(t)

    stt = ScriptedSTT("Sure, the weather in Paris tomorrow looks mild.", "Rayfall, open Safari.")
    mic = MicTriggers(stt, TriggerParser(), offer, say=lambda m: None, cue=lambda k: None)
    pcm = silence(0.5) + tone(3.0, amp=2500) + tone(2.0, amp=12000) + silence(1.0)
    asyncio.run(mic.run(chunks_of(pcm)))
    assert [t.task for t in got] == ["open Safari"]
    assert mic.rescued == 1


def test_garbled_wake_words_count_only_on_a_second_listen():
    p = TriggerParser()
    for text in ("Rayfall, open Safari.", "Free haul, open Notes.", "Pre call, take a screenshot."):
        assert p.parse_spoken(text) is None
        assert p.parse_spoken(text, loose=True) is not None, text
    for text in (
        "Recall the meeting notes.",
        "Waterfall is pretty.",
        "Free time, open Notes.",
        "We call, open Notes.",
        "Waterfall, open Notes.",
        "Downfall, open Notes.",
    ):
        assert p.parse_spoken(text, loose=True) is None, text


def test_a_short_sentence_is_not_listened_to_twice():
    stt = ScriptedSTT("Rayfall, open Safari.", "Freefall, open Safari.")
    got = []

    async def offer(t):
        got.append(t)

    mic = MicTriggers(stt, TriggerParser(), offer, say=lambda m: None, cue=lambda k: None)
    asyncio.run(mic.run(chunks_of(speech(1))))
    assert got == [] and stt.calls == 1
