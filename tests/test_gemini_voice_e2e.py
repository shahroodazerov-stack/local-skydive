"""Gemini voice mode end to end, inside the real brain server.

"Freefall." ... "open Safari" said near the Mac -> the microphone listener ->
Gemini Link -> the app session `freefall serve` hosts -> the planner -> a
command sent to the connected app. Only the microphone (scripted audio) and
the speech model (scripted transcripts) are stand-ins; the WebSocket, the
Hub session, Gemini Link and the planner loop are the real ones.
"""

import asyncio
import json
import types

import pytest

from freefall import gemini_link as gl
from freefall.server import hub_caller

from test_gemini_link_listen import ScriptedSTT, chunks_of, speech
from test_server import client


class NoGeminiWindow:
    """The Gemini window cannot be read (no transcript in voice mode)."""

    name = "none"

    def available(self):
        return "Gemini shows no transcript"

    def read(self):
        return []


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(gl, "play_cue", lambda kind: None)


def test_saying_freefall_then_the_task_runs_it_in_the_brain(monkeypatch):
    stt = ScriptedSTT("What's the weather like?", "Freefall.", "Open Safari.")
    real_listener = gl.run_listener

    async def listener(link, cfg, parser, *, say):
        return await real_listener(link, cfg, parser, say=say, chunks=chunks_of(speech(3)), stt=stt)

    monkeypatch.setattr(gl, "run_listener", listener)
    cfg = types.SimpleNamespace(gemini_link_listen=True, gemini_link_wake="", gemini_link_refocus=False)
    said: list[str] = []

    async def nosleep(_):
        await asyncio.sleep(0.01)

    async def run():
        async with client("dry-run") as (ws, session):
            link = asyncio.create_task(
                gl.run_in_brain(
                    hub_caller(types.SimpleNamespace(sessions={session})),
                    cfg,
                    reader=NoGeminiWindow(),
                    say=said.append,
                    sleep=nosleep,
                )
            )
            events = []
            try:
                async with asyncio.timeout(5):
                    while True:
                        event = json.loads(await ws.recv())
                        events.append(event)
                        if event["type"] == "computer.commands":
                            return events
            finally:
                link.cancel()
                await asyncio.gather(link, return_exceptions=True)

    events = asyncio.run(run())
    # The spoken request became the brain's task, and only that one ...
    tasks = [e["data"]["title"] for e in events if e["type"] == "task.updated"]
    assert tasks == ["Open Safari"]
    # ... which the planner turned into a command for the app (the scripted demo
    # planner the test session uses opens Safari).
    cmds = events[-1]["data"]["cmds"]
    assert cmds[0]["line"] == 'open "Safari"' and cmds[0]["mode"] == "dry-run"
    assert any('heard "Freefall"' in s for s in said)


def test_voice_mode_problems_show_in_the_app(capsys):
    from freefall.server import link_notices

    shown = []

    class Session:
        async def emit(self, kind, **data):
            shown.append((kind, data["text"]))

    hub = types.SimpleNamespace(sessions=set())

    async def run():
        say = link_notices(hub, wait_s=2.0, step_s=0.01)
        say(gl.MIC_SILENT_MESSAGE)  # before the app connected
        say('Gemini Link: heard "Freefall"; say what to do')  # routine: log only
        await asyncio.sleep(0.05)
        hub.sessions = {Session()}
        await asyncio.sleep(0.1)
        say("note: Gemini Link is not listening: no speech model")
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert shown == [("say", gl.MIC_SILENT_MESSAGE), ("say", "Gemini Link is not listening: no speech model")]
    assert 'heard "Freefall"' in capsys.readouterr().out  # still in the brain's log
