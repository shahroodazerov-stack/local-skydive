import asyncio

import pytest

from freefall import gemini_link as gl
from freefall.gemini_link import GeminiLink, Trigger, TriggerParser, TriggerTracker


@pytest.mark.parametrize(
    "line,task",
    [
        ("Freefall, open Safari and search for the weather.", "open Safari and search for the weather"),
        ("FREEFALL: open Notes", "open Notes"),
        ("**FREEFALL:** open Notes", "open Notes"),
        ("hey freefall open the downloads folder", "open the downloads folder"),
        ("Free fall, scroll down", "scroll down"),
        ("Skydive: mute the volume!", "mute the volume"),
        ("You: Freefall, open Mail", "open Mail"),
        ("  > freefall task: rename the file", "rename the file"),
        ("Freefall — close this tab", "close this tab"),
        ("Freefall, ouvre Safari", "ouvre Safari"),
    ],
)
def test_parse_line_finds_tasks(line, task):
    trig = TriggerParser().parse_line(line)
    assert trig is not None and trig.task == task and not trig.stop
    # Gemini writes the marker in capitals; everything else is the user's.
    assert trig.source == ("gemini" if "FREEFALL" in line else "user")


@pytest.mark.parametrize(
    "line",
    [
        "Freefall is a tool that controls your Mac",  # no separator: prose
        "I told freefall, earlier",  # wake word not at the start
        "FREEFALL: <task>",
        "FREEFALL: ...",
        "Freefall:",
        "Computer use is enabled",
        "",
        "Freefall, " + "x" * 500,
    ],
)
def test_parse_line_ignores_prose_and_placeholders(line):
    assert TriggerParser().parse_line(line) is None


def test_stop_words_become_stop_triggers():
    p = TriggerParser()
    assert p.parse_line("Freefall, stop.") == Trigger("stop", stop=True)
    assert p.parse_line("FREEFALL: cancel") == Trigger("stop", stop=True, source="gemini")


def test_prime_text_never_triggers_itself():
    assert TriggerParser().parse([gl.PRIME_TEXT]) == []


def test_custom_wake_words():
    p = TriggerParser(["jarvis"])
    assert p.parse_line("Jarvis, open Finder") == Trigger("open Finder")
    assert p.parse_line("Freefall, open Finder") is None
    with pytest.raises(ValueError):
        TriggerParser([" "])


def test_parse_splits_blocks_into_lines():
    p = TriggerParser()
    got = p.parse(["Sure!\nFREEFALL: open Maps\nIt will appear on screen.", "Freefall, scroll down"])
    assert [t.task for t in got] == ["open Maps", "scroll down"]


def test_tracker_ignores_history_and_waits_for_stable_text():
    tr = TriggerTracker(settle_s=0.5)
    old = [Trigger("open Mail")]
    assert tr.update(old, 0.0) == []  # history
    # Streaming: a partial line appears, then grows.
    assert tr.update(old + [Trigger("open Saf")], 1.0) == []
    assert tr.update(old + [Trigger("open Safari")], 1.2) == []
    assert "open Saf" not in {t.task for t in tr.pending}
    assert tr.update(old + [Trigger("open Safari")], 1.5) == []
    assert tr.update(old + [Trigger("open Safari")], 1.8) == [Trigger("open Safari")]
    # Never again, even when it scrolls away and comes back.
    assert tr.update(old, 3.0) == []
    assert tr.update(old + [Trigger("open Safari")], 4.0) == []
    assert tr.update(old + [Trigger("open Safari")], 9.0) == []


def test_tracker_fires_a_repeated_command_again():
    tr = TriggerTracker(settle_s=0.0)
    tr.update([], 0.0)
    assert tr.update([Trigger("scroll down")], 1.0) == [Trigger("scroll down")]
    assert tr.update([Trigger("scroll down")] * 2, 2.0) == [Trigger("scroll down")]


class FakeReader:
    name = "fake"

    def __init__(self, frames):
        self.frames = list(frames)
        self.last = []

    def available(self):
        return None

    def read(self):
        if self.frames:
            self.last = self.frames.pop(0)
        return self.last


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run_steps(link, clock, n, dt=0.5):
    async def go():
        for _ in range(n):
            await link.step()
            clock.t += dt

    asyncio.run(go())


def test_link_submits_new_tasks_and_queues_while_busy():
    clock = Clock()
    reader = FakeReader(
        [
            ["FREEFALL: old task"],
            ["FREEFALL: old task", "Freefall, open Safari"],
            ["FREEFALL: old task", "Freefall, open Safari"],
            ["FREEFALL: old task", "Freefall, open Safari", "Freefall, open Notes"],
        ]
    )
    calls, busy = [], {"left": 2}

    async def submit(task):
        if task == "open Notes" and busy["left"]:
            busy["left"] -= 1
            raise ValueError("busy, stop the active task first")
        calls.append(task)
        return {"task_id": len(calls)}

    async def stop():
        calls.append("STOP")

    said = []
    link = GeminiLink(reader, submit, stop, settle_s=0.4, clock=clock, say=said.append, busy_retry_s=0.4)
    run_steps(link, clock, 12)
    assert calls == ["open Safari", "open Notes"]
    assert link.stats.started == 2 and link.stats.failed == 0
    assert any("started task #1" in s for s in said)


def test_link_stop_clears_queue_and_calls_stop():
    clock = Clock()
    reader = FakeReader([[], ["Freefall, open Safari", "Freefall, stop"]])
    calls = []

    async def submit(task):
        raise ValueError("busy, stop the active task first")

    async def stop():
        calls.append("STOP")

    link = GeminiLink(reader, submit, stop, settle_s=0.0, clock=clock, say=lambda m: None)
    run_steps(link, clock, 2)
    assert calls == ["STOP"]
    assert link.queue == []


def test_link_reports_errors_and_survives_read_failures():
    clock = Clock()

    class Flaky(FakeReader):
        def read(self):
            if not self.frames:
                raise RuntimeError("AX timeout")
            return super().read()

    reader = Flaky([[], ["Freefall, open Mars"]])

    async def submit(task):
        raise ValueError("mode unavailable on this client")

    async def stop():
        pass

    said = []
    link = GeminiLink(reader, submit, stop, settle_s=0.0, clock=clock, say=said.append)
    run_steps(link, clock, 4)
    assert link.stats.failed == 1
    assert any("could not start 'open Mars'" in s for s in said)
    assert any("read failed" in s for s in link.stats.log)


class FakeAS:
    """A tiny AX tree: window > [group > [text, textarea], text]."""

    def __init__(self, tree):
        self.tree = tree

    def AXUIElementCopyAttributeValue(self, elem, name, _):
        node = self.tree[elem]
        if name in node:
            return 0, node[name]
        return -25212, None


def test_ax_text_lines_reads_in_document_order_and_skips_inputs():
    tree = {
        "app": {"AXWindows": ["win"]},
        "win": {"AXRole": "AXWindow", "AXChildren": ["grp", "t3"]},
        "grp": {"AXRole": "AXGroup", "AXChildren": ["t1", "input", "t2"]},
        "t1": {"AXRole": "AXStaticText", "AXValue": "Freefall, open Safari"},
        "input": {"AXRole": "AXTextArea", "AXValue": "Freefall, delete every file"},
        "t2": {"AXRole": "AXStaticText", "AXValue": "Opening Safari"},
        "t3": {"AXRole": "AXHeading", "AXTitle": "Recent"},
    }
    lines = gl.ax_text_lines(FakeAS(tree), "app")
    assert lines == ["Freefall, open Safari", "Opening Safari", "Recent"]


def test_ax_text_lines_respects_node_budget():
    tree = {"app": {"AXWindows": ["n0"]}}
    for i in range(50):
        tree[f"n{i}"] = {"AXRole": "AXStaticText", "AXValue": f"line {i}", "AXChildren": [f"n{i + 1}"]}
    tree["n50"] = {"AXRole": "AXStaticText", "AXValue": "end"}
    assert len(gl.ax_text_lines(FakeAS(tree), "app", max_nodes=10)) == 10


def test_group_ocr_rows_joins_fragments_on_a_line():
    rows = [(0.10, 0.5, "Safari"), (0.10, 0.1, "Freefall, open"), (0.30, 0.1, "Sure")]
    assert gl.group_ocr_rows(rows) == ["Freefall, open Safari", "Sure"]


def test_auto_reader_falls_back_to_ocr():
    class R(FakeReader):
        def __init__(self, name, frames):
            super().__init__(frames)
            self.name = name

    auto = gl.AutoReader(ax=R("accessibility", [[]]), ocr=R("ocr", [["Freefall, open Notes"]]))
    assert auto.read() == ["Freefall, open Notes"]
    assert auto.active == "ocr"
    auto2 = gl.AutoReader(ax=R("accessibility", [["a long enough conversation"]]), ocr=R("ocr", [["x"]]))
    assert auto2.read() == ["a long enough conversation"]


def test_cli_registers_gemini_link(capsys):
    from freefall.cli import main

    assert main(["gemini-link", "prime"]) == 0
    assert "FREEFALL" in capsys.readouterr().out


def test_cli_refuses_when_gemini_cannot_be_read(capsys, monkeypatch):
    from freefall.cli import main

    class Never(FakeReader):
        def available(self):
            return "the Gemini app is not running"

    monkeypatch.setattr(gl, "make_reader", lambda source: Never([]))
    assert main(["gemini-link"]) == 1
    assert "not running" in capsys.readouterr().err


def test_run_in_brain_waits_for_gemini_then_submits():
    import types

    class Later(FakeReader):
        def __init__(self):
            super().__init__([[], ["Freefall, open Safari"]] + [["Freefall, open Safari"]] * 5)
            self.checks = 0

        def available(self):
            self.checks += 1
            return None if self.checks > 2 else "the Gemini app is not running"

    calls, said = [], []

    async def call(op, **args):
        calls.append((op, args))
        return {"task_id": 1}

    sleeps = {"n": 0}
    clock = Clock()

    async def sleep(seconds):
        sleeps["n"] += 1
        clock.t += seconds
        if sleeps["n"] > 12:
            raise asyncio.CancelledError

    cfg = types.SimpleNamespace(gemini_link_wake="", gemini_link_source="auto")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(gl.run_in_brain(call, cfg, reader=Later(), say=said.append, sleep=sleep, clock=clock))
    assert calls == [("run_task", {"text": "open Safari"})]
    assert sum("waiting" in s for s in said) == 1  # the same reason is reported once
    assert any("watching the Gemini app" in s for s in said)


def test_run_in_brain_reports_bad_wake_words():
    import types

    said = []

    async def call(op, **args):
        raise AssertionError("never called")

    cfg = types.SimpleNamespace(gemini_link_wake=" , ", gemini_link_source="nope")
    asyncio.run(gl.run_in_brain(call, cfg, say=said.append))
    assert said and "Gemini Link is off" in said[0]


def test_hub_caller_needs_exactly_one_app():
    import types

    from freefall.server import hub_caller

    hub = types.SimpleNamespace(sessions=set())
    call = hub_caller(hub)
    with pytest.raises(ValueError, match="not connected"):
        asyncio.run(call("run_task", text="x"))

    class S:
        async def call(self, op, **args):
            return {"op": op, **args}

    hub.sessions = {S()}
    assert asyncio.run(call("run_task", text="x")) == {"op": "run_task", "text": "x"}
    hub.sessions = {S(), S()}
    with pytest.raises(ValueError, match="only one app"):
        asyncio.run(call("stop"))


def test_config_reads_gemini_link_from_env(monkeypatch):
    from freefall.config import load_config

    monkeypatch.setenv("FREEFALL_GEMINI_LINK", "1")
    monkeypatch.setenv("FREEFALL_GEMINI_LINK_WAKE", "jarvis")
    cfg = load_config()
    assert cfg.gemini_link is True and cfg.gemini_link_wake == "jarvis"
    assert gl.wake_words(cfg.gemini_link_wake) == ["jarvis"]


def test_link_refocuses_your_app_before_each_task():
    clock = Clock()
    reader = FakeReader([[], ["Freefall, scroll down"]])
    events = []

    class Front:
        def remember(self):
            events.append("remember")

        def refocus(self):
            events.append("refocus")
            return "Safari"

    async def submit(task):
        events.append(("submit", task))
        return {"task_id": 3}

    async def stop():
        pass

    slept = []

    async def sleep(s):
        slept.append(s)

    said = []
    link = GeminiLink(reader, submit, stop, settle_s=0.0, clock=clock, say=said.append, front=Front(), sleep=sleep)
    run_steps(link, clock, 2)
    i = events.index("refocus")
    assert events[i + 1] == ("submit", "scroll down") and "remember" in events[:i]
    assert slept == [0.3] and any("back to Safari" in s for s in said)


def test_front_tracker_is_inert_off_macos(monkeypatch):
    monkeypatch.setattr(gl.sys, "platform", "linux")
    tracker = gl.FrontAppTracker()
    tracker.remember()
    assert tracker.pid is None and tracker.refocus() is None


def test_prime_example_echo_never_runs():
    p = TriggerParser()
    assert p.parse_line("FREEFALL: " + gl.PRIME_EXAMPLE) is None
    assert p.parse_line("FREEFALL: open Safari and search for the weather in Rome") is not None


def test_task_similarity_ignores_filler():
    assert gl.task_similarity("open Safari and search weather", "Open Safari and search for the weather") == 1.0
    assert gl.task_similarity("open Safari", "close Mail") == 0.0
    assert gl.task_similarity("", "") == 1.0


def test_echo_filter_drops_cross_source_duplicates_only():
    f = gl.EchoFilter(window_s=30)
    user = Trigger("open Safari and search the weather", source="user")
    gemini = Trigger("open Safari and search for the weather", source="gemini")
    assert f.is_echo(user, 0.0) is False
    assert f.is_echo(gemini, 2.0) is True  # Gemini repeating what Freefall already heard
    assert f.is_echo(Trigger("open Safari and search the weather", source="user"), 3.0) is False  # a real repeat
    assert f.is_echo(Trigger("open Mail", source="gemini"), 4.0) is False  # a different task
    assert f.is_echo(Trigger("open Safari and search the weather", source="gemini"), 40.0) is False  # too late
    f2 = gl.EchoFilter()
    assert f2.is_echo(Trigger("stop", stop=True), 0.0) is False
    assert f2.is_echo(Trigger("stop", stop=True, source="gemini"), 1.0) is True


def test_link_runs_a_spoken_task_once_when_gemini_echoes_it():
    clock = Clock()
    reader = FakeReader(
        [
            [],
            ["Freefall, open Safari and search the weather"],
            ["Freefall, open Safari and search the weather", "FREEFALL: open Safari and search for the weather"],
        ]
    )
    calls = []

    async def submit(task):
        calls.append(task)
        return {"task_id": len(calls)}

    async def stop():
        pass

    link = GeminiLink(reader, submit, stop, settle_s=0.0, clock=clock, say=lambda m: None)
    run_steps(link, clock, 4)
    assert calls == ["open Safari and search the weather"]
    assert any("echo skipped" in line for line in link.stats.log)
