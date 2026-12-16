"""Speed and fluidity checks: planner warm-up, one-shot settle waits, Live
grounding cache/dedupe and event-driven frame pacing.

No network, no real clock-sensitive sleeps beyond short bounded waits.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from freefall.act.executor import ExecResult
from freefall.config import Config
from freefall.decide.fake import FakeDecider
from freefall.live.agent import LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.live.resolve import GROUNDER_CACHE_MAX, ProviderGrounder, Resolver
from freefall.providers import _http
from freefall.server import session as session_mod
from freefall.server.session import Session
from freefall.types import Frame
from test_brain import make


# ---------------------------------------------------------------------------
# Selected local/Colab planners warm while the user is still talking
# ---------------------------------------------------------------------------


class WarmPlanner:
    name = "fake:warm"
    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"
    timing = None

    def __init__(self):
        self.warm_calls = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def warm(self):
        self.warm_calls += 1
        self.started.set()
        await self.release.wait()

    async def stream(self, *args, **kwargs):
        yield 'say "ready"\n'


def test_selected_http_planner_warms_once_and_first_task_reuses_it(monkeypatch):
    planner = WarmPlanner()
    built = []

    def fake_get_provider(spec, cfg):
        built.append(spec)
        return planner

    monkeypatch.setattr(session_mod, "get_provider", fake_get_provider)

    async def run():
        s = Session(Config(provider="colab:qwen3.5-35b-a3b", decider="fake"))
        try:
            await s.create({"modes": ["dry-run"]})
            assert s.warming is not None
            await asyncio.wait_for(planner.started.wait(), 1)
            assert planner.warm_calls == 1 and built == ["colab:qwen3.5-35b-a3b"]
            # A task that starts during the warm-up reuses the same planner
            # instance and never starts a second warm-up.
            brain = s.brain()
            assert brain.provider is planner
            assert built == ["colab:qwen3.5-35b-a3b"] and planner.warm_calls == 1
            planner.release.set()
            await asyncio.wait_for(s.warming, 1)
            assert planner.warm_calls == 1
        finally:
            await s.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "spec",
    [
        "ollama:qwen3.5",
        "lmstudio:qwen3.5",
        "vllm:qwen3.5",
        "openai-compatible:qwen3.5",
        "qwen-colab:qwen3.5-35b-a3b",
        "google-colab:qwen3.5-35b-a3b",
        "colab-qwen:qwen3.5-35b-a3b",
        "strata:",
    ],
)
def test_every_local_and_colab_vendor_is_warmable(monkeypatch, spec):
    planner = WarmPlanner()
    planner.release.set()
    monkeypatch.setattr(session_mod, "get_provider", lambda _spec, _cfg: planner)

    async def run():
        s = Session(Config(provider=spec, decider="fake"))
        try:
            await s.create({"modes": ["dry-run"]})
            assert s.warming is not None
            await asyncio.wait_for(s.warming, 1)
            assert planner.warm_calls == 1
        finally:
            await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("spec", ["openrouter:google/gemini-3.1-flash-lite", "openai:gpt-6-luna", "fake:demo"])
def test_remote_and_scripted_planners_do_not_warm(monkeypatch, spec):
    built = []
    monkeypatch.setattr(session_mod, "get_provider", lambda s, c: built.append(s) or WarmPlanner())

    async def run():
        s = Session(Config(provider=spec, decider="fake"))
        try:
            await s.create({"modes": ["dry-run"]})
            assert s.warming is None and built == []
        finally:
            await s.close()

    asyncio.run(run())


def test_planner_without_warm_is_skipped_cleanly(monkeypatch):
    class Plain:
        name = "ollama:plain"
        coordinate_space = "pixels"

    built = []
    monkeypatch.setattr(session_mod, "get_provider", lambda s, c: built.append(s) or Plain())

    async def run():
        s = Session(Config(provider="ollama:plain", decider="fake"))
        try:
            await s.create({"modes": ["dry-run"]})
            assert s.warming is not None
            await asyncio.wait_for(s.warming, 1)
            assert s._warmed is None and len(built) == 1
        finally:
            await s.close()

    asyncio.run(run())


def test_http_pool_keeps_idle_connections_alive_between_turns():
    async def run():
        c = _http.client("https://example.invalid/v1")
        try:
            pool = c._transport._pool
            assert pool._keepalive_expiry >= 120.0
        finally:
            await c.aclose()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# One settle wait per action; later non-acting turns do not wait again
# ---------------------------------------------------------------------------


def test_a_settled_action_is_not_waited_on_again_by_later_turns():
    timeout = 0.3
    brain, _, _, _ = make(
        ["click 10 10\n", "wait 10\n"],
        decider=FakeDecider({"risk": 0, "step_done": 0.9}),
        dry_run=False,
        max_turns=2,
        app_response_timeout_s=timeout,
        early_done_threshold=None,
    )
    started = time.monotonic()
    result = asyncio.run(brain.run("click the button, then pause"))
    elapsed = time.monotonic() - started
    assert result.turns == 2
    # The click waits once; the wait-only turn after it must return at once.
    assert elapsed < timeout * 1.8, f"settle waited again on a non-acting turn: {elapsed:.2f}s"
    assert brain._last_dispatch_t is None and brain._last_mutating_cmd is None


def test_a_done_turn_after_a_settled_click_does_not_wait_again():
    timeout = 0.3
    brain, provider, _, _ = make(
        ["click 10 10\n", 'done "already done"\n'],
        decider=FakeDecider({"risk": 0, "step_done": 0.9}),
        dry_run=False,
        max_turns=3,
        app_response_timeout_s=timeout,
        early_done_threshold=None,
    )
    started = time.monotonic()
    result = asyncio.run(brain.run("click then finish"))
    elapsed = time.monotonic() - started
    assert result.status == "done" and result.summary == "already done"
    assert len(provider.calls) == 2
    assert elapsed < timeout * 1.8, f"the done turn paid the click's settle timeout again: {elapsed:.2f}s"


def test_a_click_that_changes_nothing_still_refuses_done_and_teaches_the_model():
    brain, provider, backend, _ = make(
        ['click 10 10\ndone "submitted"\n', 'done "already submitted"\n'],
        decider=FakeDecider({"risk": 0, "step_done": 0.9}),
        dry_run=False,
        max_turns=3,
        app_response_timeout_s=0.05,
        early_done_threshold=None,
    )
    result = asyncio.run(brain.run("submit"))
    assert len(provider.calls) == 2
    assert "No visible screen change after click 10 10" in provider.calls[1]["messages"][1].content
    assert result.status == "done" and result.summary == "already submitted"
    assert sum(e.kind == "mouse_down" for e in backend.posted) == 1


def test_a_failed_mutation_does_not_arm_the_settle_wait():
    brain, provider, _, _ = make(
        ["click 10 10\n"],
        decider=FakeDecider({"risk": 0, "step_done": 0.9}),
        dry_run=False,
        max_turns=1,
        app_response_timeout_s=0.05,
        early_done_threshold=None,
    )
    real_execute = brain.executor.execute

    async def failing_click(cmd, frame):
        if cmd.verb == "click":
            return ExecResult(cmd, error="post failed")
        return await real_execute(cmd, frame)

    brain.executor.execute = failing_click
    result = asyncio.run(brain.run("click"))
    assert len(provider.calls) == 1
    assert any("click 10 10 failed: post failed" in f for f in brain.feedback)
    assert not any("No visible screen change" in f for f in brain.feedback)
    assert brain._last_dispatch_t is None and brain._last_mutating_cmd is None
    assert result.turns == 1


def test_settle_clear_keeps_the_replan_grace_timestamp():
    brain, _, _, _ = make(
        ["click 10 10\n"],
        decider=FakeDecider({"risk": 0, "step_done": 0.9}),
        dry_run=False,
        max_turns=1,
        app_response_timeout_s=0.05,
        early_done_threshold=None,
    )
    result = asyncio.run(brain.run("click"))
    assert result.turns == 1
    assert brain._last_dispatch_t is None and brain._last_mutating_cmd is None
    assert brain._last_action_t is not None


def test_settle_returns_immediately_when_the_user_interrupted():
    brain, _, _, _ = make(
        ["click 10 10\n"],
        decider=FakeDecider({"risk": 0, "step_done": 0.1}),
        dry_run=False,
        max_turns=1,
        app_response_timeout_s=5.0,
        early_done_threshold=None,
    )
    # An action armed the settle wait, then the user took over: do not keep
    # waiting the full timeout for a screen change nobody is waiting for.
    brain._last_dispatch_t = 1.0
    brain._last_mutating_cmd = None
    brain.interrupted.set()
    started = time.monotonic()
    assert asyncio.run(brain._settle()) is False
    assert time.monotonic() - started < 0.2
    assert brain._last_dispatch_t is None


# ---------------------------------------------------------------------------
# Grounding cache and concurrent dedupe
# ---------------------------------------------------------------------------


class GroundingStub:
    coordinate_space = "pixels"
    timing = None

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.started = asyncio.Event() if len(replies) > 1 and callable(replies[0]) is False else None

    async def stream(self, msgs, images=None, max_tokens=0):
        self.calls += 1
        reply = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        if callable(reply):
            reply = await reply(msgs, images)
        yield reply


def make_grounder(provider):
    g = ProviderGrounder.__new__(ProviderGrounder)
    g.provider, g.name, g.calls, g.input_tokens, g.output_tokens = provider, "stub:grounder", 0, 0, 0
    return g


def frame(seq=1, t=1.0):
    return Frame(b"\xff\xd8jpeg", 1000, 800, t, seq=seq)


def test_grounder_caches_success_per_target_and_frame_only():
    stub = GroundingStub(["click 120 240\n"])
    g = make_grounder(stub)
    f1, f2 = frame(1, 1.0), frame(2, 2.0)
    first = asyncio.run(g.locate("Search button", f1))
    again = asyncio.run(g.locate("  search   BUTTON ", f1))
    assert first == (120, 240) and again == (120, 240)
    assert stub.calls == 1 and g.calls == 1
    # A different frame (the screen changed) never reuses stale coordinates.
    assert asyncio.run(g.locate("Search button", f2)) == (120, 240)
    assert stub.calls == 2 and g.calls == 2


def test_grounder_does_not_cache_a_miss():
    stub = GroundingStub(['say "not found"\n', "click 10 20\n"])
    g = make_grounder(stub)
    f = frame()
    assert asyncio.run(g.locate("Apply", f)) is None
    assert asyncio.run(g.locate("Apply", f)) == (10, 20)
    assert stub.calls == 2


def test_grounder_dedupes_concurrent_identical_lookups():
    gate = asyncio.Event()

    async def slow_lookup(msgs, images):
        await gate.wait()
        return "click 300 400\n"

    stub = GroundingStub([slow_lookup])
    g = make_grounder(stub)
    f = frame()

    async def run():
        first = asyncio.create_task(g.locate("Search button", f))
        second = asyncio.create_task(g.locate("search button", f))
        await asyncio.sleep(0.02)
        gate.set()
        return await asyncio.gather(first, second)

    assert asyncio.run(run()) == [(300, 400), (300, 400)]
    assert stub.calls == 1 and g.calls == 1


def test_grounder_cache_is_bounded():
    stub = GroundingStub(["click 1 2\n"])
    g = make_grounder(stub)
    for seq in range(1, GROUNDER_CACHE_MAX + 5):
        assert asyncio.run(g.locate("Search", frame(seq, float(seq)))) == (1, 2)
    assert len(g._cache) == GROUNDER_CACHE_MAX


def test_grounder_one_cancelled_waiter_does_not_cancel_a_shared_lookup():
    gate = asyncio.Event()
    started = asyncio.Event()

    async def slow_lookup(msgs, images):
        started.set()
        await gate.wait()
        return "click 300 400\n"

    stub = GroundingStub([slow_lookup])
    g = make_grounder(stub)
    f = frame()

    async def run():
        first = asyncio.create_task(g.locate("Search button", f))
        second = asyncio.create_task(g.locate("search button", f))
        await asyncio.wait_for(started.wait(), 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        gate.set()
        assert await asyncio.wait_for(second, 1) == (300, 400)

    asyncio.run(run())
    assert stub.calls == 1 and g.calls == 1


def test_grounder_cancels_the_lookup_when_its_last_waiter_leaves():
    gate = asyncio.Event()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_lookup(msgs, images):
        started.set()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "click 1 2\n"

    stub = GroundingStub([slow_lookup])
    g = make_grounder(stub)
    f = frame()

    async def run():
        caller = asyncio.create_task(g.locate("Search", f))
        await asyncio.wait_for(started.wait(), 1)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        await asyncio.wait_for(cancelled.wait(), 1)

    asyncio.run(run())
    assert g._inflight == {} and g._inflight_waiters == {}
    assert g.cached("Search", f) is None


def test_resolver_uses_a_cached_grounder_point_without_the_ax_retry_wait(monkeypatch):
    monkeypatch.setattr("freefall.live.resolve.AX_POLL_S", 0.01)
    stub = GroundingStub(["click 50 60\n"])
    g = make_grounder(stub)
    f = frame()
    queries = 0

    async def ax():
        nonlocal queries
        queries += 1
        return []  # AX has no match; the grounder finds it

    resolver = Resolver(ax, g, lambda: f)
    first = asyncio.run(resolver.find("Search button", wait_s=0.03))
    assert first is not None and (first.x, first.y) == (50, 60) and first.via == "grounder:stub:grounder"
    assert stub.calls == 1 and queries >= 1
    first_queries = queries
    started = time.monotonic()
    second = asyncio.run(resolver.find("search button", wait_s=1.0))
    elapsed = time.monotonic() - started
    assert second is not None and (second.x, second.y) == (50, 60)
    # AX is still tried first, but with a known point for this frame there is
    # no 1.5 s retry wait and no second grounding call.
    assert queries == first_queries + 1 and stub.calls == 1 and elapsed < 0.2


def test_resolver_still_prefers_ax_when_it_matches():
    stub = GroundingStub(["click 50 60\n"])
    g = make_grounder(stub)
    f = frame()

    async def ax():
        return [dict(role="AXButton", label="Search", x=10, y=20, w=40, h=20)]

    resolver = Resolver(ax, g, lambda: f)
    found = asyncio.run(resolver.find("Search", wait_s=0.05))
    assert found is not None and found.via == "ax" and (found.x, found.y) == (30, 30)
    assert stub.calls == 0


# ---------------------------------------------------------------------------
# Live activity wakes the frame pacer promptly
# ---------------------------------------------------------------------------


def test_voice_or_tool_activity_wakes_the_frame_pacer_early():
    agent = LiveAgent(None, FakeLiveBackend(), None, None)
    agent._wake_evt = asyncio.Event()

    async def run():
        waiter = asyncio.create_task(agent._pace_wait(5.0))
        await asyncio.sleep(0.01)
        agent._wake_frames()
        woke = await asyncio.wait_for(waiter, 0.3)
        assert woke is True
        assert await agent._pace_wait(0.01) is False

    started = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - started < 1.0


def test_frame_pacer_keeps_a_wakeup_that_arrives_before_the_wait():
    agent = LiveAgent(None, FakeLiveBackend(), None, None)
    agent._wake_evt = asyncio.Event()

    async def run():
        agent._wake_frames()
        started = time.monotonic()
        # The pacer cleared the event before reading frame_gap(); an activity
        # event set after that must still wake this wait at once.
        assert await agent._pace_wait(5.0, clear=False) is True
        assert time.monotonic() - started < 0.2
        # A fresh default wait still consumes a stale wake-up first.
        assert await agent._pace_wait(0.01) is False

    asyncio.run(run())


def test_server_vad_activity_switches_to_fast_frame_pacing_and_wakes_pacer():
    from test_live import local_session

    async def run():
        s, _ = local_session()
        await s.live_start()
        try:
            a = s.live
            a._wake_evt.clear()
            assert a.frame_gap() == 3.0
            await a._on_event(LiveEvent("activity", active=True))
            assert a.frame_gap() == 1.0
            assert a._wake_evt.is_set()
        finally:
            await s.live_stop()

    asyncio.run(run())


def test_tool_call_marks_activity_and_wakes_the_frame_pacer():
    class S:
        class clock:
            @staticmethod
            def now():
                return 10.0

    agent = LiveAgent.__new__(LiveAgent)
    agent.s = S()
    agent.last_tool_t = -1e9
    agent.last_voice_t = -1e9
    agent.metrics = type("M", (), {"tool_calls": [], "errors": []})()
    agent.tasks = set()
    agent._tool_tasks = {}
    agent._cancelled_calls = set()
    agent._wake_evt = asyncio.Event()
    agent.trace = []
    agent.tool_say = None

    async def tool(ev):
        return {"ok": True}

    agent._tool = tool

    async def run():
        await agent._on_event(LiveEvent("tool_call", call_id="c1", name="find", args={"target": "Search"}))
        assert agent.last_tool_t == 10.0 and agent._wake_evt.is_set()
        await asyncio.gather(*agent.tasks, return_exceptions=True)

    asyncio.run(run())
