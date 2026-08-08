"""Tests for the Google AI Mode MCP server.

The default suite is fast and hermetic: it swaps the real
:class:`GoogleAISession` (which launches a browser and hits Google) for a
:class:`FakeSession`, so we exercise the *MCP tool layer* — schemas, session
routing, return shapes, error handling — without any network or browser.

Run the fast suite:      pytest
Include the live test:   RUN_LIVE=1 pytest -m live

Everything talks to the server through FastMCP's in-memory ``Client``, i.e. the
same client-side API a real MCP host uses.
"""

from __future__ import annotations

import asyncio
import os

import pytest
import pytest_asyncio
from fastmcp import Client
from fastmcp.exceptions import ToolError

import server
from google_ai import BotDetectedError


# --------------------------------------------------------------------------- #
# Fakes / fixtures                                                            #
# --------------------------------------------------------------------------- #
class FakeSession:
    """Stand-in for GoogleAISession that records prompts instead of browsing.

    Optional scripted ``BotDetectedError`` raises let tests simulate Google's
    anti-bot response. ``bot_raises_remaining`` counts down on each call: when
    > 0, ``ask`` raises instead of returning the canned reply.
    """

    created: list["FakeSession"] = []

    def __init__(self, headless: bool) -> None:
        self.headless = headless
        self.prompts: list[str] = []
        self.closed = False
        self.bot_raises_remaining: int = 0
        FakeSession.created.append(self)

    @classmethod
    async def create(cls, playwright, headless: bool = False) -> "FakeSession":
        return cls(headless)

    async def ask(self, prompt: str, timeout: float = 60.0) -> dict:
        self.prompts.append(prompt)
        if self.bot_raises_remaining > 0:
            self.bot_raises_remaining -= 1
            raise BotDetectedError(
                f"https://www.google.com/sorry/index?continue=... (fake)"
            )
        return {
            "reply": f"reply::{prompt}",
            "links": [
                {"name": "Example Domain", "url": "https://example.com"},
                {"name": "Wikipedia", "url": "https://en.wikipedia.org/wiki/Main_Page"},
            ],
        }

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_env(monkeypatch):
    """Replace browser-backed dependencies with in-memory fakes."""

    async def fake_get_pw():
        return object()  # opaque sentinel; FakeSession.create ignores it

    monkeypatch.setattr(server, "_get_playwright", fake_get_pw)
    monkeypatch.setattr(server, "GoogleAISession", FakeSession)
    server._sessions.clear()
    FakeSession.created.clear()
    yield
    server._sessions.clear()
    FakeSession.created.clear()


@pytest_asyncio.fixture
async def client(fake_env):
    async with Client(server.mcp) as c:
        yield c


# --------------------------------------------------------------------------- #
# Tool discovery / schema                                                     #
# --------------------------------------------------------------------------- #
async def test_tools_registered(client):
    names = {t.name for t in await client.list_tools()}
    assert {"start_session", "ask"} <= names


async def test_ask_schema_requires_session_and_prompt(client):
    ask = next(t for t in await client.list_tools() if t.name == "ask")
    schema = ask.inputSchema
    assert set(schema["required"]) == {"session_id", "prompt"}
    assert schema["properties"]["session_id"]["type"] == "string"
    assert schema["properties"]["prompt"]["type"] == "string"


async def test_start_session_has_no_required_params(client):
    start = next(t for t in await client.list_tools() if t.name == "start_session")
    assert start.inputSchema.get("required", []) == []


# --------------------------------------------------------------------------- #
# start_session                                                               #
# --------------------------------------------------------------------------- #
async def test_start_session_returns_session_id(client):
    data = (await client.call_tool("start_session", {})).data
    assert isinstance(data["session_id"], str)
    assert data["session_id"]  # non-empty
    assert data["session_id"] in server._sessions


async def test_start_session_ids_are_unique(client):
    a = (await client.call_tool("start_session", {})).data["session_id"]
    b = (await client.call_tool("start_session", {})).data["session_id"]
    assert a != b
    assert len(server._sessions) == 2


async def test_start_session_passes_headless_flag(client):
    await client.call_tool("start_session", {})
    assert FakeSession.created[-1].headless == server._read_headless()


# --------------------------------------------------------------------------- #
# ask                                                                         #
# --------------------------------------------------------------------------- #
async def test_ask_returns_reply_and_links(client):
    sid = (await client.call_tool("start_session", {})).data["session_id"]
    data = (await client.call_tool(
        "ask", {"session_id": sid, "prompt": "hello world"}
    )).data

    assert data["reply"] == "reply::hello world"
    assert isinstance(data["links"], list)
    for link in data["links"]:
        assert set(link) == {"name", "url"}
        assert link["url"].startswith("http")


async def test_ask_routes_to_the_right_session(client):
    s1 = (await client.call_tool("start_session", {})).data["session_id"]
    s2 = (await client.call_tool("start_session", {})).data["session_id"]

    await client.call_tool("ask", {"session_id": s1, "prompt": "q1"})
    await client.call_tool("ask", {"session_id": s2, "prompt": "q2"})

    assert server._sessions[s1].prompts == ["q1"]
    assert server._sessions[s2].prompts == ["q2"]


async def test_multiturn_reuses_same_session_instance(client):
    sid = (await client.call_tool("start_session", {})).data["session_id"]
    await client.call_tool("ask", {"session_id": sid, "prompt": "first"})
    await client.call_tool("ask", {"session_id": sid, "prompt": "second"})

    # both prompts landed on the one underlying session -> context preserved
    assert server._sessions[sid].prompts == ["first", "second"]


async def test_ask_unknown_session_raises(client):
    with pytest.raises(ToolError):
        await client.call_tool(
            "ask", {"session_id": "does-not-exist", "prompt": "hi"}
        )


async def test_ask_requires_arguments(client):
    # missing prompt -> input validation error surfaced to the client
    sid = (await client.call_tool("start_session", {})).data["session_id"]
    with pytest.raises(ToolError):
        await client.call_tool("ask", {"session_id": sid})


# --------------------------------------------------------------------------- #
# close_session                                                               #
# --------------------------------------------------------------------------- #
async def test_close_session_releases_and_removes(client):
    sid = (await client.call_tool("start_session", {})).data["session_id"]
    fake = server._sessions[sid]

    out = (await client.call_tool("close_session", {"session_id": sid})).data
    assert out == {"ok": True}
    assert fake.closed is True
    assert sid not in server._sessions


async def test_close_session_is_idempotent(client):
    sid = (await client.call_tool("start_session", {})).data["session_id"]
    fake = server._sessions[sid]

    await client.call_tool("close_session", {"session_id": sid})
    # second close should not raise and should not double-close the fake
    out = (await client.call_tool("close_session", {"session_id": sid})).data
    assert out == {"ok": True}
    assert fake.closed is True  # still True; not called again


async def test_close_unknown_session_is_ok(client):
    # closing a never-existed or already-closed id must not raise
    out = (await client.call_tool(
        "close_session", {"session_id": "never-existed"}
    )).data
    assert out == {"ok": True}


async def test_ask_after_close_fails_clearly(client):
    sid = (await client.call_tool("start_session", {})).data["session_id"]
    await client.call_tool("close_session", {"session_id": sid})
    with pytest.raises(ToolError):
        await client.call_tool("ask", {"session_id": sid, "prompt": "hi"})


# --------------------------------------------------------------------------- #
# bot-detection auto-recovery                                                 #
# --------------------------------------------------------------------------- #
async def test_ask_recovers_when_first_call_detects(client, monkeypatch):
    """If the first ask raises BotDetectedError, the server creates a fresh
    session under the same session_id, retries once, and returns the new reply.

    Avoid the real 1-3s sleep so the suite stays fast.
    """
    async def fast_sleep(_):
        return None
    monkeypatch.setattr(server.asyncio, "sleep", fast_sleep)

    sid = (await client.call_tool("start_session", {})).data["session_id"]
    # The session was just created; arm it to raise on its first ask only,
    # so the recovery path runs and the replacement session succeeds.
    pre_recovery_session = server._sessions[sid]
    pre_recovery_session.bot_raises_remaining = 1

    out = (await client.call_tool(
        "ask", {"session_id": sid, "prompt": "what is python?"}
    )).data

    # recovery is transparent to the client: same session_id, real reply
    assert sid in server._sessions
    assert out["reply"] == "reply::what is python?"

    # the broken session was closed and a new one was created
    assert pre_recovery_session.closed is True
    assert server._sessions[sid] is not pre_recovery_session
    assert len(FakeSession.created) >= 2


async def test_ask_propagates_when_retry_also_detects(client, monkeypatch):
    """If even the fresh session is bot-detected, the error propagates as
    a ToolError — the server must not retry forever."""
    async def fast_sleep(_):
        return None
    monkeypatch.setattr(server.asyncio, "sleep", fast_sleep)

    # every FakeSession created in this test will raise on its first ask
    class AlwaysDetected(FakeSession):
        @classmethod
        async def create(cls, playwright, headless=False):
            inst = cls(headless)
            inst.bot_raises_remaining = 1
            return inst

    monkeypatch.setattr(server, "GoogleAISession", AlwaysDetected)
    server._sessions.clear()
    FakeSession.created.clear()

    sid = (await client.call_tool("start_session", {})).data["session_id"]
    with pytest.raises(ToolError):
        await client.call_tool(
            "ask", {"session_id": sid, "prompt": "what is python?"}
        )


async def test_recovery_does_not_swap_session_id(client, monkeypatch):
    """The client must see the same session_id after recovery (no need to
    track a new id)."""
    async def fast_sleep(_):
        return None
    monkeypatch.setattr(server.asyncio, "sleep", fast_sleep)

    sid_before = (await client.call_tool("start_session", {})).data["session_id"]
    server._sessions[sid_before].bot_raises_remaining = 1
    await client.call_tool(
        "ask", {"session_id": sid_before, "prompt": "ping"}
    )
    sid_after = server._sessions and next(iter(server._sessions))

    assert sid_before == sid_after


async def test_recovery_uses_random_wait_in_range(client, monkeypatch):
    """Spec: 'wait for 1-3s'. The server must call sleep with a value in
    that range; we don't constrain the randomness, just the bounds.
    """
    waits: list[float] = []
    real_sleep = asyncio.sleep

    async def recording_sleep(secs):
        waits.append(secs)
        await real_sleep(0)  # don't actually wait

    monkeypatch.setattr(server.asyncio, "sleep", recording_sleep)

    sid = (await client.call_tool("start_session", {})).data["session_id"]
    server._sessions[sid].bot_raises_remaining = 1
    await client.call_tool(
        "ask", {"session_id": sid, "prompt": "ping"}
    )

    assert waits, "recovery must call asyncio.sleep at least once"
    assert all(1.0 <= w <= 3.0 for w in waits), waits


# --------------------------------------------------------------------------- #
# _HEADLESS env parsing                                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("val,expected", [
    ("1", True),
    ("true", True),
    ("yes", True),
    ("on", True),
    ("True", True),  # case-insensitive
    ("0", False),
    ("false", False),
    ("", False),
])
def test_read_headless_parses_env(val, expected, monkeypatch):
    monkeypatch.setenv("GOOGLE_AI_MCP_HEADLESS", val)
    assert server._read_headless() is expected


def test_read_headless_defaults_false(monkeypatch):
    monkeypatch.delenv("GOOGLE_AI_MCP_HEADLESS", raising=False)
    assert server._read_headless() is False


def test_read_headless_is_read_per_call(monkeypatch):
    # Changing the env after import must be reflected on subsequent calls
    # (the old cached value should not be used).
    monkeypatch.setenv("GOOGLE_AI_MCP_HEADLESS", "0")
    assert server._read_headless() is False
    monkeypatch.setenv("GOOGLE_AI_MCP_HEADLESS", "1")
    assert server._read_headless() is True


# --------------------------------------------------------------------------- #
# CLI dispatch                                                                 #
# --------------------------------------------------------------------------- #
def test_cli_dispatches_stdio_default(monkeypatch):
    captured = {}

    def fake_run(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(server.mcp, "run", fake_run)
    server.main([])
    assert captured["kwargs"] == {"transport": "stdio"}


def test_cli_dispatches_http_with_host_port(monkeypatch):
    captured = {}

    def fake_run(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(server.mcp, "run", fake_run)
    server.main(["--transport", "http", "--host", "0.0.0.0", "--port", "9000"])
    assert captured["kwargs"] == {
        "transport": "http", "host": "0.0.0.0", "port": 9000,
    }


def test_cli_dispatches_sse(monkeypatch):
    captured = {}

    def fake_run(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(server.mcp, "run", fake_run)
    server.main(["--transport", "sse"])
    assert captured["kwargs"] == {
        "transport": "sse", "host": "127.0.0.1", "port": 8000,
    }


def test_cli_env_var_overrides_default(monkeypatch):
    captured = {}

    def fake_run(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(server.mcp, "run", fake_run)
    monkeypatch.setenv("GOOGLE_AI_MCP_PORT", "5555")
    server.main(["--transport", "http"])
    assert captured["kwargs"]["port"] == 5555


# --------------------------------------------------------------------------- #
# _get_playwright double-init safety                                            #
# --------------------------------------------------------------------------- #
async def test_get_playwright_single_init_under_concurrency(monkeypatch):
    server._playwright = None  # ensure clean slate

    started = 0

    async def fake_start():
        nonlocal started
        started += 1
        return object()

    monkeypatch.setattr(
        server, "async_playwright",
        lambda: type("PW", (), {"start": staticmethod(fake_start)})(),
    )

    results = await asyncio.gather(*(server._get_playwright() for _ in range(10)))
    assert started == 1, "Playwright driver must be started exactly once"
    assert all(r is results[0] for r in results)


# --------------------------------------------------------------------------- #
# Live end-to-end (opt in)                                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("RUN_LIVE") != "1",
    reason="set RUN_LIVE=1 to run the live browser end-to-end test",
)
async def test_live_end_to_end(tmp_path, monkeypatch):
    """Drives a real browser through the MCP tools against Google AI Mode.

    Uses a disposable profile directory (the pytest-provided ``tmp_path``) so a
    stale Chromium lock on the user's default profile can't make this test
    flaky.
    """
    monkeypatch.setenv("GOOGLE_AI_MCP_PROFILE", str(tmp_path))
    async with Client(server.mcp) as c:
        sid = (await c.call_tool("start_session", {})).data["session_id"]
        try:
            out = (await c.call_tool(
                "ask",
                {"session_id": sid, "prompt": "what is the capital of France?"},
            )).data
            assert "paris" in out["reply"].lower()
            assert isinstance(out["links"], list)
            for link in out["links"]:
                assert link["name"] and link["url"].startswith("http")
        finally:
            await server._sessions[sid].close()
