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

import os

import pytest
import pytest_asyncio
from fastmcp import Client
from fastmcp.exceptions import ToolError

import server


# --------------------------------------------------------------------------- #
# Fakes / fixtures                                                            #
# --------------------------------------------------------------------------- #
class FakeSession:
    """Stand-in for GoogleAISession that records prompts instead of browsing."""

    created: list["FakeSession"] = []

    def __init__(self, headless: bool) -> None:
        self.headless = headless
        self.prompts: list[str] = []
        self.closed = False
        FakeSession.created.append(self)

    @classmethod
    async def create(cls, playwright, headless: bool = False) -> "FakeSession":
        return cls(headless)

    async def ask(self, prompt: str, timeout: float = 60.0) -> dict:
        self.prompts.append(prompt)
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
    assert FakeSession.created[-1].headless == server._HEADLESS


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
# Live end-to-end (opt in)                                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("RUN_LIVE") != "1",
    reason="set RUN_LIVE=1 to run the live browser end-to-end test",
)
async def test_live_end_to_end():
    """Drives a real browser through the MCP tools against Google AI Mode."""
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
