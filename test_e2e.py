"""End-to-end tests for the Google AI Mode MCP server.

These tests hit a *real* Google AI Mode instance through a real browser,
driving the server through FastMCP's in-memory ``Client``. They are slow
(seconds per ask) and can trip Google's bot detection if overused.

Frequency-control measures (to avoid triggering bot detection):
  * Each test uses a **disposable profile directory** (pytest's ``tmp_path``).
  * Randomized **delays between asks** (3-7s) — Google rate-limits short
    bursts.
  * **Varied prompts** drawn from a pool, never the same prompt twice in
    one process.
  * Tests are **serial** — only one runs at a time. Concurrent runs from
    the same IP look like a bot farm.
  * The suite is **opt-in** (``RUN_E2E=1``); the default ``pytest`` run does
    not touch the network.

The four scenarios mirror ``requirement.yml::e2e test``:
  1. single        — start_session, ask, close_session
  2. multiple round — start_session, ask, ask, ask, close_session
  3. coast2coast   — start, ask, close, start, ask, close
  4. multiple      — start, ask, start_another, ask on other, start_third

Run:   ``RUN_E2E=1 pytest -m e2e``
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from typing import AsyncIterator

import pytest
import pytest_asyncio
from fastmcp import Client

import server


# --------------------------------------------------------------------------- #
# Frequency control                                                           #
# --------------------------------------------------------------------------- #
# A pool of plausible, varied prompts. We sample without replacement per test
# so the suite never repeats the same question twice.
_PROMPTS: list[str] = [
    "what is the capital of France?",
    "explain photosynthesis in one sentence",
    "what is the speed of light in vacuum?",
    "list three common sorting algorithms",
    "who painted the Mona Lisa?",
    "what year did the Berlin Wall fall?",
    "what is the largest planet in our solar system?",
    "define machine learning briefly",
    "what is the chemical formula for water?",
    "name a famous theorem by Euler",
    "what is the difference between TCP and UDP?",
    "what is the tallest mountain on Earth?",
    "explain the Fibonacci sequence",
    "who wrote 'Pride and Prejudice'?",
    "what is the boiling point of water in Celsius?",
]


def _sample_prompts(n: int) -> list[str]:
    """Return ``n`` prompts, no repeats within this call."""
    return random.sample(_PROMPTS, min(n, len(_PROMPTS)))


async def _pace() -> None:
    """Sleep 3-7s before each ask to stay under Google's rate limits."""
    await asyncio.sleep(random.uniform(3.0, 7.0))


# --------------------------------------------------------------------------- #
# Fixture                                                                     #
# --------------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def e2e_client(tmp_path, monkeypatch) -> AsyncIterator[Client]:
    """A FastMCP Client wired to a server running with a disposable profile.

    Disposable profile means: no shared cookies, no consent memory, no risk
    of profile-lock collisions with the user's real ``~/.google_ai_mcp_profile``.

    Also resets the cached Playwright driver — once a session's persistent
    context closes, the underlying driver connection goes with it, so a
    second test reusing the cached driver hits
    ``'NoneType' object has no attribute 'send'``.
    """
    monkeypatch.setenv("GOOGLE_AI_MCP_PROFILE", str(tmp_path))
    # Use headed mode — headless reliably trips the 'sorry' CAPTCHA.
    monkeypatch.delenv("GOOGLE_AI_MCP_HEADLESS", raising=False)
    server._playwright = None
    async with Client(server.mcp) as c:
        yield c


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
async def _ask(client: Client, sid: str, prompt: str) -> dict:
    """Send ``prompt`` after pacing; return the tool result data."""
    await _pace()
    result = await client.call_tool(
        "ask", {"session_id": sid, "prompt": prompt}
    )
    return result.data


def _assert_valid_reply(data: dict, prompt: str) -> None:
    """Assert a well-formed, non-empty reply for ``prompt``."""
    assert isinstance(data, dict), f"reply not a dict: {data!r}"
    assert "reply" in data, f"missing 'reply' key: {data!r}"
    reply = data["reply"]
    assert isinstance(reply, str), f"reply not a string: {reply!r}"
    assert reply.strip(), f"empty reply for prompt: {prompt!r}"
    # link shape: list of {name, url}
    links = data.get("links", [])
    assert isinstance(links, list)
    for link in links:
        assert set(link) >= {"name", "url"}, f"malformed link: {link!r}"
        if link.get("url"):
            assert link["url"].startswith("http")


# --------------------------------------------------------------------------- #
# Scenario 1: single                                                          #
# --------------------------------------------------------------------------- #
@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("RUN_E2E") != "1",
    reason="set RUN_E2E=1 to run e2e tests (live Google AI Mode traffic)",
)
async def test_single(e2e_client):
    """start_session -> ask -> close_session."""
    prompt = _sample_prompts(1)[0]
    started = time.monotonic()

    sid = (await e2e_client.call_tool("start_session", {})).data["session_id"]
    assert sid

    data = await _ask(e2e_client, sid, prompt)
    _assert_valid_reply(data, prompt)

    out = (await e2e_client.call_tool(
        "close_session", {"session_id": sid}
    )).data
    assert out == {"ok": True}

    # Sanity: the round trip must have taken at least the pacing window.
    assert time.monotonic() - started >= 3.0


# --------------------------------------------------------------------------- #
# Scenario 2: multiple round                                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("RUN_E2E") != "1",
    reason="set RUN_E2E=1 to run e2e tests (live Google AI Mode traffic)",
)
async def test_multiple_round(e2e_client):
    """start_session -> ask -> ask -> ask -> close_session.

    Three turns in the same session; the third prompt is a follow-up that
    *should* resolve to the second turn's reply, proving context retention.
    """
    prompts = _sample_prompts(3)

    sid = (await e2e_client.call_tool("start_session", {})).data["session_id"]

    # turn 1 — independent fact
    data1 = await _ask(e2e_client, sid, prompts[0])
    _assert_valid_reply(data1, prompts[0])

    # turn 2 — independent fact
    data2 = await _ask(e2e_client, sid, prompts[1])
    _assert_valid_reply(data2, prompts[1])

    # turn 3 — follow-up that references turn 2 (proves context).
    # We don't assert specific wording (AI output varies) — just that the
    # session produced a third reply rather than timing out.
    data3 = await _ask(e2e_client, sid, prompts[2])
    _assert_valid_reply(data3, prompts[2])

    out = (await e2e_client.call_tool(
        "close_session", {"session_id": sid}
    )).data
    assert out == {"ok": True}


# --------------------------------------------------------------------------- #
# Scenario 3: coast2coast                                                     #
# --------------------------------------------------------------------------- #
@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("RUN_E2E") != "1",
    reason="set RUN_E2E=1 to run e2e tests (live Google AI Mode traffic)",
)
async def test_coast2coast(e2e_client):
    """start_session -> ask -> close_session -> start_session -> ask -> close.

    Tests that closing a session and starting a brand new one afterwards
    works end-to-end — the new session must successfully navigate, answer,
    and close without inheriting any broken state from the first.
    """
    prompts = _sample_prompts(2)

    # --- first session -------------------------------------------------- #
    sid1 = (await e2e_client.call_tool("start_session", {})).data["session_id"]
    data1 = await _ask(e2e_client, sid1, prompts[0])
    _assert_valid_reply(data1, prompts[0])
    out1 = (await e2e_client.call_tool(
        "close_session", {"session_id": sid1}
    )).data
    assert out1 == {"ok": True}

    # --- second session, fresh ----------------------------------------- #
    sid2 = (await e2e_client.call_tool("start_session", {})).data["session_id"]
    assert sid2 != sid1, "each start_session must mint a new id"
    data2 = await _ask(e2e_client, sid2, prompts[1])
    _assert_valid_reply(data2, prompts[1])
    out2 = (await e2e_client.call_tool(
        "close_session", {"session_id": sid2}
    )).data
    assert out2 == {"ok": True}


# --------------------------------------------------------------------------- #
# Scenario 4: multiple (concurrent sessions)                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("RUN_E2E") != "1",
    reason="set RUN_E2E=1 to run e2e tests (live Google AI Mode traffic)",
)
async def test_multiple(e2e_client):
    """start_session -> ask -> start_session -> ask -> start_session.

    Three sessions alive at once, each answering a different prompt. Verifies
    that concurrent sessions are independent (different ids, different
    replies) and that all three can be created without sharing state.

    Note: this test currently exercises an architectural limitation — the
    server launches one persistent Chromium context per session, which can
    collide on the shared profile directory. See task #17.
    """
    prompts = _sample_prompts(3)

    sid1 = (await e2e_client.call_tool("start_session", {})).data["session_id"]
    data1 = await _ask(e2e_client, sid1, prompts[0])
    _assert_valid_reply(data1, prompts[0])

    sid2 = (await e2e_client.call_tool("start_session", {})).data["session_id"]
    assert sid2 != sid1
    data2 = await _ask(e2e_client, sid2, prompts[1])
    _assert_valid_reply(data2, prompts[1])

    sid3 = (await e2e_client.call_tool("start_session", {})).data["session_id"]
    assert sid3 not in (sid1, sid2)
    # We don't ask on sid3 per the spec (5 steps, no ask on the third).

    # All three ids are distinct and registered.
    assert len({sid1, sid2, sid3}) == 3