"""FastMCP server exposing Google AI Mode as two tools.

Tools (per requirement.yml):
  * ``start_session()`` -> ``{session_id}``
  * ``ask(session_id, prompt)`` -> ``{reply, links: [{name, url}]}``
  * ``close_session(session_id)`` -> ``{ok: true}``

Each session owns one persistent, headed Chromium tab kept alive for the life
of the server process so multi-turn conversations retain their context.

Set ``GOOGLE_AI_MCP_HEADLESS=1`` to run headless (note: Google usually blocks
headless with a CAPTCHA, so headed is the default).

Transports (default stdio)::

    python server.py                          # stdio
    python server.py --transport http         # HTTP (streamable) on 127.0.0.1:8000
    python server.py --transport http --host 0.0.0.0 --port 9000
    python server.py --transport sse          # SSE

Host/port/transport can also be set via the ``GOOGLE_AI_MCP_TRANSPORT``,
``GOOGLE_AI_MCP_HOST`` and ``GOOGLE_AI_MCP_PORT`` environment variables
(``HEADLESS`` is read at session-creation time, not import time, so it picks
up env changes after the process starts).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import uuid
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from playwright.async_api import async_playwright

from google_ai import BotDetectedError, GoogleAISession

mcp = FastMCP("google-ai")

# Lazily-started shared Playwright driver + live sessions by id.
# The driver is shared across sessions to avoid leaking Chromium instances;
# the lock makes concurrent first-call initialisation safe.
_playwright = None
_pw_lock = asyncio.Lock()
_sessions: dict[str, GoogleAISession] = {}


def _read_headless() -> bool:
    """Read the headless flag from the *current* environment.

    Re-reading per-call (rather than caching at import) means setting the
    variable after the process starts still takes effect for new sessions.
    """
    return os.environ.get("GOOGLE_AI_MCP_HEADLESS", "").lower() in (
        "1", "true", "yes", "on",
    )


async def _get_playwright():
    global _playwright
    if _playwright is None:
        async with _pw_lock:
            if _playwright is None:  # double-check after acquiring lock
                _playwright = await async_playwright().start()
    return _playwright


@mcp.tool
async def start_session() -> dict[str, str]:
    """Open a new Google AI Mode conversation and return its session id."""
    pw = await _get_playwright()
    session = await GoogleAISession.create(pw, headless=_read_headless())
    session_id = uuid.uuid4().hex
    _sessions[session_id] = session
    return {"session_id": session_id}


@mcp.tool
async def ask(session_id: str, prompt: str) -> dict[str, Any]:
    """Ask a question in an existing session; returns the reply text and links.

    ``links`` is a list of ``{"name": str, "url": str}`` source citations for
    the reply.

    If the underlying session hits Google's bot-detection page, the broken
    session is closed, we wait 1-3 seconds, and a fresh session is created
    under the same ``session_id``; the ask is retried once on the new
    session. If the retry also gets bot-detected, the error propagates.
    """
    session = _sessions.get(session_id)
    if session is None:
        # Raise ToolError directly so the message survives even when the
        # client has FASTMCP_MASK_ERROR_DETAILS enabled.
        raise ToolError(f"Unknown session_id: {session_id}")
    try:
        return await session.ask(prompt)
    except BotDetectedError:
        pass

    # --- auto-recovery ------------------------------------------------- #
    old = _sessions.pop(session_id, None)
    if old is not None:
        try:
            await old.close()
        except Exception:
            pass  # best-effort: the page is on the sorry page anyway
    await asyncio.sleep(random.uniform(1, 3))

    pw = await _get_playwright()
    new_session = await GoogleAISession.create(pw, headless=_read_headless())
    _sessions[session_id] = new_session
    return await new_session.ask(prompt)


@mcp.tool
async def close_session(session_id: str) -> dict[str, bool]:
    """Close a session and release its browser resources. Idempotent."""
    session = _sessions.pop(session_id, None)
    if session is not None:
        await session.close()
    return {"ok": True}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Google AI Mode MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http", "sse"],
        default=os.environ.get("GOOGLE_AI_MCP_TRANSPORT", "stdio"),
        help="Transport to serve on (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("GOOGLE_AI_MCP_HOST", "127.0.0.1"),
        help="Bind host for http/sse transports (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GOOGLE_AI_MCP_PORT", "8000")),
        help="Bind port for http/sse transports (default: 8000).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()