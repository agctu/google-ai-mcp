"""Core logic for driving Google AI Mode through Playwright.

The public surface is a single :class:`GoogleAISession` class that owns one
browser tab and keeps the AI Mode conversation state alive across questions.

UI knowledge (discovered by inspecting the live page):
  * Entering AI Mode = navigating to a normal Google search URL with ``udm=50``.
  * The answer of each turn lives in a ``[data-streaming-container]`` element.
    A new one is appended for every question, so the *last* one is the newest
    reply.
  * Source citations are ``[data-src-id]`` elements, each wrapping an
    ``a[href]``. We only keep the ones that appear *after* the last answer in
    document order (i.e. belong to the latest turn) and dedupe by URL.
  * The follow-up prompt goes into the single ``textarea`` on the page.
"""

from __future__ import annotations

import asyncio
import os
import urllib.parse
from typing import Any

from playwright.async_api import Page, async_playwright


class BotDetectedError(Exception):
    """Raised when Google shows the 'sorry' bot-detection page."""

# Base directory under which per-session profile sub-directories live.
# A persistent context with a real profile (cookies/consent) is what keeps
# Google from serving the "unusual traffic" CAPTCHA that headless,
# fresh-profile browsers reliably trip. We can't share one profile across
# concurrent sessions — Chromium locks the user-data-dir — so each session
# gets its own sub-directory.
_PROFILE_BASE = os.environ.get(
    "GOOGLE_AI_MCP_PROFILE",
    os.path.join(os.path.expanduser("~"), ".google_ai_mcp_profile"),
)

# JS evaluated in the page to pull the latest answer + its sources out of the
# DOM. Kept as a string so both the script and the tests share one source of
# truth.
_EXTRACT_JS = r"""
() => {
  const scs = [...document.querySelectorAll('[data-streaming-container]')];
  if (scs.length === 0) return { reply: '', links: [] };
  const last = scs[scs.length - 1];
  const reply = (last.innerText || '').trim();

  const FOLLOWING = 4; // Node.DOCUMENT_POSITION_FOLLOWING
  const seen = new Set();
  const links = [];
  for (const el of document.querySelectorAll('[data-src-id]')) {
    // only sources belonging to the latest answer
    if (!(last.compareDocumentPosition(el) & FOLLOWING)) continue;
    const a = el.tagName === 'A' ? el : el.querySelector('a[href]');
    if (!a || !a.href) continue;
    if (seen.has(a.href)) continue;
    seen.add(a.href);
    let name = (a.innerText || '').split('\n')[0].trim();
    if (!name) {
      name = (a.getAttribute('aria-label') || '').split('.')[0].trim();
    }
    links.push({ name, url: a.href });
  }
  return { reply, links };
}
"""


class GoogleAISession:
    """A single Google AI Mode conversation backed by one browser tab."""

    def __init__(self, page: Page) -> None:
        self._page = page
        self._started = False

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    async def create(
        cls,
        playwright,
        headless: bool = False,
        profile_dir: str | None = None,
    ) -> "GoogleAISession":
        """Launch a persistent context for one conversation.

        ``profile_dir`` is the per-session user-data-dir; concurrent sessions
        need separate dirs because Chromium locks the dir. Defaults to a
        unique sub-directory under ``_PROFILE_BASE``.
        """
        import uuid as _uuid

        if profile_dir is None:
            os.makedirs(_PROFILE_BASE, exist_ok=True)
            profile_dir = os.path.join(_PROFILE_BASE, _uuid.uuid4().hex)
        context = await playwright.chromium.launch_persistent_context(
            profile_dir,
            headless=headless,
            locale="en-US",
            viewport={"width": 1280, "height": 900},
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = context.pages[0] if context.pages else await context.new_page()
        return cls(page)

    async def close(self) -> None:
        # A persistent context owns its browser; closing the context is enough.
        await self._page.context.close()

    # -- interaction -------------------------------------------------------

    async def ask(self, prompt: str, timeout: float = 60.0) -> dict[str, Any]:
        """Send ``prompt`` and return ``{"reply": str, "links": [...]}``."""
        if self._page.is_closed():
            raise RuntimeError("session page is closed; start a new session")

        before = await self._answer_count()

        if not self._started:
            url = (
                "https://www.google.com/search?udm=50&hl=en&q="
                + urllib.parse.quote(prompt)
            )
            await self._page.goto(url, wait_until="domcontentloaded")
            self._started = True
            if "sorry" in self._page.url.lower():
                raise BotDetectedError(f"bot detection page: {self._page.url}")
        else:
            box = self._page.locator("textarea").last
            await box.wait_for(state="visible", timeout=timeout * 1000)
            await box.click()
            await box.fill(prompt)
            await box.press("Enter")

        await self._wait_for_answer(before, timeout)
        result = await self._page.evaluate(_EXTRACT_JS)
        return {"reply": result.get("reply", ""), "links": result.get("links", [])}

    # -- internals ---------------------------------------------------------

    async def _answer_count(self) -> int:
        return await self._page.evaluate(
            "() => document.querySelectorAll('[data-streaming-container]').length"
        )

    async def _wait_for_answer(self, before: int, timeout: float) -> None:
        """Block until a new answer appears and stops changing (stable).

        Raises ``TimeoutError`` if (a) no new answer container appears, or
        (b) the new answer never settles within ``timeout`` seconds.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout

        # 1) wait for a new answer container to appear
        while loop.time() < deadline:
            if await self._answer_count() > before:
                break
            await asyncio.sleep(0.3)
        else:
            raise TimeoutError(
                f"No AI Mode answer appeared within {timeout:.0f}s"
            )

        # 2) wait until the newest answer's text stops changing.
        # Compare full content (not just length) so synonym swaps don't
        # silently satisfy a length-only stability check.
        last_text: str | None = None
        stable = 0
        while loop.time() < deadline:
            text = await self._page.evaluate(
                """() => {
                    const scs = document.querySelectorAll('[data-streaming-container]');
                    const el = scs[scs.length - 1];
                    return el ? (el.innerText || '') : '';
                }"""
            )
            if text and text == last_text:
                stable += 1
                if stable >= 4:  # ~1.2s of no change
                    return
            else:
                stable = 0
            last_text = text
            await asyncio.sleep(0.3)

        raise TimeoutError(
            f"AI Mode answer did not finish streaming within {timeout:.0f}s "
            f"(last length: {len(last_text) if last_text else 0})"
        )


async def _demo() -> None:
    """Manual smoke test: `python google_ai.py`."""
    import sys

    headless = "--headless" in sys.argv
    async with async_playwright() as pw:
        session = await GoogleAISession.create(pw, headless=headless)
        try:
            for prompt in ("what is the capital of France", "what is its population?"):
                print(f"\n=== Q: {prompt} ===")
                out = await session.ask(prompt)
                print("REPLY:\n" + out["reply"][:500])
                print("\nLINKS:")
                for link in out["links"]:
                    print(f"  - {link['name']}: {link['url']}")
        finally:
            await session.close()


if __name__ == "__main__":
    asyncio.run(_demo())
