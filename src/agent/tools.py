"""
src/agent/tools.py

All tool definitions in one place.

────────────────────────────────────────────────────────────────
SEARCH BACKEND DESIGN
────────────────────────────────────────────────────────────────
All three supported search backends implement LangChain's BaseTool
interface. That means to the agent they are IDENTICAL — it just sees
a tool called "web_search" and calls .invoke() on it. The backend
doing the actual work is completely transparent.

To switch backends, change ONE env var:
  SEARCH_PROVIDER=ddg      # DuckDuckGo  (default, no key needed)
  SEARCH_PROVIDER=tavily   # Tavily API  (needs TAVILY_API_KEY)
  SEARCH_PROVIDER=searxng  # SearxNG     (needs SEARXNG_URL)

Backend comparison:
  ┌─────────┬──────────────┬──────────────┬────────────────────┐
  │         │ DuckDuckGo   │ Tavily       │ SearxNG            │
  ├─────────┼──────────────┼──────────────┼────────────────────┤
  │ API key │ Not needed   │ Yes          │ Not needed         │
  │ Hosting │ None         │ None (cloud) │ Self-hosted        │
  │ Quality │ Good         │ Excellent    │ Good–Excellent     │
  │ Limits  │ IP rate limit│ Plan-based   │ You control it     │
  │ Best for│ Dev / Testing│ Production   │ Private/Production │
  └─────────┴──────────────┴──────────────┴────────────────────┘

HOW TO ADD A NEW NON-SEARCH TOOL:
  1. Define or import it below.
  2. Add it to the list in get_tools().
  Zero other files need to change.
"""

import logging
from typing import Optional

from langchain_core.tools import BaseTool

from agent.config import settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Search backend factory
# ─────────────────────────────────────────────────────────────────────────────

def get_search_tool() -> BaseTool:
    """
    Returns a search tool for the configured SEARCH_PROVIDER.

    The returned tool is a standard LangChain BaseTool regardless of
    which backend is selected — the rest of the agent never needs to know.
    """
    provider = settings.search_provider

    if provider == "ddg":
        return _make_ddg_tool()
    elif provider == "tavily":
        return _make_tavily_tool()
    elif provider == "searxng":
        return _make_searxng_tool()
    else:
        raise ValueError(
            f"Unknown SEARCH_PROVIDER: '{provider}'. "
            "Choose one of: ddg, tavily, searxng"
        )


def _make_ddg_tool() -> BaseTool:
    """
    DuckDuckGo search — no API key required.

    Uses the `duckduckgo-search` library under the hood.
    Good for development and low-volume usage.

    LIMITATION: DDG has no public API. If you send too many requests
    quickly (especially from a cloud IP), you may get rate-limited or
    temporarily blocked. For production, prefer Tavily or SearxNG.

    Output: DuckDuckGoSearchResults returns a JSON string.
    Each result dict has keys: snippet, title, link
    (note: "link" not "url" — handled in tool_node's normaliser)
    """
    from langchain_community.tools import DuckDuckGoSearchResults

    logger.info("Search backend: DuckDuckGo (no API key required)")
    return DuckDuckGoSearchResults(
        num_results=settings.search_max_results,
    )


def _make_tavily_tool() -> BaseTool:
    """
    Tavily search — best quality, requires API key.
    Get a free key at https://tavily.com (1000 searches/month free).
    """
    if not settings.tavily_api_key:
        raise EnvironmentError(
            "SEARCH_PROVIDER=tavily but TAVILY_API_KEY is not set in .env"
        )

    from langchain_community.tools.tavily_search import TavilySearchResults

    logger.info("Search backend: Tavily")
    return TavilySearchResults(
        tavily_api_key=settings.tavily_api_key,
        max_results=settings.search_max_results,
        include_answer=True,
        include_raw_content=False,
    )


def _make_searxng_tool() -> BaseTool:
    """
    SearxNG — self-hosted, private, no API key needed (just your instance URL).

    SearxNG is a free open-source metasearch engine. You host it yourself
    (Docker image available). Once running, point SEARXNG_URL at it and
    it works identically to the other backends.

    Quick SearxNG local setup (separate terminal):
      docker run -d -p 8080:8080 searxng/searxng
    Then set: SEARXNG_URL=http://localhost:8080

    IMPORTANT: Your SearxNG instance must have the JSON output format
    enabled. Add this to your searxng/settings.yml:
      search:
        formats:
          - html
          - json
    """
    if not settings.searxng_url:
        raise EnvironmentError(
            "SEARCH_PROVIDER=searxng but SEARXNG_URL is not set in .env"
        )

    from langchain_community.utilities import SearxSearchWrapper
    from langchain_community.tools import SearxSearchRun

    logger.info("Search backend: SearxNG at %s", settings.searxng_url)
    wrapper = SearxSearchWrapper(
        searx_host=settings.searxng_url,
        k=settings.search_max_results,
    )
    return SearxSearchRun(wrapper=wrapper)


# ─────────────────────────────────────────────────────────────────────────────
# Tool registry — the only function nodes.py ever calls
# ─────────────────────────────────────────────────────────────────────────────

def get_tools() -> list[BaseTool]:
    """
    Returns ALL tools available to the agent.

    The search tool is selected based on SEARCH_PROVIDER in .env.
    Add more tools to this list as needed — no other file changes required.

    ── HOW TO ADD A NON-SEARCH TOOL ──────────────────────────────
    Example adding a Python code executor:
      from langchain_experimental.tools import PythonREPLTool
      return [get_search_tool(), PythonREPLTool()]
    ──────────────────────────────────────────────────────────────
    """
    return [get_search_tool()]
