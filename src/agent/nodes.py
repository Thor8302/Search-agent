"""
src/agent/nodes.py

Node functions for the LangGraph graph.

Each node is a pure(-ish) function:
  Input  → current AgentState
  Output → partial dict that LangGraph MERGES into the state

WHY partial dicts?
  If a node returns {"steps": 3}, LangGraph only updates `steps`.
  Everything else in the state remains unchanged.
  This is the "immutability mindset" — nodes declare what they CHANGE,
  not what the whole state looks like.

NODES IN THIS FILE:
  1. agent_node   — LLM reasoning step; decides to call a tool or reply.
  2. tool_node    — Executes the tool(s) the LLM requested.
  3. report_node  — Prompts the LLM to write the final markdown report
                    (only used in "report" mode).

LLM CACHING:
  _build_llm() is called once and cached at the module level.
  This avoids rebuilding the LangChain LLM object on every node call.

DEBUG MODE:
  When settings.debug_mode is True (or DEBUG_MODE=true in .env),
  every node appends a structured event to state["debug_log"].
  The CLI and API can then display these events step by step.
  Each debug event is a dict:
    {
      "step":    int,    # global step counter
      "node":    str,    # "agent_node" | "tool_node" | "report_node"
      "summary": str,    # one-line human-readable description
      "detail":  any,    # tool call args, search results, LLM text, etc.
    }
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.config import settings
from agent.prompts import CHAT_SYSTEM_PROMPT, REPORT_SYSTEM_PROMPT, REPORT_WRITE_PROMPT
from agent.state import AgentState
from agent.tools import get_tools

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# LLM cache — built once, but resettable after connection errors
# ─────────────────────────────────────────────────────────────────────────────

_llm_cache: tuple | None = None   # (llm_with_tools, tools, base_llm)


def _reset_llm_cache() -> None:
    """Force the LLM to be rebuilt on the next call (used after connection errors)."""
    global _llm_cache
    _llm_cache = None


@lru_cache(maxsize=1)
def _get_llm_components():
    """
    Build and cache the LLM, tool-bound LLM, and tools list.

    Uses @lru_cache so this runs exactly ONCE per process lifetime.
    Subsequent calls return the cached tuple instantly.

    Returns:
      (llm_with_tools, tools, base_llm)
      - llm_with_tools : LLM with tools bound (used by agent_node)
      - tools          : list of BaseTool (used by tool_node)
      - base_llm       : plain LLM without tools (used by report_node)
    """
    provider = settings.llm_provider
    tools = get_tools()

    if provider == "nvidia":
        if not settings.nvidia_api_key:
            raise EnvironmentError(
                "LLM_PROVIDER=nvidia but NVIDIA_API_KEY is not set in .env\n"
                "Get your key at https://build.nvidia.com/"
            )
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        base_llm = ChatNVIDIA(
            model=settings.llm_model,
            api_key=settings.nvidia_api_key,
            temperature=settings.llm_temperature,
        )

    elif provider == "openai":
        if not settings.openai_api_key:
            raise EnvironmentError(
                "LLM_PROVIDER=openai but OPENAI_API_KEY is not set in .env"
            )
        from langchain_openai import ChatOpenAI

        base_llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{provider}'. Choose: nvidia or openai"
        )

    llm_with_tools = base_llm.bind_tools(tools)
    return llm_with_tools, tools, base_llm


# ─────────────────────────────────────────────────────────────────────────────
# Debug helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_debug_event(step: int, node: str, summary: str, detail: Any) -> dict:
    """Create a structured debug event dict."""
    return {
        "step": step,
        "node": node,
        "summary": summary,
        "detail": detail,
    }


def _append_debug(state: AgentState, event: dict) -> list[dict]:
    """Return a new debug_log list with the event appended."""
    existing = list(state.get("debug_log", []) or [])
    existing.append(event)
    return existing


# ─────────────────────────────────────────────────────────────────────────────
# Source URL normaliser (shared between tool_node and any future tools)
# ─────────────────────────────────────────────────────────────────────────────

def _extract_sources(result: Any) -> tuple[list[dict], str]:
    """
    Normalise tool output into (sources_list, result_str).

    Handles:
      Tavily  → Python list: [{url, content, title}, ...]
      DDG     → plain string: "snippet: ..., title: ..., link: https://..."
      SearxNG → plain string or list
    """
    new_sources: list[dict] = []

    if isinstance(result, list):
        # Tavily-style list of dicts
        for item in result:
            if not isinstance(item, dict):
                continue
            url = item.get("url") or item.get("link", "")
            title = item.get("title", url)
            if url:
                new_sources.append({"title": title, "url": url})
        result_str = json.dumps(result, ensure_ascii=False)

    elif isinstance(result, str):
        # Try JSON first (some DDG versions return JSON)
        try:
            parsed = json.loads(result)
            if isinstance(parsed, list):
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    url = item.get("url") or item.get("link", "")
                    title = item.get("title", url)
                    if url:
                        new_sources.append({"title": title, "url": url})
        except (json.JSONDecodeError, ValueError):
            # DDG plain-string: "snippet: ..., title: ..., link: https://..."
            pairs = re.findall(
                r'title:\s*([^,]+?),\s*link:\s*(https?://[^\s,]+)',
                result
            )
            for title, url in pairs:
                new_sources.append({"title": title.strip(), "url": url.strip()})
        result_str = result
    else:
        result_str = str(result)

    return new_sources, result_str


# ─────────────────────────────────────────────────────────────────────────────
# Node 1: Agent (Reasoning)
# ─────────────────────────────────────────────────────────────────────────────
def agent_node(state: AgentState) -> dict:
    """
    The brain of the agent.

    In CHAT mode:
      - Uses CHAT_SYSTEM_PROMPT (conversational, selective search).
      - Returns its response directly — if no tool calls are needed,
        the graph routes to END (the response IS the reply).
      - If tool calls are present, routes to tool_node, then comes back.

    In REPORT mode:
      - Uses REPORT_SYSTEM_PROMPT (always searches, ends in report_node).
      - Same loop behaviour as before.

    Debug events emitted (when DEBUG_MODE=true):
      - "agent_thinking" — what messages were sent to the LLM
      - "agent_response" — what the LLM decided (tool call or direct reply)
    """
    llm_with_tools, _, _ = _get_llm_components()

    mode = state.get("mode", settings.agent_mode)
    step = state.get("steps", 0)
    today = datetime.now().strftime("%Y-%m-%d")

    # Pick the right system prompt for the mode
    if mode == "chat":
        system_content = CHAT_SYSTEM_PROMPT.format(date=today)
    else:
        system_content = REPORT_SYSTEM_PROMPT.format(date=today)

    system = SystemMessage(content=system_content)
    messages = [system] + state["messages"]

    logger.info("Agent thinking... (step %d, mode=%s)", step, mode)

    # Emit debug event: what we're sending to the LLM
    debug_log = list(state.get("debug_log", []) or [])
    if settings.debug_mode:
        # Summarise the conversation context
        history_summary = [
            {"role": m.__class__.__name__, "content": m.content[:300] if hasattr(m, "content") else "..."}
            for m in state["messages"][-6:]  # last 6 messages for brevity
        ]
        debug_log.append(_make_debug_event(
            step=step,
            node="agent_node",
            summary=f"Step {step}: Agent reasoning (mode={mode}, {len(state['messages'])} messages in history)",
            detail={"history_tail": history_summary},
        ))

    try:
        response: AIMessage = llm_with_tools.invoke(messages)
    except (ConnectionError, ConnectionResetError, OSError, TimeoutError) as exc:
        # Clear the LLM cache so the retry (via LangGraph RetryPolicy) gets a
        # fresh HTTP session instead of reusing the broken one.
        _get_llm_components.cache_clear()
        logger.warning("LLM connection error (cache cleared for retry): %s", exc)
        raise  # re-raise so LangGraph RetryPolicy can retry the node


    # Emit debug event: what the LLM decided
    if settings.debug_mode:
        if hasattr(response, "tool_calls") and response.tool_calls:
            tool_call_info = [
                {"tool": tc["name"], "args": tc["args"]}
                for tc in response.tool_calls
            ]
            debug_log.append(_make_debug_event(
                step=step,
                node="agent_node",
                summary=f"→ Tool call(s): {[tc['name'] for tc in response.tool_calls]}",
                detail={"tool_calls": tool_call_info},
            ))
        else:
            preview = (response.content or "")[:500]
            debug_log.append(_make_debug_event(
                step=step,
                node="agent_node",
                summary=f"→ Direct reply (no tool call): {preview[:80]}...",
                detail={"reply_preview": preview},
            ))

    return {
        "messages": [response],
        "steps": step + 1,
        "debug_log": debug_log,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2: Tool Executor
# ─────────────────────────────────────────────────────────────────────────────
def tool_node(state: AgentState) -> dict:
    """
    Executes all tool calls requested by the last AIMessage.

    What happens here:
      1. Grab the last message (should be an AIMessage with tool_calls).
      2. For each tool call, find the matching tool and run it.
      3. Wrap the result in a ToolMessage and return it.

    LangGraph automatically routes tool results back to agent_node,
    completing the Reason → Act → Observe loop.

    Debug events emitted (when DEBUG_MODE=true):
      - "tool_call_start" — which tool and args
      - "tool_call_result" — how many results, preview of content
    """
    from langchain_core.messages import ToolMessage

    _, tools, _ = _get_llm_components()
    tools_by_name = {t.name: t for t in tools}

    last_message: AIMessage = state["messages"][-1]
    tool_messages = []
    new_sources = list(state.get("sources", []))
    debug_log = list(state.get("debug_log", []) or [])
    step = state.get("steps", 0)

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        logger.info("Calling tool '%s' with args: %s", tool_name, tool_args)

        # Debug: log the tool call start
        if settings.debug_mode:
            debug_log.append(_make_debug_event(
                step=step,
                node="tool_node",
                summary=f"Executing: {tool_name}({tool_args})",
                detail={"tool": tool_name, "args": tool_args},
            ))

        if tool_name not in tools_by_name:
            result_str = f"Error: Tool '{tool_name}' not found."
            sources_found = []
        else:
            try:
                raw_result = tools_by_name[tool_name].invoke(tool_args)
                sources_found, result_str = _extract_sources(raw_result)
                new_sources.extend(sources_found)
            except Exception as exc:
                logger.error("Tool '%s' failed: %s", tool_name, exc)
                result_str = f"Tool error: {exc}"
                sources_found = []

        # Debug: log the tool result
        if settings.debug_mode:
            # Show a preview of the results, not the full wall of text
            preview = result_str[:1000] if len(result_str) > 1000 else result_str
            debug_log.append(_make_debug_event(
                step=step,
                node="tool_node",
                summary=f"← Result: {len(sources_found)} source(s) found",
                detail={
                    "sources": sources_found,
                    "result_preview": preview,
                    "result_length": len(result_str),
                },
            ))

        tool_messages.append(
            ToolMessage(
                content=result_str,
                tool_call_id=tool_call["id"],
            )
        )

    return {
        "messages": tool_messages,
        "sources": new_sources,
        "debug_log": debug_log,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 3: Report Writer (report mode only)
# ─────────────────────────────────────────────────────────────────────────────
def report_node(state: AgentState) -> dict:
    """
    Synthesises all gathered information into a final markdown report.

    This node is reached ONLY in "report" mode when the agent decides
    it has enough information (no more tool calls). It sends one final
    prompt asking the LLM to write a structured report.

    WHY a separate report node (not inline in agent_node)?
      - Clean separation: reasoning ≠ writing.
      - You can later swap the writer model independently.
      - Easier to add post-processing (e.g., critique → revise loop).

    Debug events emitted (when DEBUG_MODE=true):
      - "report_writing" — triggers when the report is being generated
    """
    _, _, base_llm = _get_llm_components()
    debug_log = list(state.get("debug_log", []) or [])
    step = state.get("steps", 0)

    sources = state.get("sources", [])
    sources_text = "\n".join(
        f"- [{s['title']}]({s['url']})" for s in sources
    ) or "No sources collected."

    prompt = REPORT_WRITE_PROMPT.format(query=state["query"]) + f"\n\nSources found:\n{sources_text}"

    if settings.debug_mode:
        debug_log.append(_make_debug_event(
            step=step,
            node="report_node",
            summary=f"Writing final report for query: {state['query'][:80]}",
            detail={"sources_count": len(sources), "sources": sources},
        ))

    logger.info("Writing final report...")
    response = base_llm.invoke(
        [
            *state["messages"],
            HumanMessage(content=prompt),
        ]
    )

    if settings.debug_mode:
        debug_log.append(_make_debug_event(
            step=step,
            node="report_node",
            summary=f"Report written ({len(response.content)} chars)",
            detail={"report_preview": response.content[:500]},
        ))

    return {
        "report": response.content,
        "debug_log": debug_log,
    }
