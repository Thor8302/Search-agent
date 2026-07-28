"""
tests/unit/test_nodes.py

Unit tests for node functions.

PHILOSOPHY:
  Unit tests mock external calls (LLM, Tavily).
  They test YOUR logic: routing, state updates, error handling.
  They should run offline, in < 1 second.
"""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


# ── Test: should_use_tool routing ────────────────────────────────────────────
def test_should_use_tool_routes_to_tool_when_tool_calls_present():
    """When LLM returns tool calls, we should route to tool_node."""
    from agent.graph import should_use_tool

    tool_call = {"name": "tavily_search_results_json", "args": {"query": "test"}, "id": "call_1"}
    ai_message = AIMessage(content="", tool_calls=[tool_call])
    state = {
        "messages": [ai_message],
        "steps": 1,
        "query": "test",
        "report": "",
        "sources": [],
    }
    assert should_use_tool(state) == "use_tool"


def test_should_use_tool_routes_to_report_when_no_tool_calls():
    """When LLM returns plain text (no tool calls), we should write the report."""
    from agent.graph import should_use_tool

    ai_message = AIMessage(content="I have enough info now.")
    state = {
        "messages": [ai_message],
        "steps": 1,
        "query": "test",
        "report": "",
        "sources": [],
    }
    assert should_use_tool(state) == "write_report"


def test_should_use_tool_enforces_max_steps():
    """When steps >= max_steps, force write_report regardless of tool calls."""
    from agent.config import settings
    from agent.graph import should_use_tool

    tool_call = {"name": "search", "args": {}, "id": "call_2"}
    ai_message = AIMessage(content="", tool_calls=[tool_call])
    state = {
        "messages": [ai_message],
        "steps": settings.agent_max_steps,  # at the limit
        "query": "test",
        "report": "",
        "sources": [],
    }
    assert should_use_tool(state) == "write_report"


# ── Test: build_initial_state ────────────────────────────────────────────────
def test_build_initial_state_structure():
    """Initial state should have the right keys and types."""
    from agent.graph import build_initial_state

    state = build_initial_state("test query")
    assert state["query"] == "test query"
    assert state["report"] == ""
    assert state["sources"] == []
    assert state["steps"] == 0
    assert len(state["messages"]) == 1
    assert isinstance(state["messages"][0], HumanMessage)
