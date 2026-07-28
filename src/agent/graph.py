"""
src/agent/graph.py

Assembles the StateGraph — the "blueprint" of the agent.

This file is deliberately thin. It ONLY wires nodes and edges.
All logic lives in nodes.py, all config lives in config.py.

GRAPH STRUCTURE — Chat mode (default):

  [START] ──► [agent_node] ──► (has tool calls?) ──► [tool_node] ──┐
                    │                                                │
                    └── (no tool calls) ──► [END]  ◄───────────────┘

  In chat mode, the agent's direct reply IS the output — no separate
  report_node needed. The LLM decides when it's done; it just stops
  calling tools and the graph ends.

GRAPH STRUCTURE — Report mode:

  [START] ──► [agent_node] ──► (has tool calls?) ──► [tool_node] ──┐
                    │                                                │
                    └── (no tool calls OR max steps) ──► [report_node] ──► [END]

MEMORY:
  When settings.memory_enabled is True, the graph is compiled with a
  MemorySaver checkpointer. You MUST then pass a thread_id in the config:
    graph.ainvoke(state, config={"configurable": {"thread_id": session_id}})

  Each unique thread_id is an isolated conversation. The checkpointer
  persists the full message history so the next call picks up where you left off.

HOW TO UPGRADE TO PERSISTENT STORAGE:
  Replace get_checkpointer() with AsyncPostgresSaver or RedisSaver.
  See memory.py for details.
"""

import uuid

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from agent.config import settings
from agent.nodes import agent_node, report_node, tool_node
from agent.state import AgentState


# ─────────────────────────────────────────────────────────────────────────────
# Routing logic (conditional edge)
# ─────────────────────────────────────────────────────────────────────────────
def should_use_tool(state: AgentState) -> str:
    """
    Decides what happens after agent_node runs.

    Returns a string that LangGraph maps to the next node:
      "use_tool"     → go to tool_node (LLM requested a tool call)
      "write_report" → go to report_node (report mode, done researching)
      "end"          → go to END (chat mode, reply is ready)

    The routing depends on the mode:
      chat mode   → "use_tool" | "end"
      report mode → "use_tool" | "write_report"
    """
    last_message = state["messages"][-1]
    current_steps = state.get("steps", 0)
    mode = state.get("mode", settings.agent_mode)

    # Hard-stop: force finish if we've hit the step limit
    if current_steps >= settings.agent_max_steps:
        if mode == "chat":
            return "end"
        return "write_report"

    # If the LLM requested tool calls, execute them
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "use_tool"

    # No tool calls → agent is done
    if mode == "chat":
        return "end"        # chat mode: agent replied directly → END
    return "write_report"   # report mode: research done → write report


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────
def build_graph():
    """
    Builds and compiles the LangGraph StateGraph.

    Returns a compiled graph ready to call with .invoke() or .ainvoke().

    Automatically wires MemorySaver if settings.memory_enabled is True.
    """
    builder = StateGraph(AgentState)

    # ── Retry policy for transient API failures ───────────────────
    # Covers: ConnectionResetError, TimeoutError, rate-limit 429s
    # 3 attempts × exponential backoff (1s → 2s → 4s)
    _retry = RetryPolicy(
        max_attempts=3,
        backoff_factor=2.0,
        initial_interval=1.0,
        retry_on=(
            ConnectionError,
            ConnectionResetError,
            TimeoutError,
            OSError,
        ),
    )

    # ── Register nodes ────────────────────────────────────────────
    builder.add_node("agent_node", agent_node, retry=_retry)
    builder.add_node("tool_node", tool_node, retry=_retry)
    builder.add_node("report_node", report_node, retry=_retry)

    # ── Wire edges ────────────────────────────────────────────────
    # Entry point
    builder.add_edge(START, "agent_node")

    # After agent decides → route conditionally
    builder.add_conditional_edges(
        "agent_node",
        should_use_tool,
        {
            "use_tool": "tool_node",
            "write_report": "report_node",  # report mode only
            "end": END,                     # chat mode only
        },
    )

    # After tool runs → always go back to agent (Observe → Reason)
    builder.add_edge("tool_node", "agent_node")

    # Report is the terminal node in report mode
    builder.add_edge("report_node", END)

    # ── Compile with or without memory ────────────────────────────
    if settings.memory_enabled:
        from agent.memory import get_checkpointer
        checkpointer = get_checkpointer()
        return builder.compile(checkpointer=checkpointer)
    else:
        return builder.compile()


def build_initial_state(
    query: str,
    session_id: str | None = None,
    mode: str | None = None,
) -> AgentState:
    """
    Helper to construct a clean initial state for a new turn.

    Args:
      query      : The user's current message.
      session_id : Stable session identifier. Auto-generated if not provided.
                   When memory is enabled, this maps to LangGraph's thread_id
                   and determines which conversation history is loaded.
      mode       : "chat" or "report". Defaults to settings.agent_mode.

    Note: When memory is enabled, the `messages` list here contains ONLY
    the new user message. The checkpointer automatically prepends the
    full prior conversation history from the thread.
    """
    return AgentState(
        messages=[HumanMessage(content=query)],
        query=query,
        session_id=session_id or str(uuid.uuid4()),
        mode=mode or settings.agent_mode,
        report="",
        sources=[],
        steps=0,
        debug_log=[],
    )


def make_config(session_id: str) -> dict:
    """
    Build the LangGraph run config for a session.

    Pass this as the second argument to graph.ainvoke():
      final_state = await graph.ainvoke(initial_state, config=make_config(session_id))

    LangGraph uses thread_id to look up the prior checkpoint (message history)
    for this session and restore it before running nodes.
    """
    return {"configurable": {"thread_id": session_id}}
