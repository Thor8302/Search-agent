"""
src/agent/state.py

Defines the AgentState — the "blood" that flows through every node.

WHY TypedDict (not a Pydantic model)?
  LangGraph works with TypedDict natively. Pydantic adds overhead
  for every state update. Use Pydantic for API request/response
  validation (in api/main.py), TypedDict for internal graph state.

ANATOMY OF STATE:
  - messages   : the conversation history (LangChain BaseMessage list).
                 The Annotated[..., add_messages] reducer APPENDS to this
                 list instead of overwriting it — critical for maintaining
                 chat history across nodes AND across turns (with memory).
  - query      : the current user query (set fresh each turn).
  - session_id : stable identifier for the conversation thread.
                 Passed to LangGraph checkpointer as thread_id so memory
                 persists across multiple .ainvoke() calls.
  - mode       : "chat" (conversational, default) or "report" (formal
                 markdown report — old behavior).
  - report     : only populated in "report" mode.
  - sources    : URLs/titles collected by search tools this turn.
  - steps      : counter incremented each time the agent reasons.
                 Used as a hard-stop guard against infinite loops.
  - debug_log  : list of debug events emitted by nodes when DEBUG_MODE=true.
                 Each event is a dict with keys: step, node, summary, detail.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # ── Core conversation history ──────────────────────────────────
    # add_messages is a built-in LangGraph reducer.
    # It APPENDS new messages rather than replacing the whole list.
    # This is what enables multi-turn memory when used with a checkpointer.
    messages: Annotated[list[BaseMessage], add_messages]

    # ── Per-turn input ────────────────────────────────────────────
    query: str        # The user's current message/question
    session_id: str   # Stable ID for the session (= LangGraph thread_id)

    # ── Mode control ──────────────────────────────────────────────
    mode: str         # "chat" (conversational) | "report" (formal markdown)

    # ── Output ────────────────────────────────────────────────────
    report: str       # Populated only in "report" mode
    sources: list[dict]  # [{"title": ..., "url": ...}] — reset each turn

    # ── Loop control ──────────────────────────────────────────────
    steps: int        # Incremented each agent_node call; guards infinite loops

    # ── Observability ─────────────────────────────────────────────
    debug_log: list[dict]  # Debug events — populated only when DEBUG_MODE=true
