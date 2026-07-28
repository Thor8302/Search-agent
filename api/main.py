"""
api/main.py

FastAPI application — the HTTP interface for the agent.

WHY FastAPI?
  - Gives us an HTTP API so the agent can be called by any client
    (frontend, CLI, another service, curl, Postman…).
  - Async-native, matching LangGraph's ainvoke.
  - Auto-generates OpenAPI docs at /docs — great for debugging.
  - Easy to extend: add /stream, /health, auth middleware later.

ENDPOINTS:
  POST /invoke         → Run the agent in report mode (backward compatible).
  POST /chat           → Run the agent in chat mode, with session memory.
  GET  /sessions/{id}  → Retrieve session message history (debug).
  GET  /health         → Liveness probe for Docker/k8s health checks.
  GET  /               → API info.
"""

import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Configure logging early
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# App lifecycle — build the graph once at startup, not per request
# ─────────────────────────────────────────────────────────────────────────────
_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Build the compiled graph once when the server starts.

    WHY not build it per-request?
      graph compilation is not free — it validates nodes, edges, and
      builds internal data structures. Do it once, reuse forever.
    """
    global _graph
    logger.info("Building agent graph...")
    from agent.graph import build_graph

    _graph = build_graph()
    logger.info("Agent graph ready.")
    yield
    logger.info("Shutting down.")


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Search Agent API",
    description="LangGraph-powered conversational agent with web search and memory.",
    version="0.2.0",
    lifespan=lifespan,
)

# Allow cross-origin requests (useful when a frontend calls this API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────────────────────────────────────
class InvokeRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="The research question or topic to investigate.",
        examples=["What are the latest developments in quantum computing?"],
    )


class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's message.",
        examples=["What's the weather like in Mars?"],
    )
    session_id: str | None = Field(
        default=None,
        description="Session ID for persistent memory. Auto-generated if not provided. "
                    "Reuse the same session_id across requests to maintain conversation history.",
        examples=["user-abc-123"],
    )
    debug: bool = Field(
        default=False,
        description="If true, the response includes a debug_log with step-by-step trace.",
    )


class SourceItem(BaseModel):
    title: str
    url: str


class DebugEvent(BaseModel):
    step: int
    node: str
    summary: str
    detail: dict | list | str | None = None


class InvokeResponse(BaseModel):
    query: str
    report: str
    sources: list[SourceItem]
    steps_taken: int
    elapsed_seconds: float


class ChatResponse(BaseModel):
    session_id: str
    query: str
    reply: str
    sources: list[SourceItem]
    steps_taken: int
    elapsed_seconds: float
    debug_log: list[DebugEvent] | None = None


class SessionMessage(BaseModel):
    role: str    # "human" | "ai" | "tool"
    content: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    message_count: int
    messages: list[SessionMessage]


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/", summary="API Info")
async def root():
    return {
        "name": "Search Agent API",
        "version": "0.2.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "POST /chat": "Conversational agent with memory (recommended)",
            "POST /invoke": "One-shot research report (backward compat)",
            "GET /sessions/{id}": "View session message history",
        },
    }


@app.get("/health", summary="Health Check")
async def health():
    """Liveness probe. Returns 200 if the server is up and the graph is ready."""
    return {"status": "ok", "graph_ready": _graph is not None}


@app.post("/chat", response_model=ChatResponse, summary="Conversational Chat with Memory")
async def chat(request: ChatRequest):
    """
    Run the agent in conversational (chat) mode.

    - Remembers conversation history per session_id.
    - Searches the web only when needed.
    - Replies naturally, not as a formal report.
    - Pass the same session_id across requests to maintain memory.
    - Pass debug=true to receive a step-by-step trace.

    Example:
      POST /chat
      { "query": "What's new in AI?", "session_id": "user-123" }
    """
    if _graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialised.")

    from agent.graph import build_initial_state, make_config
    from agent.config import settings

    # Enable debug mode for this request if requested
    original_debug = settings.debug_mode
    if request.debug:
        settings.debug_mode = True

    session_id = request.session_id or str(uuid.uuid4())
    initial_state = build_initial_state(
        query=request.query,
        session_id=session_id,
        mode="chat",
    )
    config = make_config(session_id)

    logger.info("Chat request: session=%s query=%r debug=%s", session_id, request.query, request.debug)
    start = time.perf_counter()

    try:
        final_state = await _graph.ainvoke(initial_state, config=config)
    except Exception as exc:
        logger.exception("Agent run failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc
    finally:
        # Restore original debug mode
        settings.debug_mode = original_debug

    elapsed = time.perf_counter() - start

    # Extract the last AI reply from messages
    messages = final_state.get("messages", [])
    reply = ""
    for msg in reversed(messages):
        if msg.__class__.__name__ == "AIMessage" and hasattr(msg, "content"):
            reply = msg.content
            break

    sources = final_state.get("sources", [])
    steps = final_state.get("steps", 0)
    raw_debug_log = final_state.get("debug_log", []) if request.debug else None

    logger.info("Chat finished: session=%s %.2fs steps=%d", session_id, elapsed, steps)

    # Convert debug log to Pydantic models
    debug_log_out = None
    if raw_debug_log:
        debug_log_out = [
            DebugEvent(
                step=e.get("step", 0),
                node=e.get("node", ""),
                summary=e.get("summary", ""),
                detail=e.get("detail"),
            )
            for e in raw_debug_log
        ]

    return ChatResponse(
        session_id=session_id,
        query=request.query,
        reply=reply or "No response generated.",
        sources=[SourceItem(**s) for s in sources],
        steps_taken=steps,
        elapsed_seconds=round(elapsed, 2),
        debug_log=debug_log_out,
    )


@app.post("/invoke", response_model=InvokeResponse, summary="Run Search Agent (Report Mode)")
async def invoke(request: InvokeRequest):
    """
    Runs the full agent pipeline in report mode (backward compatible):
      1. Receives a research query.
      2. Agent searches the web (potentially multiple times).
      3. Agent writes a structured markdown report.
      4. Returns the report + sources + metadata.

    For conversational use, prefer POST /chat.
    """
    if _graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialised.")

    from agent.graph import build_initial_state, make_config

    session_id = str(uuid.uuid4())  # one-shot: fresh session each time
    initial_state = build_initial_state(
        query=request.query,
        session_id=session_id,
        mode="report",
    )
    config = make_config(session_id)

    logger.info("Invoking agent for query: %r", request.query)
    start = time.perf_counter()

    try:
        final_state = await _graph.ainvoke(initial_state, config=config)
    except Exception as exc:
        logger.exception("Agent run failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    elapsed = time.perf_counter() - start
    logger.info("Agent finished in %.2fs (steps: %d)", elapsed, final_state.get("steps", 0))

    return InvokeResponse(
        query=request.query,
        report=final_state.get("report", "No report generated."),
        sources=final_state.get("sources", []),
        steps_taken=final_state.get("steps", 0),
        elapsed_seconds=round(elapsed, 2),
    )


@app.get(
    "/sessions/{session_id}",
    response_model=SessionHistoryResponse,
    summary="Get Session Message History",
)
async def get_session_history(session_id: str):
    """
    Returns the full message history for a session.

    Useful for debugging: see exactly what the agent remembers
    about a conversation. Only available when MEMORY_ENABLED=true.
    """
    from agent.config import settings

    if not settings.memory_enabled:
        raise HTTPException(
            status_code=400,
            detail="MEMORY_ENABLED=false. Session history is not available.",
        )

    if _graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialised.")

    try:
        # Get the checkpoint for this thread
        config = {"configurable": {"thread_id": session_id}}
        checkpoint = _graph.get_state(config)
        if checkpoint is None or not checkpoint.values:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

        messages = checkpoint.values.get("messages", [])
        out_messages = []
        for msg in messages:
            cls = msg.__class__.__name__
            role_map = {"HumanMessage": "human", "AIMessage": "ai", "ToolMessage": "tool"}
            role = role_map.get(cls, cls.lower())
            content = msg.content if hasattr(msg, "content") else str(msg)
            out_messages.append(SessionMessage(role=role, content=content))

        return SessionHistoryResponse(
            session_id=session_id,
            message_count=len(out_messages),
            messages=out_messages,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to retrieve session history: %s", exc)
        raise HTTPException(status_code=500, detail=f"Error: {exc}") from exc
