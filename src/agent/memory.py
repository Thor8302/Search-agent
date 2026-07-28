"""
src/agent/memory.py

Provides a single MemorySaver checkpointer instance shared across the app.

WHY a singleton?
  MemorySaver stores all thread data in a Python dict. If you create a new
  MemorySaver() per request, each request has a fresh (empty) store and
  "memory" never actually persists. A module-level singleton ensures all
  calls share the same in-process store.

HOW TO UPGRADE TO PERSISTENT STORAGE:
  Replace MemorySaver with AsyncPostgresSaver for production:

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    import psycopg

    async def get_checkpointer():
        conn = await psycopg.AsyncConnection.connect(DATABASE_URL)
        checkpointer = AsyncPostgresSaver(conn)
        await checkpointer.setup()  # creates tables on first run
        return checkpointer

THREAD IDs:
  LangGraph uses thread_id (inside config["configurable"]) to isolate
  separate conversations. Pass a unique thread_id per user session:

    graph.ainvoke(state, config={"configurable": {"thread_id": session_id}})

  Each thread_id gets its own isolated message history.
"""

from langgraph.checkpoint.memory import MemorySaver

# Module-level singleton — created once, shared for the lifetime of the process
_checkpointer: MemorySaver | None = None


def get_checkpointer() -> MemorySaver:
    """
    Returns the shared MemorySaver checkpointer.

    Safe to call repeatedly — always returns the same instance.
    The checkpointer holds ALL session data in its internal dict,
    so losing this reference means losing all session memory.
    """
    global _checkpointer
    if _checkpointer is None:
        _checkpointer = MemorySaver()
    return _checkpointer
