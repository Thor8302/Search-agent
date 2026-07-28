"""
scripts/run_local.py

Interactive REPL for the agent — like a terminal chat interface.
No API server needed. Great for development and debugging.

USAGE:
  python scripts/run_local.py                    # chat mode, auto session
  python scripts/run_local.py --debug            # chat mode + debug trace
  python scripts/run_local.py --report           # report mode (old behavior)
  python scripts/run_local.py --session my-id    # resume a named session
  python scripts/run_local.py --debug --session dev-1  # debug + named session

CONTROLS:
  Type your message and press Enter.
  Type 'exit', 'quit', or press Ctrl+C to quit.
  Type '/clear' to start a fresh session (new thread_id).
  Type '/session' to see the current session ID.
  Type '/mode chat' or '/mode report' to switch modes mid-session.
  Type '/debug on' or '/debug off' to toggle debug output.
  Type '/history' to see a summary of this session's messages.
"""

import argparse
import asyncio
import os
import sys
import logging
import uuid
from pathlib import Path

# Force UTF-8 output on Windows (prevents cp1252 UnicodeEncodeError for box-drawing chars)
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── Make sure the src/ package is importable ─────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich import box

console = Console(highlight=False, legacy_windows=False)

# ── Suppress noisy library logs unless debug mode ─────────────────
logging.basicConfig(level=logging.WARNING)


# ─────────────────────────────────────────────────────────────────────────────
# Debug output renderer
# ─────────────────────────────────────────────────────────────────────────────

def print_debug_log(debug_log: list[dict]) -> None:
    """Pretty-print all debug events from a graph run."""
    if not debug_log:
        return

    console.print()
    console.print(Rule("[dim]DEBUG TRACE[/dim]", style="dim"))

    for event in debug_log:
        node = event.get("node", "?")
        summary = event.get("summary", "")
        detail = event.get("detail", {})
        step = event.get("step", 0)

        # Node colour coding
        node_colors = {
            "agent_node": "cyan",
            "tool_node": "yellow",
            "report_node": "green",
        }
        color = node_colors.get(node, "white")

        console.print(
            f"  [dim]│[/dim] [{color}]{node}[/{color}] — {summary}"
        )

        # Print detail for tool calls
        if isinstance(detail, dict):
            if "tool_calls" in detail:
                for tc in detail["tool_calls"]:
                    console.print(f"  [dim]│     ↳ call:[/dim] [yellow]{tc['tool']}({tc['args']})[/yellow]")
            if "sources" in detail and detail["sources"]:
                console.print(f"  [dim]│     ↳ sources:[/dim]")
                for s in detail["sources"][:3]:  # max 3
                    console.print(f"  [dim]│       • {s.get('title', '?')[:60]}[/dim]")
            if "result_preview" in detail:
                preview = detail["result_preview"][:300].replace("\n", " ")
                console.print(f"  [dim]│     ↳ result: {preview}...[/dim]")
            if "reply_preview" in detail:
                preview = detail["reply_preview"][:200].replace("\n", " ")
                console.print(f"  [dim]│     ↳ reply: {preview}[/dim]")

    console.print(Rule(style="dim"))
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# Single-turn agent call
# ─────────────────────────────────────────────────────────────────────────────

async def run_turn(
    graph,
    query: str,
    session_id: str,
    mode: str,
    debug_mode_override: bool | None,
) -> tuple[str, list[dict], list[dict]]:
    """
    Run one turn of the agent.

    Returns:
      (reply_text, sources, debug_log)
    """
    from agent.graph import build_initial_state, make_config
    from agent.config import settings

    # Override debug mode at runtime if requested
    if debug_mode_override is not None:
        settings.debug_mode = debug_mode_override

    initial_state = build_initial_state(query=query, session_id=session_id, mode=mode)
    config = make_config(session_id)

    final_state = await graph.ainvoke(initial_state, config=config)

    sources = final_state.get("sources", [])
    debug_log = final_state.get("debug_log", [])

    # Get the reply:
    # - In chat mode: last AIMessage content
    # - In report mode: final_state["report"]
    if mode == "report":
        reply = final_state.get("report", "No report generated.")
    else:
        # Find the last AIMessage in messages
        messages = final_state.get("messages", [])
        reply = ""
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.__class__.__name__ == "AIMessage":
                reply = msg.content
                break
        if not reply:
            reply = final_state.get("report", "No response.")

    return reply, sources, debug_log


# ─────────────────────────────────────────────────────────────────────────────
# Main REPL
# ─────────────────────────────────────────────────────────────────────────────

async def repl(
    initial_session_id: str | None,
    mode: str,
    debug: bool,
) -> None:
    """Interactive REPL loop."""

    from agent.graph import build_graph
    from agent.config import settings

    # Apply debug mode to settings so nodes can see it
    settings.debug_mode = debug

    session_id = initial_session_id or str(uuid.uuid4())
    current_mode = mode
    current_debug = debug
    turn_count = 0

    # Build graph once, reuse across all turns
    graph = build_graph()

    # ── Welcome banner ────────────────────────────────────────────
    mode_label = "[bold green]chat[/]" if current_mode == "chat" else "[bold yellow]report[/]"
    debug_label = "[bold red]ON[/]" if current_debug else "[dim]off[/]"
    mem_label = "[bold cyan]ON[/]" if settings.memory_enabled else "[dim]off[/]"

    console.print(Panel(
        f"[bold cyan]Search Agent REPL[/bold cyan]\n"
        f"[dim]Mode:[/dim] {mode_label}  "
        f"[dim]Debug:[/dim] {debug_label}  "
        f"[dim]Memory:[/dim] {mem_label}  "
        f"[dim]Session:[/dim] [dim]{session_id[:8]}...[/dim]\n\n"
        f"[dim]Commands: /session /clear /mode [chat|report] /debug [on|off] /history /help exit[/dim]",
        title="[ Agent REPL ]",
        border_style="cyan",
    ))

    history_summary: list[dict] = []  # track turns for /history

    while True:
        # ── Prompt ────────────────────────────────────────────────
        try:
            console.print()
            raw = console.input("[bold green]You >[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not raw:
            continue

        # ── Handle slash commands ─────────────────────────────────
        if raw.lower() in ("exit", "quit"):
            console.print("[dim]Goodbye![/dim]")
            break

        if raw == "/help":
            console.print(Panel(
                "/session        — show current session ID\n"
                "/clear          — start fresh session (new thread)\n"
                "/mode chat      — switch to chat mode\n"
                "/mode report    — switch to report mode\n"
                "/debug on       — enable debug trace\n"
                "/debug off      — disable debug trace\n"
                "/history        — show turns taken this session\n"
                "exit / quit     — quit the REPL",
                title="Commands",
                border_style="dim",
            ))
            continue

        if raw == "/session":
            console.print(f"[dim]Session ID:[/dim] [cyan]{session_id}[/cyan]")
            continue

        if raw == "/clear":
            session_id = str(uuid.uuid4())
            turn_count = 0
            history_summary = []
            console.print(f"[dim]Started new session:[/dim] [cyan]{session_id}[/cyan]")
            continue

        if raw == "/history":
            if not history_summary:
                console.print("[dim]No turns yet this session.[/dim]")
            else:
                for i, t in enumerate(history_summary, 1):
                    console.print(f"  [dim]{i}.[/dim] Q: {t['query'][:60]} → {t['sources']} sources")
            continue

        if raw.startswith("/mode "):
            new_mode = raw.split()[-1].strip().lower()
            if new_mode in ("chat", "report"):
                current_mode = new_mode
                console.print(f"[dim]Mode switched to:[/dim] [bold]{current_mode}[/bold]")
            else:
                console.print("[red]Unknown mode. Use: /mode chat  or  /mode report[/red]")
            continue

        if raw.startswith("/debug "):
            flag = raw.split()[-1].strip().lower()
            if flag == "on":
                current_debug = True
                settings.debug_mode = True
                console.print("[dim]Debug mode:[/dim] [bold red]ON[/bold red]")
            elif flag == "off":
                current_debug = False
                settings.debug_mode = False
                console.print("[dim]Debug mode:[/dim] [dim]off[/dim]")
            else:
                console.print("[red]Use: /debug on  or  /debug off[/red]")
            continue

        # ── Run agent turn ────────────────────────────────────────
        turn_count += 1
        console.print(f"\n[dim]  thinking...[/dim]")

        try:
            reply, sources, debug_log = await run_turn(
                graph=graph,
                query=raw,
                session_id=session_id,
                mode=current_mode,
                debug_mode_override=current_debug,
            )
        except Exception as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            logger_err = __import__("traceback")
            import traceback
            if current_debug:
                console.print(f"[dim]{traceback.format_exc()}[/dim]")
            continue

        # ── Show debug trace ──────────────────────────────────────
        if current_debug and debug_log:
            print_debug_log(debug_log)

        # ── Show agent reply ──────────────────────────────────────
        console.print()
        if current_mode == "report":
            console.print(Panel(
                Markdown(reply),
                title="[bold]REPORT[/bold]",
                border_style="green",
            ))
        else:
            console.print(f"[bold cyan]Agent >[/bold cyan] ", end="")
            console.print(Markdown(reply))

        # ── Show sources (collapsed unless debug) ─────────────────
        if sources:
            if current_debug:
                console.print(f"\n[dim]Sources ({len(sources)}):[/dim]")
                for s in sources:
                    console.print(f"  [dim]• {s['title'][:60]}: {s['url']}[/dim]")
            else:
                titles = [s.get("title", s.get("url", ""))[:40] for s in sources[:3]]
                console.print(f"[dim]  Sources: {' · '.join(titles)}{'…' if len(sources) > 3 else ''}[/dim]")

        # Track for /history
        history_summary.append({"query": raw, "sources": len(sources)})


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search Agent — interactive REPL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--debug", "-d",
        action="store_true",
        default=False,
        help="Enable step-by-step debug trace (shows tool calls, search results, LLM decisions)",
    )
    parser.add_argument(
        "--report", "-r",
        action="store_true",
        default=False,
        help="Use report mode (produces structured markdown report instead of conversational reply)",
    )
    parser.add_argument(
        "--session", "-s",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help="Resume a named session (e.g. --session my-project). Auto-generated if not provided.",
    )
    # Legacy positional argument: python run_local.py "What is X?" still works
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Optional one-shot query (skips the REPL, runs once and exits)",
    )

    args = parser.parse_args()
    mode = "report" if args.report else "chat"

    if args.query:
        # ── One-shot mode (backward compat) ─────────────────────
        async def one_shot():
            from agent.graph import build_graph
            from agent.config import settings
            settings.debug_mode = args.debug

            graph = build_graph()
            sid = args.session or str(uuid.uuid4())
            reply, sources, debug_log = await run_turn(
                graph=graph, query=args.query, session_id=sid,
                mode=mode, debug_mode_override=args.debug,
            )
            if args.debug and debug_log:
                print_debug_log(debug_log)

            console.print()
            if mode == "report":
                console.print(Panel(Markdown(reply), title="REPORT", border_style="green"))
            else:
                console.print(f"[bold cyan]Agent >[/bold cyan] ", end="")
                console.print(Markdown(reply))

            if sources:
                console.print(f"\n[dim]Sources ({len(sources)}):[/dim]")
                for s in sources:
                    console.print(f"  [dim]• {s['title']}: {s['url']}[/dim]")

        asyncio.run(one_shot())
    else:
        # ── Interactive REPL mode ────────────────────────────────
        asyncio.run(repl(
            initial_session_id=args.session,
            mode=mode,
            debug=args.debug,
        ))


if __name__ == "__main__":
    main()
