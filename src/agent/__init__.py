"""
src/agent/__init__.py
Exposes the compiled graph as the public API of this package.
"""

from agent.graph import build_graph

__all__ = ["build_graph"]
