"""
src/agent/config.py

Single source of truth for all configuration.
Values are loaded from environment variables (or a .env file).

WHY pydantic-settings?
  - Reads .env files automatically.
  - Validates types at startup — catches a missing API key immediately
    rather than halfway through a graph run.
  - On cloud deployments, just set real env vars (no .env file needed).

LLM_PROVIDER controls which LLM backend is used:
  "nvidia" → ChatNVIDIA via build.nvidia.com  (needs NVIDIA_API_KEY)
  "openai" → ChatOpenAI via api.openai.com    (needs OPENAI_API_KEY)

SEARCH_PROVIDER controls which search backend is used:
  "ddg"     → DuckDuckGo   (no key needed, good for dev)
  "tavily"  → Tavily API   (best quality, needs TAVILY_API_KEY)
  "searxng" → SearxNG      (self-hosted, needs SEARXNG_URL)

AGENT_MODE controls the default agent behaviour:
  "chat"   → Conversational: replies naturally, no forced report.
  "report" → Report mode: always produces a structured markdown report.
             Override per-call by passing mode="report" in initial state.

DEBUG_MODE controls step-level tracing:
  true  → Each node prints/returns detailed step info (tool calls, results).
  false → Silent (production default).

MEMORY_ENABLED controls whether sessions persist across turns:
  true  → Uses MemorySaver checkpointer; requires session_id per call.
  false → Each call is stateless (no memory, old behaviour).
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # ignore unknown env vars (safe)
    )

    # ── LLM Provider ────────────────────────────────────────────
    # Change this ONE variable to switch LLM backends.
    llm_provider: Literal["nvidia", "openai"] = "nvidia"

    # NVIDIA NIM (build.nvidia.com — your key starts with nvapi-...)
    nvidia_api_key: str = ""
    # Default: a capable model that supports tool calling on NVIDIA's platform.
    # See all models: https://build.nvidia.com/models
    # Good tool-calling choices: meta/llama-3.3-70b-instruct,
    #                             mistralai/mistral-large,
    #                             nvidia/llama-3.1-nemotron-70b-instruct
    llm_model: str = "meta/llama-3.3-70b-instruct"
    llm_temperature: float = 0.0

    # OpenAI (fallback / alternative)
    openai_api_key: str = ""

    # ── Search provider ────────────────────────────────────────────
    # Change this ONE variable to switch search backends entirely.
    # "ddg" works out-of-the-box with no API key (great for dev).
    search_provider: Literal["ddg", "tavily", "searxng"] = "ddg"
    search_max_results: int = 5

    # Tavily (https://tavily.com — free tier available)
    tavily_api_key: str = ""

    # SearxNG (your self-hosted instance URL, e.g. http://localhost:8080)
    searxng_url: str = ""

    # ── Agent behaviour ────────────────────────────────────────────
    agent_max_steps: int = 10     # hard-stop: prevents infinite loops
    agent_mode: Literal["chat", "report"] = "chat"  # default mode

    # ── Memory ────────────────────────────────────────────────────
    # When true, sessions persist across multiple calls via MemorySaver.
    # Each unique session_id is an isolated conversation thread.
    memory_enabled: bool = True

    # ── Debug mode ────────────────────────────────────────────────
    # When true, every node emits detailed trace events (tool calls,
    # search results, LLM reasoning steps). Useful during development.
    # In production, set DEBUG_MODE=false for clean output.
    debug_mode: bool = False

    # ── Observability ──────────────────────────────────────────────
    langsmith_api_key: str = ""
    langsmith_project: str = "search-agent"
    langchain_tracing_v2: bool = False

    # ── API Server ─────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = False


# Module-level singleton — import `settings` anywhere in the codebase.
# This is instantiated once, so pydantic validates config exactly once
# at startup.
settings = Settings()
