# 🤖 Search Agent

A production-ready **LangGraph** research agent that searches the web and generates structured markdown reports.

## ✨ Features
- 🔍 **Web Search** via Tavily API (real-time, accurate results)
- 📝 **Report Generation** — structured markdown with sources
- 🔄 **ReAct Loop** — Reason → Search → Observe → Repeat → Report
- 🛡️ **Hard-stop guard** — max steps prevents infinite loops
- 🚀 **FastAPI** HTTP interface — call from any client
- 🐳 **Docker-ready** — one command to build and deploy
- 🔌 **Extensible** — add tools, memory, agents with minimal code changes

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -e ".[dev]"
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env and add your API keys:
#   OPENAI_API_KEY=sk-...
#   TAVILY_API_KEY=tvly-...
```

### 3. Run locally (CLI)
```bash
python scripts/run_local.py "What are the latest breakthroughs in fusion energy?"
```

### 4. Run as API server
```bash
uvicorn api.main:app --reload
# Visit http://localhost:8000/docs for the interactive API explorer
```

### 5. Run with Docker
```bash
docker-compose up --build
```

---

## 📁 Project Structure

```
Agent/
├── src/agent/          # Core agent package
│   ├── config.py       # All settings (env vars)
│   ├── state.py        # AgentState TypedDict
│   ├── prompts.py      # All prompt templates
│   ├── tools.py        # Tool registry (add new tools here)
│   ├── nodes.py        # Agent, tool executor, report writer
│   └── graph.py        # StateGraph assembly + routing
├── api/
│   └── main.py         # FastAPI app
├── tests/
│   └── unit/           # Offline unit tests
├── scripts/
│   └── run_local.py    # CLI development runner
├── Dockerfile
├── docker-compose.yml
├── langgraph.json      # LangGraph Studio config
└── pyproject.toml      # Dependencies + packaging
```

---

## 🔌 How to Extend

### Add a New Tool
1. Open [`src/agent/tools.py`](src/agent/tools.py)
2. Define your tool (LangChain tool format)
3. Add it to the `return` list in `get_tools()`

That's it. The agent automatically discovers and uses it.

### Add Memory (Short-term)
In [`src/agent/graph.py`](src/agent/graph.py), change:
```python
return builder.compile()
```
to:
```python
from langgraph.checkpoint.memory import MemorySaver
return builder.compile(checkpointer=MemorySaver())
```
Then pass `config={"configurable": {"thread_id": "session-123"}}` to `.ainvoke()`.

### Add Memory (Persistent — Postgres/Redis)
1. Uncomment the `postgres` or `redis` service in `docker-compose.yml`
2. In `graph.py`, replace `MemorySaver` with `PostgresSaver` or `RedisSaver`

### Add a New Agent (Multi-agent)
Promote `graph.py` to a supervisor agent that routes to sub-graphs. Each sub-graph is a specialist (researcher, writer, critic, etc.).

---

## 🧪 Running Tests
```bash
pytest tests/unit/
```

---

## 🐳 Deployment

### Build and push to Docker Hub
```bash
docker build -t yourusername/search-agent:latest .
docker push yourusername/search-agent:latest
```

### Run on any cloud instance
```bash
docker run -d -p 8000:8000 --env-file .env yourusername/search-agent:latest
```

The container exposes port **8000**. Point your load balancer or reverse proxy at it.

---

## 🔑 Required API Keys

| Key | Where to get it |
|-----|----------------|
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) |
| `TAVILY_API_KEY` | [tavily.com](https://tavily.com) — free tier available |

---

## 📡 API Reference

### `POST /invoke`
Run the agent and get a full report.

**Request:**
```json
{ "query": "What is the current state of AI regulation in the EU?" }
```

**Response:**
```json
{
  "query": "...",
  "report": "# Report\n\n## Summary\n...",
  "sources": [{ "title": "...", "url": "https://..." }],
  "steps_taken": 4,
  "elapsed_seconds": 12.3
}
```

### `GET /health`
Returns `200 OK` when the server is running.
