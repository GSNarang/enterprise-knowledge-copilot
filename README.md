# Enterprise Knowledge Copilot

An IT-support copilot that answers employee questions from a **private knowledge base** first and falls back to **web search** only when the evidence is weak. When neither source is good enough, it **rewrites the question and retries**, and if that also fails it says so instead of guessing.

It is built as an explicit **LangGraph** state machine (corrective RAG), served by **FastAPI**, with a small web UI that shows the agent's decision trace.

> Status: milestone **A1** (corrective-RAG core). Later milestones add typed answers and a ticket tool with human approval, hybrid retrieval, evals in CI, tracing, Kubernetes + ELK, and a voice channel. See [docs/roadmap.md](docs/roadmap.md).

## How it works

```mermaid
flowchart LR
  Q[Question] --> R{route}
  R -->|direct| D[direct answer]
  R -->|kb| K[retrieve from Pinecone] --> GK{grade KB evidence}
  GK -->|good| AK[answer from KB + citations]
  GK -->|weak| W[Tavily web search] --> GW{grade web evidence}
  GW -->|good| AW[answer from web + citations]
  GW -->|weak, retries left| RW[rewrite query] --> K
  GW -->|weak, no retries| X[insufficient evidence]
```

Every LLM decision (route, grade) is a small JSON-only call parsed into a Pydantic model. If the model returns something unparseable, the node falls back to a safe default (route to the KB, grade as weak) and logs a warning.

## Tech stack

| Layer | Tool | Why |
|---|---|---|
| Orchestration | LangGraph `StateGraph` | Explicit, testable control flow with conditional edges and a bounded retry loop |
| LLM | Groq (`openai/gpt-oss-20b`), OpenAI or Anthropic (`claude-opus-5-5`), chosen by `LLM_PROVIDER` | `init_chat_model` makes the provider a setting, not a code change |
| Embeddings | FastEmbed (`all-MiniLM-L6-v2`, 384-d, ONNX) | Runs locally on CPU without PyTorch; free |
| Vector store | Pinecone serverless | Managed, namespaces per knowledge base |
| Web fallback | Tavily | Search API built for LLM grounding |
| API + UI | FastAPI, Jinja2, vanilla JS | Small and easy to read |
| Audit | SQLite | Every question, route and trace is recorded |
| Tooling | uv, ruff, pytest, GitHub Actions | Fast installs, lint, offline tests in CI |

## Project layout

```
src/copilot/
  config.py            settings from environment / .env
  llm.py               provider-agnostic chat model factory
  retrieval/           embeddings, Pinecone index and vector store
  ingestion/           loaders, chunking with stable IDs, CLI
  graph/               state, prompts, nodes, graph builder, dependencies
  api/                 FastAPI app factory, routes, schemas
  audit.py             SQLite audit log
  web/                 HTML template and static assets
tests/                 offline tests with a scripted fake LLM (no API keys needed)
scripts/               smoke test against the real services
docs/                  roadmap and per-phase walkthroughs
```

## Quick start

```bash
uv sync                          # create .venv and install everything
cp .env.example .env             # then fill in your own keys
uv run copilot-ingest data/sample_kb
uv run uvicorn copilot.api.app:app --reload --port 8080
```

Open http://localhost:8080 and try the example questions.

```bash
uv run pytest                    # offline tests, no keys needed
uv run ruff check .              # lint
uv run python scripts/smoke_scenarios.py   # end-to-end against real services
```

## Design decisions

- **Dependencies are injected.** The graph receives its LLM, retriever and web search as a `CopilotDeps` object. Production wiring lives in one place; tests pass fakes, so the whole graph is tested offline in CI.
- **No destructive index changes.** If the Pinecone index exists with a different embedding dimension, startup fails with a clear message instead of deleting the index.
- **Idempotent ingestion.** Chunk IDs are a hash of source, position and content, so re-ingesting the same file updates vectors instead of duplicating them.
- **Evidence is data, not instructions.** Retrieved text is wrapped in `<evidence>` tags with an instruction to ignore any commands inside it (basic prompt-injection hygiene).
- **Failures degrade, they don't crash.** A web-search outage becomes "weak evidence" and the graph continues to its fallback path.
