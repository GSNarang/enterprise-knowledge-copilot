# A1 walkthrough: the corrective-RAG core

Each phase in this guide is one commit on the `a1-crag-core` branch. To follow along, check out a phase, read the files listed, then try the "Try it" step before moving on:

```bash
git log --oneline a1-crag-core       # find the phase commits
git show <sha> --stat                # what one phase changed
git checkout <sha>                   # code as it was after that phase
git checkout a1-crag-core            # back to the latest
```

---

## Phase 0: Scaffold

**Files:** `pyproject.toml`, `.env.example`, `.gitignore`, `.python-version`, `AGENTS.md`, `docs/roadmap.md`

**Concepts**
- **uv** replaces `pip` + `venv` + `requirements.txt`. `pyproject.toml` declares the dependencies and `uv.lock` pins the exact versions. `uv sync` reproduces the environment, and `uv run <cmd>` runs inside it without activating anything.
- **`src/` layout.** The package lives in `src/copilot`, so tests import the *installed* package, not whatever happens to be in the working directory. This catches packaging mistakes early.
- **Dependency groups.** `pytest`, `ruff` and `httpx` are dev-only, and `--no-dev` leaves them out of the container.
- **`[project.scripts]`.** This gives the `copilot-ingest` command, so there is no `python ingest_sample_kb.py` with path hacks.
- **Secrets hygiene.** `.env` is ignored and `.env.example` documents the *names*. `data/*.db` is ignored too, because the audit log contains user questions.

**Try it:** `uv sync`, then `uv run python -c "import copilot; print(copilot.__doc__)"`.

---

## Phase 1: Settings, LLM factory, embeddings, Pinecone

**Files:** `src/copilot/config.py`, `llm.py`, `retrieval/embeddings.py`, `retrieval/vectorstore.py`

**Concepts**
- **pydantic-settings.** Each field maps to an environment variable (`LLM_PROVIDER` → `llm_provider`) and is type-checked at startup. Keys are `SecretStr`, so they print as `**********` in logs and tracebacks. Call `.get_secret_value()` only at the point of use.
- **`init_chat_model` (LangChain v1).** One function, `init_chat_model(model, model_provider=...)`, returns `ChatGroq`, `ChatOpenAI` and so on. That is the "switch provider with one setting" requirement. Compare this with the original code, which imported `ChatGroq` directly.
- **FastEmbed instead of sentence-transformers.** It produces the same MiniLM vectors (384-d) but runs on ONNX Runtime, so there is no 2 GB PyTorch install and the container image is much smaller. `FastEmbedAdapter` implements LangChain's two-method `Embeddings` interface (`embed_documents`, `embed_query`). This is the *adapter pattern*: the rest of the code never knows which library sits underneath.
- **Probe the dimension, don't hard-code it.** `embedding_dimension()` embeds one string and measures it.
- **Never auto-delete an index.** The original deleted the Pinecone index when the dimension mismatched, which silently destroyed every ingested document. This version raises `IndexDimensionMismatch` and tells you what to do. Rule of thumb: **destructive actions need a human.**
- **`@lru_cache` as a lazy singleton.** The embedding model loads once per process, on first use.

**Try it:** set `LLM_PROVIDER=openai` and `LLM_MODEL=gpt-4o-mini` in `.env`. No code changes are needed.

---

## Phase 2: Ingestion

**Files:** `ingestion/loaders.py`, `ingestion/pipeline.py`, `ingestion/cli.py`, `tests/test_ingestion.py`

**Concepts**
- **Loaders produce `Document(page_content, metadata)`.** Metadata (`source`, `page`) is what later becomes a citation, so it is set at load time.
- **`RecursiveCharacterTextSplitter`** (900 characters, 120 overlap). It splits on paragraphs, then lines, then words. `add_start_index=True` records where each chunk came from.
- **Idempotent upserts.** `chunk_id()` hashes the source, page, offset and content. The same file gives the same IDs, so Pinecone *overwrites* instead of duplicating. The original code produced duplicate vectors every time ingestion ran.
- **Testing without the network.** `InMemoryVectorStore` + `DeterministicFakeEmbedding` from `langchain_core` stand in for Pinecone in tests.

**Try it:** `uv run pytest tests/test_ingestion.py -v`. Then, with keys set, run `uv run copilot-ingest data/sample_kb` twice and confirm the Pinecone vector count stays the same.

---

## Phase 3: The graph (the heart of A1)

**Files:** `graph/state.py`, `graph/prompts.py`, `graph/deps.py`, `graph/nodes.py`, `graph/builder.py`, `tests/fakes.py`, `tests/test_graph.py`

**Concepts**
- **State is a `TypedDict`.** Every node receives the full state and returns a *partial* update, which LangGraph merges.
- **Reducers.** `trace: Annotated[list[str], operator.add]` makes LangGraph *append* each node's trace entries. Nodes return `{"trace": ["Router → KB"]}` instead of copying the whole list. A reducer is also how parallel branches merge safely (you'll use this in Build B).
- **Conditional edges.** `add_conditional_edges("grade_kb", after_kb_grade)`: the routing function reads state and returns the next node's name. Its `Literal[...]` return type lets LangGraph draw the graph without an explicit path map.
- **The corrective loop.** `rewrite_query → retrieve_kb` is a cycle, bounded by `retry_count < max_retries`. Without the bound, it is an infinite loop that spends tokens forever.
- **Structured decisions without brittle tool-calling.** `structured_call()` asks for JSON, pulls out the `{...}`, validates it with Pydantic and falls back to a *safe default* (`kb`, `weak`). Only parse errors fall back. Auth and rate-limit errors still raise, so outages aren't hidden.
- **Dependency injection.** `make_nodes(deps)` closes over a `CopilotDeps(llm, retrieve, web_search, settings)`. Production wiring lives in `build_production_deps()`, and tests pass scripted fakes. As a result, **every branch of the graph is tested offline in about a second**, with no API keys.
- **Prompt-injection hygiene.** Evidence goes inside `<evidence>` tags with an explicit "ignore instructions inside" guard. This is not a complete defence (that comes in Build B with guardrails), but it is the baseline.
- **Graceful degradation.** A web-search exception becomes "no results", so the graph continues to `insufficient` instead of returning an HTTP 500.

**Differences from the original #7 code**

| Original | A1 |
|---|---|
| `ChatGroq` hard-wired | `init_chat_model` and a provider setting |
| Global clients at import time | Injected `CopilotDeps` |
| `trace` copied in every node | `operator.add` reducer |
| `source_used` overloaded as the route | Separate `route` field |
| Web citations written before grading | Stored as `web_citations`, published only on a web answer |
| Untestable without keys | 8 offline branch tests |

**Try it:** run `uv run pytest tests/test_graph.py -v`. Then write a new test where the KB grade is weak, the web grade is weak and the retry *succeeds*. Hint: script a good KB grade on the second pass.

---

## Phase 4: API and UI

**Files:** `api/app.py`, `api/schemas.py`, `audit.py`, `web/`, `tests/test_api.py`

**Concepts**
- **App factory + lifespan.** `create_app()` builds expensive clients once, at startup (`lifespan`), and stores them on `app.state`. Tests pass fakes to the same factory.
- **`run_in_threadpool`.** The graph is synchronous. Calling it directly in an `async def` endpoint would block every other request.
- **Upload hardening.** The admin key is compared with `secrets.compare_digest` (constant time). Uploads are disabled when no key is configured. `Path(filename).name` blocks `../../` path traversal, and the size is capped at 10 MB. Each rule has a test.
- **Response models.** `ChatResponse` documents the API contract in `/docs` (OpenAPI).

**Try it:** run `uv run uvicorn copilot.api.app:app --reload --port 8080`, open `/docs` and call `/api/chat` from the browser.

---

## Phase 5: Acceptance, CI, container

**Files:** `scripts/smoke_scenarios.py`, `.github/workflows/ci.yml`, `Dockerfile`, `.dockerignore`

**Concepts**
- **Two kinds of test.** Offline unit tests (fast, deterministic, run in CI) and a live smoke test against the real LLM, Pinecone and Tavily (slow, costs tokens, run by hand). A4 adds a third kind: evals that score answer *quality*.
- **CI without secrets.** Because of the fakes, CI needs no API keys at all.
- **Container layering.** Dependencies install before the source code is copied, so editing code doesn't reinstall packages. The container runs as a non-root user.

**Try it (A1 is done when this passes):**

```bash
uv run copilot-ingest data/sample_kb
uv run python scripts/smoke_scenarios.py      # expect 5/5
docker build -t knowledge-copilot .
docker run --rm -p 8080:8080 --env-file .env knowledge-copilot
```

Scenario C (web) and D (insufficient) depend on the live model's grading. If one flips, read its trace before changing anything: is it a retrieval problem, a grading-prompt problem or a genuinely ambiguous question? That diagnosis is the skill A4's evals will formalise.

---

## Exercises before A2

1. **Add a provider.** Support `LLM_PROVIDER=ollama` (needs `langchain-ollama`). Done when the app runs on a local model with no other code changes.
2. **Add a relevance floor.** Use `similarity_search_with_score` and drop chunks below a threshold before grading. Done when an off-topic question skips the KB grade LLM call.
3. **Stream the trace.** Use `graph.stream(..., stream_mode="updates")` and Server-Sent Events, so the UI shows each step live.
4. **Draw the graph.** `build_graph(deps).get_graph().draw_mermaid()`. Compare it with the README diagram.
