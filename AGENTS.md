# Working agreement for coding agents and contributors

This file tells any coding assistant (and any human contributor) how to work in this repo.

## Project
Enterprise Knowledge Copilot: corrective RAG on LangGraph, served by FastAPI. Read `README.md` for the architecture and `docs/roadmap.md` for milestones. Each milestone has a walkthrough in `docs/phases/`.

## Commands
- Install: `uv sync`
- Tests (offline, no keys): `uv run pytest`
- Lint and format: `uv run ruff check . --fix` then `uv run ruff format .`
- Run the app: `uv run uvicorn copilot.api.app:app --reload --port 8080`
- Ingest the sample KB: `uv run copilot-ingest data/sample_kb`
- End-to-end smoke test (needs real keys in `.env`): `uv run python scripts/smoke_scenarios.py`

## Rules
- Never commit secrets. `.env` is ignored; only `.env.example` (names, no values) is committed.
- Never read, print or log the contents of `.env`.
- Keep the graph testable: new external services go behind `CopilotDeps` in `src/copilot/graph/deps.py`, with a fake in `tests/fakes.py`.
- Every new graph branch needs an offline test in `tests/`.
- Run `uv run ruff check .` and `uv run pytest` before every commit. Both must pass.
- Keep prompts in `src/copilot/graph/prompts.py`, not inline in nodes.
- Use LangChain v1 / LangGraph v1 APIs. Do not introduce deprecated chains (`ConversationalRetrievalChain`, `LLMChain`, `initialize_agent`).
- Small, focused commits with imperative messages ("Add hybrid retriever"). One milestone phase per branch; open a pull request for review.
- Comments explain *why*, not *what*. No comments that name the tool or assistant that wrote the code.

## Layout
- `src/copilot/graph/` state, prompts, nodes, builder, deps
- `src/copilot/retrieval/` embeddings and Pinecone
- `src/copilot/ingestion/` loaders, chunking, CLI
- `src/copilot/api/` FastAPI app and routes
- `tests/` offline tests; `tests/fakes.py` has the scripted LLM, retriever and search fakes
