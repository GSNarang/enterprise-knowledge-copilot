"""FastAPI application factory.

`create_app()` builds production dependencies at startup. Tests call
`create_app(graph=..., vectorstore=...)` with fakes, so no keys are needed.
"""

import logging
import secrets
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from threading import Lock
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langchain_core.vectorstores import VectorStore
from langgraph.graph.state import CompiledStateGraph

from copilot.api.schemas import (
    ApproveRequest,
    ApproveResponse,
    ChatRequest,
    ChatResponse,
    IngestResponse,
)
from copilot.audit import AuditLog
from copilot.checkpoint import open_checkpointer
from copilot.config import Settings, get_settings
from copilot.graph.builder import (
    NotAwaitingApproval,
    UnknownThread,
    ask,
    build_graph,
    decide_ticket,
    is_awaiting_approval,
)
from copilot.ingestion.loaders import SUPPORTED_SUFFIXES, UnsupportedFileType, load_file
from copilot.ingestion.pipeline import ingest
from copilot.logging_setup import configure_logging

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def create_app(
    settings: Settings | None = None,
    graph: CompiledStateGraph | None = None,
    vectorstore: VectorStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        # An injected graph brings its own checkpointer.
        with open_checkpointer(settings) if graph is None else nullcontext() as checkpointer:
            if graph is None or vectorstore is None:
                # Imported lazily: building these talks to Pinecone and loads the embedding model.
                from copilot.graph.deps import build_production_deps
                from copilot.retrieval.vectorstore import build_vectorstore

                app.state.vectorstore = vectorstore or build_vectorstore(settings)
                app.state.graph = graph or build_graph(
                    build_production_deps(settings), checkpointer
                )
            else:
                app.state.vectorstore = vectorstore
                app.state.graph = graph
            app.state.audit = AuditLog(settings.audit_db_path)
            # Two clicks at once must not both act on the same paused run. This covers one
            # process; across several, the ticket's idempotency key still prevents duplicates.
            app.state.decision_lock = Lock()
            logger.info(
                "Copilot ready (provider=%s, model=%s)",
                settings.llm_provider,
                settings.resolved_llm_model(),
            )
            yield

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=WEB_DIR / "templates")

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        return templates.TemplateResponse(request, "index.html", {"app_name": settings.app_name})

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "provider": settings.llm_provider,
            "model": settings.resolved_llm_model(),
        }

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        # A random ID per question. Holding it is what lets a client decide on the ticket.
        thread_id = str(uuid4())
        graph, audit = request.app.state.graph, request.app.state.audit
        # The graph is synchronous; run it off the event loop so other requests aren't blocked.
        result = await run_in_threadpool(ask, graph, payload.question, thread_id)
        awaiting = await run_in_threadpool(is_awaiting_approval, graph, thread_id)
        audit.record(payload.question, result["source_used"], result["trace"])
        if awaiting:
            audit.record_ticket_event(thread_id, "proposed")
        return ChatResponse(
            answer=result["answer"],
            confidence=result["confidence"],
            suggested_ticket=result["suggested_ticket"],
            source_used=result["source_used"],
            citations=result["citations"],
            trace=result["trace"],
            final_query=result["current_query"],
            thread_id=thread_id,
            status="awaiting_approval" if awaiting else "completed",
        )

    # A plain `def`: FastAPI runs it in a worker thread, so the lock never blocks the event loop.
    @app.post("/api/approve/{thread_id}", response_model=ApproveResponse)
    def approve(thread_id: str, payload: ApproveRequest, request: Request) -> ApproveResponse:
        state = request.app.state
        with state.decision_lock:
            try:
                result = decide_ticket(state.graph, thread_id, payload.approved)
            except UnknownThread as exc:
                raise HTTPException(404, "No run with this ID") from exc
            except NotAwaitingApproval as exc:
                raise HTTPException(409, "This ticket has already been decided") from exc
            except Exception as exc:
                logger.exception("Filing the ticket failed")
                state.audit.record_ticket_event(thread_id, "filing_failed")
                raise HTTPException(502, "The ticket could not be filed. Try again.") from exc

            state.audit.record_ticket_event(thread_id, result["ticket_decision"])
            ticket = result["ticket"]
            if ticket:
                state.audit.record_ticket_event(thread_id, "created", ticket["id"])
        return ApproveResponse(status="created" if ticket else "rejected", ticket=ticket)

    @app.post("/api/ingest", response_model=IngestResponse)
    async def ingest_upload(
        request: Request,
        file: Annotated[UploadFile, File()],
        x_admin_key: Annotated[str, Header()] = "",
    ) -> IngestResponse:
        expected = settings.admin_api_key
        if expected is None:
            raise HTTPException(503, "Uploads are disabled: ADMIN_API_KEY is not set")
        if not secrets.compare_digest(x_admin_key, expected.get_secret_value()):
            raise HTTPException(401, "Invalid admin key")

        # Path(...).name drops any directory parts, so a crafted filename can't escape upload_dir.
        filename = Path(file.filename or "").name
        if Path(filename).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise HTTPException(400, f"Supported types: {', '.join(sorted(SUPPORTED_SUFFIXES))}")

        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 10 MB")

        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        dest = settings.upload_dir / filename
        dest.write_bytes(content)
        try:
            docs = load_file(dest)
        except UnsupportedFileType as exc:
            raise HTTPException(400, str(exc)) from exc

        chunks = await run_in_threadpool(ingest, docs, request.app.state.vectorstore)
        return IngestResponse(file=filename, chunks=chunks)

    return app


def __getattr__(name: str):
    # `uvicorn copilot.api.app:app` builds the app on first access, not at import time,
    # so importing this module in tests never touches real settings.
    if name == "app":
        return create_app()
    raise AttributeError(name)
