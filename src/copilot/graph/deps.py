"""External services the graph depends on, bundled so they can be swapped in tests."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from copilot.config import Settings

Retrieve = Callable[[str], list[Document]]
WebSearch = Callable[[str], dict[str, Any]]
# (ticket, idempotency_key) -> the filed ticket, including its ID
CreateTicket = Callable[[dict, str], dict]


@dataclass(frozen=True)
class CopilotDeps:
    llm: BaseChatModel
    retrieve: Retrieve
    web_search: WebSearch
    create_ticket: CreateTicket
    settings: Settings


def build_production_deps(settings: Settings) -> CopilotDeps:
    # Imported here so tests and tooling can import the graph without these clients.
    from langchain_tavily import TavilySearch

    from copilot.llm import MissingCredentialError, build_chat_model
    from copilot.retrieval.vectorstore import build_vectorstore
    from copilot.tickets import TicketStore

    if settings.tavily_api_key is None:
        raise MissingCredentialError("TAVILY_API_KEY is not set")

    retriever = build_vectorstore(settings).as_retriever(search_kwargs={"k": settings.top_k})
    tavily = TavilySearch(
        tavily_api_key=settings.tavily_api_key.get_secret_value(),
        max_results=settings.web_max_results,
        include_answer=True,
    )

    return CopilotDeps(
        llm=build_chat_model(settings),
        retrieve=retriever.invoke,
        web_search=lambda query: tavily.invoke({"query": query}),
        create_ticket=TicketStore(settings.tickets_db_path).create,
        settings=settings,
    )
