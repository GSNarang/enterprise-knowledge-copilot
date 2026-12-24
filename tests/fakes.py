"""Offline stand-ins for the LLM, retriever and web search."""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from copilot.config import Settings
from copilot.graph.deps import CopilotDeps


def scripted_llm(*replies: str) -> GenericFakeChatModel:
    """An LLM that returns `replies` in order, one per call."""
    return GenericFakeChatModel(messages=iter(AIMessage(content=r) for r in replies))


VPN_DOC = Document(
    page_content="Install the NovaSecure VPN client from the Software Portal and complete MFA.",
    metadata={"source": "company_it_handbook.md"},
)

WEB_RESULT = {
    "answer": "Check the Microsoft 365 service health dashboard.",
    "results": [
        {
            "title": "Microsoft 365 Status",
            "url": "https://status.example.com/m365",
            "content": "Teams incident TM123 is being investigated.",
        }
    ],
}


class FakeTickets:
    """Records every filing attempt; can fail the first few to simulate an outage."""

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.calls: list[tuple[dict, str]] = []

    def create(self, ticket: dict, idempotency_key: str) -> dict:
        self.calls.append((ticket, idempotency_key))
        if self.failures:
            self.failures -= 1
            raise ConnectionError("service desk is down")
        return {**ticket, "id": "INC-0001", "created_at": "2026-01-01T00:00:00+00:00"}


def make_deps(
    *replies: str,
    docs: list[Document] | None = None,
    web: dict | Callable[[str], dict] | None = None,
    max_retries: int = 1,
    tickets: FakeTickets | None = None,
) -> tuple[CopilotDeps, list[str], list[str]]:
    """Build deps plus lists that record every retrieval and web query."""
    kb_queries: list[str] = []
    web_queries: list[str] = []

    def retrieve(query: str) -> list[Document]:
        kb_queries.append(query)
        return list(docs or [])

    def web_search(query: str) -> dict:
        web_queries.append(query)
        if callable(web):
            return web(query)
        return web or {}

    deps = CopilotDeps(
        llm=scripted_llm(*replies),
        retrieve=retrieve,
        web_search=web_search,
        create_ticket=(tickets or FakeTickets()).create,
        settings=Settings(_env_file=None, max_retries=max_retries),
    )
    return deps, kb_queries, web_queries
