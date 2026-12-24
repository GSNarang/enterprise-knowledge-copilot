"""Graph nodes and routing functions.

`make_nodes(deps)` closes over the injected services, so every node is a plain
function of state that is easy to test with fakes.
"""

import json
import logging
from typing import Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from copilot.graph import prompts
from copilot.graph.deps import CopilotDeps
from copilot.graph.state import (
    AgentState,
    Citation,
    CopilotAnswer,
    EvidenceGrade,
    RouteDecision,
    SuggestedTicket,
)

logger = logging.getLogger(__name__)


def invoke_text(llm: BaseChatModel, prompt: str, label: str) -> str:
    """Call the LLM, retrying exactly once if the reply is empty or whitespace."""
    text = llm.invoke(prompt).text
    if not text.strip():
        # An empty reply is a transient blip, not bad output; one retry recovers it cheaply.
        logger.warning("Empty %s reply, retrying once", label)
        text = llm.invoke(prompt).text
    return text


def parse_json[T: BaseModel](schema: type[T], text: str) -> T | None:
    """Validate the first-to-last brace span of `text` against `schema`, or return None."""
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        return schema.model_validate(json.loads(text[start:end]))
    except (ValueError, json.JSONDecodeError, ValidationError):
        return None


def structured_call[T: BaseModel](
    llm: BaseChatModel, schema: type[T], prompt: str, default: T
) -> T:
    """Ask for JSON and validate it against `schema`.

    An empty or whitespace reply is retried exactly once. Only unparseable output
    falls back to `default`; auth, network and rate-limit errors still raise, so
    real problems are never hidden behind a default.
    """
    text = invoke_text(llm, prompt, schema.__name__)
    parsed = parse_json(schema, text)
    if parsed is None:
        logger.warning("Unparseable %s output, using default: %r", schema.__name__, text[:200])
        return default
    return parsed


def answer_call(llm: BaseChatModel, prompt: str) -> CopilotAnswer:
    """Get a typed answer; if the model ignores the format, keep its prose as the answer.

    Losing a usable answer over a formatting slip would be worse than missing metadata,
    so unparseable output becomes a low-confidence answer with no ticket.
    """
    text = invoke_text(llm, prompt, CopilotAnswer.__name__)
    parsed = parse_json(CopilotAnswer, text)
    if parsed is None:
        logger.warning("Unparseable CopilotAnswer output, using raw text: %r", text[:200])
        return CopilotAnswer(answer=text.strip(), confidence="low")
    return parsed


def answer_update(result: CopilotAnswer) -> dict:
    ticket = result.suggested_ticket
    return {
        "answer": result.answer,
        "confidence": result.confidence,
        "suggested_ticket": ticket.model_dump() if ticket else None,
    }


def fallback_ticket(question: str) -> dict:
    """The ticket offered when no source could answer: hand the question to a person."""
    return SuggestedTicket(
        title=question[:117] + "..." if len(question) > 120 else question,
        description=(
            f"User asked: {question[:1800]}\n"
            "The copilot found no reliable answer in the knowledge base or web search."
        ),
    ).model_dump()


def format_kb_evidence(docs: list[Document], max_chars: int) -> str:
    return "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content[:max_chars]}"
        for d in docs
    )


def kb_citations(docs: list[Document]) -> list[Citation]:
    seen: dict[str, Citation] = {}
    for d in docs:
        source = d.metadata.get("source", "Private KB")
        page = d.metadata.get("page")
        title = f"{source} (page {page})" if page else source
        seen.setdefault(title, {"title": title, "url": "", "kind": "private_kb"})
    return list(seen.values())


def parse_web_results(result: dict, max_chars: int) -> tuple[str, list[Citation]]:
    lines: list[str] = []
    citations: list[Citation] = []
    if result.get("answer"):
        lines.append(f"Search summary: {result['answer']}")
    for item in result.get("results", []):
        url, title = item.get("url", ""), item.get("title", "")
        lines.append(f"Title: {title}\nURL: {url}\nContent: {item.get('content', '')[:max_chars]}")
        if url and all(c["url"] != url for c in citations):
            citations.append({"title": title or url, "url": url, "kind": "web"})
    return "\n\n".join(lines), citations


def make_nodes(deps: CopilotDeps) -> dict:
    llm, settings = deps.llm, deps.settings

    def route_question(state: AgentState) -> dict:
        decision = structured_call(
            llm,
            RouteDecision,
            prompts.ROUTE.format(question=state["question"]),
            default=RouteDecision(route="kb"),
        )
        return {"route": decision.route, "trace": [f"Router → {decision.route.upper()}"]}

    def retrieve_kb(state: AgentState) -> dict:
        docs = deps.retrieve(state["current_query"])
        return {"kb_docs": docs, "trace": [f"Private KB retrieval → {len(docs)} chunks"]}

    def grade_kb(state: AgentState) -> dict:
        if not state["kb_docs"]:
            return {"kb_grade": "weak", "trace": ["KB evidence → WEAK (no chunks)"]}
        grade = structured_call(
            llm,
            EvidenceGrade,
            prompts.GRADE_KB.format(
                guard=prompts.INJECTION_GUARD,
                secrets_rule=prompts.SECRETS_RULE,
                question=state["question"],
                evidence=format_kb_evidence(state["kb_docs"], settings.max_chunk_chars),
            ),
            default=EvidenceGrade(grade="weak"),
        )
        return {"kb_grade": grade.grade, "trace": [f"KB evidence → {grade.grade.upper()}"]}

    def search_web(state: AgentState) -> dict:
        try:
            result = deps.web_search(state["current_query"])
        except Exception:
            # A search outage should degrade to "weak evidence", not an HTTP 500.
            logger.exception("Web search failed")
            return {"web_results": "", "web_citations": [], "trace": ["Web search → failed"]}
        text, citations = parse_web_results(result, settings.max_web_chars)
        return {
            "web_results": text,
            "web_citations": citations,
            "trace": [f"Web search → {len(citations)} results"],
        }

    def grade_web(state: AgentState) -> dict:
        if not state["web_results"].strip():
            return {"web_grade": "weak", "trace": ["Web evidence → WEAK (no results)"]}
        grade = structured_call(
            llm,
            EvidenceGrade,
            prompts.GRADE_WEB.format(
                guard=prompts.INJECTION_GUARD,
                secrets_rule=prompts.SECRETS_RULE,
                question=state["question"],
                evidence=state["web_results"],
            ),
            default=EvidenceGrade(grade="weak"),
        )
        return {"web_grade": grade.grade, "trace": [f"Web evidence → {grade.grade.upper()}"]}

    def rewrite_query(state: AgentState) -> dict:
        previous = state["current_query"]
        rewritten = (
            llm.invoke(prompts.REWRITE.format(question=state["question"], previous=previous))
            .text.strip()
            .strip("\"'")
        )
        rewritten = rewritten or previous  # never retrieve with an empty query
        return {
            "current_query": rewritten,
            "retry_count": state["retry_count"] + 1,
            "trace": [f"Query rewrite → {rewritten}"],
        }

    def generate_from_kb(state: AgentState) -> dict:
        result = answer_call(
            llm,
            prompts.ANSWER_FROM_KB.format(
                guard=prompts.INJECTION_GUARD,
                question=state["question"],
                evidence=format_kb_evidence(state["kb_docs"], settings.max_chunk_chars),
                answer_format=prompts.ANSWER_FORMAT,
            ),
        )
        return {
            **answer_update(result),
            "source_used": "private_kb",
            "citations": kb_citations(state["kb_docs"]),
            "trace": ["Answer → PRIVATE KB"],
        }

    def generate_from_web(state: AgentState) -> dict:
        result = answer_call(
            llm,
            prompts.ANSWER_FROM_WEB.format(
                guard=prompts.INJECTION_GUARD,
                question=state["question"],
                evidence=state["web_results"],
                answer_format=prompts.ANSWER_FORMAT,
            ),
        )
        return {
            **answer_update(result),
            "source_used": "web_search",
            "citations": state["web_citations"],
            "trace": ["Answer → WEB SEARCH"],
        }

    def direct_answer(state: AgentState) -> dict:
        answer = llm.invoke(prompts.DIRECT.format(question=state["question"])).text
        return {"answer": answer, "source_used": "direct", "trace": ["Direct reply → no retrieval"]}

    def insufficient(state: AgentState) -> dict:
        return {
            "answer": prompts.INSUFFICIENT,
            "confidence": "low",
            "suggested_ticket": fallback_ticket(state["question"]),
            "source_used": "insufficient_evidence",
            # No sources for an answer we declined to give.
            "citations": [],
            "trace": ["Stopped → insufficient evidence"],
        }

    def request_approval(state: AgentState) -> dict:
        # Resuming reruns this node from its first line, so it must have no side effects.
        # Filing the ticket is a separate node for that reason.
        approved = interrupt({"suggested_ticket": state["suggested_ticket"]})
        # Only an explicit True files a ticket; anything else counts as a rejection.
        decision = "approved" if approved is True else "rejected"
        return {"ticket_decision": decision, "trace": [f"Ticket → {decision.upper()}"]}

    def create_ticket(state: AgentState, config: RunnableConfig) -> dict:
        # One question per thread, so the thread ID identifies this ticket across retries.
        ticket = deps.create_ticket(state["suggested_ticket"], config["configurable"]["thread_id"])
        return {"ticket": ticket, "trace": [f"Ticket created → {ticket['id']}"]}

    return {
        "route_question": route_question,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb,
        "search_web": search_web,
        "grade_web": grade_web,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "insufficient": insufficient,
        "request_approval": request_approval,
        "create_ticket": create_ticket,
    }


# Routing functions: pure decisions on state, no I/O.


def after_route(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
    return "retrieve_kb" if state["route"] == "kb" else "direct_answer"


def after_kb_grade(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
    return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"


def make_after_web_grade(max_retries: int):
    def after_web_grade(
        state: AgentState,
    ) -> Literal["generate_from_web", "rewrite_query", "insufficient"]:
        if state["web_grade"] == "good":
            return "generate_from_web"
        if state["retry_count"] < max_retries:
            return "rewrite_query"
        return "insufficient"

    return after_web_grade


def after_answer(state: AgentState) -> Literal["request_approval", "__end__"]:
    return "request_approval" if state["suggested_ticket"] else END


def after_approval(state: AgentState) -> Literal["create_ticket", "__end__"]:
    return "create_ticket" if state["ticket_decision"] == "approved" else END
