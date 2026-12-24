"""Graph state and the structured decisions the LLM makes."""

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    route: Literal["kb", "direct"] = Field(
        description="kb for IT/support questions; direct for greetings or small talk"
    )


class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"] = Field(
        description="good only if the evidence is enough to answer specifically"
    )


Confidence = Literal["high", "medium", "low"]


class SuggestedTicket(BaseModel):
    """A ticket the copilot proposes; nothing is filed until a person approves it."""

    title: str = Field(max_length=120, description="Short summary of the problem")
    description: str = Field(
        max_length=2000, description="What the user reported and what was already tried"
    )
    priority: Literal["low", "medium", "high"] = "medium"
    category: Literal["hardware", "software", "access", "network", "other"] = "other"


class CopilotAnswer(BaseModel):
    """The typed reply every answer node produces."""

    answer: str = Field(description="The reply shown to the user")
    confidence: Confidence = Field(description="How directly the evidence answers the question")
    suggested_ticket: SuggestedTicket | None = Field(
        default=None, description="Set only when the user needs hands-on help from IT"
    )


class Citation(TypedDict):
    title: str
    url: str
    kind: Literal["private_kb", "web"]


SourceUsed = Literal["", "kb", "direct", "private_kb", "web_search", "insufficient_evidence"]


class AgentState(TypedDict):
    question: str
    current_query: str
    route: Literal["", "kb", "direct"]
    kb_docs: list[Document]
    web_results: str
    web_citations: list[Citation]
    kb_grade: Literal["", "good", "weak"]
    web_grade: Literal["", "good", "weak"]
    retry_count: int
    answer: str
    # Empty for direct replies, which make no claim from evidence.
    confidence: Literal["", "high", "medium", "low"]
    # Stored as a plain dict so any checkpointer can serialize it.
    suggested_ticket: dict | None
    ticket_decision: Literal["", "approved", "rejected"]
    # The filed ticket, including its ID; None until one is created.
    ticket: dict | None
    source_used: SourceUsed
    citations: list[Citation]
    # The reducer appends each node's entries instead of overwriting the list,
    # so nodes return only their own trace line.
    trace: Annotated[list[str], operator.add]


def initial_state(question: str) -> AgentState:
    return {
        "question": question,
        "current_query": question,
        "route": "",
        "kb_docs": [],
        "web_results": "",
        "web_citations": [],
        "kb_grade": "",
        "web_grade": "",
        "retry_count": 0,
        "answer": "",
        "confidence": "",
        "suggested_ticket": None,
        "ticket_decision": "",
        "ticket": None,
        "source_used": "",
        "citations": [],
        "trace": [],
    }
