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
        "source_used": "",
        "citations": [],
        "trace": [],
    }
