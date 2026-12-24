from typing import Literal

from pydantic import BaseModel, Field, StrictBool

from copilot.graph.state import SuggestedTicket


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


class CitationOut(BaseModel):
    title: str
    url: str
    kind: str


class ChatResponse(BaseModel):
    answer: str
    # "high" | "medium" | "low", or "" for small talk.
    confidence: str
    suggested_ticket: SuggestedTicket | None
    source_used: str
    citations: list[CitationOut]
    trace: list[str]
    final_query: str
    # Pass to /api/approve/{thread_id} when status is "awaiting_approval".
    thread_id: str
    status: Literal["completed", "awaiting_approval"]


class ApproveRequest(BaseModel):
    # Strict, so a stray string such as "no" is an error rather than a guess.
    approved: StrictBool


class TicketOut(SuggestedTicket):
    id: str
    created_at: str


class ApproveResponse(BaseModel):
    status: Literal["created", "rejected"]
    ticket: TicketOut | None


class IngestResponse(BaseModel):
    file: str
    chunks: int
