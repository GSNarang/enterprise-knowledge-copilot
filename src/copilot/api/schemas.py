from pydantic import BaseModel, Field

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


class IngestResponse(BaseModel):
    file: str
    chunks: int
