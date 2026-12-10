from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


class CitationOut(BaseModel):
    title: str
    url: str
    kind: str


class ChatResponse(BaseModel):
    answer: str
    source_used: str
    citations: list[CitationOut]
    trace: list[str]
    final_query: str


class IngestResponse(BaseModel):
    file: str
    chunks: int
