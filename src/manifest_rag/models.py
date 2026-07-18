"""Core domain models shared across ingest, retrieval, and generation."""

from enum import StrEnum

from pydantic import BaseModel, Field


class DocType(StrEnum):
    NOTIFICATION = "notification"
    CIRCULAR = "circular"
    TARIFF_SCHEDULE = "tariff_schedule"
    ACT = "act"
    REGULATION = "regulation"
    OTHER = "other"


class Document(BaseModel):
    """A single source document (e.g. one CBIC circular) after loading."""

    doc_id: str
    title: str
    doc_type: DocType = DocType.OTHER
    source_url: str | None = None
    issued_on: str | None = Field(default=None, description="ISO date the instrument was issued.")
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrieval unit: contextual header + body slice of a document."""

    chunk_id: str
    doc_id: str
    index: int
    header: str
    body: str

    @property
    def content(self) -> str:
        """Text as indexed/embedded: contextual header prepended to the body."""
        return f"{self.header}\n\n{self.body}" if self.header else self.body


class RetrievedChunk(BaseModel):
    """A chunk with a retriever-assigned relevance score."""

    chunk: Chunk
    score: float
    retriever: str
