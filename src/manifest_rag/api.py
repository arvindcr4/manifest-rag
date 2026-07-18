"""FastAPI surface: ``POST /query`` and ``GET /health``."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from manifest_rag import __version__
from manifest_rag.generation.grounded import GroundedAnswer

app = FastAPI(
    title="manifest-rag",
    version=__version__,
    description="Grounded Q&A over Indian customs & trade documentation. Cite or refuse.",
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)
    use_corrective_agent: bool = True


class QueryResponse(BaseModel):
    result: GroundedAnswer
    latency_ms: float
    stages: list[str] = Field(default_factory=list, description="Pipeline stages that ran.")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Answer a customs-documentation question with citations, or refuse."""
    raise HTTPException(status_code=501, detail="pipeline wiring pending; see ARCHITECTURE.md")
