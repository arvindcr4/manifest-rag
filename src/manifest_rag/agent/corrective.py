"""Corrective retrieval agent: retrieve → grade → rewrite, as an escalation.

The default query path is single-pass (hybrid retrieval → rerank → generate).
This agent wraps that path and re-enters it with a reformulated query only
when the retrieval grader judges the context insufficient. It is bounded by
``max_rounds`` and its terminal failure state is a refusal — never an
uncited answer. Rationale: docs/DECISIONS.md (D-004).
"""

from collections.abc import Callable, Sequence
from enum import StrEnum

from pydantic import BaseModel, Field

from manifest_rag.generation.grounded import GroundedAnswer
from manifest_rag.models import RetrievedChunk

Retriever = Callable[[str], list[RetrievedChunk]]
Generator = Callable[[str, Sequence[RetrievedChunk]], GroundedAnswer]


class RetrievalGrade(BaseModel):
    """Grader verdict on whether retrieved context can support an answer."""

    sufficient: bool
    missing_aspects: list[str] = Field(
        default_factory=list,
        description="Aspects of the question the context does not cover; feeds the rewrite.",
    )
    notes: str | None = None


class CorrectiveDecision(StrEnum):
    ANSWER = "answer"
    REWRITE = "rewrite"
    REFUSE = "refuse"


class CorrectiveAgent:
    """route → retrieve → grade → (answer | rewrite | refuse) loop."""

    def __init__(self, retrieve: Retriever, generate: Generator, max_rounds: int = 2) -> None:
        if max_rounds < 0:
            raise ValueError("max_rounds must be >= 0")
        self._retrieve = retrieve
        self._generate = generate
        self._max_rounds = max_rounds

    def grade(self, question: str, context: Sequence[RetrievedChunk]) -> RetrievalGrade:
        """LLM-as-grader over (question, context). Pending."""
        raise NotImplementedError("retrieval grading pending")

    def rewrite(self, question: str, grade: RetrievalGrade) -> str:
        """Reformulate the query to target ``grade.missing_aspects``. Pending."""
        raise NotImplementedError("query rewriting pending")

    def decide(self, grade: RetrievalGrade, round_index: int) -> CorrectiveDecision:
        """Routing policy (pure, implemented): answer if sufficient, rewrite
        while rounds remain, refuse otherwise."""
        if grade.sufficient:
            return CorrectiveDecision.ANSWER
        if round_index < self._max_rounds:
            return CorrectiveDecision.REWRITE
        return CorrectiveDecision.REFUSE

    def run(self, question: str) -> GroundedAnswer:
        """Full loop; a terminal refusal carries the last grade's notes. Pending."""
        raise NotImplementedError("agent loop pending until grade/rewrite land")
