"""Grounded generation with a cite-or-refuse contract.

Contract: every generated answer either (a) carries at least one citation
into the retrieved corpus, or (b) is a refusal with an explicit reason.
There is no third state, and the contract is enforced by a validator at the
output boundary — not by prompt alone. In a compliance domain a confidently
wrong answer is strictly worse than "not found in the corpus".
"""

from collections.abc import Sequence
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from manifest_rag.models import RetrievedChunk


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    quote: str | None = Field(default=None, description="Verbatim supporting span, if extracted.")


class GroundedAnswer(BaseModel):
    """The only two legal shapes: cited answer, or reasoned refusal."""

    mode: Literal["answer", "refusal"]
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    refusal_reason: str | None = None

    @model_validator(mode="after")
    def _enforce_contract(self) -> Self:
        if self.mode == "answer":
            if not self.answer or not self.answer.strip():
                raise ValueError("answer mode requires non-empty answer text")
            if not self.citations:
                raise ValueError("answer mode requires at least one citation")
            if self.refusal_reason is not None:
                raise ValueError("answer mode must not carry a refusal_reason")
        else:
            if self.answer is not None:
                raise ValueError("refusal mode must not carry answer text")
            if self.citations:
                raise ValueError("refusal mode must not carry citations")
            if not self.refusal_reason or not self.refusal_reason.strip():
                raise ValueError("refusal mode requires a refusal_reason")
        return self


class GroundedGenerator:
    """LLM wrapper that enforces the cite-or-refuse contract at the output boundary."""

    def __init__(self, model: str, api_base: str | None = None) -> None:
        self._model = model
        self._api_base = api_base

    def generate(self, question: str, context: Sequence[RetrievedChunk]) -> GroundedAnswer:
        """Produce a ``GroundedAnswer`` from the reranked context.

        Planned: structured-output prompt forcing the model to emit either
        ``{mode: answer, citations: [...]}`` or ``{mode: refusal, reason}``;
        a response failing ``GroundedAnswer`` validation is retried once,
        then converted to a refusal — never surfaced uncited.
        """
        raise NotImplementedError("LLM call pending; contract enforced by GroundedAnswer")
