import pytest
from pydantic import ValidationError

from manifest_rag.generation.grounded import Citation, GroundedAnswer

CITATION = Citation(chunk_id="doc-1:0", doc_id="doc-1", quote="within two years")


def test_answer_mode_requires_citations() -> None:
    answer = GroundedAnswer(
        mode="answer",
        answer="Two years under Section 28(1) of the Customs Act, 1962.",
        citations=[CITATION],
    )
    assert answer.mode == "answer"

    with pytest.raises(ValidationError):
        GroundedAnswer(mode="answer", answer="Uncited claim.", citations=[])


def test_answer_mode_rejects_refusal_fields() -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer(
            mode="answer",
            answer="Cited but confused.",
            citations=[CITATION],
            refusal_reason="should not be here",
        )


def test_refusal_mode_shape() -> None:
    refusal = GroundedAnswer(mode="refusal", refusal_reason="Not found in corpus snapshot.")
    assert refusal.answer is None
    assert refusal.citations == []

    with pytest.raises(ValidationError):
        GroundedAnswer(mode="refusal")  # missing reason
    with pytest.raises(ValidationError):
        GroundedAnswer(mode="refusal", refusal_reason="reason", citations=[CITATION])
    with pytest.raises(ValidationError):
        GroundedAnswer(mode="refusal", refusal_reason="reason", answer="sneaky answer")
