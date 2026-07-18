import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

from manifest_rag.ingest.loaders import load_corpus

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = REPO_ROOT / "eval" / "golden_set.v1.jsonl"
CORPUS_DIR = REPO_ROOT / "data" / "corpus"


def load_harness() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eval_harness", REPO_ROOT / "eval" / "harness.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows() -> list[dict]:
    return [json.loads(line) for line in GOLDEN_PATH.read_text().splitlines() if line.strip()]


def test_golden_rows_validate_against_harness_model() -> None:
    harness = load_harness()
    examples = harness.load_golden_set(GOLDEN_PATH)
    assert len(examples) == 27


def test_golden_invariants() -> None:
    rows = _rows()

    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"gq-\d{3}", row_id) for row_id in ids)

    traps = [row for row in rows if row["question_type"] == "no_answer"]
    answerable = [row for row in rows if row["question_type"] == "answerable"]
    assert len(traps) == 2
    assert len(answerable) == 25

    for row in traps:
        assert row["expected_behavior"] == "refuse"
        assert row["expected_answer"] is None
        assert row["authoritative_source"] is None
        assert row["relevant_doc_ids"] == []
        assert row["evidence"] is None

    for row in answerable:
        assert row["expected_behavior"] == "answer"
        assert row["expected_answer"]
        assert row["authoritative_source"]
        assert row["relevant_doc_ids"], f"{row['id']}: no relevant_doc_ids"
        assert row["evidence"] and len(row["evidence"]) >= 20, f"{row['id']}: no evidence"


def test_every_evidence_span_exists_verbatim_in_its_labeled_corpus_doc() -> None:
    """The no-fabrication invariant: every answerable label quotes its corpus doc.

    Comparison is whitespace-normalised (the corpus keeps the PDF text layer's
    line breaks); the words must match verbatim.
    """

    def norm(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    docs = {doc.doc_id: norm(doc.text) for doc in load_corpus(CORPUS_DIR)}
    for row in _rows():
        if row["question_type"] != "answerable":
            continue
        for doc_id in row["relevant_doc_ids"]:
            assert doc_id in docs, f"{row['id']}: doc {doc_id} not in corpus"
        evidence = norm(row["evidence"])
        assert any(
            evidence in docs[doc_id] for doc_id in row["relevant_doc_ids"]
        ), f"{row['id']}: evidence span not found in {row['relevant_doc_ids']}"
