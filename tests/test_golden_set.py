import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parent.parent
SEED_PATH = REPO_ROOT / "eval" / "golden_set.seed.jsonl"


def load_harness() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eval_harness", REPO_ROOT / "eval" / "harness.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_rows_validate_against_harness_model() -> None:
    harness = load_harness()
    examples = harness.load_golden_set(SEED_PATH)
    assert len(examples) == 10


def test_seed_invariants() -> None:
    rows = [json.loads(line) for line in SEED_PATH.read_text().splitlines() if line.strip()]

    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"gq-\d{3}", row_id) for row_id in ids)

    traps = [row for row in rows if row["question_type"] == "no_answer"]
    answerable = [row for row in rows if row["question_type"] == "answerable"]
    assert len(traps) == 2
    assert len(answerable) == 8

    for row in traps:
        assert row["expected_behavior"] == "refuse"
        assert row["expected_answer"] is None
        assert row["authoritative_source"] is None

    for row in answerable:
        assert row["expected_behavior"] == "answer"
        assert row["expected_answer"]
        assert row["authoritative_source"]
