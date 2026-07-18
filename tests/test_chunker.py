import pytest

from manifest_rag.ingest.chunker import TokenAwareChunker, build_header
from manifest_rag.models import DocType, Document


def make_doc(text: str) -> Document:
    return Document(
        doc_id="doc-1",
        title="Customs Act, 1962",
        doc_type=DocType.ACT,
        issued_on="1962-12-13",
        text=text,
    )


def test_boundary_windows_cover_all_tokens_with_exact_overlap() -> None:
    tokens = [f"t{i}" for i in range(10)]
    doc = make_doc(" ".join(tokens))
    chunker = TokenAwareChunker(max_tokens=4, overlap_tokens=1)

    chunks = chunker.chunk(doc)
    bodies = [chunk.body.split() for chunk in chunks]

    assert bodies == [
        ["t0", "t1", "t2", "t3"],
        ["t3", "t4", "t5", "t6"],
        ["t6", "t7", "t8", "t9"],
    ]
    assert [chunk.index for chunk in chunks] == [0, 1, 2]
    assert {token for body in bodies for token in body} == set(tokens)


def test_short_document_yields_single_chunk() -> None:
    doc = make_doc("one two three")
    chunks = TokenAwareChunker(max_tokens=10, overlap_tokens=2).chunk(doc)
    assert len(chunks) == 1
    assert chunks[0].body == "one two three"


def test_empty_document_yields_no_chunks() -> None:
    assert TokenAwareChunker().chunk(make_doc("   ")) == []


def test_contextual_header_prefixes_content() -> None:
    doc = make_doc("some body text here")
    chunk = TokenAwareChunker().chunk(doc)[0]
    assert chunk.header == build_header(doc)
    assert chunk.header.startswith("Customs Act, 1962 | act")
    assert chunk.content.startswith(chunk.header)
    assert chunk.content.endswith(chunk.body)


def test_invalid_parameters_rejected() -> None:
    with pytest.raises(ValueError):
        TokenAwareChunker(max_tokens=4, overlap_tokens=4)
    with pytest.raises(ValueError):
        TokenAwareChunker(max_tokens=0)
