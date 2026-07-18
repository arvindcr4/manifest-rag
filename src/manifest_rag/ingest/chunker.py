"""Token-aware chunking with contextual headers.

Each chunk carries a header built from document metadata ("title | type |
date") so both lexical and dense retrieval see instrument provenance inside
the chunk text itself. The header/body split is preserved on the ``Chunk``
model so exact-quote extraction can use the body alone.

The default tokenizer is whitespace split — deliberately dependency-free for
the skeleton. Production swaps in a model tokenizer (tiktoken / HF) behind
the same ``Tokenizer`` callable; the chunking algorithm is tokenizer-agnostic.
"""

from collections.abc import Callable

from manifest_rag.models import Chunk, Document

Tokenizer = Callable[[str], list[str]]


def whitespace_tokenizer(text: str) -> list[str]:
    return text.split()


def build_header(doc: Document) -> str:
    """Contextual header: 'title | doc_type | issued_on' (only parts present)."""
    parts = [doc.title, doc.doc_type.value, doc.issued_on or ""]
    return " | ".join(part for part in parts if part)


class TokenAwareChunker:
    """Sliding-window chunker: fixed token budget, fixed overlap, full coverage.

    Guarantees:
    - every token of the document appears in at least one chunk;
    - consecutive chunks share exactly ``overlap_tokens`` tokens;
    - no empty chunks; empty documents produce no chunks.
    """

    def __init__(
        self,
        max_tokens: int = 512,
        overlap_tokens: int = 64,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0 <= overlap_tokens < max_tokens:
            raise ValueError("overlap_tokens must satisfy 0 <= overlap < max_tokens")
        self._max_tokens = max_tokens
        self._overlap = overlap_tokens
        self._tokenizer = tokenizer or whitespace_tokenizer

    def chunk(self, doc: Document) -> list[Chunk]:
        tokens = self._tokenizer(doc.text)
        if not tokens:
            return []
        header = build_header(doc)
        chunks: list[Chunk] = []
        total = len(tokens)
        start = 0
        index = 0
        while start < total:
            end = min(start + self._max_tokens, total)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}:{index}",
                    doc_id=doc.doc_id,
                    index=index,
                    header=header,
                    body=" ".join(tokens[start:end]),
                )
            )
            if end == total:
                break
            start = end - self._overlap
            index += 1
        return chunks
