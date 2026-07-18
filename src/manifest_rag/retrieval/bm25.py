"""Lexical retrieval via Okapi BM25 (rank-bm25).

Exists because customs queries are full of exact identifiers — "Notification
No. 50/2017-Customs", "Section 46(3)", tariff headings like "8517" — that
dense embeddings blur but lexical match nails. Tokenisation splits on
non-alphanumerics so "50/2017-Customs" and "s. 46(3)" match their query
forms token-for-token.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path

from manifest_rag.models import Chunk, RetrievedChunk

_CHUNKS_FILE = "bm25_chunks.jsonl"
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    """Okapi BM25 over chunk contents; chunk data persisted under ``index_dir``.

    Only the chunks are persisted; the BM25 statistics are rebuilt lazily on
    first search — tokenisation is deterministic and rebuilding takes
    milliseconds at this corpus scale, which beats maintaining a pickle.
    """

    name = "bm25"

    def __init__(self, index_dir: Path) -> None:
        self._index_dir = index_dir
        self._chunks: list[Chunk] | None = None
        self._bm25 = None

    def index(self, chunks: Iterable[Chunk]) -> None:
        """Persist chunk data; scoring statistics are rebuilt on load."""
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("cannot index an empty chunk list")
        self._index_dir.mkdir(parents=True, exist_ok=True)
        with (self._index_dir / _CHUNKS_FILE).open("w", encoding="utf-8") as fh:
            for chunk in chunk_list:
                fh.write(chunk.model_dump_json() + "\n")
        self._chunks, self._bm25 = chunk_list, None

    def _load(self):
        if self._chunks is None:
            chunks_path = self._index_dir / _CHUNKS_FILE
            if not chunks_path.exists():
                raise FileNotFoundError(f"bm25 index not built under {self._index_dir}")
            self._chunks = [
                Chunk.model_validate(json.loads(line))
                for line in chunks_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(chunk.content) for chunk in self._chunks])
        return self._bm25, self._chunks

    def search(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        """Score the query against the index and return ``top_k`` chunks."""
        bm25, chunks = self._load()
        scores = bm25.get_scores(tokenize(query))
        order = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i].chunk_id))
        return [
            RetrievedChunk(chunk=chunks[i], score=float(scores[i]), retriever=self.name)
            for i in order[:top_k]
        ]
