"""Dense (embedding) retrieval over the chunk index.

sentence-transformers bi-encoder, embeddings L2-normalised and persisted as a
numpy array under ``index_dir`` — cosine similarity is then a matrix-vector
product. No external vector DB: at this corpus scale (hundreds of chunks)
exact brute-force search is faster than any ANN index and has zero moving
parts. The model import happens lazily so the package imports without torch,
and tests inject a deterministic encoder instead of downloading a model.
"""

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from manifest_rag.models import Chunk, RetrievedChunk

Encoder = Callable[[Sequence[str]], np.ndarray]
"""Maps texts -> (n, dim) float array; rows need not be pre-normalised."""

_EMBEDDINGS_FILE = "dense_embeddings.npy"
_CHUNKS_FILE = "dense_chunks.jsonl"


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class DenseRetriever:
    """Bi-encoder retrieval: chunks embedded once at ingest, queries at request time."""

    name = "dense"

    def __init__(self, model_name: str, index_dir: Path, encoder: Encoder | None = None) -> None:
        self._model_name = model_name
        self._index_dir = index_dir
        self._encoder = encoder
        self._embeddings: np.ndarray | None = None
        self._chunks: list[Chunk] | None = None

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer  # lazy: torch is heavy

            model = SentenceTransformer(self._model_name)
            self._encoder = lambda batch: model.encode(
                list(batch), batch_size=64, show_progress_bar=False, convert_to_numpy=True
            )
        return _normalise(np.asarray(self._encoder(texts), dtype=np.float32))

    def index(self, chunks: Iterable[Chunk]) -> None:
        """Embed ``chunk.content`` for each chunk and persist vectors + chunk data."""
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("cannot index an empty chunk list")
        embeddings = self._encode([chunk.content for chunk in chunk_list])
        self._index_dir.mkdir(parents=True, exist_ok=True)
        np.save(self._index_dir / _EMBEDDINGS_FILE, embeddings)
        with (self._index_dir / _CHUNKS_FILE).open("w", encoding="utf-8") as fh:
            for chunk in chunk_list:
                fh.write(chunk.model_dump_json() + "\n")
        self._embeddings, self._chunks = embeddings, chunk_list

    def _load(self) -> tuple[np.ndarray, list[Chunk]]:
        if self._embeddings is None or self._chunks is None:
            embeddings_path = self._index_dir / _EMBEDDINGS_FILE
            chunks_path = self._index_dir / _CHUNKS_FILE
            if not embeddings_path.exists() or not chunks_path.exists():
                raise FileNotFoundError(f"dense index not built under {self._index_dir}")
            self._embeddings = np.load(embeddings_path)
            self._chunks = [
                Chunk.model_validate(json.loads(line))
                for line in chunks_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return self._embeddings, self._chunks

    def search(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        """Embed the query and return ``top_k`` chunks by cosine similarity."""
        embeddings, chunks = self._load()
        query_vec = self._encode([query])[0]
        scores = embeddings @ query_vec
        order = np.argsort(-scores)[:top_k]
        return [
            RetrievedChunk(chunk=chunks[i], score=float(scores[i]), retriever=self.name)
            for i in order
        ]
