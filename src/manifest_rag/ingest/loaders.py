"""Document loaders for the customs corpus (PDF and HTML sources).

CBIC publishes notifications and circulars mostly as PDFs; tariff schedules
and older instruments are HTML. Loaders normalise both into ``Document`` with
instrument metadata (number, date, type) parsed from the standard header
block, e.g. "Notification No. 50/2017-Customs, dated 30.06.2017".
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from manifest_rag.models import Document


class DocumentLoader(Protocol):
    """Anything that can turn a source file into a Document."""

    suffixes: tuple[str, ...]

    def load(self, path: Path) -> Document: ...


class PDFLoader:
    """Extract text + instrument metadata from CBIC PDFs.

    Planned implementation: pypdf text layer with an OCR fallback for scanned
    pre-2010 circulars; OCR confidence below threshold quarantines the file
    rather than ingesting garbage.
    """

    suffixes: tuple[str, ...] = (".pdf",)

    def load(self, path: Path) -> Document:
        raise NotImplementedError("PDF extraction pending; see docs/DECISIONS.md")


class HTMLLoader:
    """Extract main content from CBIC / India Code HTML pages."""

    suffixes: tuple[str, ...] = (".html", ".htm")

    def load(self, path: Path) -> Document:
        raise NotImplementedError("HTML extraction pending")


def load_corpus(corpus_dir: Path) -> Iterator[Document]:
    """Walk ``corpus_dir`` and yield Documents via the loader matching each suffix."""
    raise NotImplementedError("corpus walker pending")
