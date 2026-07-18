"""Document loaders: cleaned corpus files -> per-instrument / per-section Documents.

The committed corpus under ``data/corpus/`` is cleaned plain text extracted
offline from the public PDFs (extraction happens at fetch time, outside the
package; ``data/corpus/sources.json`` records every source URL and fetch
date). Loaders turn those files into ``Document`` objects:

- circulars load as one Document per instrument;
- acts are split into one Document per *section* (``doc_id`` like
  ``customs-act-1962:s46``), because retrieval labels pin to the section —
  a whole-act Document would make recall@k trivially and meaninglessly high.

``html_to_text`` handles HTML sources (tariff pages, India Code section
views) with the stdlib parser so ingestion needs no extra dependency.
"""

import json
import re
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path

from manifest_rag.models import DocType, Document

MANIFEST_NAME = "sources.json"

_BLOCK_TAGS = frozenset(
    {"p", "div", "br", "li", "tr", "table", "h1", "h2", "h3", "h4", "h5", "h6", "section"}
)
_SKIP_TAGS = frozenset({"script", "style", "noscript"})


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def html_to_text(html: str) -> str:
    """Extract readable text from an HTML page (scripts/styles dropped)."""
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text()


# --- Act section splitting ---

# A body section heading looks like "46. Entry of goods on importation.—(1) ..."
# optionally prefixed by a flattened footnote marker ("2[27. Claim for refund...")
# and possibly wrapping across one line break (never across a blank line).
# The number's trailing period is mandatory: bare numbers ("57" as a page
# number followed by "Provided that —") otherwise parse as headings.
_SECTION_HEADING = re.compile(
    r"(?:\d{1,2}\[)?\s*(\d{1,3})([A-Z]{0,3})\.\s+([A-Z](?:[^\n]|\n(?!\s*\n)){3,300}?)\.?\s*[—–]"  # noqa: RUF001 — em/en dash both occur in the PDF text layer
)
_MAX_SECTION_GAP = 12  # omitted/repealed runs; larger jumps are footnote noise


def _section_key(number: str, suffix: str) -> tuple[int, str]:
    return (int(number), suffix)


def parse_act_sections(doc: Document) -> list[Document]:
    """Split a consolidated Act text into one Document per section.

    Candidate headings are matched lexically, then filtered by *monotonicity*:
    statute sections strictly increase (1, 2, 2A, 3, ...), so footnote lines,
    TOC entries and quoted material — which restart or jump numbering — are
    rejected. Front matter before section 1 is dropped.
    """
    text = doc.text
    accepted: list[tuple[tuple[int, str], str, int, int]] = []  # key, title, start, body_start
    previous = (0, "")
    for match in _SECTION_HEADING.finditer(text):
        key = _section_key(match.group(1), match.group(2))
        if key > previous and (key[0] - previous[0]) <= _MAX_SECTION_GAP:
            title = re.sub(r"\s+", " ", match.group(3)).strip()
            accepted.append((key, title, match.start(), match.end()))
            previous = key

    sections: list[Document] = []
    for i, (key, title, start, _) in enumerate(accepted):
        end = accepted[i + 1][2] if i + 1 < len(accepted) else len(text)
        number = f"{key[0]}{key[1]}"
        sections.append(
            Document(
                doc_id=f"{doc.doc_id}:s{number}",
                title=f"{doc.title}, s. {number} — {title}",
                doc_type=doc.doc_type,
                source_url=doc.source_url,
                issued_on=doc.issued_on,
                text=text[start:end].strip(),
                metadata={**doc.metadata, "section": number, "section_title": title},
            )
        )
    return sections


# --- Corpus loading (manifest-driven) ---


def load_corpus(corpus_dir: Path) -> Iterator[Document]:
    """Yield Documents for every entry in ``corpus_dir/sources.json``.

    Manifest entries with ``"granularity": "section"`` (the Acts) are split
    into per-section Documents; everything else loads as a single Document.
    Entries marked ``"status": "excluded"`` (e.g. scanned circulars that
    failed the OCR quality bar) are skipped — they document honest gaps.
    """
    manifest_path = corpus_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["documents"]:
        if entry.get("status") == "excluded":
            continue
        path = corpus_dir / entry["file"]
        raw = path.read_text(encoding="utf-8")
        text = html_to_text(raw) if path.suffix in {".html", ".htm"} else raw
        doc = Document(
            doc_id=entry["doc_id"],
            title=entry["title"],
            doc_type=DocType(entry.get("doc_type", "other")),
            source_url=entry.get("url"),
            issued_on=entry.get("issued_on"),
            text=text,
            metadata={"fetched_on": entry.get("fetched_on", "")},
        )
        if entry.get("granularity") == "section":
            yield from parse_act_sections(doc)
        else:
            yield doc
