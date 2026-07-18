from pathlib import Path

from manifest_rag.ingest.loaders import html_to_text, load_corpus, parse_act_sections
from manifest_rag.models import DocType, Document

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "data" / "corpus"


def test_html_to_text_strips_tags_scripts_and_keeps_blocks() -> None:
    html = (
        "<html><head><style>p {color: red}</style><script>alert(1)</script></head>"
        "<body><h1>Customs Act</h1><p>Section 46 &amp; 47.</p><div>Bill of entry</div></body>"
    )
    text = html_to_text(html)
    assert "Customs Act" in text
    assert "Section 46 & 47." in text
    assert "Bill of entry" in text
    assert "alert" not in text
    assert "color" not in text
    # block tags produce line breaks, not run-on text
    assert "Customs ActSection" not in text
    assert text.index("Customs Act") < text.index("Section 46")


def _act_doc(text: str) -> Document:
    return Document(doc_id="test-act", title="Test Act", doc_type=DocType.ACT, text=text)


def test_parse_act_sections_splits_on_monotonic_headings() -> None:
    text = (
        "ARRANGEMENT OF SECTIONS\n1. First thing.\n2. Second thing.\n\n"
        "1. First thing.—Body of section one.\n\n"
        "1. Subs. by Act 1 of 2000 — a footnote that must not match.\n\n"
        "2[2A. Inserted thing.—Body of section 2A.]\n\n"
        "3. Third thing\nwrapped title.—Body of section three.\n"
    )
    sections = parse_act_sections(_act_doc(text))
    assert [s.metadata["section"] for s in sections] == ["1", "2A", "3"]
    assert sections[0].doc_id == "test-act:s1"
    assert "Body of section one" in sections[0].text
    # the footnote line stayed inside section 1's body instead of splitting
    assert "footnote" in sections[0].text
    assert sections[1].title.endswith("Inserted thing")
    assert sections[2].metadata["section_title"] == "Third thing wrapped title"


def test_parse_act_sections_rejects_backward_jumps() -> None:
    text = (
        "5. Fifth.—Body five.\n"
        "2. Impostor.—Quoted material restarting numbering must not split.\n"
        "6. Sixth.—Body six.\n"
    )
    sections = parse_act_sections(_act_doc(text))
    assert [s.metadata["section"] for s in sections] == ["5", "6"]
    assert "Impostor" in sections[0].text


def test_load_corpus_yields_expected_documents() -> None:
    docs = list(load_corpus(CORPUS_DIR))
    ids = {doc.doc_id for doc in docs}
    # acts split per section; key golden-set sections must exist
    for expected in (
        "customs-act-1962:s27",
        "customs-act-1962:s28",
        "customs-act-1962:s46",
        "customs-act-1962:s74",
        "customs-act-1962:s149",
        "customs-tariff-act-1975:s3",
        "customs-tariff-act-1975:s9A",
        "circular-33-2016",
        "circular-05-2018",
    ):
        assert expected in ids
    act_sections = [d for d in docs if d.doc_id.startswith("customs-act-1962:")]
    assert len(act_sections) > 200  # the Act has 161 base sections plus letter insertions
    # excluded (scanned) circulars must NOT be ingested
    assert "circular-38-2016" not in ids
    assert "circular-17-2017" not in ids
    # every doc carries text and provenance
    for doc in docs:
        assert doc.text.strip()
        assert doc.source_url
