"""Academic text segmentation, section chunking, and PDF extraction."""

from __future__ import annotations

import re
from pathlib import Path

from ..utils import Paper, SectionChunk, SentenceRecord

_ABBREVS = (
    "et al.",
    "Fig.",
    "Figs.",
    "Eq.",
    "Eqs.",
    "Tab.",
    "Sec.",
    "e.g.",
    "i.e.",
    "vs.",
    "Dr.",
    "Prof.",
    "No.",
    "Vol.",
    "pp.",
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def split_academic_sentences(text: str, min_chars: int = 12) -> list[str]:
    """Split academic prose into sentences while preserving common abbreviations."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    protected = cleaned
    placeholders: dict[str, str] = {}
    for idx, abbr in enumerate(_ABBREVS):
        token = f"__ABBR_{idx}__"
        if abbr in protected:
            placeholders[token] = abbr
            protected = protected.replace(abbr, token)

    protected = re.sub(r"(\d)\.(\d)", r"\1__DEC__\2", protected)
    raw_parts = _SENTENCE_SPLIT_RE.split(protected)

    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace("__DEC__", ".")
        for token, abbr in placeholders.items():
            restored = restored.replace(token, abbr)
        restored = restored.strip()
        if len(restored) >= min_chars:
            sentences.append(restored)
    return sentences


def chunk_paper_sections(
    paper: Paper,
    max_sentences_per_chunk: int = 8,
    overlap: int = 1,
) -> tuple[list[SectionChunk], list[SentenceRecord]]:
    """Build section chunks and sentence records from a Paper."""
    sections = dict(paper.sections)
    if not sections and paper.abstract:
        sections["Abstract"] = paper.abstract

    chunks: list[SectionChunk] = []
    sentences: list[SentenceRecord] = []
    sent_counter = 0
    chunk_counter = 0
    step = max(1, max_sentences_per_chunk - overlap)

    for section_name, section_text in sections.items():
        sec_sents = split_academic_sentences(section_text)
        sec_records: list[SentenceRecord] = []
        for s_text in sec_sents:
            rec = SentenceRecord(
                sentence_id=f"{paper.paper_id}::s{sent_counter}",
                paper_id=paper.paper_id,
                section=section_name,
                position=sent_counter,
                text=s_text,
            )
            sentences.append(rec)
            sec_records.append(rec)
            sent_counter += 1

        for start in range(0, len(sec_records), step):
            window = sec_records[start : start + max_sentences_per_chunk]
            if not window:
                continue
            chunks.append(
                SectionChunk(
                    chunk_id=f"{paper.paper_id}::c{chunk_counter}",
                    paper_id=paper.paper_id,
                    section=section_name,
                    text=" ".join(r.text for r in window),
                    sentence_ids=[r.sentence_id for r in window],
                    title=paper.title,
                    year=paper.year,
                    venue=paper.venue,
                )
            )
            chunk_counter += 1
            if start + max_sentences_per_chunk >= len(sec_records):
                break

    return chunks, sentences


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract raw text from an academic PDF using PyMuPDF (lazy import)."""
    import fitz  # type: ignore

    doc = fitz.open(str(pdf_path))
    pages = [page.get_text("text") for page in doc]
    doc.close()
    return "\n".join(pages)
