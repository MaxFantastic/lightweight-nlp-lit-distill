"""Academic literature collectors for ACL Anthology, Semantic Scholar, and BibTeX exports."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any

from ..utils import Paper

_BIB_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,]+)\s*,(.*?)\n\s*\}", re.DOTALL)
_BIB_FIELD_RE = re.compile(
    r'(\w+)\s*=\s*(?:\{((?:[^{}]|\{[^{}]*\})*)\}|"([^"]*)")',
    re.DOTALL,
)


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def _make_paper_id(title: str, doi: str = "", external_id: str = "") -> str:
    if external_id:
        return external_id
    if doi:
        return f"doi:{doi.lower().strip()}"
    digest = hashlib.sha1(_normalize_title_key(title).encode("utf-8")).hexdigest()[:12]
    return f"paper:{digest}"


def parse_bibtex_text(raw_text: str, source: str = "bibtex") -> list[Paper]:
    """Parse BibTeX string using bibtexparser if available, else stdlib regex fallback."""
    try:
        import bibtexparser  # type: ignore

        db = bibtexparser.loads(raw_text)
        entries: list[dict[str, Any]] = list(db.entries)
    except ImportError:
        entries = []
        for match in _BIB_ENTRY_RE.finditer(raw_text):
            entry_id = match.group(2).strip()
            body = match.group(3)
            record: dict[str, Any] = {"ID": entry_id}
            for fmatch in _BIB_FIELD_RE.finditer(body):
                key = fmatch.group(1).strip().lower()
                val = fmatch.group(2) if fmatch.group(2) is not None else fmatch.group(3)
                record[key] = re.sub(r"\s+", " ", (val or "").strip())
            entries.append(record)

    papers: list[Paper] = []
    for entry in entries:
        title = re.sub(r"[{}]", "", entry.get("title", "")).strip()
        if not title:
            continue
        raw_authors = entry.get("author", "")
        authors = [a.strip() for a in re.split(r"\s+and\s+", raw_authors) if a.strip()]
        year_val = entry.get("year")
        year = int(year_val) if year_val and str(year_val).isdigit() else None
        venue = entry.get("booktitle") or entry.get("journal") or ""
        doi = entry.get("doi", "")
        papers.append(
            Paper(
                paper_id=_make_paper_id(title, doi=doi, external_id=entry.get("ID", "")),
                title=title,
                abstract=entry.get("abstract", ""),
                authors=authors,
                year=year,
                venue=venue,
                source=source,
                url=entry.get("url", ""),
                doi=doi,
            )
        )
    return papers


def parse_bibtex_file(bib_path: str | Path, source: str = "bibtex") -> list[Paper]:
    """Read and parse a .bib file (e.g., exported from Google Scholar or ACL Anthology)."""
    raw_text = Path(bib_path).read_text(encoding="utf-8")
    return parse_bibtex_text(raw_text, source=source)


class SemanticScholarCollector:
    """Collector using the official Semantic Scholar Academic Graph API."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
    FIELDS = "paperId,title,abstract,year,venue,authors,externalIds,url,openAccessPdf"

    def __init__(self, api_key: str | None = None, delay_sec: float = 1.0) -> None:
        self.api_key = api_key
        self.delay_sec = delay_sec

    def search(
        self,
        query: str,
        limit: int = 100,
        year_range: str | None = None,
        max_retries: int = 3,
    ) -> list[Paper]:
        """Fetch papers matching query with polite rate limiting and title deduplication."""
        import requests

        headers = {"x-api-key": self.api_key} if self.api_key else {}
        papers: list[Paper] = []
        seen_titles: set[str] = set()
        offset = 0
        page_size = min(100, max(1, limit))

        while len(papers) < limit:
            params: dict[str, Any] = {
                "query": query,
                "offset": offset,
                "limit": min(page_size, limit - len(papers)),
                "fields": self.FIELDS,
            }
            if year_range:
                params["year"] = year_range

            resp = None
            for attempt in range(max_retries):
                resp = requests.get(self.BASE_URL, params=params, headers=headers, timeout=30)
                if resp.status_code == 429:
                    time.sleep(self.delay_sec * (2**attempt))
                    continue
                resp.raise_for_status()
                break

            if resp is None:
                break
            payload = resp.json()
            batch = payload.get("data", [])
            if not batch:
                break

            for item in batch:
                title = (item.get("title") or "").strip()
                abstract = (item.get("abstract") or "").strip()
                tkey = _normalize_title_key(title)
                if not title or not abstract or tkey in seen_titles:
                    continue
                seen_titles.add(tkey)
                ext_ids = item.get("externalIds") or {}
                doi = ext_ids.get("DOI", "")
                open_pdf = (item.get("openAccessPdf") or {}).get("url", "")
                papers.append(
                    Paper(
                        paper_id=item.get("paperId") or _make_paper_id(title, doi=doi),
                        title=title,
                        abstract=abstract,
                        authors=[a.get("name", "") for a in (item.get("authors") or []) if a.get("name")],
                        year=item.get("year"),
                        venue=item.get("venue") or "",
                        source="semantic_scholar",
                        url=open_pdf or item.get("url") or "",
                        doi=doi,
                    )
                )
            offset += len(batch)
            if len(batch) < params["limit"]:
                break
            time.sleep(self.delay_sec)

        return papers[:limit]


class ACLAnthologyCollector:
    """Load and filter ACL Anthology BibTeX or JSONL metadata."""

    def from_bibtex(
        self,
        bib_path: str | Path,
        venues: tuple[str, ...] = ("ACL", "EMNLP", "NAACL", "TACL", "EACL", "COLING"),
        min_year: int = 2020,
        limit: int | None = None,
    ) -> list[Paper]:
        papers = parse_bibtex_file(bib_path, source="acl_anthology")
        filtered: list[Paper] = []
        venue_tokens = tuple(v.lower() for v in venues)
        for paper in papers:
            if paper.year is not None and paper.year < min_year:
                continue
            if venues and paper.venue:
                vlow = paper.venue.lower()
                if not any(tok in vlow for tok in venue_tokens):
                    continue
            filtered.append(paper)
            if limit is not None and len(filtered) >= limit:
                break
        return filtered
