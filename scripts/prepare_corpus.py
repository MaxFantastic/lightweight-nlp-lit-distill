"""Prepare a ~300-paper AI corpus from BibTeX / ACL / Semantic Scholar and create paper-level splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lit_distill.data import SemanticScholarCollector, chunk_paper_sections, parse_bibtex_file
from lit_distill.utils import Paper, paper_level_split, seed_everything, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest AI papers and create paper-level splits.")
    parser.add_argument("--bibtex", type=Path, default=None, help="Path to Google Scholar / ACL .bib file")
    parser.add_argument("--s2-query", type=str, default=None, help="Semantic Scholar search query")
    parser.add_argument("--limit", type=int, default=300, help="Maximum number of papers to collect")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for paper-level split")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    papers: list[Paper] = []

    if args.bibtex is not None and args.bibtex.exists():
        papers.extend(parse_bibtex_file(args.bibtex, source="bibtex"))

    if args.s2_query and len(papers) < args.limit:
        collector = SemanticScholarCollector()
        remaining = args.limit - len(papers)
        papers.extend(collector.search(args.s2_query, limit=remaining))

    papers = papers[: args.limit]
    if not papers:
        print("No papers collected. Provide --bibtex or --s2-query.")
        return

    splits = paper_level_split(papers, train_ratio=0.70, val_ratio=0.15, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_papers in splits.items():
        all_chunks = []
        all_sentences = []
        for paper in split_papers:
            chunks, sents = chunk_paper_sections(paper)
            all_chunks.extend(chunks)
            all_sentences.extend(sents)
        write_jsonl(args.output_dir / f"{split_name}_papers.jsonl", split_papers)
        write_jsonl(args.output_dir / f"{split_name}_chunks.jsonl", all_chunks)
        write_jsonl(args.output_dir / f"{split_name}_sentences.jsonl", all_sentences)
        print(
            f"[{split_name}] papers={len(split_papers)}, "
            f"chunks={len(all_chunks)}, sentences={len(all_sentences)}"
        )


if __name__ == "__main__":
    main()
