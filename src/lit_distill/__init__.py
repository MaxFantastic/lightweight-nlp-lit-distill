"""Lightweight NLP academic literature retrieval and extractive distillation."""

__version__ = "0.1.0"

from .utils import (
    ExtractionResult,
    Paper,
    SectionChunk,
    SentenceRecord,
    load_yaml_config,
    paper_level_split,
    read_jsonl,
    seed_everything,
    write_jsonl,
)

__all__ = [
    "__version__",
    "Paper",
    "SectionChunk",
    "SentenceRecord",
    "ExtractionResult",
    "seed_everything",
    "read_jsonl",
    "write_jsonl",
    "load_yaml_config",
    "paper_level_split",
]
