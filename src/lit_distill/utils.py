"""Core data structures, I/O helpers, reproducibility seeding, and paper-level splits."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass
class Paper:
    """Normalized academic paper record."""

    paper_id: str
    title: str
    abstract: str = ""
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str = ""
    source: str = ""
    url: str = ""
    doi: str = ""
    sections: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SectionChunk:
    """Section-aware passage chunk used for stage-1 and stage-2 retrieval."""

    chunk_id: str
    paper_id: str
    section: str
    text: str
    sentence_ids: list[str] = field(default_factory=list)
    title: str = ""
    year: int | None = None
    venue: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SentenceRecord:
    """Sentence-level unit for rhetorical tagging and extractive distillation."""

    sentence_id: str
    paper_id: str
    section: str
    position: int
    text: str
    label: str | None = None
    salience: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractionResult:
    """Structured extractive distillation output for a paper or retrieved set."""

    paper_id: str
    query: str
    selected_sentences: list[SentenceRecord]
    compression_ratio: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "query": self.query,
            "selected_sentences": [s.to_dict() for s in self.selected_sentences],
            "compression_ratio": self.compression_ratio,
            "metadata": self.metadata,
        }


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch if installed."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dictionaries."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: str | Path, records: Iterable[Any]) -> Path:
    """Write dataclass instances or dictionaries to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in records:
            payload = item.to_dict() if hasattr(item, "to_dict") else item
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return out_path


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file (lazy import of PyYAML)."""
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def paper_level_split(
    papers: Sequence[Paper | dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[Any]]:
    """Split records strictly by unique paper_id to prevent cross-split leakage."""
    if train_ratio < 0 or val_ratio < 0 or (train_ratio + val_ratio) > 1.0:
        raise ValueError("train_ratio and val_ratio must be >= 0 and sum to <= 1.0")

    grouped: dict[str, list[Any]] = {}
    for item in papers:
        pid = item.paper_id if isinstance(item, Paper) else item["paper_id"]
        grouped.setdefault(pid, []).append(item)

    paper_ids = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(paper_ids)

    n = len(paper_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    if n >= 3:
        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))

    train_ids = paper_ids[:n_train]
    val_ids = paper_ids[n_train : n_train + n_val]
    test_ids = paper_ids[n_train + n_val :]

    def _gather(ids: list[str]) -> list[Any]:
        out: list[Any] = []
        for pid in ids:
            out.extend(grouped[pid])
        return out

    return {
        "train": _gather(train_ids),
        "val": _gather(val_ids),
        "test": _gather(test_ids),
    }
