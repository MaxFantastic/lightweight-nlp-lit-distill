"""Retrieval, extraction, and lightweight efficiency telemetry metrics."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Sequence


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 10) -> float:
    """Binary Recall@K (hit rate): 1.0 if any relevant item appears in top-K, else 0.0."""
    if not relevant_ids or k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    return 1.0 if any(doc_id in relevant_ids for doc_id in top) else 0.0


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 10) -> float:
    """Mean Reciprocal Rank for a single query up to rank K."""
    if not relevant_ids or k <= 0:
        return 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain with binary relevance up to rank K."""
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def macro_f1(y_true: Sequence[str | int], y_pred: Sequence[str | int]) -> float:
    """Compute unweighted Macro-F1 across all classes present in y_true or y_pred."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    labels = sorted(set(y_true) | set(y_pred), key=str)
    if not labels:
        return 0.0

    f1_scores: list[float] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1_scores) / len(f1_scores)


def compression_ratio(extracted_text: str, source_text: str) -> float:
    """Word-level compression ratio of extracted text relative to source text."""
    src_words = len(source_text.split())
    if src_words == 0:
        return 0.0
    return len(extracted_text.split()) / src_words


def compute_rouge_scores(predictions: Sequence[str], references: Sequence[str]) -> dict[str, float]:
    """Compute average ROUGE-1/2/L F1 scores using rouge-score (lazy import)."""
    from rouge_score import rouge_scorer  # type: ignore

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = min(len(predictions), len(references))
    if n == 0:
        return totals
    for pred, ref in zip(predictions[:n], references[:n]):
        scores = scorer.score(ref, pred)
        for key in totals:
            totals[key] += scores[key].fmeasure
    return {key: round(val / n, 4) for key, val in totals.items()}


def count_parameters(model) -> dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def measure_model_size_mb(path: str | Path) -> float:
    """Measure serialized model file or directory size in megabytes."""
    target = Path(path)
    if not target.exists():
        return 0.0
    if target.is_file():
        return round(target.stat().st_size / (1024 * 1024), 2)
    total_bytes = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    return round(total_bytes / (1024 * 1024), 2)


def benchmark_latency_ms(fn: Callable[[], object], warmup: int = 2, runs: int = 10) -> float:
    """Measure mean execution latency in milliseconds."""
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(runs):
        fn()
    elapsed = time.perf_counter() - start
    return round((elapsed / max(1, runs)) * 1000.0, 2)
