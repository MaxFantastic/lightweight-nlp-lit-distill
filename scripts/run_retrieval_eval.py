"""Evaluate BM25, Dense Bi-Encoder, Hybrid RRF, and Cross-Encoder Reranking pipelines."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lit_distill.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
)
from lit_distill.utils import SectionChunk, load_yaml_config, read_jsonl
from lit_distill.evaluation import benchmark_latency_ms, mrr_at_k, ndcg_at_k, recall_at_k


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retrieval benchmark.")
    parser.add_argument("--config", type=Path, default=Path("configs/retrieval.yaml"))
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/test_chunks.jsonl"))
    parser.add_argument("--queries", type=Path, default=None, help="JSONL with {query, relevant_paper_ids}")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid", "rerank"], default="hybrid")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/retrieval"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    raw_chunks = read_jsonl(args.chunks)
    chunks = [SectionChunk(**item) for item in raw_chunks]

    bm25 = BM25Retriever(**cfg.get("bm25", {})) if args.mode in ("bm25", "hybrid", "rerank") else None
    dense_cfg = cfg.get("bi_encoder", {})
    dense = (
        DenseRetriever(
            model_name=dense_cfg.get("active_model", "BAAI/bge-small-en-v1.5"),
            normalize_embeddings=dense_cfg.get("normalize_embeddings", True),
            batch_size=dense_cfg.get("batch_size", 32),
        )
        if args.mode in ("dense", "hybrid", "rerank")
        else None
    )
    reranker_cfg = cfg.get("reranker", {})
    reranker = (
        CrossEncoderReranker(
            model_name=reranker_cfg.get("active_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            batch_size=reranker_cfg.get("batch_size", 16),
        )
        if args.mode == "rerank"
        else None
    )

    retriever = HybridRetriever(
        bm25=bm25,
        dense=dense,
        reranker=reranker,
        rrf_k=cfg.get("fusion", {}).get("rrf_k", 60),
    )
    retriever.index(chunks)

    queries = read_jsonl(args.queries) if args.queries and args.queries.exists() else [
        {"query": c.title, "relevant_paper_ids": [c.paper_id]} for c in chunks[:20] if c.title
    ]

    top_k_coarse = cfg.get("fusion", {}).get("top_k_coarse", 50)
    top_k_fine = reranker_cfg.get("top_k_fine", 10)

    r5_list, r10_list, mrr10_list, ndcg10_list = [], [], [], []
    for q in queries:
        hits = retriever.retrieve(
            q["query"],
            top_k_coarse=top_k_coarse,
            top_k_fine=top_k_fine,
            use_reranker=(args.mode == "rerank"),
        )
        retrieved_pids = [c.paper_id for c, _ in hits]
        rel = set(q.get("relevant_paper_ids", []))
        r5_list.append(recall_at_k(retrieved_pids, rel, k=5))
        r10_list.append(recall_at_k(retrieved_pids, rel, k=10))
        mrr10_list.append(mrr_at_k(retrieved_pids, rel, k=10))
        ndcg10_list.append(ndcg_at_k(retrieved_pids, rel, k=10))

    latency_ms = benchmark_latency_ms(
        lambda: retriever.retrieve(queries[0]["query"], top_k_coarse=top_k_coarse, top_k_fine=top_k_fine),
        warmup=1,
        runs=5,
    ) if queries else 0.0

    n = max(1, len(queries))
    summary = {
        "mode": args.mode,
        "num_queries": len(queries),
        "recall_at_5": round(sum(r5_list) / n, 4),
        "recall_at_10": round(sum(r10_list) / n, 4),
        "mrr_at_10": round(sum(mrr10_list) / n, 4),
        "ndcg_at_10": round(sum(ndcg10_list) / n, 4),
        "latency_ms": latency_ms,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"{args.mode}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (args.output_dir / f"{args.mode}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
