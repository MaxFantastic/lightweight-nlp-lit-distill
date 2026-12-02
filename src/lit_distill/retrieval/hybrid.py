"""Hybrid BM25 + Bi-Encoder FAISS + RRF + Cross-Encoder Reranking."""

from __future__ import annotations

import re
from typing import Sequence

from ..utils import SectionChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    order = 0
    for ranked_list in rankings:
        for rank_idx, doc_id in enumerate(ranked_list, start=1):
            if doc_id not in first_seen:
                first_seen[doc_id] = order
                order += 1
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_idx)

    sorted_items = sorted(
        scores.items(),
        key=lambda item: (-item[1], first_seen[item[0]], item[0]),
    )
    return sorted_items[:top_k] if top_k is not None else sorted_items


class BM25Retriever:
    """Sparse lexical retriever backed by rank_bm25."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunk_ids: list[str] = []
        self._bm25 = None

    def index(self, chunks: Sequence[SectionChunk]) -> None:
        from rank_bm25 import BM25Okapi  # type: ignore

        self.chunk_ids = [c.chunk_id for c in chunks]
        corpus = [_tokenize(f"{c.title} {c.text}") for c in chunks]
        self._bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        if self._bm25 is None or not self.chunk_ids:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(
            zip(self.chunk_ids, map(float, scores)),
            key=lambda x: -x[1],
        )
        return ranked[:top_k]


class DenseRetriever:
    """Lightweight Bi-Encoder vector retriever backed by SentenceTransformers and FAISS."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        normalize_embeddings: bool = True,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.batch_size = batch_size
        self.chunk_ids: list[str] = []
        self._model = None
        self._index = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def index(self, chunks: Sequence[SectionChunk]) -> None:
        import faiss  # type: ignore
        import numpy as np

        model = self._get_model()
        self.chunk_ids = [c.chunk_id for c in chunks]
        texts = [f"{c.title}. {c.text}".strip() for c in chunks]
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self._index = index

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        import numpy as np

        if self._index is None or not self.chunk_ids:
            return []
        model = self._get_model()
        q_emb = model.encode(
            [query],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        ).astype(np.float32)
        k = min(top_k, len(self.chunk_ids))
        scores, indices = self._index.search(q_emb, k)
        return [
            (self.chunk_ids[int(idx)], float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]


class CrossEncoderReranker:
    """Stage-2 lightweight Cross-Encoder reranker."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[SectionChunk],
        top_k: int = 10,
    ) -> list[tuple[SectionChunk, float]]:
        if not candidates:
            return []
        model = self._get_model()
        pairs = [(query, f"{c.title}. {c.text}".strip()) for c in candidates]
        scores = model.predict(pairs, batch_size=self.batch_size)
        ranked = sorted(
            zip(candidates, map(float, scores)),
            key=lambda x: -x[1],
        )
        return ranked[:top_k]


class HybridRetriever:
    """Orchestrates BM25 + Dense Bi-Encoder + RRF + optional Cross-Encoder reranking."""

    def __init__(
        self,
        bm25: BM25Retriever | None = None,
        dense: DenseRetriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25 or BM25Retriever()
        self.dense = dense
        self.reranker = reranker
        self.rrf_k = rrf_k
        self._chunk_map: dict[str, SectionChunk] = {}

    def index(self, chunks: Sequence[SectionChunk]) -> None:
        self._chunk_map = {c.chunk_id: c for c in chunks}
        self.bm25.index(chunks)
        if self.dense is not None:
            self.dense.index(chunks)

    def retrieve(
        self,
        query: str,
        top_k_coarse: int = 50,
        top_k_fine: int = 10,
        use_reranker: bool = True,
    ) -> list[tuple[SectionChunk, float]]:
        rankings: list[list[str]] = []
        bm25_hits = self.bm25.search(query, top_k=top_k_coarse)
        if bm25_hits:
            rankings.append([cid for cid, _ in bm25_hits])
        if self.dense is not None:
            dense_hits = self.dense.search(query, top_k=top_k_coarse)
            if dense_hits:
                rankings.append([cid for cid, _ in dense_hits])

        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k, top_k=top_k_coarse)
        coarse_chunks = [self._chunk_map[cid] for cid, _ in fused if cid in self._chunk_map]

        if use_reranker and self.reranker is not None and coarse_chunks:
            return self.reranker.rerank(query, coarse_chunks, top_k=top_k_fine)

        return [(self._chunk_map[cid], score) for cid, score in fused[:top_k_fine] if cid in self._chunk_map]
