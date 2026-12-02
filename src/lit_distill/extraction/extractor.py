"""Extractive distillation: MMR redundancy reduction, lexical baseline, and neural refiner."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from ..utils import ExtractionResult, SentenceRecord

_WORD_RE = re.compile(r"[a-z0-9]+")
RHETORICAL_LABELS = (
    "Background",
    "Objective",
    "Method",
    "Result",
    "Limitation",
    "Other",
)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense vectors (pure Python)."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def mmr_select(
    relevance_scores: Sequence[float],
    embeddings: Sequence[Sequence[float]],
    top_k: int,
    lambda_mult: float = 0.7,
) -> list[int]:
    """Select non-redundant sentence indices via Maximal Marginal Relevance (MMR)."""
    n = len(relevance_scores)
    if n == 0 or top_k <= 0:
        return []
    k = min(top_k, n)

    selected: list[int] = []
    remaining = list(range(n))

    first = max(remaining, key=lambda idx: relevance_scores[idx])
    selected.append(first)
    remaining.remove(first)

    while remaining and len(selected) < k:
        best_idx = remaining[0]
        best_score = float("-inf")
        for idx in remaining:
            max_sim = max(
                cosine_similarity(embeddings[idx], embeddings[sel])
                for sel in selected
            )
            mmr_score = lambda_mult * relevance_scores[idx] - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


def _bag_of_words_vector(tokens: Sequence[str], vocab: dict[str, int]) -> list[float]:
    vec = [0.0] * len(vocab)
    counts = Counter(tokens)
    for tok, cnt in counts.items():
        if tok in vocab:
            vec[vocab[tok]] = float(cnt)
    return vec


class LexicalCentroidExtractor:
    """Zero-dependency unsupervised extractive baseline using query overlap + centroid + MMR."""

    def extract(
        self,
        sentences: Sequence[SentenceRecord],
        query: str = "",
        compression_ratio: float = 0.15,
        lambda_mult: float = 0.7,
        min_sentences: int = 2,
        max_sentences: int = 10,
    ) -> ExtractionResult:
        if not sentences:
            return ExtractionResult(
                paper_id="",
                query=query,
                selected_sentences=[],
                compression_ratio=0.0,
            )

        tokenized = [_WORD_RE.findall(s.text.lower()) for s in sentences]
        vocab_words = sorted({tok for toks in tokenized for tok in toks} | set(_WORD_RE.findall(query.lower())))
        vocab = {w: idx for idx, w in enumerate(vocab_words)}

        sent_vecs = [_bag_of_words_vector(toks, vocab) for toks in tokenized]
        centroid = [
            sum(vec[j] for vec in sent_vecs) / len(sent_vecs)
            for j in range(len(vocab))
        ]
        query_vec = _bag_of_words_vector(_WORD_RE.findall(query.lower()), vocab) if query.strip() else centroid

        scores: list[float] = []
        for vec in sent_vecs:
            sim_centroid = cosine_similarity(vec, centroid)
            sim_query = cosine_similarity(vec, query_vec)
            scores.append(0.5 * sim_centroid + 0.5 * sim_query)

        target_k = max(min_sentences, min(max_sentences, math.ceil(len(sentences) * compression_ratio)))
        chosen_indices = sorted(mmr_select(scores, sent_vecs, top_k=target_k, lambda_mult=lambda_mult))

        selected_records: list[SentenceRecord] = []
        for idx in chosen_indices:
            rec = sentences[idx]
            selected_records.append(
                SentenceRecord(
                    sentence_id=rec.sentence_id,
                    paper_id=rec.paper_id,
                    section=rec.section,
                    position=rec.position,
                    text=rec.text,
                    label=rec.label or "Other",
                    salience=round(scores[idx], 4),
                )
            )

        orig_words = sum(len(s.text.split()) for s in sentences)
        kept_words = sum(len(s.text.split()) for s in selected_records)
        ratio = kept_words / orig_words if orig_words > 0 else 0.0

        return ExtractionResult(
            paper_id=sentences[0].paper_id,
            query=query,
            selected_sentences=selected_records,
            compression_ratio=round(ratio, 4),
            metadata={"method": "lexical_centroid_mmr"},
        )


class NeuralExtractiveRefiner:
    """Lightweight Transformer encoder wrapper for rhetorical tagging and extractive selection."""

    def __init__(
        self,
        model_name_or_path: str = "microsoft/deberta-v3-small",
        num_labels: int = len(RHETORICAL_LABELS),
        max_length: int = 256,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.num_labels = num_labels
        self.max_length = max_length
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name_or_path,
            num_labels=self.num_labels,
        )

    def predict_roles_and_embeddings(
        self,
        sentences: Sequence[SentenceRecord],
        query: str = "",
    ) -> tuple[list[str], list[float], list[list[float]]]:
        import torch

        if self._model is None or self._tokenizer is None:
            self.load()

        assert self._model is not None and self._tokenizer is not None
        self._model.eval()
        device = next(self._model.parameters()).device

        texts = [f"{query} [SEP] {s.text}" if query else s.text for s in sentences]
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = self._model(**inputs, output_hidden_states=True)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred_ids = probs.argmax(dim=-1).cpu().tolist()
            # Use 1 - P("Other") as salience proxy when trained on 6 rhetorical roles
            other_idx = len(RHETORICAL_LABELS) - 1
            salience = (1.0 - probs[:, other_idx]).cpu().tolist()
            cls_emb = outputs.hidden_states[-1][:, 0, :].cpu().tolist()

        labels = [RHETORICAL_LABELS[i] if i < len(RHETORICAL_LABELS) else "Other" for i in pred_ids]
        return labels, [float(s) for s in salience], cls_emb

    def extract(
        self,
        sentences: Sequence[SentenceRecord],
        query: str = "",
        compression_ratio: float = 0.15,
        lambda_mult: float = 0.7,
        min_sentences: int = 3,
        max_sentences: int = 12,
    ) -> ExtractionResult:
        if not sentences:
            return ExtractionResult(paper_id="", query=query, selected_sentences=[], compression_ratio=0.0)

        labels, salience, embeddings = self.predict_roles_and_embeddings(sentences, query=query)
        target_k = max(min_sentences, min(max_sentences, math.ceil(len(sentences) * compression_ratio)))
        chosen = sorted(mmr_select(salience, embeddings, top_k=target_k, lambda_mult=lambda_mult))

        selected = [
            SentenceRecord(
                sentence_id=sentences[i].sentence_id,
                paper_id=sentences[i].paper_id,
                section=sentences[i].section,
                position=sentences[i].position,
                text=sentences[i].text,
                label=labels[i],
                salience=round(salience[i], 4),
            )
            for i in chosen
        ]
        orig_words = sum(len(s.text.split()) for s in sentences)
        kept_words = sum(len(s.text.split()) for s in selected)
        ratio = kept_words / orig_words if orig_words > 0 else 0.0
        return ExtractionResult(
            paper_id=sentences[0].paper_id,
            query=query,
            selected_sentences=selected,
            compression_ratio=round(ratio, 4),
            metadata={"method": "neural_extractive_mmr", "model": self.model_name_or_path},
        )
