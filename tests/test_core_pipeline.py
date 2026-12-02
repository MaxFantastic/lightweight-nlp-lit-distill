"""Zero-dependency unit tests for core pipeline utilities and algorithms."""

from __future__ import annotations

import unittest

from lit_distill.data.collectors import parse_bibtex_text
from lit_distill.data.preprocess import split_academic_sentences
from lit_distill.evaluation.metrics import (
    compression_ratio,
    macro_f1,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from lit_distill.extraction.extractor import LexicalCentroidExtractor, mmr_select
from lit_distill.retrieval.hybrid import reciprocal_rank_fusion
from lit_distill.utils import Paper, SentenceRecord, paper_level_split


class CorePipelineTests(unittest.TestCase):
    def test_paper_level_split_no_leakage(self) -> None:
        papers = [
            Paper(paper_id=f"p{i}", title=f"Paper {i}", abstract="Sample abstract.")
            for i in range(20)
        ]
        # Duplicate paper_id entries should remain grouped in the same split
        duplicated = papers + [
            Paper(paper_id="p0", title="Paper 0 Copy", abstract="Another section.")
        ]
        splits = paper_level_split(duplicated, train_ratio=0.7, val_ratio=0.15, seed=42)
        train_ids = {p.paper_id for p in splits["train"]}
        val_ids = {p.paper_id for p in splits["val"]}
        test_ids = {p.paper_id for p in splits["test"]}

        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(val_ids & test_ids), 0)
        self.assertEqual(train_ids | val_ids | test_ids, {f"p{i}" for i in range(20)})

    def test_split_academic_sentences_abbreviations(self) -> None:
        text = (
            "Vaswani et al. introduced the Transformer architecture in Fig. 1. "
            "It achieves 28.4 BLEU (e.g., on WMT14) without recurrence. "
            "Follow-up work by Devlin et al. further improved representations."
        )
        sents = split_academic_sentences(text)
        self.assertEqual(len(sents), 3)
        self.assertIn("et al.", sents[0])
        self.assertIn("28.4 BLEU", sents[1])

    def test_parse_bibtex_fallback(self) -> None:
        bib = """
        @inproceedings{smith2024lightweight,
          title={Lightweight Retrieval for AI Literature},
          author={Alice Smith and Bob Lee},
          booktitle={Proceedings of ACL},
          year={2024},
          doi={10.18653/v1/2024.acl-long.1}
        }
        """
        papers = parse_bibtex_text(bib)
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0].title, "Lightweight Retrieval for AI Literature")
        self.assertEqual(papers[0].authors, ["Alice Smith", "Bob Lee"])
        self.assertEqual(papers[0].year, 2024)
        self.assertEqual(papers[0].venue, "Proceedings of ACL")

    def test_reciprocal_rank_fusion(self) -> None:
        r1 = ["d1", "d2", "d3"]
        r2 = ["d2", "d4", "d1"]
        fused = reciprocal_rank_fusion([r1, r2], k=60)
        fused_ids = [doc_id for doc_id, _ in fused]
        # d1 and d2 both appear at ranks (1, 3) and (2, 1); d2 has higher sum than d1
        self.assertEqual(fused_ids[0], "d2")
        self.assertEqual(fused_ids[1], "d1")
        self.assertEqual(set(fused_ids), {"d1", "d2", "d3", "d4"})

    def test_mmr_select_diversity(self) -> None:
        # Candidate 0 and 1 are identical; candidate 2 is orthogonal with high relevance
        relevance = [0.95, 0.94, 0.90]
        embeddings = [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
        selected = mmr_select(relevance, embeddings, top_k=2, lambda_mult=0.5)
        self.assertEqual(selected, [0, 2])

        # Smoke test LexicalCentroidExtractor
        sents = [
            SentenceRecord("s0", "p1", "Abstract", 0, "We propose a lightweight retriever for papers."),
            SentenceRecord("s1", "p1", "Abstract", 1, "Experiments on ACL papers show 15% speedup."),
            SentenceRecord("s2", "p1", "Abstract", 2, "Our method preserves accuracy with small models."),
        ]
        res = LexicalCentroidExtractor().extract(sents, query="lightweight retriever", min_sentences=2)
        self.assertEqual(len(res.selected_sentences), 2)
        self.assertGreater(res.compression_ratio, 0.0)

    def test_retrieval_and_f1_metrics(self) -> None:
        retrieved = ["p2", "p1", "p3"]
        relevant = {"p1", "p4"}
        self.assertEqual(recall_at_k(retrieved, relevant, k=1), 0.0)
        self.assertEqual(recall_at_k(retrieved, relevant, k=2), 1.0)
        self.assertAlmostEqual(mrr_at_k(retrieved, relevant, k=3), 0.5)
        self.assertGreater(ndcg_at_k(retrieved, relevant, k=3), 0.3)

        f1 = macro_f1(["Method", "Result", "Method"], ["Method", "Result", "Other"])
        self.assertGreater(f1, 0.4)
        self.assertLess(f1, 1.0)
        self.assertAlmostEqual(compression_ratio("two words", "one two three four"), 0.5)


if __name__ == "__main__":
    unittest.main()
