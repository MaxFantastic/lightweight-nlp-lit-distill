# Lightweight NLP Literature Retrieval & Extractive Distillation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MaxFantastic/lightweight-nlp-lit-distill/blob/main/notebooks/colab_quickstart.ipynb)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> 面向 **300 篇英文人工智能学术文献**（ACL Anthology + Semantic Scholar / Google Scholar BibTeX）的**轻量化深度学习检索与抽取式提纯**科研实验框架。重点研究小参数模型在**检索召回/精排**与**修辞角色识别 + 非冗余关键句抽取**任务上的 **精度-效率帕累托前沿（Accuracy–Efficiency Pareto Frontier）**，实现 **100% 忠实原文、零生成幻觉** 的文献证据提纯。

---

## Architecture Overview

```text
Academic Papers (~300 English AI Papers: ACL Anthology / Semantic Scholar / GS .bib)
   │
   ▼ [1. Ingestion & Sentence Segmentation]
     Section-aware chunking + academic-abbreviation-safe sentence splitting
   │
   ▼ [2. Stage-1 Hybrid Coarse Retrieval]
     BM25 (Lexical) + Lightweight Bi-Encoder (FAISS) ──▶ Reciprocal Rank Fusion (Top-50)
   │
   ▼ [3. Stage-2 Lightweight Reranking]
     Lightweight Cross-Encoder Reranker (MiniLM / Distilled) ──▶ Top-5~10 Evidence Passages
   │
   ▼ [4. Stage-3 Extractive Distillation (Zero-Hallucination)]
     Rhetorical Role Tagging (Background / Objective / Method / Result / Limitation)
     + Query-Focused Salience Scoring + MMR Redundancy Reduction ──▶ Distilled Key Sentences
```

---

## Research Experiment Matrix

| Module | Teacher / Upper Bound | Lightweight Student Candidates | Compression & Ablation Axes |
| :--- | :--- | :--- | :--- |
| **Coarse Retrieval** | `BAAI/bge-base-en-v1.5` (109M)<br>`allenai/specter2_base` | `BAAI/bge-small-en-v1.5` (33M)<br>`all-MiniLM-L6-v2` (22M) | BM25 vs Dense vs Hybrid (RRF)<br>Zero-shot vs Contrastive Fine-tuning |
| **Fine Reranking** | `BAAI/bge-reranker-base` (278M) | `ms-marco-MiniLM-L-6-v2` (22M) | Teacher-Student Score Distillation |
| **Extractive Refiner** | `allenai/scibert_scivocab_uncased` (110M)<br>`microsoft/deberta-v3-base` (184M) | `microsoft/deberta-v3-small` (44M)<br>`microsoft/deberta-v3-xsmall` (22M) | Unsupervised (Lexical Centroid) vs Neural<br>**Full FT vs LoRA vs Knowledge Distillation vs ONNX INT8** |

### Evaluation Dimensions
- **Retrieval Quality**: `Recall@5`, `Recall@10`, `MRR@10`, `NDCG@10`
- **Extraction Quality**: `Macro-F1` (rhetorical roles), `ROUGE-1/2/L`, `BERTScore`, Compression Ratio
- **Lightweight Efficiency**: Parameters (M), Model Size (MB), Peak VRAM (MB), Latency (ms/paper on CPU & GPU)

---

## Repository Structure

```text
lightweight-nlp-lit-distill/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   ├── data.yaml                  # 300-paper corpus & paper-level split settings
│   ├── retrieval.yaml             # BM25, Bi-Encoder, RRF & Reranker configs
│   └── extraction.yaml            # Teacher/Student, LoRA, KD, MMR & ONNX INT8 configs
├── docs/
│   └── experiment_plan.md         # Full research hypotheses, splits, and ablation tables
├── notebooks/
│   └── colab_quickstart.ipynb     # Cloud-ready end-to-end experiment notebook
├── scripts/
│   ├── prepare_corpus.py          # Ingest ACL/S2/BibTeX -> paper-level train/val/test JSONL
│   ├── run_retrieval_eval.py      # Evaluate BM25 / Dense / Hybrid / Reranker pipelines
│   └── run_extraction_exp.py      # Run baseline or neural extractive experiments
├── src/
│   └── lit_distill/
│       ├── utils.py               # Dataclasses, seeding, YAML/JSONL I/O, paper-level split
│       ├── data/                  # Collectors (ACL, Semantic Scholar, BibTeX) & preprocessing
│       ├── retrieval/             # BM25, FAISS Dense, Cross-Encoder & RRF fusion
│       ├── extraction/            # MMR selection, Lexical baseline, Neural extractive refiner
│       ├── compression/           # LoRA, Knowledge Distillation loss, ONNX INT8 export
│       └── evaluation/            # Retrieval, F1, ROUGE & hardware efficiency metrics
└── tests/
    └── test_core_pipeline.py      # Zero-dependency unit tests for core algorithms
```

---

## Quickstart

### Option 1: Run Directly in Google Colab (Recommended for Cloud-First Experiments)
Click the **Open in Colab** badge at the top of this README, or open:
`https://colab.research.google.com/github/MaxFantastic/lightweight-nlp-lit-distill/blob/main/notebooks/colab_quickstart.ipynb`

### Option 2: Python 3.11 / 3.12 Environment Setup
```bash
git clone https://github.com/MaxFantastic/lightweight-nlp-lit-distill.git
cd lightweight-nlp-lit-distill

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

Run core unit tests (works even without optional ML dependencies):
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Prepare a ~300-paper corpus from Semantic Scholar API or exported Google Scholar / ACL `.bib` files:
```bash
python scripts/prepare_corpus.py \
  --s2-query "efficient transformer retrieval summarization" \
  --limit 300 \
  --output-dir data/processed
```

Run retrieval and extraction baselines:
```bash
python scripts/run_retrieval_eval.py --config configs/retrieval.yaml
python scripts/run_extraction_exp.py --config configs/extraction.yaml --mode baseline
```

---

## Documentation
- See [docs/experiment_plan.md](docs/experiment_plan.md) for the complete research methodology, anti-leakage split protocol, and ablation tables.
