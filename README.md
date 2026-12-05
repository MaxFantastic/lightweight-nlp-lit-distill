<div align="center">

<img src="./docs/assets/banner.svg" alt="Lightweight NLP Literature Distillation Banner" width="100%" />

# Lightweight NLP Literature Retrieval & Extractive Distillation

**面向 300 篇英文 AI 学术文献的轻量化深度学习检索与零幻觉抽取式提纯实验框架**

<p>
  <a href="https://colab.research.google.com/github/MaxFantastic/lightweight-nlp-lit-distill/blob/main/notebooks/colab_quickstart.ipynb">
    <img src="https://img.shields.io/badge/Open%20In-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open In Colab" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11 | 3.12" />
  <img src="https://img.shields.io/badge/Distillation-Extractive%20Zero--Hallucination-10B981?style=for-the-badge" alt="Zero-Hallucination Extractive" />
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License: MIT" />
  </a>
</p>

[架构流水线](#-架构流水线) · [实验矩阵](#-实验与消融矩阵) · [评估指标](#-评估维度) · [快速开始](#-快速开始) · [目录结构](#-仓库目录)

</div>

---

## 🎯 研究目标

本项目面向 **~300 篇英文人工智能学术文献**（来源涵盖 ACL Anthology、Semantic Scholar 与 Google Scholar BibTeX），研究小参数学生模型在 **跨文献检索召回/精排** 与 **修辞角色识别 + 非冗余关键句抽取** 任务上的 **精度-效率帕累托前沿（Accuracy–Efficiency Pareto Frontier）**：

- **100% 忠实原文**：全部输出均为抽取式原文证据句，杜绝生成式模型幻觉。
- **防泄漏评估**：严格遵循 Paper-Level `train / val / test` 划分协议（详见 [`docs/experiment_plan.md`](./docs/experiment_plan.md)）。
- **轻量部署对比**：系统对比 Unsupervised Baseline、Full Fine-Tuning、LoRA、Knowledge Distillation 与 ONNX INT8 量化在 CPU / GPU 上的延迟与显存开销。

---

## 🧩 架构流水线

```mermaid
flowchart LR
    A["Academic Papers<br/>(~300 English AI Papers)"] --> B["1. Ingestion & Split<br/>Section-aware + Abbr-safe"]
    B --> C["2. Stage-1 Coarse Retrieval<br/>BM25 + Bi-Encoder (FAISS)<br/>RRF Fusion → Top-50"]
    C --> D["3. Stage-2 Reranking<br/>Lightweight Cross-Encoder<br/>→ Top-5~10 Passages"]
    D --> E["4. Stage-3 Extractive Distillation<br/>Rhetorical Role + Salience + MMR<br/>→ Evidence Sentences"]
```

1. **学术分句与结构切分**：识别论文章节（Abstract / Method / Experiments / Limitations）并保护常见学术缩写（如 `et al.`、`Fig.`、`Eq.`）不被误断句。
2. **一阶段混合粗排**：结合稀疏词法检索（BM25）与轻量化双编码器稠密检索（FAISS），通过倒数排名融合（RRF）召回 Top-50 候选段落。
3. **二阶段轻量精排**：使用蒸馏交叉编码器（如 `ms-marco-MiniLM-L-6-v2`）精选 Top-5~10 证据片段。
4. **三阶段抽取式提纯**：联合修辞角色标注（`Background` / `Objective` / `Method` / `Result` / `Limitation`）、查询相关性打分与 MMR 去冗余选句。

---

## 🧪 实验与消融矩阵

| 实验模块 | Teacher / 上界基线 | Lightweight Student 候选 | 压缩与消融维度 |
| :--- | :--- | :--- | :--- |
| **Coarse Retrieval** | `BAAI/bge-base-en-v1.5` (109M)<br>`allenai/specter2_base` | `BAAI/bge-small-en-v1.5` (33M)<br>`all-MiniLM-L6-v2` (22M) | BM25 vs Dense vs Hybrid (RRF)<br>Zero-shot vs 对比学习微调 |
| **Fine Reranking** | `BAAI/bge-reranker-base` (278M) | `ms-marco-MiniLM-L-6-v2` (22M) | Teacher–Student 分数蒸馏 |
| **Extractive Refiner** | `allenai/scibert_scivocab_uncased` (110M)<br>`microsoft/deberta-v3-base` (184M) | `microsoft/deberta-v3-small` (44M)<br>`microsoft/deberta-v3-xsmall` (22M) | 无监督词法中心 vs 神经模型<br>**Full FT vs LoRA vs KD vs ONNX INT8** |

---

## 📊 评估维度

| 维度 | 核心指标 |
| :--- | :--- |
| **检索质量 (Retrieval)** | `Recall@5` · `Recall@10` · `MRR@10` · `NDCG@10` |
| **抽取质量 (Extraction)** | `Macro-F1`（修辞角色）· `ROUGE-1/2/L` · `BERTScore` · 压缩比（Compression Ratio） |
| **轻量化效率 (Efficiency)** | 参数量（M）· 模型体积（MB）· 峰值显存（MB）· CPU / GPU 单篇延迟（ms/paper） |

---

## 🚀 快速开始

### 方式一：Google Colab 云端直跑（推荐）

直接点击页面顶部 **[Open In Colab](https://colab.research.google.com/github/MaxFantastic/lightweight-nlp-lit-distill/blob/main/notebooks/colab_quickstart.ipynb)** 徽章运行完整端到端实验笔记本。

### 方式二：本地 Python 3.11 / 3.12 环境

```bash
git clone https://github.com/MaxFantastic/lightweight-nlp-lit-distill.git
cd lightweight-nlp-lit-distill

python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows:       .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

**1. 运行核心零依赖单元测试**（无需预先下载大模型权重即可验证核心算法）：

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

**2. 构造 ~300 篇学术语料**（支持 Semantic Scholar API 或 Google Scholar / ACL `.bib`）：

```bash
python scripts/prepare_corpus.py \
  --s2-query "efficient transformer retrieval summarization" \
  --limit 300 \
  --output-dir data/processed
```

**3. 运行检索评测与抽取式提纯基线**：

```bash
python scripts/run_retrieval_eval.py --config configs/retrieval.yaml
python scripts/run_extraction_exp.py --config configs/extraction.yaml --mode baseline
```

---

## 📁 仓库目录

<details>
<summary>点击展开完整项目结构与配置文件说明</summary>

```text
lightweight-nlp-lit-distill/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   ├── data.yaml                  # 300 篇文献语料与 Paper-Level 划分配置
│   ├── retrieval.yaml             # BM25、Bi-Encoder、RRF 与 Reranker 配置
│   └── extraction.yaml            # Teacher/Student、LoRA、KD、MMR 与 ONNX INT8 配置
├── docs/
│   ├── assets/
│   │   └── banner.svg             # 项目视觉横幅
│   └── experiment_plan.md         # 研究假设、防泄漏划分与消融计划书
├── notebooks/
│   └── colab_quickstart.ipynb     # 云端一键复现实验 Notebook
├── scripts/
│   ├── prepare_corpus.py          # 采集 ACL / S2 / BibTeX 并划分 train/val/test JSONL
│   ├── run_retrieval_eval.py      # 评估 BM25 / Dense / Hybrid / Reranker 流水线
│   └── run_extraction_exp.py      # 运行无监督基线或神经抽取实验
├── src/
│   └── lit_distill/
│       ├── utils.py               # 数据类、随机种子、YAML/JSONL I/O 与论文级切分
│       ├── data/                  # ACL / Semantic Scholar / BibTeX 采集与预处理
│       ├── retrieval/             # BM25、FAISS 稠密检索、交叉精排与 RRF 融合
│       ├── extraction/            # MMR 冗余控制、词法基线与神经抽取器
│       ├── compression/           # LoRA、知识蒸馏损失与 ONNX INT8 导出
│       └── evaluation/            # 检索指标、F1、ROUGE 与硬件效率评测
└── tests/
    └── test_core_pipeline.py      # 核心流水线零依赖单元测试
```

</details>

---

## 📄 文档与许可

- 研究方法论与消融总表：[`docs/experiment_plan.md`](./docs/experiment_plan.md)
- 开源协议：[`LICENSE`](./LICENSE) (MIT)
