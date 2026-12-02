# 科研实验设计文档：面向英文 AI 学术文献的轻量化检索与抽取式提纯

## 1. 研究背景与核心问题 (Research Questions)

在约 **300 篇英文人工智能学术论文** 的中等规模科研语料场景下，大语言模型直接生成摘要存在显存开销大、推理延迟高以及数值/结论幻觉等风险。本项目构建两阶段 **“轻量检索（Retrieve）— 抽取式提纯（Extract & Distill）”** 实验框架，围绕以下三个核心研究问题展开对比与消融：

- **RQ1（轻量检索有效性）**：在 ~300 篇 AI 论文语料上，相比纯词法检索（BM25）与纯稠密检索（Dense Bi-Encoder），**BM25 + 轻量 Bi-Encoder（RRF 融合）+ 轻量 Cross-Encoder 精排** 能否在 33M 参数量级别达到接近 100M+ 教师模型的 `Recall@10` 与 `NDCG@10`？
- **RQ2（抽取式提纯与零幻觉结构化）**：在**修辞角色识别**（`Background / Objective / Method / Result / Limitation / Other`）与**查询相关关键句打分 + MMR 去冗余**的联合框架下，轻量编码器（22M–44M）相比无监督抽取基线（Lexical Centroid / TextRank）能带来多少 `Macro-F1` 与 `ROUGE-L` 提升？
- **RQ3（轻量化方法的精度—效率帕累托前沿）**：对比 **Full Fine-Tuning、LoRA（参数高效微调）、Teacher-Student Logits 知识蒸馏（Knowledge Distillation）以及 ONNX INT8 动态量化**，哪种组合在参数量、模型体积、峰值显存和单篇延迟约束下取得最优性价比？

---

## 2. 语料构建与防泄漏划分策略 (Corpus & Split Protocol)

### 2.1 数据来源与合规采集
1. **ACL Anthology（主源）**：通过官方开放 BibTeX/元数据筛选 ACL、EMNLP、NAACL、TACL 等高水平 NLP/AI 论文。
2. **Semantic Scholar Graph API / OpenAlex API（补充源）**：自动获取 NeurIPS、ICML、ICLR 等 AI 顶会论文摘要、引用与开放 PDF 链接。
3. **Google Scholar `.bib` 导入支持**：
   > **合规说明**：Google Scholar 对自动化抓取有严格的速率限制与人机校验（CAPTCHA），因此本框架**不对 Google Scholar 执行自动化爬虫**，而是支持直接解析用户在浏览器中通过 Google Scholar「导出 BibTeX」得到的 `.bib` 文件，再由 Semantic Scholar / ACL 元数据接口补齐摘要与文本。
4. **辅助预训练 / 迁移数据集**：
   - **CSAbstruct**：计算机科学摘要修辞角色标注数据集（用于冷启动或领域迁移）。
   - **SciTLDR**：ICLR 论文极简要点抽取/摘要数据集。
   - **QASPER**：NLP 论文问答与原文证据句定位数据集。

### 2.2 严格论文级划分（Paper-Level Split）
为杜绝同一篇论文的不同章节或句子同时出现在训练集与测试集（导致指标虚高），所有数据集划分均严格以 `paper_id` 为分组键：

- **规模基准**：300 篇英文 AI 论文（约 3,000–6,000 段落，40,000–60,000 句）
- **划分比例**：`Train 70% (210 篇) / Val 15% (45 篇) / Test 15% (45 篇)`
- **可复现随机种子**：`[42, 102, 202]`（报告均值 ± 标准差），并支持 5 折交叉验证（5-Fold Cross-Validation）。

---

## 3. 实验矩阵与消融设计 (Experimental Matrix)

### 表 1：阶段一文献检索对比实验（Retrieval）

| 实验组 | 粗排方式 | 精排模型 | 底座参数量 | 关键观察指标 |
| :--- | :--- | :--- | :--- | :--- |
| R1 (Lexical) | BM25 (`k1=1.5, b=0.75`) | 无 | 0M | `Recall@5/10`, `MRR@10` |
| R2 (Dense-Teacher) | `BAAI/bge-base-en-v1.5` / `specter2_base` | 无 | ~109M | `Recall@5/10`, `NDCG@10` |
| R3 (Dense-Student) | `BAAI/bge-small-en-v1.5` / `all-MiniLM-L6-v2` | 无 | 22M–33M | 体积与召回率落差 |
| R4 (Hybrid-RRF) | BM25 + `bge-small-en-v1.5` (RRF `k=60`) | 无 | 33M | 术语精确匹配 + 语义召回互补 |
| R5 (Teacher-Rerank) | Hybrid-RRF Top-50 | `BAAI/bge-reranker-base` | 33M + 278M | 精排上限 (`Upper Bound`) |
| R6 (Light-Rerank) | Hybrid-RRF Top-50 | `ms-marco-MiniLM-L-6-v2` (及蒸馏版) | 33M + 22M | 端到端毫秒级延迟与 `NDCG@10` |

### 表 2：阶段二抽取式提纯对比实验（Extractive Distillation）

| 实验组 | 方法类型 | 核心模型 | 输入粒度 | 输出形式 |
| :--- | :--- | :--- | :--- | :--- |
| E1 (Unsupervised) | 词法中心度 + MMR | `LexicalCentroidExtractor` | 句子 | Top-15% 核心证据句 |
| E2 (Teacher-SciBERT) | 监督微调 | `allenai/scibert_scivocab_uncased` | 句子 + 章节上下文 | 修辞角色 + 关键句排序 |
| E3 (Teacher-DeBERTa) | 监督微调 | `microsoft/deberta-v3-base` | 句子 + 查询词 | 修辞角色 + 关键句排序 |
| E4 (Student-Small) | 轻量化微调 | `microsoft/deberta-v3-small` | 句子 + 查询词 | 修辞角色 + 关键句排序 |
| E5 (Student-XSmall) | 超轻量微调 | `microsoft/deberta-v3-xsmall` | 句子 + 查询词 | 修辞角色 + 关键句排序 |

### 表 3：轻量化压缩消融实验（Compression Ablations，基于 Student 模型）

| 消融编号 | 训练 / 压缩策略 | 核心超参 | 预期研究结论 |
| :--- | :--- | :--- | :--- |
| A1 | Full Fine-Tuning（基线） | `lr=3e-5`, FP16 | 小样本（210 篇）下可能存在轻微过拟合 |
| A2 | **LoRA** | `r=8, alpha=16, dropout=0.1` | 可训练参数降至 <2%，验证小语料泛化性与显存下降 |
| A3 | **Knowledge Distillation (KD)** | `T=2.0, alpha_kd=0.5`（Teacher: DeBERTa-base / SciBERT） | 软标签迁移提升 22M–44M 小模型在边界修辞类（如 `Limitation`）上的 F1 |
| A4 | **LoRA + KD + ONNX INT8** | 动态 INT8 量化 (`opset=17`) | 测定 CPU 推理加速比、磁盘体积压缩率及精度损失边界 |

### 表 4：效率与硬件开销评测（Efficiency Telemetry）

对每个模型统一记录以下资源指标（分别在 Colab T4 / 本地 RTX 4060 / 纯 CPU 上测量）：
- **Params (M)**：总参数量与可训练参数量
- **Disk Size (MB)**：权重磁盘占用（FP32 / FP16 / INT8）
- **Peak VRAM (MB)**：训练与推理峰值显存
- **Latency (ms/paper)**：单篇论文（平均 150 句）端到端检索与提纯耗时

---

## 4. 评测指标定义 (Evaluation Metrics)

1. **检索指标**：
   - `Recall@K` ($K \in \{5, 10\}$)：前 $K$ 个检索结果包含至少一个真实相关段落/论文的比例。
   - `MRR@10`：首个相关结果的倒数排名均值。
   - `NDCG@10`：考虑分级相关性与位置折扣的排序质量指标。
2. **抽取与提纯指标**：
   - `Macro-F1`：6 类修辞角色的宏平均 F1（避免被高频 `Background` / `Method` 掩盖少数类 `Limitation` 的真实表现）。
   - `ROUGE-1 / ROUGE-2 / ROUGE-L` 与 `BERTScore`：抽取结果与参考要点（如 SciTLDR / 人工关键句）的语义与词面重合度。
   - `Compression Ratio`：抽取字数 / 原文字数（默认目标控制在 `10%–20%`）。
   - `Redundancy`：MMR 筛选后证据句集合的平均两两余弦相似度（越低表示去冗余越有效）。
