# AdaptiveRAG-Bench

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/release/python-390/)

**A Comprehensive Benchmark Framework for Retrieval-Augmented Generation (RAG) Routing and Compatibility.**

## 📖 Overview

![Framework Architecture](Image/Retrieval.png)

AdaptiveRAG-Bench is the first benchmark designed to evaluate **Query-Corpus Compatibility** in RAG systems. It provides a unified framework for comparing different RAG paradigms (Naive, Graph, Hybrid, Iterative) and helps determine which retrieval strategy works best for different query-corpus combinations.

## 🔥 News
- **[2025-12]** Code released.
- **[2025-12]** Dataset v1.0 available.

## 🌟 Features

- **Diverse RAG Paradigms**: Naive, Graph, Hybrid, Iterative.
- **Multi-dimensional Evaluation**: Structure Topology, Semantic Space, and Cost-Performance trade-off.
- **Modular Design**: Decoupled Chunking, Indexing, and Retrieval modules.

## 🛠️ Installation

```bash
git clone https://github.com/ziqiwang0908/AdaptiveRAG-Bench.git
cd AdaptiveRAG-Bench

# Create environment
conda env create -f environment.yml

# Setup API Keys
cp .env.example .env
# Fill in your OPENAI_API_KEY / DEEPSEEK_API_KEY in .env
```

## 📂 Data Preparation

To add a new dataset or use existing ones, please follow the directory structure below.

### Directory Structure
Ensure your raw data is placed in `Dataset/RawData/{dataset_name}/` with the following standard files:

```text
Dataset/RawData/
├── musique/
│   ├── Corpus.json       # List of documents
│   └── Question.json     # List of QA pairs
├── hotpotqa/
│   ├── Corpus.json
│   └── Question.json
└── ...
```

Download the datasets from [Google Drive](https://drive.google.com/file/d/1C-Z0HFL5oHEfsA-R6aRKFD0YhYB3JSpX/view?usp=sharing) and extract to `Dataset/RawData/`.

## 🚀 Quick Start

AdaptiveRAG-Bench provides a unified CLI entry point `main.py` for all pipeline stages: Processing, Retrieval, and Evaluation.

### 1. Data Processing & Indexing
Preprocessing involves text chunking, embedding generation, and (optional) graph construction.

```bash
# Process all data for a dataset (chunking, embedding, graph building)
python main.py process all --dataset <dataset_name>
# Process only graph (if embeddings already exist)
python main.py process graph --dataset <dataset_name>
# Process only embeddings
python main.py process embedding --dataset <dataset_name>
```

### 2. Run Retrieval & Generation
Execute the RAG pipeline to generate answers.

```bash
# Run Graph RAG
python main.py retrieve graph --dataset <dataset_name>
# Run Naive RAG
python main.py retrieve naive --dataset <dataset_name>
# Run LLM Direct (no retrieval)
python main.py retrieve llm_direct --dataset <dataset_name>
```

### 3. Evaluation
Run the multi-dimensional evaluation suite (Semantic F1, Faithfulness, Coverage, etc.).

```bash
# Evaluate retrieval results
python main.py evaluate result --dataset <dataset_name> --method <method_name>
# Evaluate semantic quality (embedding analysis)
python main.py evaluate semantic --dataset <dataset_name>
# Evaluate graph structure
python main.py evaluate structure --dataset <dataset_name>
```

### 4. Full Pipeline
Run the complete pipeline (process + retrieve + evaluate) in one command.

```bash
python main.py pipeline --dataset <dataset_name> --method <method_name>
```

Note: The system supports resuming from checkpoints. Use `--no-resume` to force a fresh restart.


Replace <dataset_name> with one of the following:

- `graphragBench_medical`
- `musique`
- `quality`
- `UltraDomain_legal`

Replace <method_name> with one of the following:

For `retrieve` and `pipeline` commands:
- `naive` - Naive RAG (vector retrieval)
- `graph` - Graph RAG (graph traversal)
- `hybrid` - Hybrid RAG (naive + graph)
- `iterative` - Iterative RAG (multi-round)
- `llm_direct` - LLM Direct (no retrieval)

For `evaluate result` command:
- `naive_rag`
- `graph_rag`
- `hybrid_rag`
- `iterative_rag`

Note: Model selection (DeepSeek/OpenAI) is configured in `.env` file.


## 📊 Evaluation Metrics

### Result Evaluation Metrics (Response Quality)

| Metric | Description | Range |
|--------|-------------|-------|
| **Answer Label** | LLM-based classification of answer correctness (Correct/Incorrect/Incomplete) | Categorical |
| **Semantic F1** | Semantic similarity between prediction and ground truth using **BERTScore** (`roberta-large`) | 0.0 - 1.0 |
| **Soft Coverage** | Measures how well the prediction semantically covers the ground truth key points (using **MiniLM**) | 0.0 - 1.0 |
| **Faithfulness (Hard)** | Ratio of answer sentences strictly grounded in retrieved context (Similarity threshold > 0.7) | 0.0 - 1.0 |
| **Faithfulness (Soft)** | Mean cosine similarity between answer sentences and their most relevant retrieved chunks | 0.0 - 1.0 |

### Corpus Evaluation Metrics (Environment Analysis)

| Category | Metric | Description |
|----------|--------|-------------|
| **Structural** | **LCC Ratio** | Ratio of the Largest Connected Component, measuring graph connectivity |
| | **Clustering Coeff** | Average clustering coefficient, measuring local node coherence/density |
| | **Graph Density** | Ratio of actual edges to potential edges in the knowledge graph |
| **Semantic** | **Intrinsic Dim** | Estimated intrinsic dimensionality (via **TwoNN**), proxy for semantic complexity |
| | **Hubness** | Degree of semantic crowding (k-nearest neighbor skewness) |
| | **Dispersion** | Average distance to the centroid, measuring semantic homogeneity |

## 📝 Citation

If you find this benchmark or code useful in your research, please cite our paper:

```bibtex
@article{AdaptiveRAGBench2025,
  title={AdaptiveRAG-Bench: A Benchmark for Query-Corpus Compatibility in Retrieval-Augmented Generation},
  author={},
  journal={arXiv preprint},
  year={2025}
}
```
