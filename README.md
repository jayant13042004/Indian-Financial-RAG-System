# Citation-Verified RAG for Indian Financial Regulations

An evaluation-driven Retrieval-Augmented Generation (RAG) system for answering questions about **RBI Master Directions and SEBI Master Circulars** with verified source citations and confidence-based refusals.

Built to explore how retrieval strategies, document structure, and citation verification affect the reliability of RAG systems in the financial regulatory domain.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-red)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

## Highlights

- **100% Recall@5** on the retrieval benchmark using hybrid search, up from 80.2% with the dense retrieval baseline.
- **31.6% improvement in MRR** through section-aware chunking and hybrid retrieval.
- **58 ms median retrieval latency** on a CPU-only laptop.
- Approximately **30 regulatory documents and 6,938 indexed chunks** across two chunking strategies.
- **81-question evaluation benchmark** with reference answers and source-page annotations.
- Programmatic citation verification, confidence-based refusals, and per-query cost tracking.
- Six-configuration ablation study to evaluate retrieval improvements independently.

## Demo

<!-- Add an application screenshot at docs/demo.png and uncomment the line below. -->

<!-- ![Application Demo](docs/demo.png) -->

**Question:** How often must KYC be updated for medium-risk and low-risk customers?

**Answer:** Once every eight years for medium-risk customers and once every ten years for low-risk customers, from the date of account opening or the last KYC updation.

**Source:** Know Your Customer Directions, 2025 — E. On-going Due Diligence, pages 41–42.

The system returns supporting quotations with document, section, and page references. When sufficient evidence is unavailable, it returns **"not found"** rather than an unsupported answer.

## Evaluation Results

Six cumulative configurations are designed to isolate the impact of individual retrieval enhancements.

### Retrieval Performance

| Configuration | Recall@5 | MRR | Retrieval p50 |
|---|---:|---:|---:|
| 0 — Fixed chunks + dense retrieval | 80.2% | 0.648 | 36 ms |
| 1 — + Section-aware chunking | 85.2% | 0.727 | 37 ms |
| **2 — + Hybrid search (BM25 + RRF)** | **100.0%** | **0.853** | **58 ms** |
| 3 — + Cross-encoder reranking | 96.3% | 0.807 | 784 ms |
| 4 — + Query rewriting | Pending | Pending | Pending |
| 5 — + Metadata filtering | Pending | Pending | Pending |

*Measured on an 81-question benchmark using a CPU-only Windows laptop. Latency in this table excludes answer generation.*

### Key Findings

- **Section-aware chunking** improved Recall@5 by 5 percentage points with negligible additional retrieval latency.
- **Hybrid search** produced the largest improvement, increasing Recall@5 by 19.8 percentage points over the baseline.
- **Cross-encoder reranking** reduced Recall@5 and MRR while increasing median retrieval latency by approximately 13.5× compared with hybrid retrieval alone.
- Based on completed experiments, **section-aware chunking with hybrid retrieval** provides the strongest quality-latency trade-off.

These results demonstrate that additional architectural complexity does not necessarily improve RAG performance.

Full end-to-end evaluation covers answer faithfulness, correctness, refusal accuracy, false-refusal rate, p50/p95 latency, and estimated inference cost. These experiments are currently in progress.

## System Architecture

```mermaid
flowchart TD
    A[RBI and SEBI PDFs] --> B[PDF Parsing and Metadata Extraction]
    B --> C[Fixed-size / Section-aware Chunking]
    C --> D[BGE Embeddings]
    D --> E[Qdrant Vector Index]
    C --> F[BM25 Index]

    Q[User Question] --> R[Optional Query Rewriting and Filters]
    R --> G[Dense Retrieval]
    R --> H[Sparse Retrieval]
    E --> G
    F --> H
    G --> I[Reciprocal Rank Fusion]
    H --> I
    I --> J[Optional Cross-encoder Reranking]
    J --> K[Top-5 Context Chunks]
    K --> L{Confidence Gate}
    L -->|Insufficient| N[Not Found]
    L -->|Sufficient| M[Gemini LLM]
    M --> O{Citation Verification}
    O -->|No valid citation| N
    O -->|Valid citation| P[Answer with Sources]
    P --> S[FastAPI / Web UI]
    N --> S
```

## Features

- **Citation verification:** Checks generated supporting quotations against the retrieved source passages.
- **Confidence-based refusals:** Rejects answers when retrieval confidence is insufficient or no supporting citation passes verification.
- **Section-aware chunking:** Preserves regulatory headings, clauses, and document metadata.
- **Hybrid retrieval:** Combines semantic vector search and BM25 using Reciprocal Rank Fusion.
- **Optional retrieval enhancements:** Cross-encoder reranking, LLM-based query rewriting, and metadata filtering.
- **Evaluation framework:** Measures the incremental contribution of retrieval components through ablation experiments.
- **Observability:** Logs latency, token consumption, and estimated inference cost in SQLite.
- **Web interface:** Provides regulator filters, expandable sources, citation verification indicators, and response timing.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Document parsing | PyMuPDF |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Vector database | Qdrant |
| Sparse retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion (RRF) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Answer generation | Google Gemini |
| LLM judge | Google Gemini |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Query tracking | SQLite |
| Evaluation | Custom Python evaluation framework |
| Containerization | Docker |

The core retrieval and generation pipeline is implemented without LangChain, allowing individual components to be independently configured, inspected, and evaluated.

## Document Corpus

Approximately 30 publicly available documents sourced from the official [RBI](https://www.rbi.org.in/) and [SEBI](https://www.sebi.gov.in/) websites.

| Regulator | Coverage |
|---|---|
| RBI | KYC, banking, NBFCs, digital payments, fraud risk management, cybersecurity, lending, credit cards and compliance |
| SEBI | LODR, mutual funds, stock brokers, depositories, ICDR, portfolio managers, investment advisers and AIFs |

| Chunking strategy | Indexed chunks |
|---|---:|
| Fixed-size chunking | 2,906 |
| Section-aware chunking | 4,032 |
| **Total** | **6,938** |

Document metadata and versions are maintained in `data/manifest.csv`.

## Getting Started

### 1. Installation

```powershell
git clone https://github.com/YOUR_USERNAME/rbi-sebi-rag.git
cd rbi-sebi-rag

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Environment Configuration

```powershell
Copy-Item .env.example .env
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_api_key
EMBED_MODEL=BAAI/bge-small-en-v1.5
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

Model selection and retrieval parameters are configurable.

### 3. Build the Index

Download the documents listed in `data/manifest.csv` into `data/pdfs/`, ensuring the filenames match the manifest.

```powershell
python -m rag.ingest
```

This performs PDF parsing, chunking, embedding generation, and vector indexing.

### 4. Run the Application

```powershell
python -m uvicorn api:app --port 8000
```

Open **http://127.0.0.1:8000**.

| Endpoint | Description |
|---|---|
| `/` | Web application |
| `/ask` | Question-answering API (POST) |
| `/docs` | Interactive API documentation |
| `/stats` | Query and performance statistics |
| `/health` | Health check |

A GPU is optional. Stop the API server before running evaluation scripts because embedded Qdrant allows only one accessing process at a time.

## Evaluation Methodology

The benchmark contains 81 questions with reference answers and source annotations, including deliberately unanswerable questions to evaluate refusal behaviour.

Gold retrieval labels use **document IDs and page ranges rather than chunk IDs**, allowing fair comparisons between chunking strategies.

### Metrics

| Metric | Purpose |
|---|---|
| Recall@5 | Relevant source retrieval within the top five results |
| MRR | Ranking quality of the first relevant result |
| Faithfulness | Whether generated claims are supported by retrieved context |
| Correctness | Agreement with the reference answer |
| Refusal accuracy | Correct rejection of unanswerable questions |
| False refusal rate | Incorrect rejection of answerable questions |
| p50 / p95 latency | Median and tail response latency |
| Cost per query | Estimated API inference cost |

Answer quality is evaluated using an LLM judge, with support for manual agreement validation.

### Reproduce the Experiments

```powershell
# Validate benchmark
python scripts/validate_questions.py

# Retrieval-only evaluation without LLM calls
python eval/run_eval.py --no-gen --configs 0,1,2,3

# End-to-end evaluation of hybrid retrieval
python eval/run_eval.py --configs 2

# Complete ablation study
python eval/run_eval.py

# Human vs. LLM judge agreement
python eval/judge_check.py
```

Evaluation outputs include aggregate metrics, per-question results, calibrated thresholds, and samples for human annotation.

Configurations involving query rewriting require LLM calls even in retrieval-only mode.

## Project Structure

```text
rbi-sebi-rag/
├── api.py                   # FastAPI backend
├── app.py                   # Optional Streamlit interface
├── static/
│   └── index.html           # Web interface
├── rag/
│   ├── config.py            # Models and experiment configurations
│   ├── ingest.py            # Parsing, chunking and indexing
│   ├── retrieve.py          # Retrieval, fusion and reranking
│   ├── generate.py          # LLM generation and citation verification
│   ├── pipeline.py          # RAG orchestration and refusal gate
│   └── tracking.py          # Latency, token and cost tracking
├── eval/
│   ├── questions.jsonl      # Evaluation benchmark
│   ├── run_eval.py          # Ablation and evaluation runner
│   └── judge_check.py       # Human-judge agreement
├── scripts/                 # Data preparation and validation
├── data/
│   └── manifest.csv         # Document metadata
├── results/                 # Evaluation outputs
├── requirements.txt
├── Dockerfile
└── README.md
```

## Engineering Decisions

**Hybrid retrieval over dense-only search.** Regulatory documents contain precise terminology, abbreviations, and numerical requirements. Combining semantic and lexical retrieval improved benchmark coverage substantially.

**Optional reranking.** The tested cross-encoder introduced additional latency without improving retrieval quality. Hybrid retrieval is therefore the preferred configuration based on the completed experiments.

**Citation verification over model trust.** Supporting quotations are checked programmatically rather than accepting generated citations at face value.

**Configuration-specific confidence thresholds.** Dense similarity and cross-encoder scores have different distributions, requiring separate refusal thresholds.

**Explicit pipeline implementation.** Retrieval, generation, verification, and evaluation are independently implemented to simplify debugging, experimentation, and component replacement.

## Limitations and Future Improvements

- Refusal thresholds are calibrated on the evaluation dataset itself. A held-out test set is needed for reliable generalization estimates.
- Exact quote verification confirms that a quotation exists, but does not guarantee that it logically supports every generated claim.
- Heuristic heading detection and flattened PDF tables can lose document structure. Scanned PDFs are not supported.
- The benchmark and indexed corpus cover a limited subset of financial regulations.
- Generation and automated judging depend on external API availability and rate limits.

Planned improvements include held-out evaluation, human validation of the LLM judge, LangSmith integration, table-aware parsing, claim-level citation verification, and hosted deployment.

## Disclaimer

This is an educational and portfolio project, not a legal, financial, or compliance advisory service. Answers are limited to the indexed document versions and may be incomplete or outdated. Always verify information against the latest official regulatory documents.

## Author

**Jayant Jagtap**  
Indian Institute of Technology Hyderabad
