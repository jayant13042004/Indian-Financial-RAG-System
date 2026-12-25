# Citation-Verified RAG for Indian Financial Regulations

Ask questions about **RBI Master Directions** and **SEBI Master Circulars** and get an answer with a **verbatim quote, document, section and page** for every claim. Each quote is checked in code against the source passage. If the documents don't answer the question, the system says **"not found"** instead of guessing.

The core of this project is an **evaluation**: a hand-built question set with known source passages, and a table showing how each retrieval improvement changed quality, latency and cost.

![Demo](docs/demo.png)  <!-- add a screenshot or GIF of the UI here -->

## Results

> Fill this table from `results/results.md` after running the evaluation. Report every row, including steps that did not help.

| Config | Recall@5 | MRR | Faithfulness | Correctness | Refusal acc. | False refusal | p50 latency | $/query |
|---|---|---|---|---|---|---|---|---|
| 0 baseline (fixed chunks + dense) | XX% | X.XX | XX% | XX% | XX% | XX% | X s | $X |
| 1 + section-aware chunking | | | | | | | | |
| 2 + hybrid search (BM25 + RRF) | | | | | | | | |
| 3 + cross-encoder reranker | | | | | | | | |
| 4 + query rewriting | | | | | | | | |
| 5 + metadata filters | | | | | | | | |

- Evaluation set: **N** questions (**N** answerable, **N** unanswerable), written and verified by hand against the PDFs.
- The LLM judge was checked against 20 hand-labelled samples: **XX%** agreement.
- Latency was measured on a CPU-only Windows laptop. The reranker dominates search time; a GPU or a hosted reranker would remove most of it.

**Key findings** (replace with your own):
1. _What helped most, and by how much._
2. _What did not help, and a likely reason._
3. _The quality vs. latency trade-off you chose._

## Example

**Question:** How often must KYC be updated for medium-risk and low-risk customers?

**Answer:** For medium-risk customers, once in every eight years, and for low-risk customers, once in every 10 years from the date of opening of the account or the last KYC updation.

**Source:** Know Your Customer Directions, 2025, section *E. On-going Due Diligence*, pages 41-42 (quote verified against the source chunk).

Questions the documents do not answer (for example, a specific penalty amount that is not stated) return **"not found"**.

## Features

- **Verified citations:** the model must return exact quotes; code checks each quote is a substring of the cited chunk. If no quote verifies, the answer is discarded.
- **Refusals:** low retrieval confidence, an unverifiable answer, or the model's own "not found" all lead to a refusal.
- **Hybrid retrieval:** dense vectors (Qdrant) and BM25 keyword search, merged with reciprocal rank fusion.
- **Reranking:** a cross-encoder re-scores the candidates.
- **Query rewriting** and **metadata filters** (regulator, document year), both measured separately in the evaluation.
- **Tracking:** latency, token counts and cost are logged per query (SQLite) and exposed at `/stats`.
- **Web UI** with a regulator filter, expandable sources, verified badges and timing.

## How it works

```
PDFs -> PyMuPDF parse (headers/footers removed)
     -> two chunk sets: fixed-size (~350 words) | section-aware (split at headings)
     -> bge-small embeddings -> Qdrant        + BM25 index (in memory)

Question -> [rewrite] -> [filters] -> dense + BM25 -> RRF -> [rerank] -> top 5
         -> confidence gate -> LLM returns JSON {answer, quotes}
         -> each quote verified against its chunk -> answer or "not found"
         -> FastAPI /ask -> web UI; every call logged
```

## Tech stack

Python, PyMuPDF, sentence-transformers (`BAAI/bge-small-en-v1.5` embeddings, `BAAI/bge-reranker-base` reranker), Qdrant (embedded mode), rank-bm25, Google Gemini API (answering and judging), FastAPI, plain HTML/JS front end, optional Streamlit UI, Docker.

## Corpus

About 30 public documents downloaded from rbi.org.in and sebi.gov.in:

- **RBI (about 22):** Commercial Banks directions (KYC, responsible business conduct, credit and debit cards, interest rates, credit information reporting, fraud risk management, outsourcing, cybersecurity, digital payment security, compliance, internal ombudsman), NBFC directions (scale-based regulation, P2P lending, account aggregator, microfinance), payments (payment aggregators, prepaid instruments, authentication, cyber resilience for payment operators), priority sector lending, repo, credit derivatives.
- **SEBI (about 8):** master circulars for LODR, mutual funds, stock brokers, depositories, ICDR, portfolio managers, investment advisers and alternative investment funds.

Documents are listed with their versions and dates in `data/manifest.csv`. The PDFs themselves are not committed; see Setup.

## Setup (Windows PowerShell)

```powershell
git clone https://github.com/YOUR_USERNAME/indian-fin-reg-rag.git
cd indian-fin-reg-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then add your GEMINI_API_KEY
```

1. Download the PDFs listed in `data/manifest.csv` from the RBI and SEBI websites into `data/pdfs/` (file names must match the manifest exactly).
2. Build the index (one time; embedding about 7,000 chunks takes a while on CPU):
   ```powershell
   python -m rag.ingest
   ```
3. Start the app:
   ```powershell
   $env:GEMINI_API_KEY="your_key"
   python -m uvicorn api:app --port 8000
   ```
4. Open **http://127.0.0.1:8000**. API docs are at `/docs`, usage statistics at `/stats`.

Only one process can open the local Qdrant index at a time. Stop the API before running the evaluation or any other script that uses the index.

## Evaluation

The evaluation is the point of the project.

**Question set (`eval/questions.jsonl`):** each answerable question has a gold answer and the gold source document and pages, checked by hand. About 10 questions are deliberately unanswerable to test refusals. Gold labels are document + page ranges, so fixed-size and section-aware chunking are compared fairly.

**Metrics**
- **Recall@5 and MRR:** is a chunk from the gold pages retrieved, and how high does it rank?
- **Faithfulness:** does every claim in the answer stay within the retrieved text? (LLM judge)
- **Correctness:** does the answer match the gold answer? (LLM judge)
- **Refusal accuracy and false-refusal rate:** does it decline unanswerable questions without declining answerable ones?
- **Latency and cost** per query.

**Run it**
```powershell
python scripts\validate_questions.py     # check question file format and page numbers
python eval\run_eval.py --no-gen         # retrieval metrics only (fast, no LLM calls)
python eval\run_eval.py                  # full ladder, writes results/results.md
python eval\judge_check.py               # after hand-labelling results/judge_sample.csv
```

The configurations are cumulative, so each row differs from the row above by exactly one change, which isolates that change's effect.

## Project structure

```
api.py                 FastAPI app: /ask, /stats, /health, serves the UI at /
static/index.html      Web UI
app.py                 Optional Streamlit UI
rag/
  config.py            Models, paths, and the experiment ladder
  ingest.py            Parse PDFs, chunk (fixed + section-aware), embed, index
  retrieve.py          Dense, BM25, RRF, reranker, metadata filters
  generate.py          Gemini calls, query rewrite, answer + quote verification
  pipeline.py          Ties retrieval and generation together, refusal gate, logging
  tracking.py          SQLite query log and stats
eval/                  Question drafting, evaluation runner, judge check
scripts/               Download helper, question validator, heading inspector
data/manifest.csv      Document list: file, regulator, title, date
results/               Evaluation outputs
```

## Design decisions

- **No LangChain.** Chunking, fusion, reranking and citation checking are small, explicit functions, so each component can be swapped and measured on its own.
- **Quote verification over trust.** A model can write a convincing citation that is not in the source. Checking each quote as a substring of the retrieved chunk makes citation errors detectable.
- **Gold labels by page, not chunk.** This keeps the comparison between chunking strategies fair.
- **Refusal gate on retrieval confidence**, calibrated on the evaluation set (see limitations).

## Limitations

- **Refusal threshold is calibrated on the same questions it is evaluated on**, and there are only about 10 unanswerable questions, so refusal numbers are optimistic. A held-out split would fix this.
- **Heading detection is heuristic** (font size, bold, regex). Some table header cells are mistaken for headings, which produces noisy section labels in a few documents.
- **Tables are flattened to plain text**, so table-heavy answers can lose structure.
- **No OCR.** Scanned PDFs are not supported.
- **CPU latency.** Search takes tens of seconds per query on a laptop CPU because of the reranker.
- **LLM judge bias.** The judge may favour answers from its own model family; it was validated on only 20 hand-labelled samples.
- **Rule-based filters** can exclude the right document when a question names one regulator but the answer is in the other's document.
- **Coverage.** Only the documents in the manifest are indexed, and regulations change; re-ingest when documents are updated.

## Roadmap

- Held-out test split for refusal calibration
- Better heading detection and table-aware parsing
- Faster reranking (GPU, smaller model, or hosted reranker)
- Docker deployment with a hosted demo

## Disclaimer

This is a portfolio project. It returns information from the indexed documents only and is not legal or compliance advice. Always check the source document before acting on an answer.