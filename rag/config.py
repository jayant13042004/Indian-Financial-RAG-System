import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
MANIFEST = DATA / "manifest.csv"          # file,regulator,title,date(YYYY-MM-DD)
QDRANT_PATH = DATA / "qdrant"
THRESHOLDS = DATA / "thresholds.json"
RESULTS = ROOT / "results"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
#RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LLM_MODEL = os.getenv("LLM_MODEL1", "gemini-3.5-flash")
#LLM_MODEL3 = os.getenv("LLM_MODEL3", "openai/gpt-oss-120b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")
PRICE_IN = float(os.getenv("PRICE_INPUT_MODEL1_PER_MTOK", "0.30"))
PRICE_OUT = float(os.getenv("PRICE_OUTPUT_MODEL1_PER_MTOK", "2.50"))

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge convention
CTX_K = 5          # chunks passed to the LLM
POOL = 30          # candidates fetched before fusion / rerank
RERANK_POOL = 30   # how many candidates the reranker scores
RERANK_MAXLEN = 512


@dataclass(frozen=True)
class Config:
    name: str
    chunking: str = "fixed"     # fixed | section
    hybrid: bool = False
    rerank: bool = False
    rewrite: bool = False
    filters: bool = False


# Cumulative ladder: each row adds exactly one thing to the row above.
CONFIGS = [
    Config("0 baseline (fixed + dense)"),
    Config("1 + section chunking", chunking="section"),
    Config("2 + hybrid (BM25+RRF)", chunking="section", hybrid=True),
    Config("3 + reranker", chunking="section", hybrid=True, rerank=True),
    Config("4 + query rewrite", chunking="section", hybrid=True, rerank=True, rewrite=True),
    Config("5 + metadata filters", chunking="section", hybrid=True, rerank=True, rewrite=True, filters=True),
]
FINAL = CONFIGS[-1]