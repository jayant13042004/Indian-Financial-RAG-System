from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel

from pathlib import Path
from fastapi.responses import FileResponse


from rag import tracking
from rag.pipeline import RAG

app = FastAPI(title="Indian Financial Regulations RAG")
rag = RAG()
rag.ret.reranker   # warm-up

class Ask(BaseModel):
    question: str
    regulator: Optional[str] = None   # "RBI" | "SEBI"
    date_from: Optional[int] = None   # year


@app.post("/ask")
def ask(body: Ask):
    f = {k: v for k, v in {"regulator": body.regulator, "date_from": body.date_from}.items() if v} or None
    return rag.ask(body.question, filters=f)


@app.get("/stats")
def stats():
    return tracking.stats()


@app.get("/health")
def health():
    return {"ok": True}

@app.get("/")
def root():
    return FileResponse(Path(__file__).parent / "static" / "index.html")