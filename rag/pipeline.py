import json, re, time

from . import generate as G
from . import tracking
from .config import CTX_K, FINAL, THRESHOLDS, Config
from .retrieve import Retriever


def auto_filters(q):
    """Cheap rule-based metadata filters from the question text."""
    ql, f = q.lower(), {}
    rbi = bool(re.search(r"\brbi\b|reserve bank", ql))
    sebi = bool(re.search(r"\bsebi\b|securities and exchange board", ql))
    if rbi != sebi:
        f["regulator"] = "RBI" if rbi else "SEBI"
    m = re.search(r"(?:since|after|from)\s+(20\d\d)", ql)
    if m:
        f["date_from"] = int(m.group(1))
    return f or None


class RAG:
    def __init__(self):
        self.ret = Retriever()
        self.thr = json.load(open(THRESHOLDS)) if THRESHOLDS.exists() else {}

    def retrieve(self, q, cfg: Config, filters=None):
        i = o = 0
        t0 = time.time()
        rq = q
        if cfg.rewrite:
            rq, i, o = G.rewrite(q)
        f = filters or (auto_filters(q) if cfg.filters else None)
        r = self.ret.search(rq, cfg, f)
        r.update(rewritten=rq, filters=f, in_tok=i, out_tok=o, ms=(time.time() - t0) * 1000)
        return r

    def generate(self, q, r, cfg: Config):
        """Gate on retrieval confidence, then answer from top CTX_K chunks."""
        thr = self.thr.get(cfg.name, 0.0)
        if not r["hits"] or r["confidence"] < thr:
            return {"answer": "NOT_FOUND", "found": False, "citations": []}, 0, 0, 0.0
        t0 = time.time()
        out, i, o = G.answer(q, r["hits"][:CTX_K])
        return out, i, o, (time.time() - t0) * 1000

    def ask(self, q, cfg: Config = FINAL, filters=None, log=True):
        r = self.retrieve(q, cfg, filters)
        out, i, o, g_ms = self.generate(q, r, cfg)
        ti, to = r["in_tok"] + i, r["out_tok"] + o
        cost = G.cost(ti, to)
        if log:
            tracking.log(q, cfg.name, r["ms"], g_ms, ti, to, cost, out["found"])
        return {**out, "confidence": r["confidence"], "filters": r["filters"], "rewritten_query": r["rewritten"],
                "metrics": {"retrieve_ms": round(r["ms"]), "generate_ms": round(g_ms),
                            "input_tokens": ti, "output_tokens": to, "cost_usd": round(cost, 6)}}