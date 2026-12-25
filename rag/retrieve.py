import json, math, os, re, time

import numpy as np

from .config import DATA, EMBED_MODEL, POOL, QDRANT_PATH, QUERY_PREFIX, RERANK_MAXLEN, RERANK_MODEL, RERANK_POOL, Config


def rrf(rank_lists, k=60):
    """Reciprocal rank fusion over lists of ids. Returns ids sorted by fused score."""
    score = {}
    for lst in rank_lists:
        for r, i in enumerate(lst):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=score.get, reverse=True)


def tok(s):
    return re.findall(r"\w+", s.lower())


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


class Retriever:
    def __init__(self):
        from qdrant_client import QdrantClient
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.embedder = SentenceTransformer(EMBED_MODEL)
        url = os.getenv("QDRANT_URL")
        self.qd = QdrantClient(url=url) if url else QdrantClient(path=str(QDRANT_PATH))
        self.chunks, self.bm25 = {}, {}
        for name in ("fixed", "section"):
            p = DATA / f"chunks_{name}.jsonl"
            if not p.exists():
                continue
            cs = [json.loads(l) for l in open(p, encoding="utf-8")]
            self.chunks[name] = cs
            self.bm25[name] = BM25Okapi([tok((c["section"] or "") + " " + c["text"]) for c in cs])
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAXLEN)
        return self._reranker

    def _qfilter(self, f):
        if not f:
            return None
        from qdrant_client.models import FieldCondition, Filter, MatchValue, Range
        must = []
        if f.get("regulator"):
            must.append(FieldCondition(key="regulator", match=MatchValue(value=f["regulator"].upper())))
        if f.get("date_from"):
            must.append(FieldCondition(key="year", range=Range(gte=int(f["date_from"]))))
        return Filter(must=must) if must else None

    def dense(self, query, name, f, n):
        v = self.embedder.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
        res = self.qd.query_points(name, query=v, limit=n, query_filter=self._qfilter(f)).points
        return [(p.id, p.score) for p in res]

    def sparse(self, query, name, f, n):
        scores = self.bm25[name].get_scores(tok(query))
        cs = self.chunks[name]
        order = np.argsort(-scores)
        out = []
        for i in order:
            c = cs[i]
            if f and f.get("regulator") and c["regulator"] != f["regulator"].upper():
                continue
            if f and f.get("date_from") and c["year"] < int(f["date_from"]):
                continue
            out.append((int(i), float(scores[i])))
            if len(out) == n:
                break
        return out

    def search(self, query, cfg: Config, f=None, top=10):
        """Returns {'hits': [chunk+score], 'confidence': float, 'ms': float}"""
        t0 = time.time()
        name = cfg.chunking
        pool = POOL if (cfg.hybrid or cfg.rerank) else top
        d = self.dense(query, name, f, pool)
        dense_scores = dict(d)
        ids = [i for i, _ in d]
        if cfg.hybrid:
            s = self.sparse(query, name, f, pool)
            ids = rrf([[i for i, _ in d], [i for i, _ in s]])[:pool]
        confidence = max(dense_scores.values()) if dense_scores else 0.0   # top cosine
        if cfg.rerank and ids:
            ids = ids[:RERANK_POOL]
            cs = [self.chunks[name][i] for i in ids]
            pairs = [(query, (c["section"] + "\n" if c["section"] else "") + c["text"]) for c in cs]
            sc = [sigmoid(float(x)) for x in self.reranker.predict(pairs, batch_size=16)]
            order = np.argsort(sc)[::-1]
            ids = [ids[j] for j in order]
            scores = [sc[j] for j in order]
            confidence = scores[0]
        else:
            scores = [dense_scores.get(i, 0.0) for i in ids]
        hits = [{**self.chunks[name][i], "score": float(s)} for i, s in list(zip(ids, scores))[:top]]
        return {"hits": hits, "confidence": float(confidence), "ms": (time.time() - t0) * 1000}