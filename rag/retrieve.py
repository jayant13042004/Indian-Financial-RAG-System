
import json
import math
import os
import re
import time

import numpy as np
import torch

from .config import (
    DATA,
    EMBED_MODEL,
    POOL,
    QDRANT_PATH,
    QUERY_PREFIX,
    RERANK_MAXLEN,
    RERANK_MODEL,
    RERANK_POOL,
    RERANK_BATCH_SIZE,
    Config
)


def rrf(rank_lists, k=60):
    score = {}

    for lst in rank_lists:
        for r, i in enumerate(lst):
            score[i] = (
                score.get(i, 0.0)
                + 1.0 / (k + r + 1)
            )

    return sorted(
        score,
        key=score.get,
        reverse=True
    )


def tok(s):
    return re.findall(r"\w+", s.lower())


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))

    z = math.exp(x)
    return z / (1 + z)


class Retriever:

    def __init__(self):
        from qdrant_client import QdrantClient
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(
            f"[Retriever] Device: {self.device}",
            flush=True
        )

        print(
            f"[Retriever] Loading {EMBED_MODEL}",
            flush=True
        )

        self.embedder = SentenceTransformer(
            EMBED_MODEL,
            device=self.device
        )

        url = os.getenv("QDRANT_URL")

        self.qd = (
            QdrantClient(url=url)
            if url
            else QdrantClient(path=str(QDRANT_PATH))
        )

        self.chunks = {}
        self.bm25 = {}

        for name in ("fixed", "section"):
            p = DATA / f"chunks_{name}.jsonl"

            if not p.exists():
                continue

            with open(p, encoding="utf-8") as fh:
                cs = [json.loads(l) for l in fh]

            self.chunks[name] = cs

            self.bm25[name] = BM25Okapi([
                tok((c["section"] or "") + " " + c["text"])
                for c in cs
            ])

            print(
                f"[Retriever] Loaded {len(cs)} {name} chunks",
                flush=True
            )

        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            print(
                f"[Reranker] Loading {RERANK_MODEL} "
                f"on {self.device}",
                flush=True
            )

            self._reranker = CrossEncoder(
                RERANK_MODEL,
                max_length=RERANK_MAXLEN,
                device=self.device
            )

            print(
                f"[Reranker] Pool={RERANK_POOL}, "
                f"Max length={RERANK_MAXLEN}, "
                f"Batch size={RERANK_BATCH_SIZE}",
                flush=True
            )

        return self._reranker

    def _qfilter(self, f):
        if not f:
            return None

        from qdrant_client.models import (
            FieldCondition,
            Filter,
            MatchValue,
            Range
        )

        must = []

        if f.get("regulator"):
            must.append(
                FieldCondition(
                    key="regulator",
                    match=MatchValue(
                        value=f["regulator"].upper()
                    )
                )
            )

        if f.get("date_from"):
            must.append(
                FieldCondition(
                    key="year",
                    range=Range(
                        gte=int(f["date_from"])
                    )
                )
            )

        return Filter(must=must) if must else None

    def dense(self, query, name, f, n):
        v = self.embedder.encode(
            QUERY_PREFIX + query,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()

        res = self.qd.query_points(
            name,
            query=v,
            limit=n,
            query_filter=self._qfilter(f)
        ).points

        return [(p.id, p.score) for p in res]

    def sparse(self, query, name, f, n):
        scores = self.bm25[name].get_scores(tok(query))

        cs = self.chunks[name]
        order = np.argsort(-scores)

        out = []

        for i in order:
            c = cs[i]

            if (
                f
                and f.get("regulator")
                and c["regulator"] != f["regulator"].upper()
            ):
                continue

            if (
                f
                and f.get("date_from")
                and c["year"] < int(f["date_from"])
            ):
                continue

            out.append((int(i), float(scores[i])))

            if len(out) == n:
                break

        return out

    def search(self, query, cfg: Config, f=None, top=10):
        t0 = time.perf_counter()

        name = cfg.chunking

        pool = (
            POOL
            if cfg.hybrid or cfg.rerank
            else top
        )

        d = self.dense(query, name, f, pool)

        dense_scores = dict(d)
        ids = [i for i, _ in d]

        if cfg.hybrid:
            s = self.sparse(query, name, f, pool)

            ids = rrf([
                [i for i, _ in d],
                [i for i, _ in s]
            ])[:pool]

        confidence = (
            max(dense_scores.values())
            if dense_scores
            else 0.0
        )

        if cfg.rerank and ids:
            ids = ids[:RERANK_POOL]

            cs = [
                self.chunks[name][i]
                for i in ids
            ]

            pairs = [
                (
                    query,
                    (
                        c["section"] + "\n"
                        if c["section"]
                        else ""
                    ) + c["text"]
                )
                for c in cs
            ]

            raw_scores = self.reranker.predict(
                pairs,
                batch_size=RERANK_BATCH_SIZE,
                show_progress_bar=False,
                activation_fn=torch.nn.Identity()
            )

            sc = [
                sigmoid(float(x))
                for x in raw_scores
            ]

            order = np.argsort(sc)[::-1]

            ids = [ids[j] for j in order]
            scores = [sc[j] for j in order]

            confidence = scores[0]

        else:
            scores = [
                dense_scores.get(i, 0.0)
                for i in ids
            ]

        hits = [
            {
                **self.chunks[name][i],
                "score": float(s)
            }
            for i, s in list(zip(ids, scores))[:top]
        ]

        return {
            "hits": hits,
            "confidence": float(confidence),
            "ms": (time.perf_counter() - t0) * 1000
        }

    def close(self):
        self.qd.close()
