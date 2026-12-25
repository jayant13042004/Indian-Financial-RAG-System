import time
from dataclasses import replace
from rag.pipeline import RAG
from rag.config import FINAL, CTX_K
from rag import generate as G

q = "What are the KYC re-verification requirements for high-risk customers?"
rag = RAG()
rag.ret.reranker                       # load the model first, not counted below
cfg = replace(FINAL, rewrite=False)
rag.ret.search(q, cfg)                 # warm-up run

t = time.time(); rq, _, _ = G.rewrite(q); print(f"rewrite: {time.time()-t:.1f}s -> {rq}")
t = time.time(); rag.ret.dense(q, "section", None, 30); print(f"dense:   {time.time()-t:.1f}s")
t = time.time(); rag.ret.sparse(q, "section", None, 30); print(f"bm25:    {time.time()-t:.1f}s")
t = time.time(); res = rag.ret.search(q, cfg); print(f"full search (no rewrite): {time.time()-t:.1f}s")
res2 = rag.ret.search(rq, cfg)

for label, r in (("ORIGINAL query", res), ("REWRITTEN query", res2)):
    print(f"\n{label} top hits:")
    for h in r["hits"][:CTX_K]:
        print(f"  {h['score']:.3f} | {h['doc_id'][:40]} | pp {h['page_start']}-{h['page_end']} | {(h['section'] or '')[:45]}")

text, _, _ = G.llm(G.ANSWER_SYS, f"Context:\n{G.build_context(res2['hits'][:CTX_K])}\n\nQuestion: {q}")
print("\nRAW LLM OUTPUT:\n", text)