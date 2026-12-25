from rag.pipeline import RAG

rag = RAG()
for q in ["What are the KYC re-verification requirements for high-risk customers?",
          "What is the penalty for late KYC updation under SEBI rules?"]:
    r = rag.ask(q)
    print("\nQ:", q)
    print("FOUND:", r["found"])
    print(r["answer"])
    for c in r["citations"]:
        print(" -", c["title"], c["pages"], "verified:", c["verified"], "|", c["quote"][:150])
    print(r["metrics"])