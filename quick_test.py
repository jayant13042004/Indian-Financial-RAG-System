from rag.pipeline import RAG

r = RAG().ask("What are the KYC requirements for high-risk customers?")
print(r["answer"])
print(r["citations"])
print(r["metrics"])