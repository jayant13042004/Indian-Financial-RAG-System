import json, sys

cs = [json.loads(l) for l in open("data/chunks_section.jsonl", encoding="utf-8")]
key = sys.argv[1].lower() if len(sys.argv) > 1 else ""
docs = sorted({c["doc_id"] for c in cs if key in c["doc_id"].lower()})
doc = docs[0]
print("DOC:", doc, f"({len(docs)} matched)")
secs = [c["section"] for c in cs if c["doc_id"] == doc and c["section"]]
print(f"{len(secs)} chunks with headings out of {sum(c['doc_id'] == doc for c in cs)}")
for h in sorted(set(secs))[:40]:
    print(" -", h)