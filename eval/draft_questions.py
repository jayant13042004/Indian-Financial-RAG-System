"""Draft candidate questions from random chunks. Usage: python eval/draft_questions.py 90"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import DATA
from rag.generate import llm, parse_json

SYS = ('Write ONE specific question that a compliance officer might ask, answerable ONLY from this passage '
       '(no "according to this passage"), and a short correct answer. JSON: {"question": "...", "gold_answer": "..."}')

n = int(sys.argv[1]) if len(sys.argv) > 1 else 90
chunks = [json.loads(l) for l in open(DATA / "chunks_section.jsonl", encoding="utf-8")]
chunks = [c for c in chunks if len(c["text"].split()) > 120]
random.seed(7)
path = Path(__file__).parent / "questions_draft.jsonl"
done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if path.exists() else set()
out = open(path, "a", encoding="utf-8")
for k, c in enumerate(random.sample(chunks, min(n, len(chunks)))):
    qid = f"q{k:03d}"
    if qid in done:
        continue
    try:
        j = parse_json(llm(SYS, f"{c['section'] or ''}\n{c['text']}", max_tokens=300)[0])
    except Exception as e:
        print(qid, "ERROR:", str(e)[:150], flush=True)
        continue
    if not j.get("question"):
        print(qid, "no question returned", flush=True)
        continue
    out.write(json.dumps({"id": qid, "question": j["question"], "answerable": True,
                          "gold_answer": j["gold_answer"],
                          "gold": [{"doc": c["doc_id"], "pages": list(range(c["page_start"], c["page_end"] + 1))}]},
                         ensure_ascii=False) + "\n")
    out.flush()
    print(qid, "ok:", j["question"][:90], flush=True)