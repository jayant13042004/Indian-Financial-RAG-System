import csv, json, sys
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
qpath = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval" / "questions.jsonl"

# doc_id -> number of pages
docs = {}
for r in csv.DictReader(open(ROOT / "data" / "manifest.csv", encoding="utf-8-sig")):
    pdf = ROOT / "data" / "pdfs" / r["file"]
    docs[Path(r["file"]).stem] = len(fitz.open(pdf)) if pdf.exists() else None

qs, problems, seen = [], [], set()
for n, line in enumerate(open(qpath, encoding="utf-8"), 1):
    if not line.strip():
        continue
    try:
        qs.append(json.loads(line))
    except json.JSONDecodeError as e:
        problems.append(f"line {n}: invalid JSON ({e})")

for q in qs:
    qid = q.get("id", "?")
    if qid in seen:
        problems.append(f"{qid}: duplicate id")
    seen.add(qid)
    if not q.get("question"):
        problems.append(f"{qid}: empty question")
    if q.get("answerable"):
        if not q.get("gold_answer"):
            problems.append(f"{qid}: missing gold_answer")
        if not q.get("gold"):
            problems.append(f"{qid}: answerable but no gold")
        for g in q.get("gold", []):
            if g["doc"] not in docs:
                problems.append(f"{qid}: doc not in manifest -> {g['doc']!r}")
            elif docs[g["doc"]] and any(p < 1 or p > docs[g["doc"]] for p in g["pages"]):
                problems.append(f"{qid}: page outside 1-{docs[g['doc']]} in {g['doc']!r}")
    elif q.get("gold"):
        problems.append(f"{qid}: unanswerable but has gold")

n_una = sum(not q.get("answerable") for q in qs)
print(f"{len(qs)} questions | {len(qs) - n_una} answerable | {n_una} unanswerable")
print("All good." if not problems else f"{len(problems)} problem(s):")
for p in problems:
    print(" -", p)