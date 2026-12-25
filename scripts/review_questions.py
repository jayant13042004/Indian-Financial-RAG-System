"""Review drafted questions one by one and build eval/questions.jsonl.

  python scripts/review_questions.py                 # review drafts (resumable)
  python scripts/review_questions.py --unanswerable  # add questions the documents do NOT answer
"""
import json, re, sys, textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRAFT = ROOT / "eval" / "questions_draft.jsonl"
OUT = ROOT / "eval" / "questions.jsonl"
REJ = ROOT / "eval" / "rejected_ids.txt"
CHUNKS = ROOT / "data" / "chunks_section.jsonl"

chunks = [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]


def read_lines(p):
    return [l for l in open(p, encoding="utf-8").read().splitlines() if l.strip()] if p.exists() else []


def kept():
    return [json.loads(l) for l in read_lines(OUT)]


def save(q):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")


def ask(prompt, default=""):
    v = input(f"{prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return v or default


def passage_for(g):
    pages = set(g["pages"])
    exact = [c for c in chunks if c["doc_id"] == g["doc"] and c["page_start"] == g["pages"][0] and c["page_end"] == g["pages"][-1]]
    if exact:
        return exact[0]
    near = [c for c in chunks if c["doc_id"] == g["doc"] and not pages.isdisjoint(range(c["page_start"], c["page_end"] + 1))]
    return near[0] if near else None


def parse_pages(s):
    m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", s)
    if not m:
        return None
    a = int(m.group(1)); b = int(m.group(2) or a)
    return list(range(a, b + 1)) if b >= a else None


def review():
    done = {q["id"] for q in kept()} | set(read_lines(REJ))
    todo = [json.loads(l) for l in read_lines(DRAFT) if json.loads(l)["id"] not in done]
    print(f"{len(todo)} drafts left to review. {len(kept())} questions kept so far.\n")
    for i, q in enumerate(todo, 1):
        g = q["gold"][0]
        c = passage_for(g)
        print("=" * 90)
        print(f"[{i}/{len(todo)}]  id {q['id']}")
        print(f"DOC:   {g['doc']}")
        print(f"PAGES: {g['pages'][0]}-{g['pages'][-1]}")
        print(f"\nQUESTION: {q['question']}")
        print(f"ANSWER:   {q['gold_answer']}")
        print("\n--- SOURCE PASSAGE " + "-" * 70)
        print(textwrap.fill(c["text"], 100) if c else "(passage not found)")
        print("-" * 90)
        while True:
            a = input("[k] keep   [e] edit question/answer   [p] edit pages   [d] drop   [s] stop for now > ").strip().lower()
            if a == "k":
                save(q); break
            if a == "d":
                open(REJ, "a").write(q["id"] + "\n"); break
            if a == "e":
                q["question"] = ask("Question", q["question"])
                q["gold_answer"] = ask("Gold answer", q["gold_answer"])
            elif a == "p":
                p = parse_pages(ask("Pages, e.g. 41 or 41-42", f"{g['pages'][0]}-{g['pages'][-1]}"))
                if p:
                    g["pages"] = p
                else:
                    print("Could not read that.")
            elif a == "s":
                print("Stopped. Run the same command again to continue."); return
    print("\nAll drafts reviewed.")


def unanswerable():
    from rank_bm25 import BM25Okapi
    tok = lambda s: re.findall(r"\w+", s.lower())
    bm = BM25Okapi([tok(c["text"]) for c in chunks])
    n = sum(1 for q in kept() if not q["answerable"])
    print("Type a question the documents should NOT answer. Blank line to finish.\n")
    while True:
        q = input("Question: ").strip()
        if not q:
            break
        scores = bm.get_scores(tok(q))
        top = sorted(range(len(chunks)), key=lambda i: -scores[i])[:3]
        print("\nClosest passages (read them: do they answer your question?)")
        for i in top:
            c = chunks[i]
            print(f"  - {c['doc_id'][:50]} pp {c['page_start']}-{c['page_end']}: {c['text'][:260]}...")
        if input("\nTruly unanswerable from these documents? [y/n] > ").strip().lower() == "y":
            n += 1
            save({"id": f"u{n:03d}", "question": q, "answerable": False, "gold_answer": "", "gold": []})
            print(f"Saved as u{n:03d}\n")
        else:
            print("Skipped.\n")


if __name__ == "__main__":
    unanswerable() if "--unanswerable" in sys.argv else review()
    ks = kept()
    print(f"\nTotals: {sum(q['answerable'] for q in ks)} answerable, {sum(not q['answerable'] for q in ks)} unanswerable.")