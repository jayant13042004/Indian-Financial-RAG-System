"""Parse PDFs -> two chunk sets (fixed, section) -> embed -> Qdrant.  Run: python -m rag.ingest"""
import csv, json, re
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

from .config import DATA, EMBED_MODEL, MANIFEST, PDF_DIR, QDRANT_PATH

FIXED_WORDS, FIXED_OVERLAP = 350, 50      # ~500 tokens
SECTION_MAX_WORDS = 400
MIN_SECTION_WORDS = 60
CHAPTER_RE = re.compile(r"^(chapter|part|annex|annexure|appendix)\b", re.I)


def read_lines(pdf_path: Path):
    """Return [(page, text, size, bold)] with repeated headers/footers removed."""
    doc = fitz.open(pdf_path)
    lines = []
    for pno, page in enumerate(doc, start=1):
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                spans = [s for s in l["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join(s["text"].strip() for s in spans)
                size = max(s["size"] for s in spans)
                bold = all(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans)
                edge = l["bbox"][1] < 0.08 * page.rect.height or l["bbox"][3] > 0.92 * page.rect.height
                lines.append((pno, re.sub(r"\s+", " ", text), round(size, 1), bold, edge))
    n_pages = len(doc)
    if n_pages >= 5:  # drop running headers/footers (margin lines repeated on many pages)
        cnt = Counter(t for _, t in set((x[0], re.sub(r"\d+", "#", x[1])) for x in lines if x[4]))
        lines = [x for x in lines if not (x[4] and cnt[re.sub(r"\d+", "#", x[1])] >= 0.4 * n_pages)]
    return [x[:4] for x in lines]


def is_heading(text, size, bold, body_size):
    if len(text) > 100 or len(text) < 3 or re.fullmatch(r"[\d\W]+", text):
        return False
    if CHAPTER_RE.match(text):
        return True
    return (bold or size >= body_size * 1.15) and not text.endswith((",", ";"))


def split_words(wp, max_words, overlap):
    """wp: [(word, page)] -> [(text, page_start, page_end)]"""
    out, i = [], 0
    while i < len(wp):
        seg = wp[i:i + max_words]
        out.append((" ".join(w for w, _ in seg), seg[0][1], seg[-1][1]))
        if i + max_words >= len(wp):
            break
        i += max_words - overlap
    return out


def chunk_doc(lines, meta):
    base = {"doc_id": meta["doc_id"], "regulator": meta["regulator"], "title": meta["title"],
            "date": meta["date"], "year": int(meta["date"][:4]) if meta["date"][:4].isdigit() else 0}
    fixed, section = [], []
    # fixed-size over the whole document
    wp = [(w, p) for p, t, *_ in lines for w in t.split()]
    for text, p0, p1 in split_words(wp, FIXED_WORDS, FIXED_OVERLAP):
        fixed.append({**base, "section": None, "page_start": p0, "page_end": p1, "text": text})
    # structure-aware
    body_size = Counter(s for _, _, s, _ in lines).most_common(1)[0][0] if lines else 10
    heading, cur = "", []  # cur: [(word, page)]

    def flush():
        for text, p0, p1 in split_words(cur, SECTION_MAX_WORDS, 0):
            section.append({**base, "section": heading or None, "page_start": p0, "page_end": p1, "text": text})

    for p, t, size, bold in lines:
        if is_heading(t, size, bold, body_size):
            if len(cur) < MIN_SECTION_WORDS:      # tiny section: merge heading into the next one
                heading = f"{heading} > {t}" if heading else t
            else:
                flush(); heading, cur = t, []
        else:
            cur.extend((w, p) for w in t.split())
    if cur:
        flush()
    return fixed, section


def main():
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from sentence_transformers import SentenceTransformer

    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    sets = {"fixed": [], "section": []}
    for r in rows:
        meta = {**r, "doc_id": Path(r["file"]).stem}
        path = PDF_DIR / r["file"]
        if not path.exists():
            print("missing:", path); continue
        f, s = chunk_doc(read_lines(path), meta)
        sets["fixed"] += f; sets["section"] += s
        print(f"{r['file']}: {len(f)} fixed, {len(s)} section chunks")

    model = SentenceTransformer(EMBED_MODEL)
    qd = QdrantClient(path=str(QDRANT_PATH))
    for name, chunks in sets.items():
        for i, c in enumerate(chunks):
            c["id"] = i
        with open(DATA / f"chunks_{name}.jsonl", "w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        texts = [(f"{c['section']}\n{c['text']}" if c["section"] else c["text"]) for c in chunks]
        vecs = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
        qd.recreate_collection(name, vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
        pts = [PointStruct(id=c["id"], vector=v.tolist(),
                           payload={k: c[k] for k in ("regulator", "year", "doc_id")}) for c, v in zip(chunks, vecs)]
        for i in range(0, len(pts), 256):
            qd.upsert(name, pts[i:i + 256])
        print(f"indexed {len(chunks)} chunks -> '{name}'")


if __name__ == "__main__":
    main()