"""Run the ablation ladder.   python eval/run_eval.py [--no-gen] [--configs 0,3,5] [--limit N]
Writes results/results.md, results/details_*.jsonl, results/judge_sample.csv"""
import argparse, csv, json, random, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import generate as G
from rag.config import CONFIGS, CTX_K, JUDGE_MODEL, RESULTS, THRESHOLDS
from rag.pipeline import RAG

JUDGE_SYS = """You grade a RAG system. Given the question, the reference answer, the context passages the system saw, and the system's answer, return JSON only:
{"faithful": 0 or 1, "correct": 0, 0.5 or 1, "reason": "short"}
faithful = 1 only if EVERY claim in the system answer is supported by the context passages.
correct = 1 if the answer matches the reference answer in substance, 0.5 if partially, 0 if wrong or missing."""


def is_hit(chunk, gold):
    return any(chunk["doc_id"] == g["doc"] and
               not set(range(chunk["page_start"], chunk["page_end"] + 1)).isdisjoint(g["pages"]) for g in gold)


def first_hit_rank(hits, gold):
    for r, h in enumerate(hits, 1):
        if is_hit(h, gold):
            return r
    return None


def calibrate(rows):
    """Pick the confidence threshold maximising balanced accuracy (answerable pass / unanswerable block)."""
    ans = [r["conf"] for r in rows if r["q"]["answerable"]]
    una = [r["conf"] for r in rows if not r["q"]["answerable"]]
    if not ans or not una:
        return 0.0
    best, best_t = -1, 0.0
    for t in sorted(set(ans + una)):
        bal = (sum(c >= t for c in ans) / len(ans) + sum(c < t for c in una) / len(una)) / 2
        if bal > best:
            best, best_t = bal, t
    return best_t


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gen", action="store_true")
    ap.add_argument("--configs", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(Path(__file__).parent / "questions.jsonl", encoding="utf-8")]
    if a.limit:
        qs = qs[:a.limit]
    cfgs = [CONFIGS[int(i)] for i in a.configs.split(",")] if a.configs else CONFIGS
    rag = RAG()
    RESULTS.mkdir(exist_ok=True)
    table, thresholds, final_rows = [], {}, None

    for cfg in cfgs:
        print("==", cfg.name)
        rows = []
        for q in qs:
            r = rag.retrieve(q["question"], cfg)
            rows.append({"q": q, "r": r, "conf": r["confidence"], "ret_ms": r["ms"]})
        ans_rows = [x for x in rows if x["q"]["answerable"]]
        ranks = [first_hit_rank(x["r"]["hits"], x["q"]["gold"]) for x in ans_rows]
        recall5 = sum(1 for k in ranks if k and k <= 5) / len(ans_rows)
        mrr = sum(1 / k for k in ranks if k) / len(ans_rows)
        thr = calibrate(rows)
        thresholds[cfg.name] = thr
        rag.thr[cfg.name] = thr
        res = {"cfg": cfg.name, "recall5": recall5, "mrr": mrr, "thr": thr}

        if not a.no_gen:
            faith, corr, lat, cost = [], [], [], []
            refused_ok = refused_bad = 0
            sample = []
            for x in rows:
                q, r = x["q"], x["r"]
                out, i, o, g_ms = rag.generate(q["question"], r, cfg)
                ti, to = r["in_tok"] + i, r["out_tok"] + o
                lat.append(x["ret_ms"] + g_ms); cost.append(G.cost(ti, to))
                x.update(out=out)
                if not out["found"]:
                    if q["answerable"]: refused_bad += 1; corr.append(0.0)
                    else: refused_ok += 1
                    continue
                if not q["answerable"]:
                    continue  # answered something unanswerable: counted as refusal failure
                ctx = G.build_context(r["hits"][:CTX_K])
                jt, *_ = G.llm(JUDGE_SYS, f"Question: {q['question']}\nReference answer: {q['gold_answer']}\n\n"
                                          f"Context:\n{ctx}\n\nSystem answer: {out['answer']}", model=JUDGE_MODEL, max_tokens=200)
                j = G.parse_json(jt)
                faith.append(float(j.get("faithful", 0))); corr.append(float(j.get("correct", 0)))
                x["judge"] = j
                sample.append(x)
            n_una = sum(not x["q"]["answerable"] for x in rows)
            res.update(faith=statistics.mean(faith) if faith else 0, correct=statistics.mean(corr) if corr else 0,
                       refusal_acc=refused_ok / n_una if n_una else float("nan"),
                       false_refusal=refused_bad / len(ans_rows),
                       p50=statistics.median(lat), p95=sorted(lat)[int(0.95 * (len(lat) - 1))], cost=statistics.mean(cost))
            if cfg is cfgs[-1]:
                final_rows = sample
        with open(RESULTS / f"details_{cfg.name.split()[0]}.jsonl", "w", encoding="utf-8") as fh:
            for x in rows:
                fh.write(json.dumps({"id": x["q"]["id"], "conf": x["conf"], "hits": [(h["doc_id"], h["page_start"], h["page_end"]) for h in x["r"]["hits"]],
                                     "out": x.get("out"), "judge": x.get("judge")}, ensure_ascii=False) + "\n")
        table.append(res)

    json.dump({**(json.load(open(THRESHOLDS)) if THRESHOLDS.exists() else {}), **thresholds}, open(THRESHOLDS, "w"), indent=1)
    hdr = "| Config | Recall@5 | MRR | Faithfulness | Correctness | Refusal acc. | False refusal | p50 ms | p95 ms | $/query |\n|---|---|---|---|---|---|---|---|---|---|\n"
    body = ""
    for t in table:
        if "faith" in t:
            body += (f"| {t['cfg']} | {pct(t['recall5'])} | {t['mrr']:.3f} | {pct(t['faith'])} | {pct(t['correct'])} | "
                     f"{pct(t['refusal_acc'])} | {pct(t['false_refusal'])} | {t['p50']:.0f} | {t['p95']:.0f} | {t['cost']:.5f} |\n")
        else:
            body += f"| {t['cfg']} | {pct(t['recall5'])} | {t['mrr']:.3f} | - | - | - | - | - | - | - |\n"
    (RESULTS / "results.md").write_text(hdr + body, encoding="utf-8")
    print("\n" + hdr + body)

    if final_rows:  # 20 random judgments from the final config, for hand-checking
        random.seed(1)
        with open(RESULTS / "judge_sample.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "question", "gold_answer", "system_answer", "judge_faithful", "judge_correct", "human_faithful", "human_correct"])
            for x in random.sample(final_rows, min(20, len(final_rows))):
                w.writerow([x["q"]["id"], x["q"]["question"], x["q"]["gold_answer"], x["out"]["answer"],
                            x["judge"].get("faithful"), x["judge"].get("correct"), "", ""])
        print("Fill human_* columns in results/judge_sample.csv, then run: python eval/judge_check.py")


if __name__ == "__main__":
    main()