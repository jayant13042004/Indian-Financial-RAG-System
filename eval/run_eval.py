
import argparse
import csv
import json
import math
import random
import statistics
import sys
import time

from pathlib import Path
from tqdm import tqdm

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from rag import generate as G

from rag.config import (
    CONFIGS,
    CTX_K,
    JUDGE_MODEL,
    RESULTS,
    THRESHOLDS
)

from rag.pipeline import RAG


JUDGE_SYS = """You grade a RAG system. Given the question, the reference answer, the context passages the system saw, and the system's answer, return JSON only:
{"faithful": 0 or 1, "correct": 0, 0.5 or 1, "reason": "short"}
faithful = 1 only if EVERY claim in the system answer is supported by the context passages.
correct = 1 if the answer matches the reference answer in substance, 0.5 if partially, 0 if wrong or missing."""


def is_hit(chunk, gold):
    return any(
        chunk["doc_id"] == g["doc"]
        and not set(
            range(
                chunk["page_start"],
                chunk["page_end"] + 1
            )
        ).isdisjoint(g["pages"])
        for g in gold
    )


def first_hit_rank(hits, gold):
    for r, h in enumerate(hits, 1):
        if is_hit(h, gold):
            return r

    return None


def calibrate(rows):
    ans = [
        r["conf"]
        for r in rows
        if r["q"]["answerable"]
    ]

    una = [
        r["conf"]
        for r in rows
        if not r["q"]["answerable"]
    ]

    if not ans or not una:
        return 0.0

    best = -1
    best_t = 0.0

    candidates = sorted(set(ans + una))

    candidates.append(
        math.nextafter(max(candidates), math.inf)
    )

    for t in candidates:
        bal = (
            sum(c >= t for c in ans) / len(ans)
            + sum(c < t for c in una) / len(una)
        ) / 2

        if bal > best:
            best = bal
            best_t = t

    return best_t


def pct(x):
    if x is None or math.isnan(x):
        return "N/A"

    return f"{100 * x:.1f}%"


def num(x, digits=0):
    if x is None or math.isnan(x):
        return "N/A"

    return f"{x:.{digits}f}"


def mean(values):
    return (
        statistics.mean(values)
        if values
        else float("nan")
    )


def percentile(values, p):
    if not values:
        return float("nan")

    values = sorted(values)

    pos = (len(values) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)

    if lo == hi:
        return values[lo]

    return (
        values[lo] * (hi - pos)
        + values[hi] * (pos - lo)
    )


def detail(x):
    return {
        "id": x["q"]["id"],
        "conf": x["conf"],
        "ret_ms": x["ret_ms"],
        "hits": [
            (
                h["doc_id"],
                h["page_start"],
                h["page_end"]
            )
            for h in x["r"]["hits"]
        ],
        "out": x.get("out"),
        "judge": x.get("judge"),
        "judge_error": x.get("judge_error"),
        "generation_error": x.get("generation_error")
    }


def save_results(table, result_dir):
    hdr = (
        "| Config | Recall@5 | MRR | Faithfulness | "
        "Correctness | Refusal acc. | False refusal | "
        "Ret p50 ms | Ret p95 ms | p50 ms | p95 ms | "
        "$/query | Judge failures | Gen failures |\n"
        "|---|---|---|---|---|---|---|---|---|"
        "---|---|---|---|---|\n"
    )

    body = ""

    for t in table:
        prefix = (
            f"| {t['cfg']} | "
            f"{pct(t['recall5'])} | "
            f"{num(t['mrr'], 3)} | "
        )

        if "faith" in t:
            body += (
                prefix
                + f"{pct(t['faith'])} | "
                + f"{pct(t['correct'])} | "
                + f"{pct(t['refusal_acc'])} | "
                + f"{pct(t['false_refusal'])} | "
                + f"{num(t['ret_p50'])} | "
                + f"{num(t['ret_p95'])} | "
                + f"{num(t['p50'])} | "
                + f"{num(t['p95'])} | "
                + f"{num(t['cost'], 5)} | "
                + f"{t['judge_failures']} | "
                + f"{t['generation_failures']} |\n"
            )

        else:
            body += (
                prefix
                + "- | - | - | - | "
                + f"{num(t['ret_p50'])} | "
                + f"{num(t['ret_p95'])} | "
                + "- | - | - | - | - |\n"
            )

    (result_dir / "results.md").write_text(
        hdr + body,
        encoding="utf-8"
    )

    return hdr + body


def save_thresholds(thresholds, path):
    old = {}

    if path.exists():
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(
            {**old, **thresholds},
            fh,
            indent=2
        )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--no-gen",
        action="store_true"
    )

    ap.add_argument(
        "--configs",
        default=""
    )

    ap.add_argument(
        "--limit",
        type=int,
        default=0
    )

    ap.add_argument(
        "--save-thresholds",
        action="store_true"
    )

    a = ap.parse_args()

    if a.limit < 0:
        ap.error("--limit must be non-negative")

    questions_path = (
        Path(__file__).parent / "questions.jsonl"
    )

    with open(questions_path, encoding="utf-8") as fh:
        qs = [
            json.loads(l)
            for l in fh
            if l.strip()
        ]

    if a.limit:
        qs = qs[:a.limit]

    if not qs:
        raise ValueError("No evaluation questions found")

    if a.configs:
        indices = [
            int(i.strip())
            for i in a.configs.split(",")
        ]

        if any(
            i < 0 or i >= len(CONFIGS)
            for i in indices
        ):
            ap.error("Invalid configuration index")

        cfgs = [CONFIGS[i] for i in indices]

    else:
        cfgs = CONFIGS

    if a.limit or a.no_gen or a.configs:
        mode = (
            "retrieval"
            if a.no_gen
            else "evaluation"
        )

        suffix = (
            f"_limit_{a.limit}"
            if a.limit
            else "_full"
        )

        if a.configs:
            suffix += (
                "_cfg_"
                + a.configs.replace(",", "_")
            )

        result_dir = RESULTS / (mode + suffix)

    else:
        result_dir = RESULTS

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        f"\nQuestions: {len(qs)}",
        flush=True
    )

    print(
        f"Configurations: {len(cfgs)}",
        flush=True
    )

    print(
        f"Mode: {'Retrieval only' if a.no_gen else 'Full evaluation'}",
        flush=True
    )

    print(
        f"Results: {result_dir}\n",
        flush=True
    )

    if a.no_gen and any(c.rewrite for c in cfgs):
        print(
            "[Note] Query rewrite configurations "
            "still make LLM calls.\n",
            flush=True
        )

    if not a.no_gen:
        print(
            "[Note] Thresholds are calibrated and "
            "evaluated on the same questions. "
            "Treat refusal metrics as exploratory.\n",
            flush=True
        )

    rag = RAG()

    table = []
    thresholds = {}
    final_rows = None

    total_start = time.perf_counter()

    try:
        for cfg in cfgs:
            cfg_start = time.perf_counter()

            print(
                f"\n== {cfg.name}",
                flush=True
            )

            rows = []

            for q in tqdm(
                qs,
                desc="Retrieval",
                unit="query",
                dynamic_ncols=True
            ):
                r = rag.retrieve(
                    q["question"],
                    cfg
                )

                rows.append({
                    "q": q,
                    "r": r,
                    "conf": r["confidence"],
                    "ret_ms": r["ms"]
                })

            ans_rows = [
                x for x in rows
                if x["q"]["answerable"]
            ]

            ranks = [
                first_hit_rank(
                    x["r"]["hits"],
                    x["q"]["gold"]
                )
                for x in ans_rows
            ]

            recall5 = (
                sum(
                    1 for k in ranks
                    if k and k <= 5
                ) / len(ans_rows)
                if ans_rows
                else float("nan")
            )

            mrr = (
                sum(
                    1 / k for k in ranks
                    if k
                ) / len(ans_rows)
                if ans_rows
                else float("nan")
            )

            thr = calibrate(rows)

            thresholds[cfg.name] = thr
            rag.thr[cfg.name] = thr

            ret_lat = [
                x["ret_ms"]
                for x in rows
            ]

            res = {
                "cfg": cfg.name,
                "recall5": recall5,
                "mrr": mrr,
                "thr": thr,
                "ret_p50": statistics.median(ret_lat),
                "ret_p95": percentile(ret_lat, 0.95)
            }

            print(
                f"[Retrieval] Recall@5={pct(recall5)} | "
                f"MRR={num(mrr, 3)} | "
                f"Median={res['ret_p50']:.0f}ms",
                flush=True
            )

            details_path = (
                result_dir
                / f"details_{cfg.name.split()[0]}.jsonl"
            )

            if not a.no_gen:
                faith = []
                corr = []
                lat = []
                cost = []
                sample = []

                refused_ok = 0
                refused_bad = 0
                judge_failures = 0
                generation_failures = 0

                evaluated_ans = 0
                evaluated_una = 0

                with open(
                    details_path,
                    "w",
                    encoding="utf-8"
                ) as fh:

                    for x in tqdm(
                        rows,
                        desc="Generation + Judging",
                        unit="query",
                        dynamic_ncols=True
                    ):
                        q = x["q"]
                        r = x["r"]

                        try:
                            out, i, o, g_ms = rag.generate(
                                q["question"],
                                r,
                                cfg
                            )

                        except Exception as e:
                            generation_failures += 1

                            x["generation_error"] = str(e)

                            tqdm.write(
                                f"[Generation error] "
                                f"{q['id']}: {e}"
                            )

                            fh.write(
                                json.dumps(
                                    detail(x),
                                    ensure_ascii=False
                                ) + "\n"
                            )

                            fh.flush()
                            continue

                        ti = r["in_tok"] + i
                        to = r["out_tok"] + o

                        lat.append(
                            x["ret_ms"] + g_ms
                        )

                        cost.append(G.cost(ti, to))

                        x["out"] = out

                        if q["answerable"]:
                            evaluated_ans += 1
                        else:
                            evaluated_una += 1

                        if not out["found"]:
                            if q["answerable"]:
                                refused_bad += 1
                                corr.append(0.0)
                            else:
                                refused_ok += 1

                        elif q["answerable"]:
                            ctx = G.build_context(
                                r["hits"][:CTX_K]
                            )

                            try:
                                jt, *_ = G.llm(
                                    JUDGE_SYS,
                                    f"Question: {q['question']}\n"
                                    f"Reference answer: "
                                    f"{q['gold_answer']}\n\n"
                                    f"Context:\n{ctx}\n\n"
                                    f"System answer: "
                                    f"{out['answer']}",
                                    model=JUDGE_MODEL,
                                    max_tokens=200
                                )

                                j = G.parse_json(jt)

                                jf = float(j["faithful"])
                                jc = float(j["correct"])

                                if jf not in (0.0, 1.0):
                                    raise ValueError(
                                        "Invalid faithfulness score"
                                    )

                                if jc not in (0.0, 0.5, 1.0):
                                    raise ValueError(
                                        "Invalid correctness score"
                                    )

                                faith.append(jf)
                                corr.append(jc)

                                x["judge"] = j
                                sample.append(x)

                            except Exception as e:
                                judge_failures += 1

                                x["judge_error"] = str(e)

                                tqdm.write(
                                    f"[Judge error] "
                                    f"{q['id']}: {e}"
                                )

                        fh.write(
                            json.dumps(
                                detail(x),
                                ensure_ascii=False
                            ) + "\n"
                        )

                        fh.flush()

                res.update(
                    faith=mean(faith),
                    correct=mean(corr),
                    refusal_acc=(
                        refused_ok / evaluated_una
                        if evaluated_una
                        else float("nan")
                    ),
                    false_refusal=(
                        refused_bad / evaluated_ans
                        if evaluated_ans
                        else float("nan")
                    ),
                    p50=(
                        statistics.median(lat)
                        if lat
                        else float("nan")
                    ),
                    p95=percentile(lat, 0.95),
                    cost=mean(cost),
                    judge_failures=judge_failures,
                    generation_failures=generation_failures
                )

                if cfg is cfgs[-1]:
                    final_rows = sample

            else:
                with open(
                    details_path,
                    "w",
                    encoding="utf-8"
                ) as fh:
                    for x in rows:
                        fh.write(
                            json.dumps(
                                detail(x),
                                ensure_ascii=False
                            ) + "\n"
                        )

            table.append(res)

            save_results(
                table,
                result_dir
            )

            save_thresholds(
                thresholds,
                result_dir / "thresholds.json"
            )

            elapsed = (
                time.perf_counter() - cfg_start
            )

            print(
                f"[Completed] {cfg.name} "
                f"in {elapsed:.1f}s",
                flush=True
            )

            print(
                "[Saved] Intermediate results",
                flush=True
            )

        if a.save_thresholds:
            if a.limit:
                print(
                    "[Warning] Limited-run thresholds "
                    "were not saved to production."
                )

            else:
                save_thresholds(
                    thresholds,
                    THRESHOLDS
                )

                print(
                    "[Saved] Production thresholds"
                )

        print(
            "\n" + save_results(table, result_dir)
        )

        if final_rows:
            random.seed(1)

            sample_path = (
                result_dir / "judge_sample.csv"
            )

            with open(
                sample_path,
                "w",
                newline="",
                encoding="utf-8"
            ) as fh:
                w = csv.writer(fh)

                w.writerow([
                    "id",
                    "question",
                    "gold_answer",
                    "system_answer",
                    "judge_faithful",
                    "judge_correct",
                    "human_faithful",
                    "human_correct"
                ])

                for x in random.sample(
                    final_rows,
                    min(20, len(final_rows))
                ):
                    w.writerow([
                        x["q"]["id"],
                        x["q"]["question"],
                        x["q"]["gold_answer"],
                        x["out"]["answer"],
                        x["judge"].get("faithful"),
                        x["judge"].get("correct"),
                        "",
                        ""
                    ])

            print(
                f"Human evaluation sample: {sample_path}"
            )

        elapsed = (
            time.perf_counter() - total_start
        )

        print(
            f"\nTotal runtime: {elapsed / 60:.2f} minutes"
        )

    except KeyboardInterrupt:
        print(
            "\nEvaluation interrupted. "
            "Completed configuration results are saved.",
            flush=True
        )

    finally:
        rag.ret.close()


if __name__ == "__main__":
    main()
