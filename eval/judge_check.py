"""Agreement between LLM judge and your hand labels (fill human_* columns first)."""
import csv
from pathlib import Path
rows = list(csv.DictReader(open(Path(__file__).resolve().parent.parent / "results" / "judge_sample.csv", encoding="utf-8")))
rows = [r for r in rows if r["human_faithful"] != "" and r["human_correct"] != ""]
f = sum(float(r["judge_faithful"]) == float(r["human_faithful"]) for r in rows)
c = sum(float(r["judge_correct"]) == float(r["human_correct"]) for r in rows)
print(f"Judged-by-hand: {len(rows)}\nFaithfulness agreement: {f}/{len(rows)} = {f/len(rows):.0%}\nCorrectness agreement:  {c}/{len(rows)} = {c/len(rows):.0%}")
