"""Choose RELEVANCE_THRESHOLD from data instead of guessing.

For every labelled in-domain question (positives: a gold section is retrievable) and
every not-in-docs question (negatives), run first-pass retrieval and record the best
re-ranker score. For each threshold it reports how often the evaluator's PASS/FAIL
decision is right:
    pass_rate_on_answerable   - answerable questions that PASS first time (higher = fewer useless retries)
    fail_rate_on_unanswerable - not-in-docs questions that FAIL (higher = more abstentions instead of guesses)

Usage:  python -m eval.threshold_sweep
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings  # noqa: E402
from src.retrieval.retriever import retrieve  # noqa: E402

THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def main() -> None:
    rows = [json.loads(l) for l in Path(__file__).with_name("questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    positives, negatives = [], []
    for row in rows:
        if row.get("in_docs") is False:
            target = negatives
        elif row.get("relevant_sections"):
            target = positives
        else:
            continue
        query = row["question"] + (f" {row['clarification']}" if row.get("clarification") else "")
        docs = retrieve([query], query)
        gold = set(row.get("relevant_sections") or [])
        best = max((d["relevance"] for d in docs), default=0.0)
        hit = any(d["section_key"] in gold for d in docs)
        target.append({"id": row["id"], "best": best, "gold_in_top_k": hit})
        print(f"{row['id']}: best score {best:.3f}  gold in top-{settings.top_k}: {hit}")

    if not positives:
        print("\nNo labelled questions yet. Run: python -m eval.label_helper")
        return
    answerable = [p for p in positives if p["gold_in_top_k"]]
    print(f"\n{len(answerable)} answerable (gold in top-{settings.top_k}) / {len(positives)} labelled; {len(negatives)} not-in-docs\n")
    print("| threshold | pass_rate_on_answerable | fail_rate_on_unanswerable |")
    print("|---|---|---|")
    for t in THRESHOLDS:
        p = sum(x["best"] >= t for x in answerable) / len(answerable) if answerable else float("nan")
        n = sum(x["best"] < t for x in negatives) / len(negatives) if negatives else float("nan")
        print(f"| {t} | {p:.2f} | {n:.2f} |")


if __name__ == "__main__":
    main()
