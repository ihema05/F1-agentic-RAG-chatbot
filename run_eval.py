"""Run the full evaluation and write every number the report needs.

For each question in eval/questions.jsonl it runs the complete graph (HITL pauses are
answered automatically: clarification from the question file, reviewer = approve, so
latency excludes human waiting time), then computes:

  * routing accuracy + confusion matrix (expected vs predicted route)
  * data-source accuracy (expected vs chosen collection, for questions that name one)
  * retrieval relevance (Recall@k, Precision@k, MRR) for three configurations:
        dense      - single-pass dense top-k (baseline from the lecture)
        rerank     - dense top-FETCH_K + cross-encoder, keep top-k
        agentic    - the chunks the graph finally used (after routing/rewrites/retries)
    (only questions with human labels in "relevant_sections")
  * faithfulness, groundedness (citation accuracy), citation coverage (LLM judge)
  * abstention on questions whose answer is not in the docs
  * latency per routing path and per node

Usage:
    python -m eval.run_eval                     # everything
    python -m eval.run_eval --skip-judge        # no LLM-judge metrics (much faster)
    python -m eval.run_eval --ids q01 q02 q26   # a subset
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import mean, mrr, percentile, precision_at_k, recall_at_k  # noqa: E402
from src.config import settings  # noqa: E402
from src.graph import runner  # noqa: E402
from src.graph.builder import build_graph  # noqa: E402
from src.prompts.generation import IDK_ANSWER  # noqa: E402
from src.retrieval.retriever import retrieve  # noqa: E402

QUESTIONS = Path(__file__).with_name("questions.jsonl")
RESULTS = Path(__file__).with_name("results")
ROUTES = ["domain", "general", "out_of_scope"]
SOURCES = ["fia_rules", "teams_drivers", "history", "cars_circuits", "all"]


def run_question(graph, row: dict) -> dict:
    """Run one question through the graph, auto-resolving interrupts."""
    seconds, interrupts = 0.0, []
    result = runner.start(graph, row["question"])
    seconds += result.seconds
    while result.paused and len(interrupts) < 6:
        kind = result.interrupt["type"]
        interrupts.append(kind)
        value = {"clarification": row.get("clarification", "")} if kind == "clarification" else {"action": "approve"}
        result = runner.resume(graph, result.thread_id, value)
        seconds += result.seconds
    state = result.state
    node_ms = defaultdict(int)
    for ev in state.get("trace", []):
        node_ms[ev["node"]] += ev.get("ms", 0)
    return {"state": state, "seconds": seconds, "interrupts": interrupts, "node_ms": dict(node_ms)}


def path_label(route: str, state: dict, interrupts: list[str]) -> str:
    if route != "domain":
        return route
    label = "domain"
    if "clarification" in interrupts:
        label += "+clarify"
    if state.get("retries", 0) > 0:
        label += "+retry"
    return label


def retrieval_scores(section_keys: list[str], relevant: set[str], ks: list[int]) -> dict:
    out = {f"recall@{k}": recall_at_k(section_keys, relevant, k) for k in ks}
    out.update({f"precision@{k}": precision_at_k(section_keys, relevant, k) for k in ks})
    out["mrr"] = mrr(section_keys, relevant)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.ids:
        rows = [r for r in rows if r["id"] in set(args.ids)]
    out_dir = RESULTS / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = build_graph()
    if not args.no_warmup:  # load models once so the first question's latency is not inflated
        print("Warm-up (loading models)...")
        runner.start(graph, "hello")
        retrieve(["warm up"], "warm up")

    ks = sorted({1, 3, settings.top_k})
    per_question, judge_details = [], []
    for i, row in enumerate(rows, start=1):
        print(f"[{i}/{len(rows)}] {row['id']}: {row['question'][:70]}", flush=True)
        run = run_question(graph, row)
        state = run["state"]
        route = state.get("route", "?")
        answer = state.get("final_answer", "")
        record = {
            "id": row["id"],
            "question": row["question"],
            "expected_route": row["expected_route"],
            "route": route,
            "complexity": state.get("complexity"),
            "source": state.get("source"),
            "expected_source": row.get("expected_source"),
            "interrupts": run["interrupts"],
            "retries": state.get("retries", 0),
            "status": state.get("status"),
            "path": path_label(route, state, run["interrupts"]),
            "seconds": round(run["seconds"], 3),
            "node_ms": run["node_ms"],
            "answer": answer,
            "abstained": IDK_ANSWER.lower().rstrip(".") in answer.lower(),
            "trace": [{"node": e["node"], "summary": e["summary"], "ms": e.get("ms")} for e in state.get("trace", [])],
        }
        router_event = next((e for e in state.get("trace", []) if e["node"] == "router"), None)
        record["router_source"] = (router_event or {}).get("data", {}).get("source")

        relevant = set(row.get("relevant_sections") or [])
        if relevant:
            query = row["question"] + (f" {row['clarification']}" if row.get("clarification") else "")
            dense = retrieve([query], query, use_reranker=False, expand=False)
            rerank = retrieve([query], query, use_reranker=True, expand=False)
            agentic = state.get("documents", [])
            record["retrieval"] = {
                "dense": retrieval_scores([d["section_key"] for d in dense], relevant, ks),
                "rerank": retrieval_scores([d["section_key"] for d in rerank], relevant, ks),
                "agentic": retrieval_scores([d["section_key"] for d in agentic], relevant, ks),
            }

        if not args.skip_judge and route == "domain" and state.get("context_docs") and answer and not record["abstained"]:
            from eval.judge import faithfulness, groundedness

            f = faithfulness(answer, state["context_docs"])
            g = groundedness(answer, state["context_docs"])
            record["faithfulness"] = f["score"]
            record["groundedness"] = g["score"]
            record["citation_coverage"] = g["citation_coverage"]
            judge_details.append({"id": row["id"], "faithfulness": f, "groundedness": g, "human_check": None})

        per_question.append(record)
        with (out_dir / "per_question.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = summarise(per_question, rows, ks)
    summary["config"] = {
        "llm_provider": settings.llm_provider, "llm_model": settings.llm_model, "fast_llm_model": settings.fast_llm_model,
        "judge_model": settings.judge_model, "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model, "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap, "fetch_k": settings.fetch_k, "top_k": settings.top_k,
        "relevance_threshold": settings.relevance_threshold, "max_retries": settings.max_retries,
        "questions": len(rows), "judge": not args.skip_judge,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "judge_details.json").write_text(json.dumps(judge_details, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown = to_markdown(summary)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"\nResults saved in {out_dir}")


def summarise(records: list[dict], rows: list[dict], ks: list[int]) -> dict:
    expected = {r["id"]: r for r in rows}
    confusion = {e: Counter() for e in ROUTES}
    for r in records:
        confusion.setdefault(r["expected_route"], Counter())[r["route"]] += 1
    route_acc = mean([1.0 if r["route"] == r["expected_route"] else 0.0 for r in records])
    # The router's first choice of collection (the rewrite step may later widen it to "all",
    # so read it from the router's trace event, not from the final state).
    with_source = [r for r in records if r.get("expected_source")]
    source_acc = mean([1.0 if r.get("router_source") == r["expected_source"] else 0.0 for r in with_source])
    source_confusion: dict[str, Counter] = defaultdict(Counter)
    for r in with_source:
        source_confusion[r["expected_source"]][r.get("router_source") or "?"] += 1

    retrieval = {}
    for config_name in ("dense", "rerank", "agentic"):
        scored = [r["retrieval"][config_name] for r in records if "retrieval" in r]
        if scored:
            retrieval[config_name] = {m: mean([s[m] for s in scored]) for m in scored[0]}
    retrieval["n_labelled"] = sum(1 for r in records if "retrieval" in r)

    gen = {
        "faithfulness": mean([r["faithfulness"] for r in records if r.get("faithfulness") is not None]),
        "groundedness": mean([r["groundedness"] for r in records if r.get("groundedness") is not None]),
        "citation_coverage": mean([r["citation_coverage"] for r in records if r.get("citation_coverage") is not None]),
        "n_judged": sum(1 for r in records if r.get("faithfulness") is not None),
    }

    not_in_docs = [r for r in records if expected[r["id"]].get("in_docs") is False]
    in_docs_domain = [r for r in records if r["expected_route"] == "domain" and expected[r["id"]].get("in_docs", True)]
    abstention = {
        "not_in_docs_abstained": sum(r["abstained"] for r in not_in_docs),
        "not_in_docs_total": len(not_in_docs),
        "in_docs_abstained": sum(r["abstained"] for r in in_docs_domain),
        "in_docs_total": len(in_docs_domain),
    }

    by_path = defaultdict(list)
    by_route = defaultdict(list)
    for r in records:
        by_path[r["path"]].append(r["seconds"])
        by_route[r["route"]].append(r["seconds"])

    def lat(values):
        return {"n": len(values), "mean_s": mean(values), "median_s": percentile(values, 50), "p90_s": percentile(values, 90)}

    node_totals = defaultdict(list)
    for r in records:
        for node, ms in r["node_ms"].items():
            node_totals[node].append(ms / 1000)

    retries = Counter(r["retries"] for r in records if r["route"] == "domain")
    clarify = {
        "expected": sum(1 for r in records if expected[r["id"]].get("expect_clarification")),
        "triggered_on_expected": sum(1 for r in records if expected[r["id"]].get("expect_clarification") and "clarification" in r["interrupts"]),
        "triggered_unexpectedly": sum(1 for r in records if not expected[r["id"]].get("expect_clarification") and "clarification" in r["interrupts"]),
    }
    return {
        "routing": {"accuracy": route_acc, "confusion": {k: dict(v) for k, v in confusion.items()}},
        "source_routing": {"accuracy": source_acc, "n": len(with_source),
                           "confusion": {k: dict(v) for k, v in source_confusion.items()}},
        "retrieval": retrieval,
        "generation": gen,
        "abstention": abstention,
        "clarification": clarify,
        "retries_distribution": dict(sorted(retries.items())),
        "latency_by_route": {k: lat(v) for k, v in sorted(by_route.items())},
        "latency_by_path": {k: lat(v) for k, v in sorted(by_path.items())},
        "node_mean_seconds": {k: mean(v) for k, v in sorted(node_totals.items())},
        "ks": ks,
    }


def _fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def to_markdown(s: dict) -> str:
    lines = ["# Evaluation summary", ""]
    lines += [f"Routing accuracy: {_fmt(s['routing']['accuracy'])}", "", "| expected \\ predicted | " + " | ".join(ROUTES) + " |",
              "|---|" + "---|" * len(ROUTES)]
    for exp, row in s["routing"]["confusion"].items():
        lines.append(f"| {exp} | " + " | ".join(str(row.get(p, 0)) for p in ROUTES) + " |")
    sr = s.get("source_routing", {})
    if sr.get("n"):
        lines += ["", f"Data-source (collection) accuracy: {_fmt(sr['accuracy'])} on {sr['n']} questions", "",
                  "| expected \\ chosen | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
        for exp, row in sr["confusion"].items():
            lines.append(f"| {exp} | " + " | ".join(str(row.get(p, 0)) for p in SOURCES) + " |")
    r = s["retrieval"]
    lines += ["", f"## Retrieval relevance ({r['n_labelled']} labelled questions)", ""]
    metrics = [f"recall@{k}" for k in s["ks"]] + [f"precision@{k}" for k in s["ks"]] + ["mrr"]
    lines += ["| config | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for name in ("dense", "rerank", "agentic"):
        if name in r:
            lines.append(f"| {name} | " + " | ".join(_fmt(r[name][m]) for m in metrics) + " |")
    g = s["generation"]
    lines += ["", f"## Generation ({g['n_judged']} judged answers)", "",
              f"- Faithfulness: {_fmt(g['faithfulness'])}", f"- Groundedness (citation accuracy): {_fmt(g['groundedness'])}",
              f"- Citation coverage: {_fmt(g['citation_coverage'])}"]
    a = s["abstention"]
    lines += ["", "## Abstention", "",
              f"- Not-in-sources questions answered with \"I don't know\": {a['not_in_docs_abstained']}/{a['not_in_docs_total']}",
              f"- In-sources questions answered with \"I don't know\": {a['in_docs_abstained']}/{a['in_docs_total']}"]
    c = s["clarification"]
    lines += [f"- Clarification interrupt triggered on vague questions: {c['triggered_on_expected']}/{c['expected']} (unexpected: {c['triggered_unexpectedly']})",
              f"- Retries per domain question: {s['retries_distribution']}"]
    lines += ["", "## Latency per routing path (seconds, human wait excluded)", "", "| path | n | mean | median | p90 |", "|---|---|---|---|---|"]
    for path, v in s["latency_by_path"].items():
        lines.append(f"| {path} | {v['n']} | {_fmt(v['mean_s'])} | {_fmt(v['median_s'])} | {_fmt(v['p90_s'])} |")
    lines += ["", "| node | mean seconds per question that used it |", "|---|---|"]
    for node, v in s["node_mean_seconds"].items():
        lines.append(f"| {node} | {_fmt(v)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
