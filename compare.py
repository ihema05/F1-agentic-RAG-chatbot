"""Step 5: base qwen2.5:3b vs fine-tuned jarvis-f1, on the held-out validation split.

Both models get exactly the prompt JARVIS sends at run time (system rules + numbered passages +
question). We measure what the generator node needs:
  * format OK      - cites passages with valid [n] numbers, or abstains with the exact IDK sentence
  * valid citations - every [n] is between 1 and the number of passages
  * abstention agreement - says "I don't know" exactly when the teacher did
  * ROUGE-L F1 vs the teacher (Groq gpt-oss) answer
  * seconds per answer (Ollama, your GPU)

Writes peft/output/comparison.md (table for the report) and comparison.json (every answer).
For the full agentic pipeline, also run eval/run_eval.py with LLM_MODEL=jarvis-f1 (see peft/README.md).

Run:  .venv\\Scripts\\python.exe peft\\compare.py
"""
from __future__ import annotations

import argparse
import json
import re
import time

from common import BASE_OLLAMA, OLLAMA_NAME, OUT_DIR, VAL_FILE, banner, start_log

CITATION = re.compile(r"\[(\d+)\]")
IDK = "i don't know based on my f1 sources"


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rouge_l(pred: str, ref: str) -> float:
    a, b = tokens(pred), tokens(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def score(answer: str, n_docs: int, teacher: str) -> dict:
    abstained = IDK in answer.lower()
    cited = [int(n) for n in CITATION.findall(answer)]
    valid = bool(cited) and all(1 <= n <= n_docs for n in cited)
    return {
        "format_ok": abstained or valid,
        "valid_citations": valid,
        "has_citation": bool(cited),
        "abstain_agree": abstained == (IDK in teacher.lower()),
        "rougeL": rouge_l(answer, teacher),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=f"{BASE_OLLAMA},{OLLAMA_NAME}")
    ap.add_argument("--limit", type=int, default=0, help="only the first N validation examples")
    args = ap.parse_args()

    start_log("5_compare")
    banner("Step 5/5  Base vs fine-tuned on the held-out split")
    import ollama
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_ollama import ChatOllama

    from src.config import settings

    rows = [json.loads(l) for l in VAL_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    have = {m.model for m in ollama.list().models}
    for m in models:
        if m not in have and f"{m}:latest" not in have:
            print(f"Pulling {m} ...")
            ollama.pull(m)

    results = {m: [] for m in models}
    for m in models:
        llm = ChatOllama(model=m, base_url=settings.ollama_base_url, temperature=0, num_ctx=4096)
        llm.invoke("hi")  # load into VRAM before timing
        print(f"\n--- {m} on {len(rows)} validation examples ---")
        for i, r in enumerate(rows, 1):
            sys_msg, user_msg, ref = (x["content"] for x in r["messages"])
            t = time.perf_counter()
            out = llm.invoke([SystemMessage(content=sys_msg), HumanMessage(content=user_msg)]).content.strip()
            secs = time.perf_counter() - t
            s = score(out, r["n_docs"], ref) | {"seconds": secs}
            results[m].append({"id": r["id"], "question": user_msg.rsplit("QUESTION:", 1)[-1].split("ANSWER:")[0].strip(),
                               "teacher": ref, "answer": out, **s})
            print(f"  [{i:3d}/{len(rows)}] format {'OK ' if s['format_ok'] else 'BAD'} rougeL {s['rougeL']:.2f} {secs:4.1f}s", flush=True)

    def mean(m, key):
        vals = [float(x[key]) for x in results[m]]
        return sum(vals) / max(1, len(vals))

    lines = ["# PEFT comparison: base vs fine-tuned generator", "",
             f"Held-out examples: {len(rows)} (never seen in training). Reference = Groq teacher answer.", "",
             "| Model | Format OK | Valid citations | Abstention agreement | ROUGE-L F1 | Sec / answer |",
             "|---|---|---|---|---|---|"]
    for m in models:
        lines.append(f"| `{m}` | {mean(m, 'format_ok'):.0%} | {mean(m, 'valid_citations'):.0%} | "
                     f"{mean(m, 'abstain_agree'):.0%} | {mean(m, 'rougeL'):.3f} | {mean(m, 'seconds'):.1f} |")
    info = OUT_DIR / "jarvis-f1-lora" / "training_info.json"
    if info.exists():
        lines += ["", "Training: `" + info.read_text(encoding="utf-8").replace("\n", " ") + "`"]
    report = "\n".join(lines)
    (OUT_DIR / "comparison.md").write_text(report + "\n", encoding="utf-8")
    (OUT_DIR / "comparison.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + report)
    banner(f"Step 5 done: {OUT_DIR / 'comparison.md'}")


if __name__ == "__main__":
    main()
