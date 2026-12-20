"""Step 2: build the fine-tuning set by distillation (teacher = Groq, student = local 3B).

For random chunks of OUR corpus (FIA regulations + Wikipedia, read from Chroma):
  a) a Groq model writes 2 questions that the chunk answers (JSON);
  b) the project's real retriever (hybrid BM25 + dense + cross-encoder) fetches passages for the
     question exactly as JARVIS does in the local Ollama set-up (TOP_K=4, no section widening,
     only passages above RELEVANCE_THRESHOLD);
  c) the Groq teacher (gpt-oss-120b / gpt-oss-20b) answers with JARVIS's own grounded prompt
     (src/prompts/generation.py), so the student learns the exact prompt it sees at run time;
  d) answers without valid [n] citations are thrown away;
  e) ~12% "I don't know" examples are added for free: a question paired with passages retrieved
     for a DIFFERENT question, target = the project's IDK answer.

Everything is appended to peft/data/raw.jsonl, so the script can be stopped (Ctrl+C) and re-run;
it continues where it stopped. At the end train.jsonl / val.jsonl (90/10) are (re)written.

Groq free tier: limits are per model and per day. When a model's daily limit is hit, the script
switches to the other model; when both are used up it stops cleanly (run it again tomorrow to
add more). NOTE: this uses the same key as the app, so the app's Groq mode may be rate-limited
for a while afterwards.

Run:  .venv\\Scripts\\python.exe peft\\make_dataset.py --target 200
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import deque

# Retrieval exactly like the local (Ollama) set-up of the app. Must be set BEFORE importing src.
os.environ["TOP_K"] = "4"
os.environ["CONTEXT_CHARS"] = "0"

import threading  # noqa: E402

from common import BASE_MODEL, DATA_DIR, RAW_FILE, ROOT, TRAIN_FILE, VAL_FILE, banner, start_log  # noqa: E402

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from src.config import COLLECTIONS, settings  # noqa: E402
from src.graph.nodes.evaluator import CITATION  # noqa: E402
from src.graph.nodes.generate import format_context, order_for_long_context  # noqa: E402
from src.ingestion.vectorstore import get_vectorstore  # noqa: E402
from src.llm import parse_json  # noqa: E402
from src.prompts.generation import GROUNDED_SYSTEM, GROUNDED_USER, IDK_ANSWER  # noqa: E402
from src.retrieval.retriever import retrieve  # noqa: E402

QGEN_SYSTEM = """You write questions about Formula 1 to test a search assistant.
You get ONE passage. Write 2 different questions that a fan could ask and that this passage answers.
Rules:
- Each question must make sense on its own: name the driver, team, season, circuit or rule. Never write "the passage", "this article", "the text" or "according to".
- Question 1: short and factual (a number, name, date, rule value). Question 2: needs a 2-4 sentence explanation or a short list.
- Plain, natural wording, like a real person typing.
Return only JSON: {"questions": ["...", "..."]}"""


class DailyLimit(Exception):
    pass


class GroqModel:
    """One Groq model with a simple tokens-per-minute pacer and daily-limit detection."""

    def __init__(self, name: str, tpm: int, json_mode: bool = False):
        self.name, self.tpm, self.json_mode = name, tpm, json_mode
        self.window: deque[tuple[float, int]] = deque()
        self.exhausted = False
        self.reasoning_low = "gpt-oss" in name
        self._llm = None

    def _client(self):
        if self._llm is None:
            from langchain_groq import ChatGroq

            kwargs = dict(model=self.name, temperature=0.3 if self.json_mode else 0.0, max_retries=2)
            if self.json_mode:
                kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
            if self.reasoning_low:
                kwargs["reasoning_effort"] = "low"  # fewer hidden reasoning tokens = more examples per day
            try:
                self._llm = ChatGroq(**kwargs)
            except Exception:  # noqa: BLE001 - older langchain-groq without reasoning_effort
                kwargs.pop("reasoning_effort", None)
                self.reasoning_low = False
                self._llm = ChatGroq(**kwargs)
        return self._llm

    def _pace(self, tokens: int) -> None:
        while True:
            now = time.time()
            while self.window and now - self.window[0][0] > 60:
                self.window.popleft()
            used = sum(t for _, t in self.window)
            if used + tokens <= self.tpm or not self.window:
                self.window.append((now, tokens))
                return
            wait = 61 - (now - self.window[0][0])
            print(f"    (pacing {self.name}: waiting {wait:.0f}s for the per-minute token limit)", flush=True)
            time.sleep(max(1.0, wait))

    def invoke(self, messages, out_tokens: int = 500) -> str:
        chars = sum(len(m.content) for m in messages)
        self._pace(int(chars / 3.5) + out_tokens)
        for attempt in range(6):
            try:
                reply = self._client().invoke(messages)
                content = reply.content
                if isinstance(content, list):
                    content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
                return str(content).strip()
            except Exception as exc:  # noqa: BLE001
                text = str(exc)
                low = text.lower()
                if "per day" in low or "(tpd)" in low or "(rpd)" in low:
                    self.exhausted = True
                    raise DailyLimit(f"{self.name}: daily limit reached") from exc
                if "reasoning" in low and self.reasoning_low:  # parameter not accepted: drop it
                    self.reasoning_low, self._llm = False, None
                    continue
                if "429" in text or "rate" in low or "timeout" in low or "connection" in low:
                    wait = 15 * (attempt + 1)
                    print(f"    ({self.name}: {text[:90]!r} -> retry in {wait}s)", flush=True)
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError(f"{self.name}: too many failed attempts")


def load_chunks(min_chars: int = 350) -> dict[str, list[dict]]:
    chunks: dict[str, list[dict]] = {}
    for name in COLLECTIONS:
        got = get_vectorstore(name).get(include=["documents", "metadatas"])
        items = [
            {"chunk_id": cid, "text": text, "collection": name, "title": (meta or {}).get("title", "")}
            for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"])
            if text and len(text) >= min_chars
        ]
        chunks[name] = items
        print(f"  {name:14s} {len(items):5d} usable chunks")
    return chunks


def read_raw() -> list[dict]:
    if not RAW_FILE.exists():
        return []
    return [json.loads(line) for line in RAW_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_raw(record: dict) -> None:
    with open(RAW_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def clean_answer(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^\s*(ANSWER|Answer)\s*:\s*", "", text)
    text = re.split(r"\n\s*(?:-{3,}\s*\n)?\s*\**Sources?\**\s*:", text)[0]  # the app adds Sources itself
    return text.strip()


def valid_answer(answer: str, n_docs: int) -> tuple[bool, str]:
    if not answer:
        return False, "empty"
    if IDK_ANSWER.lower().rstrip(".") in answer.lower():
        return True, "idk"
    cited = {int(n) for n in CITATION.findall(answer)}
    if not cited:
        return False, "no citations"
    if any(n < 1 or n > n_docs for n in cited):
        return False, f"citation out of range {sorted(cited)}"
    return True, "ok"


def build_splits(seed: int = 42, val_ratio: float = 0.1) -> None:
    records = [r for r in read_raw() if r.get("kind") in {"teacher", "idk_negative"}]
    by_question: dict[str, list[dict]] = {}
    for r in records:
        by_question.setdefault(r["question"].strip().lower(), []).append(r)
    keys = sorted(by_question)
    random.Random(seed).shuffle(keys)
    n_val = max(1, int(len(keys) * val_ratio)) if len(keys) >= 10 else 0
    val_keys = set(keys[:n_val])

    def to_example(r: dict) -> dict:
        return {
            "id": r["id"],
            "kind": r["kind"],
            "teacher": r.get("teacher", ""),
            "messages": [
                {"role": "system", "content": r["system"]},
                {"role": "user", "content": r["user"]},
                {"role": "assistant", "content": r["answer"]},
            ],
            "n_docs": r["n_docs"],
        }

    train, val = [], []
    for k in keys:
        (val if k in val_keys else train).extend(to_example(r) for r in by_question[k])
    random.Random(seed).shuffle(train)
    for path, rows in ((TRAIN_FILE, train), (VAL_FILE, val)):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_idk = sum(1 for r in train + val if r["kind"] == "idk_negative" or IDK_ANSWER in r["messages"][2]["content"])
    print(f"\nWrote {len(train)} train / {len(val)} val examples ({n_idk} 'I don't know') ->"
          f" {TRAIN_FILE.relative_to(ROOT)}, {VAL_FILE.relative_to(ROOT)}")


def prefetch_base_model() -> threading.Thread:
    """Download the student model for step 3 while we wait on Groq (saves ~30 min later)."""

    def work():
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(BASE_MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
            print(f"\n  (background) {BASE_MODEL} downloaded for step 3", flush=True)
        except Exception as exc:  # noqa: BLE001 - step 3 will simply download it then
            print(f"\n  (background) model pre-download failed, step 3 will retry: {exc}", flush=True)

    thread = threading.Thread(target=work, name="prefetch", daemon=False)
    thread.start()
    return thread


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=int, default=200, help="teacher-answered examples to have in total")
    parser.add_argument("--teachers", default="openai/gpt-oss-120b,openai/gpt-oss-20b",
                        help="Groq models that write answers (used round-robin)")
    parser.add_argument("--qgen", default="openai/gpt-oss-20b", help="Groq model that writes the questions")
    parser.add_argument("--tpm", type=int, default=7000, help="tokens per minute budget per model (free tier ~8000)")
    parser.add_argument("--idk-ratio", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--build-only", action="store_true", help="only rebuild train/val from raw.jsonl")
    parser.add_argument("--no-prefetch", action="store_true", help="don't download the student model in the background")
    args = parser.parse_args()

    start_log("2_make_dataset")
    banner("Step 2/5  Build the training set (Groq teacher -> local student)")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.build_only:
        build_splits()
        return
    if not os.getenv("GROQ_API_KEY", "").startswith("gsk_"):
        raise SystemExit("[X] GROQ_API_KEY is missing in .env (the teacher runs on Groq).")

    prefetch = None if args.no_prefetch else prefetch_base_model()
    raw = read_raw()
    done_chunks = {r.get("source_chunk") for r in raw}
    have = sum(1 for r in raw if r.get("kind") == "teacher")
    eval_questions = set()
    eval_file = ROOT / "eval" / "questions.jsonl"
    if eval_file.exists():  # never train on the course evaluation questions
        eval_questions = {json.loads(l)["question"].strip().lower() for l in eval_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    print(f"Already have {have} teacher examples (target {args.target}). Retrieval: TOP_K={settings.top_k}, "
          f"CONTEXT_CHARS={settings.context_chars}, threshold={settings.relevance_threshold}")
    if have >= args.target:
        build_splits()
        return

    print("Loading chunks from Chroma...")
    chunks = load_chunks()
    rng = random.Random(args.seed + have)
    pool = [c for name in COLLECTIONS for c in chunks[name] if c["chunk_id"] not in done_chunks]
    # balanced over the 4 sources: interleave shuffled per-collection lists
    per = {name: [c for c in pool if c["collection"] == name] for name in COLLECTIONS}
    for items in per.values():
        rng.shuffle(items)
    order = [c for group in zip(*per.values()) for c in group]
    order += [c for items in per.values() for c in items[len(order) // len(COLLECTIONS):]]

    teachers = [GroqModel(n.strip(), args.tpm) for n in args.teachers.split(",") if n.strip()]
    qgens = [GroqModel(args.qgen, args.tpm, json_mode=True)] + [GroqModel(t.name, args.tpm, json_mode=True)
                                                                 for t in teachers if t.name != args.qgen]
    recent: list[dict] = [r for r in raw if r.get("kind") == "teacher"][-30:]  # for I-don't-know negatives
    turn = 0
    t0 = time.time()
    stats = {"kept": 0, "dropped": 0, "no_passages": 0, "idk": 0}

    try:
        for chunk in order:
            if have >= args.target:
                break
            # a) questions
            qgen = next((q for q in qgens if not q.exhausted), None)
            if qgen is None:
                print("All Groq models hit their daily limit. Stopping (re-run tomorrow to add more).")
                break
            try:
                reply = qgen.invoke([SystemMessage(content=QGEN_SYSTEM),
                                     HumanMessage(content=f"PASSAGE ({chunk['collection']}):\n{chunk['text'][:2200]}")],
                                    out_tokens=300)
                questions = [str(q).strip() for q in parse_json(reply).get("questions", []) if str(q).strip()][:2]
            except DailyLimit as exc:
                print(f"  {exc}; switching model")
                continue
            except (ValueError, TypeError) as exc:
                print(f"  question generation failed ({exc}); skipping chunk")
                append_raw({"id": f"skip-{chunk['chunk_id']}", "kind": "skipped", "source_chunk": chunk["chunk_id"]})
                continue

            for question in questions:
                if have >= args.target:
                    break
                if question.lower() in eval_questions:
                    continue
                # b) retrieve exactly like the app (router's choice ~ the chunk's collection)
                docs = retrieve([question], rerank_query=question, section=chunk["collection"])
                relevant = [d for d in docs if d.get("relevance", 0.0) >= settings.relevance_threshold]
                if not relevant:
                    stats["no_passages"] += 1
                    continue
                ctx = order_for_long_context(relevant)
                user = GROUNDED_USER.format(context=format_context(ctx), question=question, feedback="")
                # c) teacher answer (round-robin over models that still have quota)
                live = [t for t in teachers if not t.exhausted]
                if not live:
                    raise DailyLimit("all teachers exhausted")
                teacher = live[turn % len(live)]
                turn += 1
                try:
                    answer = clean_answer(teacher.invoke([SystemMessage(content=GROUNDED_SYSTEM), HumanMessage(content=user)]))
                except DailyLimit as exc:
                    print(f"  {exc}; switching model")
                    continue
                ok, why = valid_answer(answer, len(ctx))
                rec = {
                    "id": f"t{int(time.time() * 1000)}", "kind": "teacher" if ok else "rejected", "why": why,
                    "question": question, "collection": chunk["collection"], "source_chunk": chunk["chunk_id"],
                    "chunk_ids": [d["chunk_id"] for d in ctx], "n_docs": len(ctx), "teacher": teacher.name,
                    "system": GROUNDED_SYSTEM, "user": user, "answer": answer,
                }
                append_raw(rec)
                if not ok:
                    stats["dropped"] += 1
                    print(f"  [drop] {why}: {question[:70]}")
                    continue
                have += 1
                stats["kept"] += 1
                recent.append(rec)
                rate = stats["kept"] / max(1e-6, (time.time() - t0) / 60)
                print(f"[{have:3d}/{args.target}] {chunk['collection']:13s} {len(ctx)} passages  {teacher.name.split('/')[-1]:12s}"
                      f" {why:3s}  {question[:60]}  ({rate:.1f}/min)", flush=True)

                # e) free "I don't know" negative
                if rng.random() < args.idk_ratio and len(recent) > 5:
                    other = rng.choice([r for r in recent if r["collection"] != rec["collection"]] or recent[:-1])
                    if not set(other["chunk_ids"]) & set(rec["chunk_ids"]):
                        other_ctx_user = other["user"].rsplit("\n\nQUESTION:", 1)[0]
                        neg_user = f"{other_ctx_user}\n\nQUESTION: {question}\n\nANSWER:"
                        append_raw({"id": f"n{int(time.time() * 1000)}", "kind": "idk_negative", "question": question,
                                    "collection": rec["collection"], "source_chunk": f"neg-{rec['id']}",
                                    "chunk_ids": other["chunk_ids"], "n_docs": other["n_docs"], "teacher": "rule",
                                    "system": GROUNDED_SYSTEM, "user": neg_user, "answer": IDK_ANSWER})
                        stats["idk"] += 1
    except DailyLimit:
        print("All teacher models hit their daily Groq limit. Stopping cleanly (re-run later to add more).")
    except KeyboardInterrupt:
        print("\nStopped by user. Progress is saved; re-run to continue.")

    print(f"\nThis run: kept {stats['kept']}, dropped {stats['dropped']}, no relevant passages {stats['no_passages']}, "
          f"I-don't-know negatives {stats['idk']}  ({(time.time() - t0) / 60:.1f} min)")
    build_splits()
    if prefetch is not None and prefetch.is_alive():
        print(f"Waiting for the background download of {BASE_MODEL} to finish (needed by step 3)...", flush=True)
        prefetch.join()


if __name__ == "__main__":
    main()
