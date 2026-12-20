"""Interactive helper for HUMAN relevance labelling (the gold set for Recall@k/MRR).

For each in-domain question it shows candidate source sections (an FIA article or a
Wikipedia section, pooled from dense search over all 4 collections) and you type which ones really answer the
question. Labels are saved into eval/questions.jsonl as "relevant_sections".

Commands at the prompt:
    1 4 7        mark candidates 1, 4 and 7 as relevant
    s <words>    search all section names/headings for <words> and show matches
    + <key>      add a section key manually, e.g. + fia/B#b6-4  or  + wiki/Lando_Norris#Formula_One_career
    show <n>     print the full text of candidate n
    skip         leave this question unlabelled for now
    q            save and quit

Usage:
    python -m eval.label_helper            # label unlabelled questions
    python -m eval.label_helper --redo     # relabel everything
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.chunker import chunk_documents  # noqa: E402
from src.ingestion.loader import load_documents  # noqa: E402
from src.retrieval.retriever import dense_search  # noqa: E402

QUESTIONS = Path(__file__).with_name("questions.jsonl")


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_questions(rows: list[dict]) -> None:
    QUESTIONS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def section_index() -> dict[str, dict]:
    sections: dict[str, dict] = {}
    for chunk in chunk_documents(load_documents()):
        key = chunk.metadata["section_key"]
        entry = sections.setdefault(key, {"breadcrumb": chunk.metadata["breadcrumb"], "text": ""})
        entry["text"] += chunk.page_content + "\n"
    return sections


def candidates_for(question: str, k: int = 40, limit: int = 12) -> list[str]:
    keys: list[str] = []
    for hit in dense_search(question, k=k):
        if hit["section_key"] not in keys:
            keys.append(hit["section_key"])
    return keys[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()

    rows = load_questions()
    sections = section_index()
    print(f"{len(sections)} source sections indexed.\n")

    for row in rows:
        if "relevant_sections" not in row:  # general / out-of-scope / not-in-sources questions
            continue
        if row["relevant_sections"] and not args.redo:
            continue
        query = row["question"] + (f" {row['clarification']}" if row.get("clarification") else "")
        shown = candidates_for(query)
        chosen: list[str] = []
        print("=" * 100)
        print(f"{row['id']}: {row['question']}")
        if row.get("clarification"):
            print(f"   (clarification: {row['clarification']})")
        while True:
            for i, key in enumerate(shown, start=1):
                mark = "*" if key in chosen else " "
                snippet = sections[key]["text"].split("\n", 1)[-1][:110].replace("\n", " ")
                print(f" {mark}{i:2d}. {key}\n      {sections[key]['breadcrumb']} | {snippet}")
            cmd = input("relevant> ").strip()
            if cmd == "q":
                save_questions(rows)
                print("Saved.")
                return
            if cmd == "skip":
                break
            if cmd.startswith("s "):
                words = cmd[2:].lower().split()
                matches = [k for k, v in sections.items() if all(w in (k + v["breadcrumb"]).lower() for w in words)]
                shown = shown + [m for m in matches[:10] if m not in shown]
                continue
            if cmd.startswith("+ "):
                key = cmd[2:].strip()
                if key in sections:
                    chosen.append(key)
                    shown.append(key) if key not in shown else None
                else:
                    print("   unknown section key")
                continue
            if cmd.startswith("show "):
                n = int(cmd.split()[1])
                print(sections[shown[n - 1]]["text"][:2500])
                continue
            try:
                picks = [int(x) for x in cmd.replace(",", " ").split()]
            except ValueError:
                print("   type numbers, 's words', '+ key', 'show n', 'skip' or 'q'")
                continue
            chosen = list(dict.fromkeys(chosen + [shown[p - 1] for p in picks if 1 <= p <= len(shown)]))
            row["relevant_sections"] = chosen
            row["labelled_by"] = input("your name (for the report's contribution matrix)> ").strip()
            save_questions(rows)
            print(f"   saved {len(chosen)} relevant section(s)\n")
            break
    save_questions(rows)
    print("All done.")


if __name__ == "__main__":
    main()
