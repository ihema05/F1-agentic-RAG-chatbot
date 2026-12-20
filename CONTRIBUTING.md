# Team workflow and module ownership

The course grades each member on **their own** commits, pull requests and code reviews, so:

* every member commits and pushes **from their own GitHub account**;
* every file below has one **owner**, who commits it and is the person who explains it in the discussion;
* every PR is **reviewed and approved by a different member** before it is merged.

Replace `A`–`D` with your names and GitHub usernames here, in `README.md` and in the report's contribution matrix.

## 1. Ownership

| | Member A: Data sources & parsing | Member B: Indexing, state, routing & edges | Member C: Retrieval, self-correction, generation & citations | Member D: Human-in-the-loop, UI & evaluation |
|---|---|---|---|---|
| **Code** | `config/sources.yaml`, `scripts/download_corpus.py`, `scripts/download_fia.py`, `scripts/download_wikipedia.py`, `src/ingestion/{sources,fia_pdf,wiki_html}.py` | `src/config.py`, `src/llm.py`, `src/ingestion/{loader,chunker}.py`, `src/graph/state.py`, `src/graph/edges.py`, `src/graph/builder.py`, `src/graph/runner.py`, `src/graph/nodes/{_common,router,direct,__init__}.py`, `src/prompts/router.py` | `src/ingestion/{vectorstore,ingest}.py`, `src/retrieval/*`, `src/citations.py`, `src/graph/nodes/{retrieval,evaluator,rewrite,generate}.py`, `src/prompts/{queries,generation,judge}.py` | `src/graph/nodes/hitl.py`, `ui/*`, `.streamlit/config.toml` |
| **Tests / eval** | `tests/test_parsers.py` | `tests/test_units.py` | `eval/judge.py`, `eval/run_eval.py` | `tests/conftest.py`, `tests/test_graph_flow.py`, `eval/metrics.py`, `eval/label_helper.py`, `eval/threshold_sweep.py` |
| **Repo files** | `requirements.txt`, `.gitignore`, `pytest.ini` | `.env.example` | `eval/questions.jsonl` (question set) | `README.md`, `CONTRIBUTING.md`, `CHANGES.md`, `docs/*` |
| **Labelling** (`python -m eval.label_helper`) | q01–q06 | q07–q12 | q13–q18 | q19–q25 |
| **Report** | §2 Problem & motivation (why F1 needs agentic RAG); data-source part of §5 | §3 Architecture & LangGraph workflow | §4 Challenges & solutions; retrieval + generation parts of §5 | HITL/UI case studies and screenshots in §5; §6 Limitations |
| **Shared** | §1 title page and contribution matrix: everyone fills in their own row | | | |

The code is split into roughly equal amounts per member (about 1,000 lines each, counting tests).

## 2. One-time setup (each member)

```powershell
git config --global user.name  "Your Name"
git config --global user.email "the-email-on-your-github-account@example.com"   # must match GitHub, or commits won't count for you
git clone <repo-url>
```

On GitHub: **Settings → Branches → Add rule** for `main`: require a pull request, require 1 approval, and disallow direct pushes.

## 3. Branch and PR workflow

```powershell
git checkout main
git pull
git checkout -b feat/parsers              # one branch per task
# ... add or modify ONLY the files you own ...
git add src/ingestion/fia_pdf.py
git commit -m "feat(ingestion): parse FIA regulation PDFs into articles"
git push -u origin feat/parsers
```

Then open a PR on GitHub, describe what it does and how you tested it, and request a review.

* Make **several small commits** (one logical change each), not one giant commit.
* Merge with **"Create a merge commit"** or **"Rebase and merge"**. Avoid **squash** merging, which collapses a PR into one commit.
* Reviewers should leave real comments (a question, a suggestion, or "tested locally, works"). Reviews are graded too.

## 4. Suggested PR order (respects import dependencies)

| # | Branch | Owner | Reviewer | Contents |
|---|---|---|---|---|
| 1 | `chore/scaffold` | A | B | `requirements.txt`, `.gitignore`, `pytest.ini`, empty `__init__.py` files |
| 2 | `feat/config-llm-state` | B | C | `src/config.py`, `src/llm.py`, `src/graph/state.py`, `src/graph/nodes/_common.py`, `.env.example` |
| 3 | `feat/sources-config` | A | D | `config/sources.yaml`, `src/ingestion/sources.py` |
| 4 | `feat/download-scripts` | A | B | `scripts/download_fia.py`, `scripts/download_wikipedia.py`, `scripts/download_corpus.py` |
| 5 | `feat/parsers` | A | C | `src/ingestion/fia_pdf.py`, `src/ingestion/wiki_html.py`, `tests/test_parsers.py` |
| 6 | `feat/loader-chunker` | B | A | `src/ingestion/loader.py`, `src/ingestion/chunker.py` |
| 7 | `feat/vectorstore-retrieval` | C | A | `src/ingestion/vectorstore.py`, `src/ingestion/ingest.py`, `src/retrieval/*` |
| 8 | `feat/prompts-citations` | C | B | `src/prompts/{queries,generation,judge}.py`, `src/citations.py` |
| 9 | `feat/self-correction-nodes` | C | D | `nodes/{retrieval,evaluator,rewrite,generate}.py` |
| 10 | `feat/hitl-nodes` | D | B | `nodes/hitl.py` |
| 11 | `feat/router-edges-builder` | B | D | `src/prompts/router.py`, `nodes/{router,direct,__init__}.py`, `edges.py`, `builder.py`, `runner.py` |
| 12 | `test/graph-flow` | D | C | `tests/conftest.py`, `tests/test_graph_flow.py` |
| 13 | `feat/ui` | D | A | `ui/*`, `.streamlit/config.toml` |
| 14 | `test/units` | B | A | `tests/test_units.py` |
| 15 | `feat/eval-retrieval` | D | B | `eval/__init__.py`, `eval/metrics.py`, `eval/label_helper.py`, `eval/threshold_sweep.py` |
| 16 | `feat/eval-generation` | C | D | `eval/judge.py`, `eval/run_eval.py`, `eval/questions.jsonl`, `eval/results/.gitkeep` |
| 17–20 | `data/labels-<name>` | each | another member | your labelled questions in `eval/questions.jsonl` |
| 21 | `docs/readme` | D | all | `README.md`, `CONTRIBUTING.md`, `CHANGES.md`, `docs/*` |

After PR 13 the app runs (`streamlit run ui/app.py`); after PR 14 the full `python -m pytest` suite passes on `main`.

## 5. Before every PR

```powershell
python -m pytest          # must pass
```

If you changed `config/sources.yaml`, re-download (`python -m scripts.download_corpus`). If you changed parsing, chunking or the embedding model, rebuild the index (`python -m src.ingestion.ingest`). Never commit `.env`, `data/corpus/`, `data/chroma/` or `eval/results/run_*` (they are in `.gitignore`).
