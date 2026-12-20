# JARVIS: an Agentic RAG Formula 1 Assistant with LangChain & LangGraph

**JARVIS** answers questions about **Formula 1**: the rules, teams, drivers, history, records, cars and circuits. It answers from two kinds of source, and every answer cites them:

* the **official FIA 2026 Formula 1 Regulations** (Sections A–E, latest issue of each, PDF), and
* **English Wikipedia** articles about F1 (fetched with the Wikipedia API).

Instead of a single retrieve-and-generate pass, a **LangGraph** state machine:

* **routes** every message by intent, complexity and **data source** (4 separate collections: `fia_rules`, `teams_drivers`, `history`, `cars_circuits`). F1 questions go to retrieval, small talk gets a direct answer, off-topic requests get a polite refusal;
* **asks one clarifying question** before searching when a question is too vague ("Is that legal?", "Who's the best driver?");
* **evaluates** what it retrieved and what it wrote, and **loops** (query rewrite → HyDE → re-retrieve) until the quality threshold is met or a retry limit is reached;
* **pauses for a human "race engineer"** (LangGraph `interrupt()` + SQLite checkpointing) who approves, edits or rejects every answer before it is shown. Rules are reissued often and stats must be exact;
* **cites** the FIA section, article and issue, or the Wikipedia article, and dates changing facts with **"as of &lt;download date&gt;"**;
* shows all of this live in a **Streamlit** UI.

It runs on a CPU laptop (8 GB RAM, no GPU) in one of two ways. **Fully local:** Ollama (`qwen2.5:3b` + `nomic-embed-text`). **Fast:** the free **Groq** API for the LLM and `all-MiniLM-L6-v2` on the CPU for embeddings, with no Ollama. Chroma and the small cross-encoder run locally either way.

---

## Contents

1. [Requirement coverage](#requirement-coverage)
2. [Architecture](#architecture)
3. [Knowledge base](#knowledge-base)
4. [Project structure](#project-structure)
5. [Setup](#setup)
6. [Running the app](#running-the-app)
7. [Sample queries for every branch and the HITL interrupts](#sample-queries)
8. [Evaluation](#evaluation)
9. [Configuration](#configuration)
10. [Troubleshooting](#troubleshooting)
11. [Team and contributions](#team-and-contributions)
12. [Data and model licences](#data-and-model-licences)

---

## Requirement coverage

| Course requirement | Where it is implemented |
|---|---|
| Custom domain + knowledge base in a vector store | Formula 1: FIA 2026 regulations PDFs + Wikipedia → `scripts/download_*.py` → `src/ingestion/` → 4 Chroma collections (`data/chroma/`) |
| Conditional routing (intent, complexity, data source) | `src/graph/nodes/router.py` + `src/prompts/router.py` (JSON + few-shot) + `route_after_router` in `src/graph/edges.py` |
| Cyclic self-correction loop with max retries | `grade_documents` / `check_answer` (evaluators) → `rewrite` → `retrieve` cycle; `route_after_grade`, `route_after_check`; `MAX_RETRIES` |
| HITL with checkpointing + interrupts, pause **and** resume | `src/graph/nodes/hitl.py` (`interrupt()`: clarification + race-engineer review), `SqliteSaver` in `src/graph/builder.py`, `Command(resume=...)` in `src/graph/runner.py` |
| UI showing route, refinement steps, pause/resume | `ui/app.py`, `ui/components.py` |
| Modular code: ingestion, state, nodes, edges, prompts, UI | `src/ingestion/`, `src/graph/state.py`, `src/graph/nodes/`, `src/graph/edges.py`, `src/prompts/`, `ui/` |
| Evaluation: retrieval relevance, faithfulness, groundedness, latency per route | `eval/run_eval.py`, `eval/metrics.py`, `eval/judge.py` |

Techniques from the course lecture (Lecture 8, RAG) and where they are used:

| Lecture technique | Used in |
|---|---|
| Dense retrieval with a bi-encoder (`nomic-embed-text`, 768-d, with `search_document:` / `search_query:` prefixes) | `src/ingestion/vectorstore.py` |
| Vector DB record = vector + text + metadata | Chroma; metadata carries FIA issue/article/page or Wikipedia download date for citations |
| Routing to a data source | the router's `source` selects one of 4 Chroma collections (`src/retrieval/retriever.py`) |
| Chunking: document structure + recursive character splitting with overlap | `src/ingestion/chunker.py` (FIA articles / Wikipedia sections, then 1,800 chars ≈ 450 tokens, 200 overlap) |
| Grounding prompt with numbered sources and an explicit "I don't know" path | `src/prompts/generation.py` |
| Re-ranking (retrieve broadly, cross-encoder keeps the best) | `src/retrieval/reranker.py` (top-20 → top-4) |
| Query rewriting / sub-queries / HyDE | `src/graph/nodes/rewrite.py`, `src/graph/nodes/retrieval.py` |
| "Lost in the middle" ordering | `order_for_long_context` in `src/graph/nodes/generate.py` |
| Token budget (4,096-token context) | `LLM_NUM_CTX=4096`, `TOP_K=4` chunks of ≈ 450 tokens |
| Recall@k, Precision@k, MRR; faithfulness; citation accuracy; LLM-as-judge | `eval/metrics.py`, `eval/judge.py` |

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> router{{"router (JSON, few-shot)<br/>intent · complexity · data source · vague?"}}
    router -- "general (hi JARVIS)" --> general["general<br/>direct answer, no retrieval"]
    router -- "out_of_scope" --> refuse["refuse<br/>polite refusal"]
    router -- "F1, vague" --> clarify[/"clarify<br/>HITL interrupt #1: ONE question"/]
    router -- "F1" --> plan["plan_queries<br/>split complex questions into sub-queries"]
    clarify -- "resume(clarification)" --> plan
    plan --> retrieve["retrieve<br/>collection: fia_rules | teams_drivers | history | cars_circuits | all<br/>dense top-20 → cross-encoder → top-4"]
    retrieve --> grade{"grade_documents<br/>evaluator: relevance ≥ threshold?"}
    grade -- "pass" --> generate["generate<br/>grounded prompt, cites [n]<br/>+ Sources footer + 'as of' date (code)"]
    grade -- "fail, retries < max" --> rewrite["rewrite (retries += 1)<br/>retry 1: rewrite + widen to all collections<br/>retry 2: HyDE"]
    rewrite --> retrieve
    grade -- "fail, retries = max" --> give_up["give_up<br/>“I don't know …”"]
    generate --> check{"check_answer<br/>citations present and valid?"}
    check -- "fail, retries < max" --> rewrite
    check -- "ok, or retries exhausted" --> review[/"review<br/>HITL interrupt #2: race engineer<br/>approve · edit · reject"/]
    check -. "ENABLE_REVIEW=false" .-> finalize["finalize"]
    review -- "reject (≤ MAX_REVIEW_ROUNDS)" --> generate
    review -- "approve / edit" --> END([END])
    general --> END
    refuse --> END
    give_up --> END
    finalize --> END
```

The diagram LangGraph produces from the compiled graph is in `docs/graph.mmd` (regenerate with `python -m src.graph.builder`).

**State schema** (`src/graph/state.py`, a `TypedDict`, fully JSON-serialisable so the checkpointer can persist it):

| Group | Fields |
|---|---|
| Input | `question`, `chat_history` |
| Router output | `route`, `complexity`, `source` (collection), `needs_clarification`, `clarifying_question`, `router_reason` |
| HITL | `clarification`, `review_rounds`, `review_feedback`, `review_action` |
| Retrieval loop | `search_queries`, `query_history`, `documents`, `relevant_documents`, `grade`, `retries` |
| Generation | `answer`, `context_docs`, `answer_check`, `final_answer`, `status` |
| Observability | `trace` (list with an `operator.add` reducer; every node appends one event with its timing) |

**Design decisions**

* **Small-model friendly.** `qwen2.5:3b` gets short prompts, many few-shot examples, and JSON output (Ollama `format=json`) for routing, query decomposition and rewriting. The router prompt contains an example for every data source, for vague questions and for off-topic requests.
* **Exact facts come from code, not the model.** The model only writes `[1]`, `[2]` markers. Code then appends a **Sources** footer with the FIA section, article, issue number and issue date (and PDF page), or the Wikipedia article, section and download date (`src/citations.py`). For questions about facts that change (standings, current drivers, records), the prompt asks for "as of &lt;date&gt;", and code adds `As of <download date>` if the model forgot.
* **Four separate collections.** Each data source is its own Chroma collection, and the router chooses one. If the first attempt fails, the rewrite step widens the search to all four (the query is embedded once and the nearest chunks from all collections are merged).
* **Structure-aware parsing.** FIA PDFs: running headers/footers and contents pages are removed, and every article (`B7`, `B7.2`) becomes a heading, so chunks map to articles and citations link to `…pdf#page=N`. Wikipedia: the HTML is used (not plain-text extracts) so **tables and infoboxes survive**. Champions, records and the current grid live in tables. Rows become `Season: 1988; Driver: Ayrton Senna; …`.
* **Embeddings: `nomic-embed-text` via Ollama.** Chunks are ≈ 450 tokens, as required (400–800). `all-MiniLM-L6-v2` only reads the first 256 tokens of a chunk, so it would silently ignore half of every chunk. nomic reads up to 8k tokens and still runs on a CPU. MiniLM remains available as an option (see [Configuration](#configuration)).
* **Hybrid search + small-to-big context.** Each collection is searched twice: dense embeddings (meaning) and BM25 keywords (exact years, numbers, article ids such as "1988" or "B6.4"). The cross-encoder re-ranks both lists, one passage is kept per section, and each passage is widened to its whole section (the full entries table, the full FIA article), within `CONTEXT_CHARS` per passage and `CONTEXT_TOTAL_CHARS` overall (`src/retrieval/bm25.py`, `expand_to_section` in `src/retrieval/retriever.py`). Small chunks keep search precise, and the LLM still sees complete tables.
* **Evaluator = cross-encoder score, not an LLM grader.** On an 8 GB CPU laptop, asking a 3B LLM to grade each chunk is too slow. The `ms-marco-MiniLM-L6-v2` cross-encoder scores all candidates in about a second and returns a 0–1 score; one `RELEVANCE_THRESHOLD` decides PASS/FAIL. A second, rule-based evaluator checks the generated answer (citations present and valid, no abstention despite relevant documents). The code-added footer is ignored by this check, so it cannot hide a missing citation.
* **Each user turn runs on its own thread id.** Paused threads stay in `data/checkpoints.sqlite` and can be resumed after an app restart.

---

## Knowledge base

| Source | What | How | Collection(s) |
|---|---|---|---|
| FIA 2026 F1 Regulations | Section A General Provisions, B Sporting, C Technical, D Financial – F1 Teams, E Financial – PU Manufacturers. **Latest issue of each**; issue number + date stored as metadata | `scripts/download_fia.py` reads <https://www.fia.com/regulation/category/110> (all `?page=N` listing pages) | `fia_rules` |
| Wikipedia (general) | Formula One, History of Formula One, Formula One car, Formula One engines, Formula One regulations, Lists of Drivers' / Constructors' Champions, List of circuits, List of driver records, 2026 season | `scripts/download_wikipedia.py` (MediaWiki API `action=parse`, one request per article, download date stored) | `history`, `cars_circuits`, `fia_rules`, `teams_drivers` (see config) |
| Wikipedia (grid) | the 11 teams and 22 race drivers of 2026 | same | `teams_drivers` |

**The article list is a config file: [`config/sources.yaml`](config/sources.yaml).** Add a title under a collection (or under several), run the download and ingestion again, and that's it. Per-article `max_chars` caps keep the corpus inside the course's **50–1,000 pages**. `download_corpus` and `ingest --stats` print the estimated size and warn above 1,000 pages. As of December 2026 the latest 2026 issues are Section A Iss 03, B Iss 09, C Iss 21, D Iss 07 and E Iss 07. The script finds them automatically and will pick up any newer issue.

---

## Project structure

```
.
├── config/sources.yaml        # WHICH documents: FIA sections + Wikipedia articles per collection
├── src/
│   ├── config.py              # all settings, read from .env
│   ├── llm.py                 # Ollama / Groq chat-model factory + robust JSON parsing
│   ├── citations.py           # citation labels, Sources footer, "as of <date>" rule
│   ├── ingestion/
│   │   ├── sources.py         # reads config/sources.yaml
│   │   ├── fia_pdf.py         # FIA PDF -> Markdown with one heading per article
│   │   ├── wiki_html.py       # Wikipedia HTML -> Markdown (tables + infobox kept)
│   │   ├── loader.py  chunker.py  vectorstore.py  ingest.py
│   ├── retrieval/             # dense search per collection + cross-encoder re-ranking
│   │   ├── retriever.py  reranker.py
│   ├── prompts/               # every prompt, one file per concern
│   │   ├── router.py  queries.py  generation.py  judge.py
│   └── graph/
│       ├── state.py  edges.py  builder.py  runner.py
│       └── nodes/             # router, hitl, retrieval, evaluator, rewrite, generate, direct
├── scripts/
│   ├── download_corpus.py     # runs both downloads + reports corpus size
│   ├── download_fia.py        # latest FIA regulation issues (or --from-dir for manual PDFs)
│   └── download_wikipedia.py  # Wikipedia API
├── ui/                        # Streamlit app
├── eval/                      # questions.jsonl (36 F1 questions), labelling, metrics, judge
├── tests/                     # pytest (fake LLM; no Ollama, no network needed)
├── docs/graph.mmd             # auto-generated LangGraph diagram
├── .env.example  requirements.txt  pytest.ini  CONTRIBUTING.md  CHANGES.md
```

---

## Setup

Python **3.10 – 3.13** (tested with 3.13). Commands are for **Windows PowerShell**; on macOS/Linux use `python3` and `source .venv/bin/activate`.

**1. Choose where the LLM runs**

* **Option A: Groq free API (fast, no Ollama).** Create a key at <https://console.groq.com/keys>, then use the "set-up B" block in `.env.example`: Groq for the LLM (`openai/gpt-oss-120b` answers, `openai/gpt-oss-20b` routes and rewrites; old Llama model names in `.env` are mapped to these automatically) and `all-MiniLM-L6-v2` on the CPU for embeddings (`CHUNK_SIZE=1000`). Answers take a few seconds. Free-tier limits are per model and per day; your exact numbers are on <https://console.groq.com/settings/limits>. Never commit `.env`: it holds the key, and `.gitignore` already excludes it.
* **Option B: fully local with Ollama** (install from <https://ollama.com/download>, then):

  ```powershell
  ollama pull qwen2.5:3b         # the LLM (1.9 GB)
  ollama pull nomic-embed-text   # the embedding model (274 MB)
  ```

**2. Install**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Edit `config/sources.yaml` → `wikipedia.user_agent` and put a team e-mail address in it (Wikimedia asks API clients to identify themselves).

**3. Download the knowledge base** (about 2–4 minutes):

```powershell
python -m scripts.download_corpus
```

It prints the chosen FIA issues, any Wikipedia title that failed, and the estimated corpus size.
If **fia.com blocks the script** (HTTP 403), open <https://www.fia.com/regulation/category/110> in a browser, download the latest 2026 PDF of Sections A–E **without renaming them**, put them in one folder, and run
`python -m scripts.download_corpus --fia-from-dir C:\path\to\folder` (the issue number and date are read from the FIA file names).

**4. Build the 4 collections** (embedding ≈ 1,500–2,500 chunks on a laptop CPU takes a few minutes):

```powershell
python -m src.ingestion.ingest --stats   # optional: sizes only, no embedding
python -m src.ingestion.ingest
```

**5. Check the graph logic without the LLM**

```powershell
python -m pytest
```

The tests use a scripted fake LLM and synthetic FIA/Wikipedia files. They check routing to every collection, both interrupts, resume after restart, the retry loop, citations, "as of" dates, and the PDF/HTML parsers.

**Memory on an 8 GB laptop:** qwen2.5:3b (≈ 2.5 GB with a 4k context), nomic-embed-text (≈ 0.3 GB), the cross-encoder and Chroma together stay around 3.5–4 GB. Close other heavy apps while it runs.

---

## Running the app

```powershell
streamlit run ui/app.py
```

The interface works like a modern chat assistant with an F1 identity (dark by default, red `#E10600`, checkered-flag logo, racing line). It works on desktop, tablet and phone.

* **Welcome page** (shown when JARVIS opens; switch it off in Settings): a night-race hero with start lights that light up and go out (click to restart), an original podium illustration with an anonymous winner lifting the trophy, champagne and confetti (click it to celebrate; it drifts with the mouse), a car racing along the track, four topic cards that ask a real example question, live numbers from the index (FIA pages, Wikipedia articles, passages) that count up, and a "race weekend" explanation of how an answer is made. No real people or official logos are drawn.
* **Motion:** an F1 car drives out of the JARVIS logo on the start screen; a small car on a track at the top moves as you scroll the conversation; older messages slide in as you scroll back; cards tilt toward the mouse.
* **Sidebar** (collapsible, closed by default on phones): logo, **New chat**, **chat history** (grouped by Today / Yesterday / earlier; click to reopen, 🗑 on hover to delete), **Settings**. Chats are saved in `data/chats/`, including a run that is still paused.
* **Welcome screen:** "Hello! 👋 How can I help you today?" with four cards (Explain an F1 rule · Tell me about a driver · Explore F1 history · Compare F1 cars). Each card opens a few common questions; one click asks it.
* **Answers:** Markdown (lists, tables, code), source chips with the FIA issue or Wikipedia download date, and an action row with **Copy**, **Regenerate** (last answer: runs the agent again from scratch) and **👍 / 👎**. A "thinking" indicator shows what JARVIS is doing (searching the rulebook, checking the answer, ...). If the AI service fails, a friendly error card with **Try again** appears; the details go to the developer log.
* **👍 / 👎 = the human-in-the-loop review.** Every new answer pauses the graph (`interrupt()` in `review`) until the user rates it. 👍 approves and delivers it. 👎 (with an optional reason) and **Try again** rejects it, and JARVIS regenerates with that feedback, up to `MAX_REVIEW_ROUNDS` (**Keep it** delivers it anyway). Asking a new question while an answer is unrated counts as 👍. Ratings of delivered answers are saved as feedback records.
* **Clarification:** for vague questions JARVIS asks one question *before searching* (the `clarify` interrupt). The user answers in the normal chat box.
* **Input:** "Ask JARVIS anything about Formula 1...", Enter sends, Shift+Enter adds a new line, the box grows with the text. There is no file upload (the backend does not support it).
* **Settings:** Appearance (Dark / Light), Chat (show sources; allow clarifying questions, which switches the `clarify` interrupt on/off), **Developer Mode**, About JARVIS. Saved in `data/ui_settings.json`.
* **Developer Mode** (off by default; turn it on for the course demo) adds a **Developer dashboard** button to the sidebar. Regular users never see technical details. Tabs:
  * *Overview:* corpus and index size, models really called (after Groq name mapping), whether an API key is configured (the key itself is never shown), the RAG pipeline settings, FIA issues and download date.
  * *Response:* for any answer of the open chat: route, data source, retries, latency, **token usage per model**, latency per graph node, the **prompt sent to the answer model**, the raw model reply, the router decision and every step.
  * *Retrieval:* every search attempt (rewrite / HyDE) with its hits, the evaluator verdict, and the passages given to the model with **relevance scores**.
  * *Workflow:* the live LangGraph diagram (red = path taken, yellow = paused).
  * *Errors:* API errors and tracebacks from `data/logs/errors.jsonl` (keys masked).
  * *Feedback:* all 👍/👎 records from `data/logs/feedback.jsonl`.

> **Speed.** With Groq an answer usually takes a few seconds. With a 3B Ollama model on a CPU, expect tens of seconds (router + generation + one call per retry). Measure it with `eval/run_eval.py`.

---

## Sample queries

What actually happens depends on the LLM's routing decision and on retrieval scores. The trace shows exactly what happened.

**Clear questions, one per data source**

| Query | Intended branch | What to look for |
|---|---|---|
| `How many points does the winner of a sprint get?` | F1 → `fia_rules` | Sources footer: *Section B (Sporting), Article B…, Iss 09 (2026-10-01)* → **race engineer pause** |
| `What is the cost cap for F1 teams?` | F1 → `fia_rules` | citation from Section D (Financial – F1 Teams) |
| `Who are the Williams drivers?` | F1 → `teams_drivers` | answer starts **"As of &lt;download date&gt;"** (changing fact) |
| `Who won the 1988 Drivers' Championship?` | F1 → `history` | cited from *List of Formula One World Drivers' Champions* table |
| `Which driver has the most race wins?` | F1 → `history` | record: dated "as of …" |
| `What does the MGU-K do?` | F1 → `cars_circuits` | cited from *Formula One engines* |
| `Compare Hamilton's and Schumacher's titles and tell me the minimum car mass` | F1 · **complex** · `all` | `plan_queries` shows 2–3 sub-queries |

**Vague questions → clarification HITL (paused before retrieval)**

| Query | JARVIS asks (example) | Example answer to resume with |
|---|---|---|
| `Is that legal?` | Which part of the car or which session do you mean? | `a front wing that bends under load, 2026 rules` |
| `Who's the best driver?` | All-time or this season, and by which measure? | `all-time, by number of titles` |
| `How many points do you get?` | For a Grand Prix or a sprint, and in which era? | `a sprint, 2026 rules` |

**Self-correction loop, small talk and off-topic**

| Query | Intended branch | What to look for |
|---|---|---|
| `What brand of sunglasses does Max Verstappen wear?` | F1, but **not in the sources** | grade FAIL → `rewrite` (retry 1, widened to all) → FAIL → `hyde` (retry 2) → `give_up`: "I don't know based on my F1 sources" |
| `hi JARVIS` / `who are you?` | **general** | `router → general`, no retrieval |
| `Who won the Champions League?` / `Solve my calculus homework` / `Write a Python function to sort a list` | **out of scope** | `router → refuse`, polite refusal |
| any F1 question, then **👎** with `give every position from 1st to 10th` | review HITL reject loop | regenerated draft; 👍 delivers it |

---

## Evaluation

All numbers for the report come from these scripts. Nothing is pre-filled.

**1. Label the gold set (split between the team).** `eval/questions.jsonl` has 36 questions: 20 clear F1 questions (5 per data source, with `expected_source`), 2 complex, 3 vague (with the clarification to give), 2 F1 questions whose answer is *not* in the sources, 4 small-talk and 5 off-topic. For each answerable F1 question, mark which FIA articles / Wikipedia sections answer it:

```powershell
python -m eval.label_helper
```

Labels are section keys such as `fia/B#b7-2` or `wiki/Lando_Norris#Formula_One_career`, so they stay valid if you change the chunk size.

**2. Pick the relevance threshold from data:** `python -m eval.threshold_sweep`

**3. Run the evaluation:**

```powershell
python -m eval.run_eval              # full run with the LLM judge (slow on CPU)
python -m eval.run_eval --skip-judge # routing, retrieval and latency only
```

Outputs go to `eval/results/run_<timestamp>/`: routing accuracy + confusion matrix, **data-source (collection) accuracy + confusion matrix**, Recall@k / Precision@k / MRR for dense, dense + re-rank and the full agentic pipeline, faithfulness, groundedness (citation accuracy), citation coverage, abstention, clarification hits, retries, and **latency per routing path** (mean/median/p90) and per node. `judge_details.json` keeps every judge verdict with a `human_check` field so you can hand-check a sample.

---

## Configuration

Runtime settings are in `.env` (see `.env.example`). The documents are listed in `config/sources.yaml`.

| Key | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `ollama` / `qwen2.5:3b` | generator (and default for everything else) |
| `FAST_LLM_MODEL` | same as `LLM_MODEL` | router, query decomposition, rewrite, HyDE |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `ollama` / `nomic-embed-text` | or `huggingface` / `sentence-transformers/all-MiniLM-L6-v2` (then use `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=150`) |
| `COLLECTION_PREFIX` | `jarvis_` | Chroma collection names: `jarvis_fia_rules`, `jarvis_teams_drivers`, … |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1800 / 200 chars | ≈ 450 tokens; re-run ingestion after changing |
| `FETCH_K` / `TOP_K` | 20 / 4 | dense candidates / chunks sent to the LLM |
| `USE_BM25` | true | hybrid keyword + dense search |
| `CONTEXT_CHARS` / `CONTEXT_TOTAL_CHARS` | 4500 / 16000 with Groq (0 = off with Ollama) | widen each passage to its section; total budget |
| `RELEVANCE_THRESHOLD` | 0.5 | evaluator pass mark (0–1 re-ranker score). Re-tune with `threshold_sweep` |
| `MAX_RETRIES` | 2 | rewrite → re-retrieve cycles |
| `ENABLE_CLARIFICATION` / `ENABLE_REVIEW` | true / true | the two HITL points |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` on the first question or during ingestion | Ollama set-up: Ollama is not running (start the app or `ollama serve`). Groq set-up: check `LLM_PROVIDER=groq` and `EMBEDDING_PROVIDER=huggingface` in `.env`. |
| `401 Invalid API Key` / `429 Too Many Requests` (Groq) | wrong `GROQ_API_KEY` in `.env` / free-tier limit reached: wait, or move the model that ran out to another one (limits are per model). |
| `model "nomic-embed-text" not found` / `"qwen2.5:3b" not found` | `ollama pull nomic-embed-text` / `ollama pull qwen2.5:3b` |
| `No corpus found` / `Vector store not found` | `python -m scripts.download_corpus`, then `python -m src.ingestion.ingest` |
| FIA download returns 403 or finds nothing | download the PDFs in a browser and use `--fia-from-dir` (see Setup step 3) |
| A Wikipedia title is listed under "failed" | fix the title in `config/sources.yaml` (copy it from the article URL) and run `python -m scripts.download_wikipedia --only "<Title>"` |
| A driver changed team during the season | edit the driver list in `config/sources.yaml`, re-download and re-ingest |
| Router keeps choosing the wrong collection | open the trace (the router's `reason` is in the event data); a wrong first choice is usually fixed by the retry, which searches all collections |
| Very slow / out of memory on 8 GB | close other apps; `FAST_LLM_MODEL=qwen2.5:1.5b`; `LLM_NUM_CTX=3072` with `TOP_K=3` |
| `ModuleNotFoundError: src` | run commands from the repository root |

---

## Team and contributions

Team **JARVIS**. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for module ownership, the branch/PR workflow and the review rota, and **[CHANGES.md](CHANGES.md)** for what changed when the project moved from the FastAPI docs to Formula 1.

| Member | GitHub | Owns |
|---|---|---|
| [Member A name] | @[username-A] | Data sources, ingestion & retrieval |
| [Member B name] | @[username-B] | Graph state, routing & edges |
| [Member C name] | @[username-C] | Self-correction loop, generation, citations & generation metrics |
| [Member D name] | @[username-D] | Human-in-the-loop, UI & tests |

---

## Data and model licences

* **Wikipedia** text is licensed **CC BY-SA 4.0**. Every answer links to the article it used (attribution). The downloaded HTML stays in `data/corpus/` (git-ignored).
* **FIA Formula 1 Regulations** © Fédération Internationale de l'Automobile, downloaded from fia.com for this educational project. Do not commit or redistribute the PDFs (`data/corpus/` is git-ignored).
* `qwen2.5:3b` is distributed under the Qwen Research licence (the 1.5B and 7B Qwen2.5 models are Apache-2.0). Check it suits your use, or switch models in `.env`.
* `nomic-embed-text`, `all-MiniLM-L6-v2`, `ms-marco-MiniLM-L6-v2`: Apache-2.0.
