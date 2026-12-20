# CHANGES: FastAPI docs assistant → JARVIS (Formula 1)

The architecture is unchanged: same LangGraph nodes, edges, loops and both HITL interrupts. `docs/graph.mmd`, generated from the compiled graph, is byte-for-byte identical to the FastAPI version. Only what the new topic needed was changed: data, sources, router, prompts, citations, examples, tests and docs.

## Unchanged (22 files)

`src/graph/builder.py`, `src/graph/edges.py`, `src/graph/runner.py`, `src/graph/nodes/_common.py`, `src/graph/nodes/__init__.py`, `src/llm.py`, `src/retrieval/reranker.py`, `src/prompts/judge.py`, `eval/threshold_sweep.py`, `eval/__init__.py`, `docs/graph.mmd`, `.gitignore`, `pytest.ini`, all `__init__.py` / `.gitkeep` files.

## New files

| File | Why |
|---|---|
| `config/sources.yaml` | The list of documents is now a **config file**: FIA sections to download, and Wikipedia articles grouped by collection (an article can be in several). Add a title → re-download → re-ingest. |
| `scripts/download_fia.py` | Reads the FIA regulations listing (all `?page=N` pages), keeps the configured season, picks the **latest issue** of Sections A–E, and stores issue number, issue date, URL and download date in `manifest.json`. `--from-dir` for PDFs saved by hand if fia.com blocks scripts. |
| `scripts/download_wikipedia.py` | One MediaWiki API (`action=parse`) request per article, not a dump. It saves the HTML plus title, URL, revision and **download date**, and reports titles that failed. |
| `src/ingestion/sources.py` | Reads `config/sources.yaml` for the scripts and the loader. |
| `src/ingestion/fia_pdf.py` | PDF → Markdown with one heading per article (`B7`, `B7.2`). Removes running headers/footers and contents pages, ignores cross-references, and records each article's page for `#page=N` links. |
| `src/ingestion/wiki_html.py` | Wikipedia HTML → Markdown. Keeps **tables and infoboxes** (champions, records and the grid live there), expands rowspans, and drops references, navboxes and "External links"-type sections. Each article is capped at `max_chars`. |
| `src/citations.py` | Code-generated **Sources footer** (FIA section + article + issue + date + page, or Wikipedia article + section + download date) and the **"as of &lt;download date&gt;"** rule for facts that change. A 3B model cannot be trusted to copy these exactly. |
| `tests/test_parsers.py` | Tests for both parsers and the chunker on synthetic FIA/Wikipedia inputs. |
| `CHANGES.md` | This file. |

## Changed files

| File | What changed and why |
|---|---|
| `src/config.py` | `COLLECTIONS` (the 4 data sources); `COLLECTION_PREFIX` replaces `COLLECTION_NAME`; `SOURCES_FILE`; embeddings default to **`nomic-embed-text` via Ollama** (MiniLM reads only 256 tokens, but chunks are now ~450); `CHUNK_SIZE` 1000→1800, `CHUNK_OVERLAP` 150→200 (target 400–800 tokens). |
| `src/ingestion/loader.py` | Rewritten: loads FIA PDFs + Wikipedia HTML from their manifests, with the metadata needed for routing and citations (collection, issue, issue date, download date). One Document per collection. Corpus size report in pages. |
| `src/ingestion/chunker.py` | Same two-stage strategy; section keys are now `doc_id#anchor`; adds `article` + `page` for FIA chunks and links to the exact section or page. |
| `src/ingestion/vectorstore.py` | **4 separate Chroma collections** instead of one with a metadata filter; nomic task prefixes (`search_document:` / `search_query:`) and normalised vectors. |
| `src/ingestion/ingest.py` | Per-collection stats, corpus size in pages (warning above 1,000), FIA issues and Wikipedia dates saved for the UI. |
| `src/retrieval/retriever.py` | Searches the collection the router chose, or all 4 (embeds the query once, merges, de-duplicates). Passes citation metadata through. Re-ranking unchanged. |
| `src/graph/state.py` | `Source` = `fia_rules` / `teams_drivers` / `history` / `cars_circuits` / `all`. |
| `src/graph/nodes/router.py` | Validates the new source names; F1 default clarifying question. |
| `src/graph/nodes/generate.py` | Passage headers show FIA issue / Wikipedia date; after generation, code appends the Sources footer and the "as of" date when needed. |
| `src/graph/nodes/evaluator.py` | `check_answer` ignores the code-added footer, so it cannot hide a missing citation. |
| `src/graph/nodes/hitl.py` | Review payload includes full citations; wording for the "race engineer" reviewer. |
| `src/graph/nodes/retrieval.py`, `rewrite.py`, `direct.py` | Wording only ("collection" instead of "section"). |
| `src/prompts/router.py` | F1 router: short rules, JSON output, **16 few-shot examples** covering every collection, the 3 vague examples (one clarifying question each), small talk, other sports, homework and coding. |
| `src/prompts/generation.py` | JARVIS persona, 6 short rules + 1 worked example, "as of" rule, F1 refusal text and small-talk prompt. |
| `src/prompts/queries.py` | Decomposition / rewrite / HyDE prompts use F1 and FIA vocabulary. |
| `scripts/download_corpus.py` | Now runs both downloaders and prints the corpus size. |
| `ui/app.py`, `ui/components.py`, `.streamlit/config.toml` | JARVIS branding, collection badges, race-engineer review panel, full citations in Sources, corpus dates in the sidebar, sample queries per branch (clear / vague / off-topic). |
| `eval/questions.jsonl` | 36 F1 questions: 20 clear (5 per collection, with `expected_source`), 2 complex, 3 vague, 2 not in the sources, 4 small talk, 5 off-topic. |
| `eval/run_eval.py` | Adds **data-source (collection) accuracy** + confusion matrix. |
| `eval/judge.py` | Strips the Sources footer before judging faithfulness/groundedness. |
| `eval/label_helper.py`, `eval/metrics.py` | Section-key examples for FIA/Wikipedia. |
| `tests/conftest.py`, `tests/test_graph_flow.py`, `tests/test_units.py` | Fake LLM/retriever for F1. Tests for every collection, the 3 vague questions, off-topic and small talk, citations and "as of" dates, FIA title/file-name parsing and latest-issue selection, and `sources.yaml` validity. 40 tests (was 14). |
| `requirements.txt` | + `pypdf`, `beautifulsoup4`, `PyYAML`. |
| `.env.example` | New embedding, collection and chunking defaults. |
| `README.md`, `CONTRIBUTING.md` | Rewritten for JARVIS / F1; ownership rebalanced across the 4 members to include the new files. |

## Removed

`docs/architecture.png` (it showed the FastAPI pipeline). The README's Mermaid diagram replaces it.

## Update 2: Groq, better answers, new look

| File | Change |
|---|---|
| `src/llm.py` | Groq support with retries; retired Groq model names (Llama 3.x) map to `openai/gpt-oss-120b` / `gpt-oss-20b`; `resolve_model()` for the UI. |
| `src/retrieval/bm25.py` (new) | BM25 keyword index built from the chunks already in Chroma. |
| `src/retrieval/retriever.py` | Hybrid dense + BM25 candidates; one passage per section; small-to-big widening to the whole section within a context budget. |
| `src/config.py` | `TOP_K` 5, `CONTEXT_CHARS` 4500, `CONTEXT_TOTAL_CHARS` 16000 with Groq; `USE_BM25`; `LLM_MAX_RETRIES`. |
| `src/prompts/generation.py` | Lists must contain every item; tables are read row by row; FIA passages preferred for rules. |
| `src/citations.py` | Cleaner "As of <date>" prefix (own line before lists). |
| `ui/app.py`, `ui/components.py`, `.streamlit/config.toml` | Dark F1 theme, route/source/status pills, answer with linked Sources, race-engineer review card, clickable sample questions, dark workflow graph, real model names in the sidebar. |
| `run_jarvis.bat` (new) | One-click setup + start; re-uses the Anaconda base environment (`--system-site-packages`), so PyTorch is not downloaded again. |
| `tests/test_units.py` | BM25 and overlap-merge tests (42 tests). |


## Update 3: UI/UX redesign

Streamlit stays, and the API, RAG pipeline, graph and chat history are unchanged. Every button calls the real agent; nothing is mocked.

| File | Change |
|---|---|
| `ui/app.py` | Rewritten: chat-assistant layout (sidebar with New chat, history and Settings; welcome screen with 4 suggestion cards; Copy / Regenerate / 👍 👎 under answers; thinking indicator; error card with Try again; Settings dialog; Developer dashboard view). |
| `ui/components.py` | New design system: dark/light tokens, red glow on hover and focus, ChatGPT-style user bubbles, source chips, checkered-flag wordmark and animated racing line, responsive rules (phones), `prefers-reduced-motion`. Copy-to-clipboard runs in the browser. Streamlit's own theme follows Dark/Light. |
| `ui/dev.py` (new) | Developer dashboard: Overview, Response (latency, tokens, prompt, raw reply), Retrieval (scores), Workflow, Errors, Feedback. |
| `ui/telemetry.py` (new) | Token usage per model (`get_usage_metadata_callback`), error log and feedback log as JSON lines in `data/logs/`; anything that looks like an API key is masked. |
| `ui/prefs.py` (new) | User settings in `data/ui_settings.json`; "ask clarifying questions" switches `ENABLE_CLARIFICATION` at run time. |
| `ui/history.py` | Timestamps with microseconds, so two chats saved in the same second keep their order (fixed a flaky test). |
| `src/graph/nodes/generate.py` | The trace event now keeps the prompt and the raw reply (for the dashboard). |
| `tests/test_units.py` | Tests for settings, log masking and token tracking. |

Not included because the backend does not support them: file attachments, streaming token-by-token output, choosing the model from the UI.

## Update 4: welcome page and motion

| File | Change |
|---|---|
| `ui/landing.py` (new) | Welcome page: start lights, original podium scene (anonymous drivers, trophy, champagne, confetti), racing car, topic cards that ask a real question, real index numbers, "race weekend" steps. |
| `ui/components.py` | Original F1 car illustration (spinning wheels) in the logo, the welcome track, the thinking indicator and a scroll-progress track; scroll reveal, card tilt, click effects. |
| `ui/app.py` | Opens on the welcome page; Settings can turn it off or open it again. |
| `ui/prefs.py` | New setting `intro`. |
