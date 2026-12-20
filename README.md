# PEFT bonus: QLoRA fine-tuning of JARVIS's answer generator

**Goal.** Make the small local model (`qwen2.5:3b`, runs offline in Ollama) answer like the big
cloud model (Groq `gpt-oss-120b`): grounded only in the retrieved passages, with `[n]` citations,
and the exact "I don't know based on my F1 sources." sentence when the passages don't contain the answer.

**Method: knowledge distillation + QLoRA.**

| | |
|---|---|
| Student (fine-tuned) | `Qwen/Qwen2.5-3B-Instruct`, the same weights as Ollama's `qwen2.5:3b` |
| Teacher | Groq `openai/gpt-oss-120b` (+ `gpt-oss-20b` when the daily quota runs out) |
| PEFT method | LoRA, r = 16, alpha = 32, dropout 0.05, on q/k/v/o + gate/up/down projections (~1% of weights trainable) |
| Quantisation | base frozen in 4-bit NF4 with double quantisation (QLoRA), bf16 compute |
| Hardware | RTX 3050 Laptop, 4 GB VRAM (i7-11800H, 16 GB RAM) |
| Memory tricks | gradient checkpointing, paged 8-bit AdamW, batch 1 x 8 accumulation, loss computed on the answer tokens only (the 152k-vocab output layer runs on the answer positions only) |
| Training data | questions written by Groq from random chunks of **our** corpus, passages from **our** retriever (hybrid BM25 + dense + cross-encoder, `TOP_K=4`), answers by the teacher with **our** prompt (`src/prompts/generation.py`), invalid citations filtered out, ~12% "I don't know" negatives |
| Deployment | adapter merged into the base, converted to GGUF with llama.cpp's `convert_hf_to_gguf.py` (q8_0) and imported into Ollama as `jarvis-f1` (current Ollama no longer accepts LoRA adapters or quantises GGUF imports) |

## Results (RTX 3050 Laptop, 4 GB)

| | Base `qwen2.5:3b` | Fine-tuned `jarvis-f1` |
|---|---|---|
| Format OK (valid `[n]` citations or exact abstention) | 69% | **100%** |
| Answered questions with valid citations | 6 / 10 | **10 / 10** |
| Abstention agreement with the teacher | 92% | 92% |
| ROUGE-L F1 vs teacher | 0.577 | **0.663** |
| Seconds per answer (Ollama) | 1.6 (q4) | 2.9 (q8_0) |

13 held-out examples, never seen in training (`peft/output/comparison.md`, all answers in `comparison.json`).
Training: 115 examples, 3 epochs, 37 min, peak VRAM 3.13 GB; validation loss **0.954 -> 0.501** (`loss_curve.png`).

Honest limits: the held-out set is small; the fine-tuned model still makes occasional factual slips inside a
correctly cited answer (e.g. "five" instead of "four" consecutive poles), and it is slower mainly because this Ollama
version cannot quantise GGUF imports, so it runs as q8_0 instead of q4. The gain is in the *format/grounding behaviour*
the generator node depends on, not in new F1 knowledge (knowledge comes from retrieval).

## Run it

From the project folder (needs the app set up once with `run_jarvis.bat`, Ollama installed, and a Groq key in `.env`):

```bat
peft\run_peft.bat        :: menu: 1 setup, 2 data, 3 train, 4 export, 5 compare, A all
```

or step by step:

```bat
.venv\Scripts\python.exe peft\setup_gpu.py          :: 1. CUDA PyTorch + peft + bitsandbytes (one time)
.venv\Scripts\python.exe peft\make_dataset.py       :: 2. ~200 teacher examples (resumable, Ctrl+C safe)
.venv\Scripts\python.exe peft\train_lora.py         :: 3. QLoRA on the GPU, best adapter by validation loss
.venv\Scripts\python.exe peft\export_to_ollama.py   :: 4. merge + GGUF + Ollama model "jarvis-f1"
.venv\Scripts\python.exe peft\compare.py            :: 5. base vs fine-tuned table -> peft/output/comparison.md
```

Then start the app with the fine-tuned model: `run_jarvis.bat` and choose **3**, or `run_jarvis.bat 3`.

Full agentic pipeline evaluation with the fine-tuned generator (same question set as the main report):

```bat
set LLM_PROVIDER=ollama& set LLM_MODEL=jarvis-f1& set FAST_LLM_MODEL=qwen2.5:3b& set TOP_K=4& set CONTEXT_CHARS=0
.venv\Scripts\python.exe -m eval.run_eval
```

## Outputs (for the report)

* `peft/output/jarvis-f1-lora/`: the LoRA adapter (a few tens of MB) + `training_info.json`
* `peft/output/train_log.csv`, `peft/output/loss_curve.png`: training/validation loss
* `peft/output/comparison.md` / `.json`: base vs fine-tuned on held-out examples
* `peft/logs/*.log`: full console output of every step

## Notes

* The Groq free tier is limited per model **per day**. Step 2 stops cleanly when the quota is used
  up and continues from where it stopped next time. While it runs, the app's Groq mode shares the same quota.
* If step 3 runs out of GPU memory: `train_lora.py --max-len 1536`, or `--model Qwen/Qwen2.5-1.5B-Instruct`
  (then compare against `qwen2.5:1.5b`: `compare.py --models qwen2.5:1.5b,jarvis-f1`).
* Only the generator is fine-tuned; routing and query rewriting still use the base `qwen2.5:3b`.
* The course evaluation questions (`eval/questions.jsonl`) are never used for training.
