"""Shared paths and helpers for the PEFT (QLoRA) bonus pipeline.

Pipeline (run from the project root, or use peft\\run_peft.bat):
  1. python peft/setup_gpu.py        CUDA PyTorch + peft + bitsandbytes into .venv
  2. python peft/make_dataset.py     distil Groq (teacher) answers on our own retrieved passages
  3. python peft/train_lora.py       QLoRA fine-tune of Qwen2.5-3B-Instruct on the RTX GPU
  4. python peft/export_to_ollama.py merge the adapter and register it in Ollama as "jarvis-f1"
  5. python peft/compare.py          base qwen2.5:3b vs jarvis-f1 on the held-out split
"""
from __future__ import annotations

import datetime as _dt
import os
import sys
from pathlib import Path

PEFT_DIR = Path(__file__).resolve().parent
ROOT = PEFT_DIR.parent
DATA_DIR = PEFT_DIR / "data"
OUT_DIR = PEFT_DIR / "output"
LOG_DIR = PEFT_DIR / "logs"

RAW_FILE = DATA_DIR / "raw.jsonl"          # every generated example (resumable)
TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"

# Student model. Same weights as Ollama's "qwen2.5:3b", so base vs fine-tuned is a fair comparison.
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BASE_OLLAMA = "qwen2.5:3b"
ADAPTER_DIR = OUT_DIR / "jarvis-f1-lora"
OLLAMA_NAME = "jarvis-f1"

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _Tee:
    """Print to the console AND append to a log file (the console stays readable live)."""

    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_log(step: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"{step}.log"
    sys.stdout = _Tee(sys.stdout, path)
    sys.stderr = _Tee(sys.stderr, path)
    print(f"\n===== {step} started {_dt.datetime.now():%Y-%m-%d %H:%M:%S} (log: {path.relative_to(ROOT)}) =====", flush=True)
    return path


def banner(text: str) -> None:
    print("\n" + "=" * 78 + f"\n  {text}\n" + "=" * 78, flush=True)
