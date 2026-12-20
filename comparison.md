# PEFT comparison: base vs fine-tuned generator

Held-out examples: 13 (never seen in training). Reference = Groq teacher answer.

| Model | Format OK | Valid citations | Abstention agreement | ROUGE-L F1 | Sec / answer |
|---|---|---|---|---|---|
| `qwen2.5:3b` | 69% | 46% | 92% | 0.577 | 1.6 |
| `jarvis-f1` | 100% | 77% | 92% | 0.663 | 2.9 |

Training: `{   "base_model": "Qwen/Qwen2.5-3B-Instruct",   "rank": 16,   "alpha": 32,   "dropout": 0.05,   "lr": 0.0002,   "epochs": 3,   "train_examples": 115,   "val_examples": 11,   "max_len": 2048,   "val_loss_before": 0.9537,   "best_val_loss": 0.5011,   "oom_skipped": 0,   "peak_vram_gb": 3.13,   "minutes": 36.9,   "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU" }`
