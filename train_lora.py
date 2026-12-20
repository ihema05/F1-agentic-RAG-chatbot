"""Step 3: QLoRA fine-tuning of Qwen2.5-3B-Instruct on a 4 GB RTX 3050.

PEFT method: LoRA adapters (rank 16) on all attention + MLP projections of a 4-bit (NF4)
quantised, frozen base model = QLoRA (Dettmers et al., 2023). Only ~1% of the weights train.

Why it fits in 4 GB of VRAM:
  * base weights in 4-bit NF4 (~2.0 GB incl. the bf16 embedding), double quantisation;
  * gradient checkpointing (recompute activations instead of storing them);
  * paged 8-bit AdamW for the LoRA weights;
  * the loss is computed ONLY on the answer tokens: we run the transformer body, keep the hidden
    states of the answer positions and apply the 152k-word output layer to those only. A normal
    causal-LM forward would build a (2048 x 151,936) logits matrix (~1.2 GB in fp32) for the
    prompt too, which is what makes a 3B model run out of memory on 4 GB cards.
  * batch size 1 + gradient accumulation (effective batch 8).

The prompt tokens (system prompt + retrieved passages + question) are context only; the model
is trained to produce the teacher's grounded, cited answer.

Run:  .venv\\Scripts\\python.exe peft\\train_lora.py            (defaults are tuned for 4 GB)
      .venv\\Scripts\\python.exe peft\\train_lora.py --model Qwen/Qwen2.5-1.5B-Instruct   (if 3B runs out of memory)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

from common import ADAPTER_DIR, BASE_MODEL, OUT_DIR, ROOT, TRAIN_FILE, VAL_FILE, banner, start_log


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=2048, help="examples longer than this are skipped")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=10, help="optimizer steps between validation runs")
    p.add_argument("--out", default=str(ADAPTER_DIR))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    start_log("3_train_lora")
    banner(f"Step 3/5  QLoRA fine-tuning of {args.model}")

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        sys.exit("[X] PyTorch does not see the GPU. Run step 1 first: .venv\\Scripts\\python.exe peft\\setup_gpu.py")
    if not TRAIN_FILE.exists():
        sys.exit("[X] No training data. Run step 2 first: .venv\\Scripts\\python.exe peft\\make_dataset.py")
    import bitsandbytes as bnb

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name}, {gpu.total_memory / 2**30:.1f} GB | torch {torch.__version__}")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # ---------------- data ----------------
    tok = AutoTokenizer.from_pretrained(args.model)
    end_text = tok.eos_token if tok.eos_token == "<|im_end|>" else "<|im_end|>"

    def encode(example: dict):
        msgs = example["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(msgs[-1]["content"] + end_text, add_special_tokens=False)["input_ids"]
        return p_ids, a_ids

    def prepare(rows: list[dict], name: str):
        out, skipped = [], 0
        for r in rows:
            p_ids, a_ids = encode(r)
            if len(p_ids) + len(a_ids) > args.max_len:
                skipped += 1
                continue
            out.append((p_ids, a_ids))
        lens = sorted(len(a) + len(b) for a, b in out) or [0]
        print(f"{name}: {len(out)} examples (skipped {skipped} longer than {args.max_len} tokens), "
              f"tokens median {lens[len(lens) // 2]}, max {lens[-1]}")
        return out

    train = prepare(load_jsonl(TRAIN_FILE), "train")
    val = prepare(load_jsonl(VAL_FILE), "val") if VAL_FILE.exists() else []
    if not train:
        sys.exit("[X] No usable training examples.")

    # ---------------- model ----------------
    print(f"Loading {args.model} in 4-bit NF4 (first run downloads it from Hugging Face)...")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb_cfg, dtype=dtype,
                                                 device_map={"": 0}, low_cpu_mem_usage=True,
                                                 use_kernels=False)  # hub kernels need Triton (Linux only)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    base = model.get_base_model()  # Qwen2ForCausalLM with the LoRA layers injected
    print(f"VRAM after loading: {torch.cuda.memory_allocated() / 2**30:.2f} GB")

    def answer_loss(p_ids: list[int], a_ids: list[int]):
        ids = torch.tensor([p_ids + a_ids], device="cuda")
        with torch.autocast("cuda", dtype=dtype):
            hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
            h = hidden[:, len(p_ids) - 1 : -1, :]  # positions that predict the answer tokens
            logits = base.lm_head(h).float()
        target = ids[:, len(p_ids):]
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))

    @torch.no_grad()
    def evaluate() -> float:
        if not val:
            return float("nan")
        model.eval()
        total, n = 0.0, 0
        for p_ids, a_ids in val:
            total += answer_loss(p_ids, a_ids).item() * len(a_ids)
            n += len(a_ids)
        model.train()
        return total / max(1, n)

    params = [q for q in model.parameters() if q.requires_grad]
    optim = bnb.optim.PagedAdamW8bit(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / args.grad_accum)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=max(1, int(0.06 * total_steps)),
                                            num_training_steps=total_steps)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "train_log.csv"
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    log.writerow(["step", "epoch", "train_loss", "val_loss", "lr", "peak_vram_gb", "minutes"])

    print(f"\nTraining: {len(train)} examples x {args.epochs} epochs = {total_steps} optimizer steps "
          f"(effective batch {args.grad_accum}), lr {args.lr}, LoRA r={args.rank} alpha={args.alpha}")
    v0 = evaluate()
    print(f"Validation loss BEFORE fine-tuning: {v0:.4f}")
    log.writerow([0, 0, "", f"{v0:.4f}", 0, f"{torch.cuda.max_memory_allocated() / 2**30:.2f}", 0])
    best = v0 if val else float("inf")

    model.train()
    t0 = time.time()
    step, micro, running, ooms = 0, 0, [], 0
    order = list(range(len(train)))
    while step < total_steps:
        random.shuffle(order)
        for idx in order:
            p_ids, a_ids = train[idx]
            try:
                loss = answer_loss(p_ids, a_ids)
                (loss / args.grad_accum).backward()
                running.append(loss.item())
            except torch.cuda.OutOfMemoryError:
                ooms += 1
                optim.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"  [OOM] skipped an example of {len(p_ids) + len(a_ids)} tokens ({ooms} so far)", flush=True)
                if ooms > max(5, len(train) // 20):
                    sys.exit("[X] Too many out-of-memory errors. Re-run with --max-len 1536, "
                             "or use --model Qwen/Qwen2.5-1.5B-Instruct")
                continue
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            mins = (time.time() - t0) / 60
            tl = sum(running) / len(running)
            running = []
            eta = mins / step * (total_steps - step)
            peak = torch.cuda.max_memory_allocated() / 2**30
            line = (f"step {step:4d}/{total_steps}  epoch {step / steps_per_epoch:4.2f}  train_loss {tl:.4f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  peak VRAM {peak:.2f} GB  {mins:5.1f} min (ETA {eta:4.1f} min)")
            vl = ""
            if step % args.eval_every == 0 or step == total_steps:
                v = evaluate()
                vl = f"{v:.4f}"
                line += f"  val_loss {v:.4f}"
                if val and v < best:
                    best = v
                    model.save_pretrained(out_dir)
                    tok.save_pretrained(out_dir)
                    line += "  [saved best]"
            print(line, flush=True)
            log.writerow([step, f"{step / steps_per_epoch:.2f}", f"{tl:.4f}", vl, f"{sched.get_last_lr()[0]:.2e}", f"{peak:.2f}", f"{mins:.1f}"])
            log_file.flush()
            if step >= total_steps:
                break

    if not val:  # no validation split: keep the final weights
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
    log_file.close()
    info = {"base_model": args.model, "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout, "lr": args.lr,
            "epochs": args.epochs, "train_examples": len(train), "val_examples": len(val), "max_len": args.max_len,
            "val_loss_before": round(v0, 4), "best_val_loss": round(best, 4), "oom_skipped": ooms,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "minutes": round((time.time() - t0) / 60, 1), "gpu": gpu.name}
    (out_dir / "training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    plot_curve(log_path, OUT_DIR / "loss_curve.png")
    banner(f"Step 3 done: adapter saved to {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")
    print(json.dumps(info, indent=2))


def plot_curve(csv_path: Path, png_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: skipping the loss plot; the numbers are in train_log.csv)")
        return
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    tr = [(int(r["step"]), float(r["train_loss"])) for r in rows if r["train_loss"]]
    va = [(int(r["step"]), float(r["val_loss"])) for r in rows if r["val_loss"]]
    plt.figure(figsize=(7, 4))
    if tr:
        plt.plot(*zip(*tr), label="train loss")
    if va:
        plt.plot(*zip(*va), marker="o", label="validation loss")
    plt.xlabel("optimizer step")
    plt.ylabel("cross-entropy (answer tokens)")
    plt.title("JARVIS QLoRA fine-tuning")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    print(f"Loss curve saved to {png_path}")


if __name__ == "__main__":
    main()
