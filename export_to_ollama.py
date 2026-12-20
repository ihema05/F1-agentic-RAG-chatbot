"""Step 4: serve the fine-tuned model in Ollama as "jarvis-f1".

Default route (--method gguf, works with current Ollama versions):
  1. merge the LoRA weights into the fp16 base model on the CPU (W' = W + B*A * alpha/r);
  2. convert the merged model to GGUF with llama.cpp's convert_hf_to_gguf.py
     (llama.cpp's Python converters are downloaded once into peft/tools/, nothing is compiled);
  3. `ollama create jarvis-f1 -q q4_K_M` (4-bit, ~1.9 GB, same size/speed as qwen2.5:3b);
     if this Ollama cannot quantise GGUF imports, a q8_0 GGUF (~3.3 GB) is imported instead;
  4. quick test, then the temporary merged copy and big GGUF are deleted (the adapter stays).

Other routes: --method adapter (GGUF LoRA on top of qwen2.5:3b; older Ollama only, newer
versions answer "LoRA adapters are no longer supported") and --method merge (direct safetensors
import; needs an Ollama whose importer supports Qwen2).

Run:  .venv\\Scripts\\python.exe peft\\export_to_ollama.py
Then: run_jarvis.bat -> option 3, or `ollama run jarvis-f1`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from common import ADAPTER_DIR, BASE_MODEL, BASE_OLLAMA, OLLAMA_NAME, OUT_DIR, PEFT_DIR, banner, start_log

PY = sys.executable
TOOLS = PEFT_DIR / "tools"
LLAMA_DIR = TOOLS / "llama.cpp"
LLAMA_ZIP = "https://codeload.github.com/ggml-org/llama.cpp/zip/refs/heads/master"
GGUF_NAME = "jarvis-f1-lora.gguf"

ADAPTER_MODELFILE = f"""# JARVIS F1 assistant: {BASE_OLLAMA} + our QLoRA adapter (team JARVIS PEFT bonus)
FROM {BASE_OLLAMA}
ADAPTER ./{GGUF_NAME}
PARAMETER temperature 0
PARAMETER num_ctx 4096
"""

MERGED_MODELFILE = '''# JARVIS F1 assistant: merged Qwen2.5-3B-Instruct + QLoRA adapter
FROM ./merged
TEMPLATE """{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0
PARAMETER num_ctx 4096
'''


GGUF_MODELFILE = '''# JARVIS F1 assistant: Qwen2.5-3B-Instruct + merged QLoRA adapter (team JARVIS PEFT bonus)
FROM ./{gguf}
TEMPLATE """{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0
PARAMETER num_ctx 4096
'''


def find_ollama() -> str:
    exe = shutil.which("ollama")
    if exe:
        return exe
    guess = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if guess.exists():
        return str(guess)
    sys.exit("[X] ollama.exe not found. Install Ollama from https://ollama.com/download")


def run(cmd: list[str], **kw) -> int:
    print("> " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.call(cmd, **kw)


def ensure_base_in_ollama(ollama: str) -> None:
    if subprocess.call([ollama, "show", BASE_OLLAMA], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
        print(f"Pulling {BASE_OLLAMA} into Ollama (1.9 GB, one time)...")
        if run([ollama, "pull", BASE_OLLAMA]) != 0:
            sys.exit(f"[X] could not pull {BASE_OLLAMA}")


def ensure_llama_cpp() -> Path:
    """Download llama.cpp's Python converters once (no compiling needed)."""
    script = LLAMA_DIR / "convert_lora_to_gguf.py"
    # newer llama.cpp keeps the shared converter code in a conversion/ package
    if not script.exists() or not (LLAMA_DIR / "conversion" / "__init__.py").exists():
        shutil.rmtree(LLAMA_DIR, ignore_errors=True)
        TOOLS.mkdir(parents=True, exist_ok=True)
        zpath = TOOLS / "llama.cpp-master.zip"
        print("Downloading llama.cpp converter scripts from GitHub ...", flush=True)
        urllib.request.urlretrieve(LLAMA_ZIP, zpath)
        keep_dirs = ("gguf-py/", "conversion/")
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                rel = member.split("/", 1)[1] if "/" in member else ""
                top_level_py = rel.endswith(".py") and "/" not in rel
                if rel and not member.endswith("/") and (top_level_py or rel.startswith(keep_dirs)):
                    target = LLAMA_DIR / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(member))
        zpath.unlink(missing_ok=True)
    # the gguf package that matches these scripts
    # + sentencepiece: llama.cpp tries it first for Qwen, then falls back to the BPE tokenizer
    if run([PY, "-m", "pip", "install", "--quiet", str(LLAMA_DIR / "gguf-py"), "sentencepiece", "protobuf"]) != 0:
        sys.exit("[X] pip install of llama.cpp's gguf-py / sentencepiece failed")
    return script


def base_snapshot(base_id: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(base_id, allow_patterns=["*.json", "*.txt"])  # config only; weights already cached


def create_and_test(ollama: str, name: str, modelfile: Path, quant: str | None = None) -> None:
    cmd = [ollama, "create", name, "-f", str(modelfile)] + (["-q", quant] if quant else [])
    if run(cmd, cwd=modelfile.parent) != 0:
        sys.exit("[X] `ollama create` failed (see above).")
    test_model(ollama, name)


def test_model(ollama: str, name: str) -> None:
    print("\nQuick test:", flush=True)
    test = subprocess.run([ollama, "run", name, "In one sentence, who are you?"], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=600)
    print((test.stdout or "").strip() or (test.stderr or "").strip())
    if test.returncode != 0 or not test.stdout.strip():
        sys.exit("[X] Ollama created the model but it does not answer (see above).")


def via_adapter(ollama: str, adapter: Path, base_id: str, name: str) -> None:
    script = ensure_llama_cpp()
    gguf = OUT_DIR / GGUF_NAME
    cmd = [PY, str(script), "--outtype", "f16", "--outfile", str(gguf), "--base", base_snapshot(base_id), str(adapter)]
    if run(cmd) != 0 or not gguf.exists():
        sys.exit("[X] LoRA -> GGUF conversion failed (see above).")
    print(f"GGUF adapter: {gguf} ({gguf.stat().st_size / 2**20:.0f} MB)")
    ensure_base_in_ollama(ollama)
    modelfile = OUT_DIR / "Modelfile"
    modelfile.write_text(ADAPTER_MODELFILE, encoding="utf-8")
    create_and_test(ollama, name, modelfile)


def merge_adapter(adapter: Path, base_id: str) -> Path:
    """Merged fp16 model in peft/output/merged (re-used if newer than the adapter)."""
    merged = OUT_DIR / "merged"
    cfg = merged / "config.json"
    if cfg.exists() and cfg.stat().st_mtime > (adapter / "adapter_model.safetensors").stat().st_mtime:
        print(f"Re-using the merged model in {merged}")
        return merged
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {base_id} in fp16 on the CPU and merging {adapter.name} ...")
    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True,
                                                 use_kernels=False)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    shutil.rmtree(merged, ignore_errors=True)
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(merged)
    del model
    print(f"Merged model saved to {merged}")
    return merged


def via_gguf(ollama: str, adapter: Path, base_id: str, name: str, keep: bool) -> None:
    merged = merge_adapter(adapter, base_id)
    convert = ensure_llama_cpp().parent / "convert_hf_to_gguf.py"
    modelfile = OUT_DIR / "Modelfile"
    attempts = [("f16", "q4_K_M"), ("q8_0", None)]  # (GGUF type written by llama.cpp, Ollama -q)
    done = False
    for outtype, quant in attempts:
        gguf = OUT_DIR / f"jarvis-f1-{outtype}.gguf"
        if not gguf.exists():
            part = gguf.with_suffix(".part")  # renamed only after a successful conversion
            part.unlink(missing_ok=True)
            if run([PY, str(convert), str(merged), "--outtype", outtype, "--outfile", str(part)]) != 0 or not part.exists():
                part.unlink(missing_ok=True)
                sys.exit("[X] HF -> GGUF conversion failed (see above).")
            part.replace(gguf)
        print(f"GGUF: {gguf.name} ({gguf.stat().st_size / 2**30:.2f} GB)")
        modelfile.write_text(GGUF_MODELFILE.format(gguf=gguf.name), encoding="utf-8")
        cmd = [ollama, "create", name, "-f", str(modelfile)] + (["-q", quant] if quant else [])
        print("> " + " ".join(cmd), flush=True)
        res = subprocess.run(cmd, cwd=OUT_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = (res.stdout + res.stderr).strip()
        print("  " + "\n  ".join(out.splitlines()[-3:]), flush=True)
        if res.returncode == 0:
            done = True
            print(f"[OK] created {name} from {gguf.name}" + (f" quantised to {quant}" if quant else ""))
            break
        print(f"  -> trying the next option", flush=True)
    if not done:
        sys.exit("[X] `ollama create` failed for every option (see above).")
    test_model(ollama, name)
    if not keep:
        shutil.rmtree(merged, ignore_errors=True)
        for f in OUT_DIR.glob("jarvis-f1-*.gguf"):
            if f.name != GGUF_NAME:
                f.unlink(missing_ok=True)
        print("(temporary merged model and GGUF deleted: Ollama keeps its own copy; the adapter stays in "
              "peft/output/jarvis-f1-lora)")


def via_merge(ollama: str, adapter: Path, base_id: str, name: str, keep: bool) -> None:
    merged = merge_adapter(adapter, base_id)
    modelfile = OUT_DIR / "Modelfile"
    modelfile.write_text(MERGED_MODELFILE, encoding="utf-8")
    create_and_test(ollama, name, modelfile, quant="q4_K_M")
    if not keep:
        shutil.rmtree(merged, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=str(ADAPTER_DIR))
    p.add_argument("--name", default=OLLAMA_NAME)
    p.add_argument("--method", choices=["gguf", "adapter", "merge"], default="gguf")
    p.add_argument("--keep-merged", action="store_true")
    args = p.parse_args()

    start_log("4_export_to_ollama")
    banner(f"Step 4/5  Register the fine-tuned model in Ollama as '{args.name}' ({args.method} route)")
    adapter = Path(args.adapter)
    if not (adapter / "adapter_config.json").exists():
        sys.exit("[X] No adapter found. Run step 3 first: .venv\\Scripts\\python.exe peft\\train_lora.py")
    base_id = json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"] or BASE_MODEL
    ollama = find_ollama()

    if args.method == "gguf":
        via_gguf(ollama, adapter, base_id, args.name, args.keep_merged)
    elif args.method == "adapter":
        via_adapter(ollama, adapter, base_id, args.name)
    else:
        via_merge(ollama, adapter, base_id, args.name, args.keep_merged)
    banner(f"Step 4 done: Ollama model '{args.name}' is ready (run_jarvis.bat -> option 3)")


if __name__ == "__main__":
    main()
