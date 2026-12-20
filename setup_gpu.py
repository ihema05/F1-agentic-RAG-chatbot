"""Step 1: make the project's .venv able to train on the NVIDIA GPU.

The app's .venv has the CPU-only PyTorch build. QLoRA needs the CUDA build, so this script
swaps ONLY torch (everything else in .venv is reused) and adds the three small PEFT packages
(peft, bitsandbytes, accelerate). The CUDA build still runs on a CPU, so the app keeps working.

Run:  .venv\\Scripts\\python.exe peft\\setup_gpu.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys

from common import PEFT_DIR, banner, start_log

PY = sys.executable
# (pip index tag, minimum CUDA version the NVIDIA driver must support), newest first
TORCH_INDEXES = [("cu130", 13.0), ("cu128", 12.8), ("cu126", 12.6), ("cu118", 11.8)]


def run(cmd: list[str]) -> int:
    print("> " + " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def torch_has_cuda() -> bool:
    code = "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    return subprocess.call([PY, "-c", code], stderr=subprocess.DEVNULL) == 0


def driver_cuda_version() -> float:
    smi = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0.0
    print(out, flush=True)
    match = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", out)
    return float(match.group(1)) if match else 0.0


def main() -> None:
    start_log("1_setup_gpu")
    banner("Step 1/5  GPU set-up (CUDA PyTorch + peft + bitsandbytes)")
    print(f"Python: {PY}")

    cuda = driver_cuda_version()
    if cuda == 0.0:
        sys.exit("[X] nvidia-smi not found or no NVIDIA driver. Install/update the NVIDIA driver and re-run.")
    print(f"NVIDIA driver supports CUDA up to {cuda}")

    if torch_has_cuda():
        print("[OK] PyTorch in .venv already sees the GPU - not downloading it again.")
    else:
        print("PyTorch in .venv is the CPU-only build. Replacing it with the CUDA build (about 2.5-3 GB, one time)...")
        run([PY, "-m", "pip", "uninstall", "-y", "torch"])
        installed = False
        for tag, needs in TORCH_INDEXES:
            if cuda + 1e-6 < needs:
                continue
            print(f"\nTrying PyTorch for {tag} ...")
            if run([PY, "-m", "pip", "install", "torch", "--index-url", f"https://download.pytorch.org/whl/{tag}"]) == 0 \
                    and torch_has_cuda():
                installed = True
                break
        if not installed:
            print("[X] Could not install a CUDA PyTorch build. Restoring the CPU build so the app still works.")
            run([PY, "-m", "pip", "install", "torch"])
            sys.exit(1)
        print("[OK] CUDA PyTorch installed.")

    print("\nInstalling the PEFT packages (small)...")
    if run([PY, "-m", "pip", "install", "-r", str(PEFT_DIR / "requirements-peft.txt")]) != 0:
        sys.exit("[X] pip install of the PEFT packages failed (see above).")

    check = (
        "import torch, peft, bitsandbytes, accelerate, transformers\n"
        "p = torch.cuda.get_device_properties(0)\n"
        "print(f'torch {torch.__version__} | GPU: {p.name} | VRAM {p.total_memory/2**30:.1f} GB | bf16: {torch.cuda.is_bf16_supported()}')\n"
        "print(f'transformers {transformers.__version__} | peft {peft.__version__} | bitsandbytes {bitsandbytes.__version__} | accelerate {accelerate.__version__}')\n"
        "x = torch.randn(256, 256, device='cuda'); print('CUDA matmul OK:', float((x @ x).sum()) == float((x @ x).sum()))\n"
    )
    if run([PY, "-c", check]) != 0:
        sys.exit("[X] Verification failed (see above).")
    banner("Step 1 done: the GPU is ready for QLoRA")


if __name__ == "__main__":
    main()
