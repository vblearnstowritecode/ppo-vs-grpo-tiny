"""
Day 6 Experiment: Racing llama.cpp (C++ / CUDA, 4-bit & 8-bit GGUF)
against Day 5's Eager PyTorch (fp16) on the EXACT same model & Tesla T4 GPU!

Model: SmolLM2-1.7B-Instruct (bartowski GGUF mirror)
Tests (matching Day 5's 512-token Prefill & 64-token Decode):
  1. llama.cpp GPU (Q8_0,   8-bit, 1.82 GB) -> -ngl 99 (all 24 layers on T4)
  2. llama.cpp GPU (Q4_K_M, 4-bit, 1.06 GB) -> -ngl 99 (all 24 layers on T4)
  3. llama.cpp CPU (Q4_K_M, 4-bit, 1.06 GB) -> -ngl 0  (CPU-only baseline)
"""

import os
import subprocess
import time
from huggingface_hub import hf_hub_download

REPO_ID = "bartowski/SmolLM2-1.7B-Instruct-GGUF"
FILES = {
    "Q8_0": "SmolLM2-1.7B-Instruct-Q8_0.gguf",
    "Q4_K_M": "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
}


def run_cmd(cmd, cwd=None):
    print(f"$ {cmd}")
    proc = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        print("STDOUT:", proc.stdout[-1000:])
        print("STDERR:", proc.stderr[-1000:])
        raise RuntimeError(f"Command failed: {cmd}")
    return proc.stdout


PREBUILT_URL = (
    "https://github.com/hybridgroup/llama-cpp-builder/releases/download/"
    "b13171/llama-b13171-bin-ubuntu-cuda-x64.tar.gz"
)


def get_llama_bench():
    """Download prebuilt Ubuntu x64 CUDA llama.cpp binaries (~5 seconds, zero compiling!)."""
    out_dir = "/content/llama-bin"
    os.makedirs(out_dir, exist_ok=True)
    # Check if already extracted
    for root, _, files in os.walk(out_dir):
        if "llama-bench" in files:
            return os.path.join(root, "llama-bench")

    t0 = time.time()
    print("Downloading prebuilt llama.cpp CUDA binary...")
    run_cmd(f"curl -L -sS {PREBUILT_URL} -o /content/llama-cuda.tar.gz")
    run_cmd(f"tar -xzf /content/llama-cuda.tar.gz -C {out_dir}")

    for root, _, files in os.walk(out_dir):
        if "llama-bench" in files:
            bench_bin = os.path.join(root, "llama-bench")
            os.chmod(bench_bin, 0o755)
            print(f"Ready in {time.time() - t0:.1f}s -> {bench_bin}\n")
            return bench_bin

    raise RuntimeError("llama-bench binary not found in archive!")


def main():
    print(run_cmd("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"))

    # 1. Grab prebuilt llama-bench with CUDA (5 seconds!)
    bench_bin = get_llama_bench()
    bin_dir = os.path.dirname(bench_bin)
    env_prefix = f"LD_LIBRARY_PATH={bin_dir}:${{LD_LIBRARY_PATH:-}}"

    # 2. Download Q8_0 (8-bit) and Q4_K_M (4-bit) GGUF files
    paths = {}
    for label, fname in FILES.items():
        print(f"Downloading {fname}...")
        p = hf_hub_download(repo_id=REPO_ID, filename=fname)
        size_gb = os.path.getsize(p) / (1024**3)
        print(f"  -> {label}: {size_gb:.2f} GB")
        paths[label] = p

    print("\n================ RUNNING LLAMA-BENCH (p=512, n=64) ================\n")

    # 3. Benchmark Q8_0 on T4 GPU (-ngl 99)
    print("--- [1] llama.cpp T4 GPU: Q8_0 (8-bit, ~1.82 GB) ---")
    print(run_cmd(f"{env_prefix} {bench_bin} -m {paths['Q8_0']} -p 512 -n 64 -ngl 99 -r 3"))

    # 4. Benchmark Q4_K_M on T4 GPU (-ngl 99)
    print("--- [2] llama.cpp T4 GPU: Q4_K_M (4-bit, ~1.06 GB) ---")
    print(run_cmd(f"{env_prefix} {bench_bin} -m {paths['Q4_K_M']} -p 512 -n 64 -ngl 99 -r 3"))

    # 5. Benchmark Q4_K_M on CPU only (-ngl 0) for contrast
    print("--- [3] llama.cpp CPU ONLY: Q4_K_M (4-bit, ~1.06 GB) ---")
    print(run_cmd(f"{env_prefix} {bench_bin} -m {paths['Q4_K_M']} -p 512 -n 64 -ngl 0 -r 1"))

    print("Reference from Day 5 (Eager PyTorch fp16, 3.19 GB, T4 GPU):")
    print("  Prefill (512 tok): 5,074 tok/s | Decode (batch=1): 27.2 tok/s")


if __name__ == "__main__":
    main()
