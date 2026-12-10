"""
Day 5 Experiment: Proving LLM Decode is Memory-Bandwidth Bound on a Tesla T4 GPU.

We benchmark HuggingFaceTB/SmolLM2-1.7B-Instruct (~3.4 GB in fp16) across 4 tests:
  1. Prefill (512 prompt tokens in parallel) -> compute-bound (blazing fast!)
  2. Decode batch=1 (fp16, 3.4 GB weights)   -> memory-bound (slow!)
  3. Decode batch=16 (fp16, 16 users at once)-> ~10x higher throughput!
  4. Decode batch=1 (fp32, 6.8 GB weights)   -> ~2x slower because 2x bytes hauled!
"""

import gc
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "HuggingFaceTB/SmolLM2-1.7B-Instruct"


def measure_prefill(model, input_ids):
    """Time one forward pass over a long prompt (Prefill = all tokens in parallel)."""
    # Warmup
    with torch.no_grad():
        _ = model(input_ids=input_ids, use_cache=True)
    torch.cuda.synchronize()

    iters = 5
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            _ = model(input_ids=input_ids, use_cache=True)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters
    total_tokens = input_ids.numel()
    return elapsed * 1000.0, total_tokens / elapsed


def measure_decode(model, prompt_ids, new_tokens=64):
    """Time generating new_tokens one-by-one using KV cache (Decode)."""
    batch_size = prompt_ids.shape[0]
    # Warmup
    with torch.no_grad():
        _ = model.generate(
            input_ids=prompt_ids,
            max_new_tokens=8,
            min_new_tokens=8,
            do_sample=False,
            use_cache=True,
        )
    torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(
            input_ids=prompt_ids,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            use_cache=True,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    total_gen_tokens = batch_size * new_tokens
    ms_per_step = (elapsed / new_tokens) * 1000.0
    toks_per_sec = total_gen_tokens / elapsed
    return ms_per_step, toks_per_sec


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}\n")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # --- Load fp16 model (~3.4 GB) ---
    print(f"Loading {MODEL_NAME} in fp16...")
    model_fp16 = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16, device_map="cuda"
    ).eval()
    fp16_gb = sum(p.numel() * p.element_size() for p in model_fp16.parameters()) / (1024**3)
    print(f"fp16 weight size: {fp16_gb:.2f} GB\n")

    # 1. Prefill: 512 tokens in parallel
    prefill_ids = torch.randint(100, 10000, (1, 512), device="cuda")
    pf_ms, pf_tps = measure_prefill(model_fp16, prefill_ids)
    print(f"[1] Prefill (512 tokens, fp16)   : {pf_ms:6.1f} ms total | {pf_tps:7.0f} tok/s")

    # 2. Decode batch=1 (fp16)
    dec1_ids = torch.randint(100, 10000, (1, 32), device="cuda")
    d1_ms, d1_tps = measure_decode(model_fp16, dec1_ids, new_tokens=64)
    eff_bw_1 = fp16_gb / (d1_ms / 1000.0)
    print(f"[2] Decode batch=1  (fp16, 3.4GB): {d1_ms:6.1f} ms/step  | {d1_tps:7.1f} tok/s | Effective BW: {eff_bw_1:.0f} GB/s")

    # 3. Decode batch=16 (fp16)
    dec16_ids = torch.randint(100, 10000, (16, 32), device="cuda")
    d16_ms, d16_tps = measure_decode(model_fp16, dec16_ids, new_tokens=64)
    print(f"[3] Decode batch=16 (fp16, 3.4GB): {d16_ms:6.1f} ms/step  | {d16_tps:7.1f} tok/s  ({d16_tps/d1_tps:.1f}x total throughput!)")

    del model_fp16
    gc.collect()
    torch.cuda.empty_cache()

    # --- Load fp32 model (~6.8 GB = 2x weight bytes!) ---
    print(f"\nLoading {MODEL_NAME} in fp32 (2x weight bytes)...")
    model_fp32 = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float32, device_map="cuda"
    ).eval()
    fp32_gb = sum(p.numel() * p.element_size() for p in model_fp32.parameters()) / (1024**3)
    d1_fp32_ms, d1_fp32_tps = measure_decode(model_fp32, dec1_ids, new_tokens=64)
    eff_bw_32 = fp32_gb / (d1_fp32_ms / 1000.0)
    print(f"[4] Decode batch=1  (fp32, 6.8GB): {d1_fp32_ms:6.1f} ms/step  | {d1_fp32_tps:7.1f} tok/s | Effective BW: {eff_bw_32:.0f} GB/s")

    print("\n================ DAY 5 BENCHMARK SUMMARY (Tesla T4, SmolLM2-1.7B) ================")
    print(f"Prefill (512 tok, fp16)   : {pf_tps:7.0f} tok/s  ({pf_ms:.1f} ms total)")
    print(f"Decode  (batch=1, fp16)   : {d1_tps:7.1f} tok/s  ({d1_ms:.1f} ms/step)  | {fp16_gb:.2f} GB hauled/step")
    print(f"Decode  (batch=16, fp16)  : {d16_tps:7.1f} tok/s  ({d16_ms:.1f} ms/step)  | {d16_tps/d1_tps:.1f}x throughput!")
    print(f"Decode  (batch=1, fp32)   : {d1_fp32_tps:7.1f} tok/s  ({d1_fp32_ms:.1f} ms/step)  | {fp32_gb:.2f} GB hauled/step ({d1_tps/d1_fp32_tps:.2f}x slower!)")


if __name__ == "__main__":
    main()
