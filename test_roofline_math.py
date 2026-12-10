"""
Unit tests for Day 5 GPU Memory Bandwidth vs. Compute Roofline math (no GPU required).

Verifies why batch=1 LLM decode is memory-bandwidth bound on a Tesla T4
(65 TFLOPS fp16, 320 GB/s GDDR6).
"""


def step_times_ms(params_b, bytes_per_param, batch_size, gpu_tflops=65.0, gpu_bw_gbs=320.0):
    """
    Estimate math time vs. VRAM memory-haul time (in ms) for one forward step.
    Rough FLOPs per token ~= 2 * params (multiply + add per weight).
    """
    weight_gb = params_b * bytes_per_param  # 1B params * 2 bytes = 2 GB
    total_flops_t = (2.0 * params_b * batch_size) / 1000.0  # in TFLOPs
    math_ms = (total_flops_t / gpu_tflops) * 1000.0
    mem_ms = (weight_gb / gpu_bw_gbs) * 1000.0
    return math_ms, mem_ms


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []

    # 1. SmolLM2-1.7B fp16 at batch=1: memory trip >> math time (memory-bound!)
    math_1, mem_1 = step_times_ms(params_b=1.7, bytes_per_param=2, batch_size=1)
    tests.append(run_test("batch=1 decode is heavily memory-bound (mem_ms > 100x math_ms)", mem_1 > 100 * math_1))

    # 2. Batching 16 users keeps memory trip identical while multiplying math by 16x
    math_16, mem_16 = step_times_ms(params_b=1.7, bytes_per_param=2, batch_size=16)
    tests.append(run_test("batch=16 keeps weight haul identical and still memory-bound", mem_16 == mem_1 and mem_16 > math_16))

    # 3. Prefill of 512 tokens flips to compute-bound (math_ms > mem_ms!)
    math_512, mem_512 = step_times_ms(params_b=1.7, bytes_per_param=2, batch_size=512)
    tests.append(run_test("512-token Prefill flips to compute-bound (math_ms > mem_ms)", math_512 > mem_512))

    # 4. Quantizing fp16 (2B) -> int4 (0.5B) cuts memory haul time by 4x!
    _, mem_fp16 = step_times_ms(params_b=1.7, bytes_per_param=2.0, batch_size=1)
    _, mem_int4 = step_times_ms(params_b=1.7, bytes_per_param=0.5, batch_size=1)
    tests.append(run_test("4-bit quantization cuts weight haul time by 4x", abs(mem_fp16 / mem_int4 - 4.0) < 1e-9))

    passed = sum(1 for t in tests if t)
    print(f"\nResult: {passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
