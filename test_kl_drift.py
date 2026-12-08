"""
Unit tests for Day 3 KL Drift estimator (no GPU required).

Verifies the non-negative KL estimator used in DeepSeek GRPO:
  kl = exp(ref_lp - new_lp) - (ref_lp - new_lp) - 1
"""

import math


def kl_estimate(new_prob, ref_prob):
    """Schulman k3 non-negative KL estimator for a single sampled token."""
    diff = math.log(ref_prob) - math.log(new_prob)
    return math.exp(diff) - diff - 1.0


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []

    # 1. Identical distributions -> KL is exactly 0.0
    k_same = kl_estimate(0.50, 0.50)
    tests.append(run_test("Identical probabilities give KL = 0.0", abs(k_same) < 1e-12))

    # 2. Always non-negative, whether new_prob rises or falls
    k_up = kl_estimate(0.80, 0.50)
    k_down = kl_estimate(0.20, 0.50)
    tests.append(run_test("KL is strictly positive when policy shifts up or down", k_up > 0 and k_down > 0))

    # 3. Bigger drift -> bigger KL penalty
    k_small = kl_estimate(0.55, 0.50)
    k_big = kl_estimate(0.95, 0.50)
    tests.append(run_test("Larger shift produces larger KL drift", k_big > k_small))

    # 4. Extreme hack (policy puts 99% on a 0.1% reference token) -> huge KL alarm!
    k_hack = kl_estimate(0.99, 0.001)
    tests.append(run_test("Extreme drift triggers huge KL alarm (> 5.0)", k_hack > 5.0))

    passed = sum(1 for t in tests if t)
    print(f"\nResult: {passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
