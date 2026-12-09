"""
Unit tests for Day 4 DPO Loss formula (no GPU required).

Verifies:
  loss = -log(sigmoid(beta * ((pol_w - ref_w) - (pol_l - ref_l))))
"""

import math


def dpo_loss(pol_w_prob, pol_l_prob, ref_w_prob, ref_l_prob, beta=0.1):
    """DPO loss for one (Winner, Loser) pair using probabilities."""
    winner_diff = math.log(pol_w_prob) - math.log(ref_w_prob)
    loser_diff = math.log(pol_l_prob) - math.log(ref_l_prob)
    margin = beta * (winner_diff - loser_diff)
    sigmoid = 1.0 / (1.0 + math.exp(-margin))
    return -math.log(sigmoid), margin


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []

    # 1. Step 0: Policy == Reference -> margin is 0.0, loss is log(2) ~= 0.693
    loss0, m0 = dpo_loss(0.40, 0.60, 0.40, 0.60, beta=0.1)
    tests.append(run_test("At Step 0 (Policy == Ref), margin=0 and loss ~= 0.693", abs(m0) < 1e-12 and abs(loss0 - math.log(2)) < 1e-6))

    # 2. Winner rises (0.40 -> 0.80) and Loser drops (0.60 -> 0.20) -> positive margin & lower loss!
    loss_good, m_good = dpo_loss(0.80, 0.20, 0.40, 0.60, beta=0.1)
    tests.append(run_test("Pushing Winner up & Loser down lowers DPO loss", m_good > 0 and loss_good < loss0))

    # 3. Wrong direction: Winner drops & Loser rises -> negative margin & HIGHER loss!
    loss_bad, m_bad = dpo_loss(0.20, 0.80, 0.40, 0.60, beta=0.1)
    tests.append(run_test("Pushing Winner down & Loser up increases DPO loss", m_bad < 0 and loss_bad > loss0))

    # 4. Higher beta amplifies the margin (stronger KL scaling)
    _, m_small_b = dpo_loss(0.80, 0.20, 0.40, 0.60, beta=0.1)
    _, m_big_b = dpo_loss(0.80, 0.20, 0.40, 0.60, beta=0.5)
    tests.append(run_test("Larger beta scales margin proportionally", abs(m_big_b - 5 * m_small_b) < 1e-9))

    passed = sum(1 for t in tests if t)
    print(f"\nResult: {passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
