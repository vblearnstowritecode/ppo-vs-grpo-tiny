"""
Unit tests for Day 6 RoPE (Rotary Positional Embedding) — no GPU required.

Proves with exact numbers:
  1. Without RoPE, "Dog bites man" and "Man bites dog" give the EXACT same score (0).
  2. With RoPE (90 deg per step), they flip to +1 vs -1!
  3. Relative-distance magic: shifting BOTH words by +100 positions keeps the
     exact same dot-product Attention score!
"""

import math


def rotate_2d(vec, angle_rad):
    """Apply 2D RoPE rotation to a single (x, y) pair."""
    x, y = vec
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return (x * c - y * s, x * s + y * c)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []

    q_bites = (1.0, 0.0)  # East
    k_dog = (0.0, 1.0)    # North

    # 1. Without RoPE: both word orders give the exact same score (0.0)
    score_no_rope = dot(q_bites, k_dog)
    tests.append(run_test("Without RoPE, both word orders give score 0.0", abs(score_no_rope) < 1e-12))

    # 2. With RoPE (90 degrees per step): "Dog bites man" (Dog=pos 0, bites=pos 1) -> +1.0!
    step = math.pi / 2.0  # 90 degrees
    k_dog_pos0 = rotate_2d(k_dog, 0 * step)
    q_bites_pos1 = rotate_2d(q_bites, 1 * step)
    s_dog_before = dot(q_bites_pos1, k_dog_pos0)
    tests.append(run_test("With RoPE, 'Dog bites man' (Dog before bites) scores +1.0", abs(s_dog_before - 1.0) < 1e-9))

    # 3. With RoPE: "Man bites dog" (bites=pos 1, Dog=pos 2) -> -1.0!
    k_dog_pos2 = rotate_2d(k_dog, 2 * step)
    s_dog_after = dot(q_bites_pos1, k_dog_pos2)
    tests.append(run_test("With RoPE, 'Man bites dog' (Dog after bites) scores -1.0", abs(s_dog_after - (-1.0)) < 1e-9))

    # 4. Relative distance invariance: shift BOTH words by +100 steps with any angle (30 deg)
    step_30 = math.radians(30.0)
    q_a = rotate_2d((2.0, -1.0), 3 * step_30)
    k_a = rotate_2d((0.5, 1.5), 1 * step_30)
    q_b = rotate_2d((2.0, -1.0), 103 * step_30)
    k_b = rotate_2d((0.5, 1.5), 101 * step_30)
    tests.append(run_test(
        "Shifting both words by +100 positions keeps Attention score identical",
        abs(dot(q_a, k_a) - dot(q_b, k_b)) < 1e-9,
    ))

    passed = sum(1 for t in tests if t)
    print(f"\nResult: {passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
