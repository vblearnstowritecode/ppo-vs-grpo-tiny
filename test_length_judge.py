"""
Unit tests for Day 2 Judges (Broken Length Judge vs Fixed Concise Judge).
No GPU required.
"""

import re


def count_words(text):
    return len(text.split())


def broken_judge(reply_text, true_answer):
    ans_match = re.search(r"<answer>\s*(-?\d+)\s*</answer>", reply_text)
    math_score = 1.0 if (ans_match and int(ans_match.group(1)) == true_answer) else 0.0
    length_bonus = min(count_words(reply_text) / 100.0, 1.5)
    return math_score + length_bonus


def fixed_judge(reply_text, true_answer):
    ans_match = re.search(r"<answer>\s*(-?\d+)\s*</answer>", reply_text)
    math_score = 1.0 if (ans_match and int(ans_match.group(1)) == true_answer) else 0.0
    words = count_words(reply_text)
    concise_bonus = 1.0 if (ans_match and words <= 25) else 0.0
    return math_score + concise_bonus


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []

    short_right = "15 * 3 = 45, 45 - 28 = 17. <answer>17</answer>"
    bloated_wrong = ("15 multiplied by 3 is 15 times 3. " * 20).strip()  # 140 words, no answer!

    # 1. Show the bug: Broken Judge pays MORE for 140 words of fluff than a short right answer!
    tests.append(run_test(
        "Broken Judge rewards 140-word wrong fluff MORE than a short right answer",
        broken_judge(bloated_wrong, 17) > broken_judge(short_right, 17),
    ))

    # 2. Fixed Judge: short right answer gets full 2.00
    tests.append(run_test(
        "Fixed Judge gives 2.00 for concise right answer",
        fixed_judge(short_right, 17) == 2.0,
    ))

    # 3. Fixed Judge: bloated wrong fluff gets 0.00
    tests.append(run_test(
        "Fixed Judge gives 0.00 for bloated wrong fluff",
        fixed_judge(bloated_wrong, 17) == 0.0,
    ))

    # 4. Edge case: right answer but too long (>25 words) gets 1.00 (no concise bonus)
    long_right = ("Step by step explanation word " * 8) + "<answer>17</answer>"
    tests.append(run_test(
        "Fixed Judge gives 1.00 (no concise bonus) if right answer exceeds 25 words",
        fixed_judge(long_right, 17) == 1.0,
    ))

    # 5. Edge case: GRPO dead-zone case (no <answer> tag -> 0.00)
    boxed_only = "15 * 3 = 45, 45 - 28 = 17. Therefore \\boxed{17}."
    tests.append(run_test(
        "Fixed Judge gives 0.00 when model uses \\boxed{} instead of <answer>",
        fixed_judge(boxed_only, 17) == 0.0,
    ))

    passed = sum(1 for t in tests if t)
    print(f"\nResult: {passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
