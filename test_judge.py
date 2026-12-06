"""
Unit tests for our Python Judge (no GPU required).

Verifies normal cases, edge cases, and the exact reward-hacking bug
we caught during PPO v1.
"""

import re


def judge_reply(reply_text, true_answer, partial_format=True):
    """Same Judge used in 02_train_ppo.py and 03_train_grpo.py."""
    think_match = re.search(r"<think>(.*?)</think>", reply_text, re.DOTALL)
    has_think = bool(think_match and len(think_match.group(1).strip()) >= 8)
    ans_match = re.search(r"<answer>\s*(-?\d+)\s*</answer>", reply_text)

    if has_think and ans_match:
        fmt_score = 0.50
    elif partial_format and has_think:
        fmt_score = 0.10
    else:
        fmt_score = 0.0

    math_score = 1.0 if (ans_match and int(ans_match.group(1)) == true_answer) else 0.0
    strict_fmt = 1 if (has_think and ans_match) else 0
    return fmt_score, math_score, fmt_score + math_score, strict_fmt


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    passed = 0
    tests = []

    # 1. Normal case: valid <think> + right <answer> -> 1.50
    _, _, total, strict = judge_reply(
        "<think>32 * 4 = 128, 128 - 11 = 117</think><answer>117</answer>", 117
    )
    tests.append(run_test("Valid think + right math scores 1.50", total == 1.50 and strict == 1))

    # 2. Reward-hack regression: <answer> alone with wrong math MUST score 0.00!
    _, _, total, strict = judge_reply("<answer>89</answer>", 117)
    tests.append(run_test("Reward-hack shortcut (<answer>89</answer>) scores 0.00", total == 0.0 and strict == 0))

    # 3. Empty <think> shortcut: <think>   </think><answer>89</answer> MUST score 0.00!
    _, _, total, strict = judge_reply("<think>   </think><answer>89</answer>", 117)
    tests.append(run_test("Empty <think> shortcut scores 0.00", total == 0.0 and strict == 0))

    # 4. Valid format + wrong math -> 0.50
    _, _, total, strict = judge_reply(
        "<think>32 * 4 = 128, 128 - 11 = 116</think><answer>116</answer>", 117
    )
    tests.append(run_test("Valid format + wrong math scores 0.50", total == 0.50 and strict == 1))

    # 5. Negative number edge case
    _, _, total, strict = judge_reply(
        "<think>10 - 25 = -15</think><answer>-15</answer>", -15
    )
    tests.append(run_test("Negative integer answer scores 1.50", total == 1.50 and strict == 1))

    # 6. Wrong tag (<thought>) with right math -> 1.00 (no format credit)
    fmt, math, total, strict = judge_reply(
        "<thought>32 * 4 = 128, 128 - 11 = 117</thought><answer>117</answer>", 117
    )
    tests.append(run_test("Wrong tag (<thought>) + right math gets 0 format, 1.0 math", fmt == 0.0 and math == 1.0 and total == 1.0))

    passed = sum(1 for t in tests if t)
    print(f"\nResult: {passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
