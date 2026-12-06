"""
Milestone 1: Measure the untouched model (Baseline) on 20 math prompts.

We test Qwen2.5-0.5B-Instruct BEFORE any RL training so we have a clean
starting score to compare against PPO and GRPO later.
"""

import random
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def make_math_problems(count=20, seed=42):
    """Create a fixed list of 2-step math problems."""
    rng = random.Random(seed)
    problems = []
    for _ in range(count):
        a = rng.randint(12, 35)
        b = rng.randint(4, 9)
        c = rng.randint(10, 45)
        answer = (a * b) - c
        prompt = (
            f"Compute ({a} * {b}) - {c}. "
            "Show brief reasoning inside <think>...</think> "
            "and put ONLY the final integer inside <answer>...</answer>."
        )
        problems.append({"prompt": prompt, "answer": answer})
    return problems


def judge_reply(reply_text, true_answer):
    """
    Our Python Judge (0 GB VRAM!).
    +0.5 for using <think>...</think><answer>NUMBER</answer> format
    +1.0 if NUMBER equals true_answer
    """
    has_think = bool(re.search(r"<think>.*?</think>", reply_text, re.DOTALL))
    ans_match = re.search(r"<answer>\s*(-?\d+)\s*</answer>", reply_text)

    format_score = 0.5 if (has_think and ans_match) else 0.0
    math_score = 0.0
    if ans_match and int(ans_match.group(1)) == true_answer:
        math_score = 1.0

    return format_score, math_score, format_score + math_score


def main():
    # 1. Check GPU info
    gpu_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} ({total_gb:.1f} GB VRAM)")

    # 2. Load tokenizer and model in 16-bit (fp16)
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    used_gb = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"Model loaded! VRAM used by weights: {used_gb:.2f} GB\n")

    # 3. Generate answers for 20 fixed problems
    problems = make_math_problems(count=20, seed=42)
    total_format = 0
    total_math = 0
    total_reward = 0.0

    for i, item in enumerate(problems):
        messages = [{"role": "user", "content": item["prompt"]}]
        chat_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(chat_text, return_tensors="pt").to("cuda")

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,  # greedy decoding for a clean, repeatable baseline
            )

        # Keep only the newly generated tokens (strip the prompt)
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        reply = tokenizer.decode(new_tokens, skip_special_tokens=True)

        fmt_s, math_s, total_s = judge_reply(reply, item["answer"])
        total_format += 1 if fmt_s > 0 else 0
        total_math += 1 if math_s > 0 else 0
        total_reward += total_s

        # Print the first 5 examples so we can inspect how the model behaves
        if i < 5:
            print(f"--- Example {i+1} ---")
            print(f"Prompt : {item['prompt']}")
            print(f"Truth  : {item['answer']}")
            print(f"Reply  : {reply.strip()}")
            print(f"Scores : format={fmt_s}, math={math_s}, total={total_s}\n")

    # 4. Print baseline summary
    n = len(problems)
    print("========== BASELINE SUMMARY ==========")
    print(f"Format correct : {total_format}/{n} ({100*total_format/n:.0f}%)")
    print(f"Math correct   : {total_math}/{n} ({100*total_math/n:.0f}%)")
    print(f"Average reward : {total_reward/n:.2f} / 1.50")


if __name__ == "__main__":
    main()
