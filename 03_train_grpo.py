"""
Milestone 4: Train Qwen2.5-0.5B-Instruct with GRPO in clean, readable PyTorch.

Exact diff from 02_train_ppo.py:
  - DELETED: CriticModel, Critic optimizer, Critic Loss, GAE
  - ADDED  : Generate a group of G=4 answers per prompt (2 prompts x 4 = 8 total)
             Advantage = (score - group_avg) / (group_std + 1e-8)
  - SAME   : Policy (Qwen2.5-0.5B + LoRA), Reference (LoRA OFF), Judge, +-20% Clip, 40 steps
"""

import random
import re
import time
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# --- Training settings (apples-to-apples with PPO!) ---
NUM_STEPS = 40
PROMPTS_PER_STEP = 2  # 2 prompts x 4 answers = 8 total answers per step (same as PPO!)
GROUP_SIZE = 4        # G = 4 sibling answers per prompt
GRPO_EPOCHS = 2       # reuse each batch twice with +-20% clipping
CLIP_EPS = 0.2        # +-20% safety rail (ratio stays in [0.8, 1.2])
KL_COEF = 0.01        # same gentle anchor to frozen Reference model
POLICY_LR = 5e-5
MAX_NEW_TOKENS = 128


def make_math_problems(count, seed):
    """Same problem generator as Baseline and PPO."""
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


def judge_reply(reply_text, true_answer, partial_format=True):
    """Exact same fixed Python Judge as PPO (0 GB VRAM)."""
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


def get_token_log_probs(model, input_ids, attention_mask):
    """Get log-probability of each actual token in the sequence."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)


def evaluate_model(policy, tokenizer, problems, show_examples=5):
    """Evaluate on our exact 20 baseline problems with greedy decoding."""
    policy.eval()
    total_strict_fmt = 0
    total_math = 0
    total_reward = 0.0

    for i, item in enumerate(problems):
        messages = [{"role": "user", "content": item["prompt"]}]
        chat_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(chat_text, return_tensors="pt").to("cuda")

        with torch.no_grad():
            out_ids = policy.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )

        new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
        reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
        fmt_s, math_s, total_s, strict_fmt = judge_reply(
            reply, item["answer"], partial_format=False
        )
        total_strict_fmt += strict_fmt
        total_math += 1 if math_s > 0 else 0
        total_reward += total_s

        if i < show_examples:
            print(f"--- After-GRPO Example {i+1} ---")
            print(f"Prompt : {item['prompt']}")
            print(f"Truth  : {item['answer']}")
            print(f"Reply  : {reply.strip()}")
            print(f"Scores : format={fmt_s}, math={math_s}, total={total_s}\n")

    n = len(problems)
    print("========== AFTER-GRPO SUMMARY (vs Baseline & PPO) ==========")
    print(f"Format correct : {total_strict_fmt}/{n} ({100*total_strict_fmt/n:.0f}%)  [Baseline: 0% | PPO: 100%]")
    print(f"Math correct   : {total_math}/{n} ({100*total_math/n:.0f}%)  [Baseline: 20% | PPO: 100%]")
    print(f"Average reward : {total_reward/n:.2f} / 1.50  [Baseline: 0.20 | PPO: 1.50]")


def main():
    torch.manual_seed(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Build ONLY the Policy (NO Critic model at all!)
    print("Loading Policy ONLY (No Critic model!)...")
    base_policy = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16, device_map="cuda"
    )
    policy_lora = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )
    policy = get_peft_model(base_policy, policy_lora)

    vram_loaded = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"Policy loaded! VRAM used: {vram_loaded:.2f} GB  [PPO was 1.88 GB]\n")

    policy_opt = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=POLICY_LR
    )

    # 2. Main GRPO Loop
    print(f"Starting GRPO training for {NUM_STEPS} steps ({PROMPTS_PER_STEP} prompts x {GROUP_SIZE} group answers)...\n")
    for step in range(1, NUM_STEPS + 1):
        # Step A: Take 2 fresh prompts and repeat each 4 times (group of 4!)
        raw_batch = make_math_problems(count=PROMPTS_PER_STEP, seed=1000 + step)
        expanded_batch = []
        for item in raw_batch:
            for _ in range(GROUP_SIZE):
                expanded_batch.append(item)

        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for item in expanded_batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        prompt_len = enc["input_ids"].shape[1]

        policy.eval()
        with torch.no_grad():
            full_ids = policy.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )

        full_mask = (full_ids != tokenizer.pad_token_id).long()
        gen_ids = full_ids[:, prompt_len:]
        gen_mask = (gen_ids != tokenizer.pad_token_id).float()

        # Step B: Score all 8 answers with our Python Judge
        judge_scores = []
        for i, item in enumerate(expanded_batch):
            reply = tokenizer.decode(gen_ids[i], skip_special_tokens=True)
            _, _, total_s, _ = judge_reply(reply, item["answer"], partial_format=True)
            judge_scores.append(total_s)

        # Step C: Group-Relative Advantage (NO Critic needed!)
        # Reshape scores into [2 prompts, 4 sibling answers]
        scores_t = torch.tensor(judge_scores, device="cuda").view(PROMPTS_PER_STEP, GROUP_SIZE)
        group_mean = scores_t.mean(dim=1, keepdim=True)
        group_std = scores_t.std(dim=1, keepdim=True)
        zero_var_groups = int((group_std < 1e-6).sum().item())

        # If all 4 answers tied (std == 0), advantage becomes 0.0
        adv_per_answer = torch.where(
            group_std > 1e-6,
            (scores_t - group_mean) / (group_std + 1e-8),
            torch.zeros_like(scores_t),
        ).view(-1, 1)  # [8, 1] -> every token in an answer shares this Advantage!

        # Step D: Snapshot old Policy log-probs and frozen Reference log-probs
        with torch.no_grad():
            old_lp = get_token_log_probs(policy, full_ids, full_mask)[:, prompt_len - 1:]
            with policy.disable_adapter():  # LoRA OFF -> exact Reference model!
                ref_lp = get_token_log_probs(policy, full_ids, full_mask)[:, prompt_len - 1:]

        # Step E: GRPO Policy update (exact same +-20% safety clip + KL anchor!)
        policy.train()
        last_ratio = 1.0
        for _ in range(GRPO_EPOCHS):
            new_lp = get_token_log_probs(policy, full_ids, full_mask)[:, prompt_len - 1:]
            ratio = torch.exp(new_lp - old_lp)
            clipped_ratio = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS)

            obj1 = ratio * adv_per_answer
            obj2 = clipped_ratio * adv_per_answer
            surrogate = torch.min(obj1, obj2)

            # DeepSeek GRPO non-negative KL penalty toward frozen Reference
            kl = torch.exp(ref_lp - new_lp) - (ref_lp - new_lp) - 1.0
            per_token_loss = -(surrogate - KL_COEF * kl)
            loss = (per_token_loss * gen_mask).sum() / (gen_mask.sum() + 1e-8)

            policy_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            policy_opt.step()

            last_ratio = (ratio * gen_mask).sum().item() / (gen_mask.sum().item() + 1e-8)

        if step == 1 or step % 5 == 0:
            avg_r = sum(judge_scores) / len(judge_scores)
            peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
            print(
                f"Step {step:2d}/{NUM_STEPS} | "
                f"Avg Reward: {avg_r:.2f}/1.50 | "
                f"Tied Groups: {zero_var_groups}/{PROMPTS_PER_STEP} | "
                f"Avg Ratio: {last_ratio:.3f} | "
                f"Peak VRAM: {peak_gb:.2f} GB"
            )

    elapsed = time.time() - start_time
    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
    print(f"\nGRPO training finished in {elapsed:.1f}s | Peak VRAM: {peak_gb:.2f} GB  [PPO was 292.7s | 6.53 GB]\n")

    # 3. Evaluate on the exact same 20 baseline test problems!
    test_problems = make_math_problems(count=20, seed=42)
    evaluate_model(policy, tokenizer, test_problems, show_examples=5)


if __name__ == "__main__":
    main()
