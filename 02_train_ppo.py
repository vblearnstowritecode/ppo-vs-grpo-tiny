"""
Milestone 2 & 3: Train Qwen2.5-0.5B-Instruct with PPO in clean, readable PyTorch.

Every piece we discussed is visible right here:
  1. Policy    = Qwen2.5-0.5B + LoRA sticky notes (trained)
  2. Reference = Same model with LoRA turned OFF (frozen, 0 extra VRAM)
  3. Critic    = Second copy of Qwen2.5-0.5B + LoRA + Linear(896 -> 1) (trained)
  4. Judge     = Tiny Python function checking <think>, <answer>, and math (0 VRAM)
"""

import random
import re
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# --- Training settings (small & fast for learning) ---
NUM_STEPS = 40
BATCH_SIZE = 8        # 8 fresh math problems per PPO step
PPO_EPOCHS = 2        # reuse each batch twice with +-20% clipping
CLIP_EPS = 0.2        # +-20% safety rail (ratio stays in [0.8, 1.2])
KL_COEF = 0.01        # gentler anchor so longer <think> steps aren't punished
GAMMA = 1.0           # no discounting over short answers
GAE_LAMBDA = 0.95     # smooths per-token credit across the answer
POLICY_LR = 5e-5
CRITIC_LR = 1e-4
MAX_NEW_TOKENS = 128


def make_math_problems(count, seed):
    """Create 2-step math problems. Test uses seed=42; training uses other seeds."""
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
    """
    Fixed Python Judge (0 GB VRAM) — no shortcut for skipping <think>!
    Max score = 1.50:
      +0.50 ONLY if BOTH <think>...</think> (with real reasoning) AND <answer>NUMBER</answer> exist
      +1.00 ONLY if NUMBER == true_answer
      (During training: +0.10 tiny nudge if <think>...</think> is present without <answer>,
       and ZERO reward for <answer> alone with wrong math!)
    """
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


class CriticModel(nn.Module):
    """
    The Critic (Head Chef):
    Takes Qwen2.5-0.5B's body (outputs 896 numbers per token)
    and snaps on a 1-line Linear(896 -> 1) head to predict the expected score!
    """

    def __init__(self, model_name):
        super().__init__()
        base = AutoModel.from_pretrained(model_name, dtype=torch.float16)
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
        )
        self.backbone = get_peft_model(base, lora_cfg)
        hidden_size = base.config.hidden_size  # 896 for Qwen2.5-0.5B
        self.value_head = nn.Linear(hidden_size, 1)
        # Start predictions small & calm near 0.2
        nn.init.normal_(self.value_head.weight, std=0.01)
        nn.init.constant_(self.value_head.bias, 0.2)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state.float()  # [batch, seq_len, 896]
        values = self.value_head(hidden).squeeze(-1)  # [batch, seq_len]
        return values


def get_token_log_probs(model, input_ids, attention_mask):
    """Get log-probability of each actual token in the sequence."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    # Shift: logit at position t predicts token at position t+1
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    return token_log_probs  # [batch, seq_len - 1]


def compute_gae(rewards, values, mask):
    """
    Turn per-token rewards + Critic values into per-token Advantages.
    Each token gets credit for how much it moved the win-probability bar!
    """
    batch_size, seq_len = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(batch_size, device=rewards.device)

    for t in reversed(range(seq_len)):
        next_val = values[:, t + 1] if (t + 1 < seq_len) else torch.zeros_like(values[:, t])
        # If next token is padding (mask=0), there is no future value
        next_mask = mask[:, t + 1] if (t + 1 < seq_len) else torch.zeros_like(mask[:, t])
        delta = rewards[:, t] + GAMMA * next_val * next_mask - values[:, t]
        last_gae = delta + GAMMA * GAE_LAMBDA * next_mask * last_gae
        advantages[:, t] = last_gae * mask[:, t]

    returns = advantages + values
    return advantages, returns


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
            print(f"--- After-PPO Example {i+1} ---")
            print(f"Prompt : {item['prompt']}")
            print(f"Truth  : {item['answer']}")
            print(f"Reply  : {reply.strip()}")
            print(f"Scores : format={fmt_s}, math={math_s}, total={total_s}\n")

    n = len(problems)
    print("========== AFTER-PPO SUMMARY (vs Baseline) ==========")
    print(f"Format correct : {total_strict_fmt}/{n} ({100*total_strict_fmt/n:.0f}%)  [Baseline: 0%]")
    print(f"Math correct   : {total_math}/{n} ({100*total_math/n:.0f}%)  [Baseline: 20%]")
    print(f"Average reward : {total_reward/n:.2f} / 1.50  [Baseline: 0.20 / 1.50]")


def main():
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Build Policy (Base + LoRA sticky notes)
    print("Loading Policy (Base + LoRA)...")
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

    # 2. Build Critic (Second model + Linear(896 -> 1))
    print("Loading Critic (Second model + 1-number Value Head)...")
    critic = CriticModel(MODEL_NAME).to("cuda")

    vram_loaded = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"Policy + Critic loaded! VRAM used: {vram_loaded:.2f} GB\n")

    policy_opt = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=POLICY_LR
    )
    critic_opt = torch.optim.AdamW(
        [p for p in critic.parameters() if p.requires_grad], lr=CRITIC_LR
    )

    # 3. Main PPO Loop
    print(f"Starting PPO training for {NUM_STEPS} steps (batch={BATCH_SIZE})...\n")
    for step in range(1, NUM_STEPS + 1):
        # Step A: Generate 8 answers from current Policy
        batch = make_math_problems(count=BATCH_SIZE, seed=1000 + step)
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for item in batch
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

        # Build mask: 1 for generated answer tokens, 0 for prompt & padding
        full_mask = (full_ids != tokenizer.pad_token_id).long()
        gen_ids = full_ids[:, prompt_len:]
        gen_mask = (gen_ids != tokenizer.pad_token_id).float()

        # Step B: Score each answer with our Python Judge
        judge_scores = []
        for i, item in enumerate(batch):
            reply = tokenizer.decode(gen_ids[i], skip_special_tokens=True)
            _, _, total_s, _ = judge_reply(reply, item["answer"], partial_format=True)
            judge_scores.append(total_s)

        # Step C: Snapshot old Policy log-probs, frozen Reference log-probs, and Critic values
        critic.eval()
        with torch.no_grad():
            old_all_lp = get_token_log_probs(policy, full_ids, full_mask)
            with policy.disable_adapter():  # Turn LoRA OFF -> exact Reference model!
                ref_all_lp = get_token_log_probs(policy, full_ids, full_mask)
            old_all_vals = critic(full_ids, full_mask)

        # Slice to only the generated answer tokens
        # Log-prob at index (prompt_len - 1) predicts the first generated token
        old_lp = old_all_lp[:, prompt_len - 1:]
        ref_lp = ref_all_lp[:, prompt_len - 1:]
        old_vals = old_all_vals[:, prompt_len - 1 : -1]

        # Build per-token reward tensor: tiny KL penalty on each token + Judge score on last token
        kl_per_token = old_lp - ref_lp
        token_rewards = -KL_COEF * kl_per_token * gen_mask
        for i, score in enumerate(judge_scores):
            valid_len = int(gen_mask[i].sum().item())
            if valid_len > 0:
                token_rewards[i, valid_len - 1] += score

        # Step D: Compute per-token Advantage (how much each token beat Critic's guess)
        advantages, returns = compute_gae(token_rewards, old_vals, gen_mask)
        valid_adv = advantages[gen_mask.bool()]
        if valid_adv.numel() > 1:
            advantages = (advantages - valid_adv.mean()) / (valid_adv.std() + 1e-8)

        # Step E: PPO updates (Policy with +-20% clip + Critic regression)
        policy.train()
        critic.train()
        last_c_loss = 0.0
        last_ratio = 1.0

        for _ in range(PPO_EPOCHS):
            # --- Update Policy ---
            new_all_lp = get_token_log_probs(policy, full_ids, full_mask)
            new_lp = new_all_lp[:, prompt_len - 1:]

            ratio = torch.exp(new_lp - old_lp)
            clipped_ratio = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS)

            obj1 = ratio * advantages
            obj2 = clipped_ratio * advantages
            policy_loss = -(torch.min(obj1, obj2) * gen_mask).sum() / (gen_mask.sum() + 1e-8)

            policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            policy_opt.step()

            # --- Update Critic ---
            new_all_vals = critic(full_ids, full_mask)
            new_vals = new_all_vals[:, prompt_len - 1 : -1]
            critic_loss = (((new_vals - returns) ** 2) * gen_mask).sum() / (gen_mask.sum() + 1e-8)

            critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()

            last_c_loss = critic_loss.item()
            last_ratio = (ratio * gen_mask).sum().item() / (gen_mask.sum().item() + 1e-8)

        if step == 1 or step % 5 == 0:
            avg_r = sum(judge_scores) / len(judge_scores)
            peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
            print(
                f"Step {step:2d}/{NUM_STEPS} | "
                f"Avg Reward: {avg_r:.2f}/1.50 | "
                f"Critic Loss: {last_c_loss:.3f} | "
                f"Avg Ratio: {last_ratio:.3f} | "
                f"Peak VRAM: {peak_gb:.2f} GB"
            )

    elapsed = time.time() - start_time
    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
    print(f"\nPPO training finished in {elapsed:.1f}s | Peak VRAM: {peak_gb:.2f} GB\n")

    # 4. Evaluate on the exact same 20 baseline test problems!
    test_problems = make_math_problems(count=20, seed=42)
    evaluate_model(policy, tokenizer, test_problems, show_examples=5)


if __name__ == "__main__":
    main()
