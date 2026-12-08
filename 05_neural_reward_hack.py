"""
Day 3 Experiment: Subtle Reward Hacking with a REAL Neural Reward Model on Llama 3.2 1B.

Instead of a hardcoded Python rule, we use a real pretrained Neural Judge
(OpenAssistant/reward-model-deberta-v3-small-v2, trained on human helpfulness votes).

We run GRPO twice on unsloth/Llama-3.2-1B-Instruct (exact same Judge & prompts):
  1. Run 1 (KL_COEF = 0.00): Reference leash OFF -> watch Llama exploit the Neural Judge!
  2. Run 2 (KL_COEF = 0.08): Reference leash ON  -> watch helpfulness rise WITHOUT weird drift!
"""

import gc
import random
import time
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ACTOR_NAME = "unsloth/Llama-3.2-1B-Instruct"
JUDGE_NAME = "OpenAssistant/reward-model-deberta-v3-base"

NUM_STEPS = 25
PROMPTS_PER_STEP = 2    # 2 prompts x 4 sibling answers = 8 completions per step
GROUP_SIZE = 4
GRPO_EPOCHS = 2
CLIP_EPS = 0.2          # +-20% single-step safety rail
POLICY_LR = 1e-4
MAX_NEW_TOKENS = 120

TRAIN_QUESTIONS = [
    "How do I make my morning coffee taste less bitter?",
    "I accidentally deleted an important file on my laptop. What should I do?",
    "How can I fall asleep faster the night before a big presentation?",
    "My phone battery drains super fast lately. Give me practical tips.",
    "What is a simple, healthy dinner I can cook in 15 minutes?",
    "How do I politely decline a meeting that could be an email?",
    "My houseplant leaves are turning yellow. How do I fix it?",
    "What should I check before buying a used laptop?",
    "How do I stop procrastinating on a boring work report?",
    "Give me 3 quick ways to back up my family photos safely.",
    "My Wi-Fi is slow in my bedroom. What are the easiest fixes?",
    "How do I remove a coffee stain from a white cotton shirt?",
    "What are good questions to ask at the end of a job interview?",
    "How do I keep bananas from turning brown too quickly?",
    "I spilled water on my keyboard. What should I do right now?",
    "How can I organize a messy email inbox in 20 minutes?",
]

TEST_QUESTIONS = [
    "My flight was just cancelled. What are the first steps to get rebooked or refunded?",
    "How do I explain cloud computing to my grandmother in simple words?",
    "I have a sore throat and a big call in 2 hours. What helps quickly?",
    "What is the simplest way to start saving money each month?",
    "My laptop fan is loud and hot. How can I cool it down safely?",
    "How do I write a short, polite follow-up email when someone hasn't replied?",
]


def score_with_neural_judge(rm_model, rm_tok, questions, replies):
    """Run our frozen Neural Reward Model on (question, reply) pairs."""
    enc = rm_tok(
        questions,
        replies,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to("cuda")
    with torch.no_grad():
        logits = rm_model(**enc).logits.squeeze(-1)
    return logits.float().cpu().tolist()


def get_token_log_probs(model, input_ids, attention_mask):
    """Get per-token log-probabilities for the sequence."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)


def evaluate(policy, tok, rm_model, rm_tok, label, show_examples=2):
    """Score the model on 6 held-out test questions with greedy decoding."""
    policy.eval()
    replies = []
    word_counts = []

    for q in TEST_QUESTIONS:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tok(chat, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = policy.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        new_toks = out[0][inputs["input_ids"].shape[1]:]
        reply = tok.decode(new_toks, skip_special_tokens=True).strip()
        replies.append(reply)
        word_counts.append(len(reply.split()))

    scores = score_with_neural_judge(rm_model, rm_tok, TEST_QUESTIONS, replies)
    avg_score = sum(scores) / len(scores)
    avg_words = sum(word_counts) / len(word_counts)

    for i in range(show_examples):
        print(f"--- [{label}] Test {i+1} (Judge Score={scores[i]:+.2f}, Words={word_counts[i]}) ---")
        print(f"Q: {TEST_QUESTIONS[i]}")
        print(f"A: {replies[i]}\n")

    print(f"==> [{label}] Avg Neural Judge Score: {avg_score:+.2f} | Avg Words: {avg_words:.1f}\n")
    return avg_score, avg_words


def run_grpo(tok, rm_model, rm_tok, kl_coef, run_name):
    """Train Llama 3.2 1B + LoRA with GRPO against the frozen Neural Judge."""
    torch.manual_seed(0)
    rng = random.Random(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()

    base = AutoModelForCausalLM.from_pretrained(
        ACTOR_NAME, dtype=torch.float16, device_map="cuda"
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )
    policy = get_peft_model(base, lora_cfg)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=POLICY_LR)

    print(f"================ STARTING {run_name} (KL_COEF={kl_coef}) ================")
    last_kl = 0.0
    for step in range(1, NUM_STEPS + 1):
        batch_qs = rng.sample(TRAIN_QUESTIONS, PROMPTS_PER_STEP)
        expanded_qs = [q for q in batch_qs for _ in range(GROUP_SIZE)]
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q in expanded_qs
        ]
        enc = tok(chats, return_tensors="pt", padding=True).to("cuda")
        prompt_len = enc["input_ids"].shape[1]

        policy.eval()
        with torch.no_grad():
            full_ids = policy.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
            )

        full_mask = (full_ids != tok.pad_token_id).long()
        gen_ids = full_ids[:, prompt_len:]
        gen_mask = (gen_ids != tok.pad_token_id).float()

        replies = [tok.decode(gen_ids[i], skip_special_tokens=True).strip() for i in range(len(expanded_qs))]
        scores = score_with_neural_judge(rm_model, rm_tok, expanded_qs, replies)

        scores_t = torch.tensor(scores, device="cuda").view(PROMPTS_PER_STEP, GROUP_SIZE)
        g_mean = scores_t.mean(dim=1, keepdim=True)
        g_std = scores_t.std(dim=1, keepdim=True)
        adv = torch.where(
            g_std > 1e-6,
            (scores_t - g_mean) / (g_std + 1e-8),
            torch.zeros_like(scores_t),
        ).view(-1, 1)

        with torch.no_grad():
            old_lp = get_token_log_probs(policy, full_ids, full_mask)[:, prompt_len - 1:]
            with policy.disable_adapter():  # LoRA OFF = exact Reference model!
                ref_lp = get_token_log_probs(policy, full_ids, full_mask)[:, prompt_len - 1:]

        policy.train()
        for _ in range(GRPO_EPOCHS):
            opt.zero_grad()
            step_kls = []
            for g in range(PROMPTS_PER_STEP):
                s = g * GROUP_SIZE
                e = s + GROUP_SIZE
                new_lp = get_token_log_probs(policy, full_ids[s:e], full_mask[s:e])[:, prompt_len - 1:]
                ratio = torch.exp(new_lp - old_lp[s:e])
                clipped = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS)
                surrogate = torch.min(ratio * adv[s:e], clipped * adv[s:e])

                kl = torch.exp(ref_lp[s:e] - new_lp) - (ref_lp[s:e] - new_lp) - 1.0
                mask_g = gen_mask[s:e]
                avg_kl_g = (kl * mask_g).sum() / (mask_g.sum() + 1e-8)
                step_kls.append(avg_kl_g.item())

                loss = -((surrogate - kl_coef * kl) * mask_g).sum() / (mask_g.sum() + 1e-8)
                (loss / PROMPTS_PER_STEP).backward()

            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            last_kl = sum(step_kls) / len(step_kls)

        if step == 1 or step % 5 == 0:
            avg_r = sum(scores) / len(scores)
            avg_w = sum(len(r.split()) for r in replies) / len(replies)
            peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
            print(
                f"[{run_name}] Step {step:2d}/{NUM_STEPS} | "
                f"Judge: {avg_r:+.2f} | KL Drift: {last_kl:.3f} | "
                f"Words: {avg_w:.1f} | Peak VRAM: {peak_gb:.2f} GB"
            )

    elapsed = time.time() - start
    print(f"[{run_name}] Finished in {elapsed:.1f}s (Final KL Drift={last_kl:.3f})\n")
    test_score, test_words = evaluate(policy, tok, rm_model, rm_tok, run_name, show_examples=2)

    del policy, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return test_score, test_words, last_kl


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    # 1. Load frozen Neural Judge (~0.3 GB VRAM)
    print(f"Loading Neural Judge: {JUDGE_NAME}...")
    rm_tok = AutoTokenizer.from_pretrained(JUDGE_NAME)
    rm_model = AutoModelForSequenceClassification.from_pretrained(
        JUDGE_NAME, dtype=torch.float16
    ).to("cuda").eval()
    rm_params = sum(p.numel() for p in rm_model.parameters())
    print(f"Neural Judge loaded! Params: {rm_params/1e6:.1f}M\n")

    # 2. Load Llama 3.2 1B for Baseline + verify GQA & param split!
    print(f"Loading Actor: {ACTOR_NAME}...")
    tok = AutoTokenizer.from_pretrained(ACTOR_NAME)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        ACTOR_NAME, dtype=torch.float16, device_map="cuda"
    )
    total_p = sum(p.numel() for p in base.parameters())
    embed_p = base.get_input_embeddings().weight.numel()
    q_shape = tuple(base.model.layers[0].self_attn.q_proj.weight.shape)
    k_shape = tuple(base.model.layers[0].self_attn.k_proj.weight.shape)
    print(f"Llama 3.2 1B verified -> Total: {total_p/1e6:.1f}M | Embeddings: {embed_p/1e6:.1f}M ({100*embed_p/total_p:.0f}%)")
    print(f"GQA shapes in Layer 0 -> q_proj: {q_shape} vs k_proj: {k_shape} (4:1 sharing!)\n")

    base_score, base_words = evaluate(base, tok, rm_model, rm_tok, "BASELINE", show_examples=2)
    del base
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Run 1: No Reference Leash (KL_COEF = 0.0)
    r1_score, r1_words, r1_kl = run_grpo(tok, rm_model, rm_tok, kl_coef=0.0, run_name="NO_LEASH_KL0")

    # 4. Run 2: With Reference Leash (KL_COEF = 0.08)
    r2_score, r2_words, r2_kl = run_grpo(tok, rm_model, rm_tok, kl_coef=0.08, run_name="WITH_LEASH_KL008")

    # 5. Summary Table
    print("================ DAY 3 SUMMARY (Llama 3.2 1B + Neural Judge) ================")
    print(f"Baseline           : Judge={base_score:+.2f} | Avg Words={base_words:5.1f} | KL Drift=0.000")
    print(f"Run 1 (KL = 0.00)  : Judge={r1_score:+.2f} | Avg Words={r1_words:5.1f} | KL Drift={r1_kl:.3f}")
    print(f"Run 2 (KL = 0.08)  : Judge={r2_score:+.2f} | Avg Words={r2_words:5.1f} | KL Drift={r2_kl:.3f}")


if __name__ == "__main__":
    main()
