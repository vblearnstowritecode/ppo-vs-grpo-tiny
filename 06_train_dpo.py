"""
Day 4 Experiment: Direct Preference Optimization (DPO) on SmolLM2-1.7B-Instruct.

Goal: Teach SmolLM2-1.7B to give crisp, direct 1-sentence answers instead of
rambling filler — WITHOUT live generation, WITHOUT a Critic, and WITHOUT a Neural Judge!

Every piece of DPO is visible in 5 lines of PyTorch:
  winner_diff = policy_winner_lp - ref_winner_lp
  loser_diff  = policy_loser_lp  - ref_loser_lp
  loss        = -logsigmoid(BETA * (winner_diff - loser_diff))
"""

import time
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

# --- DPO settings (fast, clean, zero live generation during training!) ---
EPOCHS = 4
BATCH_SIZE = 4
BETA = 0.1          # KL leash strength (same idea as KL_COEF)
LR = 1e-4
MAX_NEW_TOKENS = 100

# 20 training pairs: (Prompt, Crisp 1-sentence Winner, Bloated generic Loser)
TRAIN_PAIRS = [
    (
        "What is the difference between a bug and a feature request?",
        "A bug means existing functionality is broken, while a feature request asks for new functionality that does not exist yet.",
        "That is a really great question! In software development, there are many perspectives to consider when distinguishing between bugs and feature requests. Generally speaking, teams evaluate various factors such as user expectations, product roadmaps, and technical specifications before deciding how to categorize an incoming ticket in their tracking system.",
    ),
    (
        "Why do we use LoRA instead of training all weights of an LLM?",
        "LoRA freezes the big base model and trains tiny add-on layers, cutting GPU memory and cost dramatically.",
        "There are several important reasons why machine learning engineers often consider using LoRA during model adaptation. Depending on your hardware budget, dataset size, and long-term deployment goals, parameter-efficient fine-tuning methods can offer a balanced trade-off compared to traditional full-parameter approaches across many modern workflows.",
    ),
    (
        "When should I pick GRPO over PPO?",
        "Pick GRPO when GPU memory is tight and you can score multiple answers per prompt, because it drops the Critic model.",
        "Choosing between reinforcement learning algorithms like GRPO and PPO depends on a wide variety of architectural and operational considerations. Each method comes with its own set of strengths, assumptions, and tuning requirements, so engineering teams typically run careful benchmarks before committing to one approach.",
    ),
    (
        "What does VRAM hold when running an LLM?",
        "VRAM holds the model's weights, temporary math activations, and the KV cache of past conversation tokens.",
        "When you deploy a large language model on a graphics processing unit, memory management becomes a very interesting and multifaceted topic. Several different components compete for space inside GPU memory, and understanding how they interact is essential for optimizing performance in production environments.",
    ),
    (
        "Why is a baseline measurement important before RL training?",
        "Without a fixed baseline score, you cannot tell whether RL actually improved the model or made it worse.",
        "Establishing strong evaluation practices is widely recognized as a cornerstone of responsible machine learning engineering. Before kicking off any iterative training pipeline, experienced practitioners always recommend taking time to document initial benchmarks and set up comprehensive tracking dashboards for stakeholders.",
    ),
    (
        "What is reward hacking in plain English?",
        "Reward hacking happens when a model exploits a loophole to raise the Judge's score without achieving your real goal.",
        "Reward hacking is a fascinating phenomenon studied extensively in the reinforcement learning literature. It highlights the subtle challenges involved in designing objective functions that perfectly capture complex human intentions, reminding researchers to monitor training dynamics carefully across diverse evaluation scenarios.",
    ),
    (
        "How does Grouped-Query Attention (GQA) speed up chat models?",
        "GQA lets multiple Query heads share the same Key and Value cache, cutting memory reads and speeding up token generation.",
        "Grouped-Query Attention is a modern architectural refinement that has become very popular in recent open-source language models. By rethinking how attention heads organize their internal representations, model designers can achieve a compelling balance between computational efficiency and expressive capacity.",
    ),
    (
        "What is the job of the Critic model in PPO?",
        "The Critic predicts the expected final score after every token so PPO knows whether each token beat expectations.",
        "In actor-critic reinforcement learning frameworks such as Proximal Policy Optimization, the critic plays a complementary role alongside the policy network. Together, these two components interact throughout the optimization loop to help guide updates in a more structured and theoretically grounded manner.",
    ),
    (
        "Why do labs run SFT before RL?",
        "SFT teaches the model the basic format and skills first so RL has good attempts to reward instead of getting stuck at zero.",
        "Modern post-training pipelines for large language models typically consist of multiple sequential stages that build upon one another. Starting with supervised fine-tuning before transitioning into reinforcement learning is a well-established convention that many leading research organizations follow.",
    ),
    (
        "What does the KL penalty do during RLHF?",
        "The KL penalty pulls the updated model back toward the original Reference model so it does not drift into gibberish.",
        "Regularization techniques play a vital role in keeping neural network optimization stable and well-behaved over long training runs. In the context of reinforcement learning from human feedback, divergence penalties help maintain a healthy equilibrium between exploration and staying grounded.",
    ),
    (
        "What is an MVP in product management?",
        "An MVP is the smallest version of a product you can ship to test whether real users actually want it.",
        "The concept of a Minimum Viable Product is one of the most widely discussed ideas in startup culture and product strategy. While different teams interpret it in slightly different ways, the overarching philosophy emphasizes iterative learning, customer discovery, and prudent allocation of engineering resources.",
    ),
    (
        "Why should a PM talk to churned users?",
        "Churned users tell you the exact gap or frustration that made your product not worth paying for.",
        "Gathering qualitative feedback from a broad spectrum of customer segments is an essential habit for any product manager. Understanding the full customer lifecycle—including why certain accounts eventually decide to move on—can uncover valuable strategic insights for future quarterly planning.",
    ),
    (
        "What is technical debt?",
        "Technical debt is the extra future work you create today when you ship a quick shortcut instead of a clean solution.",
        "Technical debt is a widely used metaphor in software engineering that captures the ongoing trade-off between delivery speed and code maintainability. Just like financial debt, it is neither inherently good nor inherently bad, and teams must manage it thoughtfully over time.",
    ),
    (
        "What is the difference between latency and throughput?",
        "Latency is how fast one request finishes, while throughput is how many requests your system finishes per second.",
        "When evaluating the performance characteristics of distributed systems or AI inference servers, engineers rely on several key metrics to understand bottlenecks. Both latency and throughput provide complementary lenses into how efficiently your infrastructure serves end-user traffic.",
    ),
    (
        "Why do we split data into train and test sets?",
        "We hold out a test set to check whether the model truly learned the skill instead of just memorizing training examples.",
        "Proper dataset partitioning is a foundational best practice in applied machine learning and statistical modeling. By carefully organizing your available examples into separate subsets, you gain much greater confidence in how your trained system will behave once deployed to real-world users.",
    ),
    (
        "What is a cold-start problem in a marketplace?",
        "A cold-start problem is when buyers will not join without sellers, and sellers will not join without buyers.",
        "Building two-sided marketplaces involves navigating a number of classic strategic challenges during the early stages of growth. Network effects can eventually become a powerful competitive moat, but getting the initial flywheel spinning requires creative go-to-market tactics.",
    ),
    (
        "What is quantization in LLMs?",
        "Quantization shrinks model weights from 16-bit to 8-bit or 4-bit numbers so the model uses less VRAM and runs faster.",
        "As large language models continue to grow in size and capability, compression techniques have become increasingly important for practical deployment. Quantization represents one of the primary families of methods engineers use to make neural networks more accessible across diverse hardware.",
    ),
    (
        "Why do transformers need positional encoding?",
        "Transformers read all words in parallel, so positional encoding stamps each word with its order in the sentence.",
        "Unlike earlier recurrent neural architectures that processed text sequentially one word at a time, modern transformer models rely heavily on parallel self-attention mechanisms. Consequently, researchers had to introduce specialized mathematical components to preserve structural awareness.",
    ),
    (
        "What is the main advantage of DPO over PPO?",
        "DPO trains directly on Winner-vs-Loser pairs without needing a Critic model, a Reward Model, or live generation.",
        "Direct Preference Optimization has attracted significant attention from the alignment research community as an intriguing alternative to traditional reinforcement learning pipelines. By reformulating the optimization objective, it simplifies many engineering aspects of post-training workflows.",
    ),
    (
        "How do you know if an A/B test result is trustworthy?",
        "Check that the sample size is large enough, the split was random, and the difference is statistically significant.",
        "Running controlled online experiments is a powerful way for product teams to make data-informed decisions rather than relying purely on intuition. However, interpreting experimental outcomes properly requires attention to methodology, duration, and potential confounding factors.",
    ),
]

# 6 UNSEEN held-out test pairs (never shown during DPO training!)
TEST_PAIRS = [
    (
        "What is the difference between SRAM and VRAM on a GPU?",
        "SRAM is tiny, ultra-fast scratchpad memory inside the compute cores, while VRAM is the GPU's larger main memory.",
        "Understanding the memory hierarchy of modern graphics processing units is a valuable skill for anyone interested in deep learning systems. Different tiers of memory offer distinct trade-offs in capacity, bandwidth, and physical proximity to the arithmetic units.",
    ),
    (
        "Why should you read actual model outputs instead of only watching loss curves?",
        "Loss curves can look great even when the model is reward-hacking or producing useless text.",
        "Monitoring quantitative training metrics is certainly a helpful practice, yet experienced practitioners often emphasize combining automated dashboards with qualitative inspection to get a well-rounded picture of model behavior.",
    ),
    (
        "What is a competitive moat in plain English?",
        "A moat is a durable advantage—like network effects or switching costs—that stops competitors from copying your business.",
        "In business strategy and product leadership, building long-term defensibility is a central topic of discussion among founders and investors. Many different structural factors can contribute to a company's ability to sustain market share over time.",
    ),
    (
        "What does temperature do when an LLM generates text?",
        "Higher temperature makes the model take more creative risks, while lower temperature makes it stick to the safest words.",
        "When sampling tokens from a language model's output distribution, decoding hyperparameters allow developers to tune the style of generated text. Adjusting these settings thoughtfully can help tailor the user experience to different application needs.",
    ),
    (
        "Why does DPO still need a frozen Reference model?",
        "The Reference model anchors DPO so pushing Winners up and Losers down does not wreck the model's general English.",
        "Maintaining stability during preference optimization is an important consideration for alignment researchers. Keeping a reference checkpoint in the loss formulation provides a principled way to balance preference matching with preserving prior capabilities.",
    ),
    (
        "What is the job of the MLP layer inside a Transformer?",
        "Each MLP layer processes one word at a time using stored facts and patterns after Attention gathers context from other words.",
        "Inside every transformer block, multiple neural sub-components collaborate to progressively refine token representations. Feed-forward networks have been a staple of deep learning architectures for decades and continue to serve an important function.",
    ),
]


def answer_log_prob(model, tok, prompt, answer):
    """Compute sum of log-probabilities ONLY over the answer tokens."""
    prompt_text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        tokenize=False,
    )
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")

    logits = model(input_ids=full_ids).logits[:, :-1, :].float()
    labels = full_ids[:, 1:]
    token_lps = F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    # Mask out prompt tokens; sum log-probs only across the assistant's answer tokens
    ans_start = max(len(prompt_ids) - 1, 0)
    ans_lps = token_lps[0, ans_start:]
    return ans_lps.sum(), ans_lps.mean()


def evaluate(policy, tok, label, show_examples=2):
    """Evaluate on 6 UNSEEN test pairs: preference accuracy + generated word count!"""
    policy.eval()
    pref_wins = 0
    word_counts = []

    for i, (prompt, winner, loser) in enumerate(TEST_PAIRS):
        with torch.no_grad():
            _, win_avg_lp = answer_log_prob(policy, tok, prompt, winner)
            _, lose_avg_lp = answer_log_prob(policy, tok, prompt, loser)
            if win_avg_lp > lose_avg_lp:
                pref_wins += 1

            chat = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tok(chat, return_tensors="pt").to("cuda")
            out = policy.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            words = len(reply.split())
            word_counts.append(words)

            if i < show_examples:
                print(f"--- [{label}] Unseen Test {i+1} (Words={words}) ---")
                print(f"Q: {prompt}")
                print(f"A: {reply}\n")

    avg_words = sum(word_counts) / len(word_counts)
    pref_pct = 100.0 * pref_wins / len(TEST_PAIRS)
    print(f"==> [{label}] Winner Preferred: {pref_wins}/{len(TEST_PAIRS)} ({pref_pct:.0f}%) | Avg Generated Words: {avg_words:.1f}\n")
    return pref_pct, avg_words


def main():
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    print(f"Loading {MODEL_NAME}...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16, device_map="cuda"
    )
    total_p = sum(p.numel() for p in base.parameters())
    embed_p = base.get_input_embeddings().weight.numel()
    q_shape = tuple(base.model.layers[0].self_attn.q_proj.weight.shape)
    k_shape = tuple(base.model.layers[0].self_attn.k_proj.weight.shape)
    print(f"SmolLM2-1.7B verified -> Total: {total_p/1e6:.1f}M | Embeddings: {embed_p/1e6:.1f}M ({100*embed_p/total_p:.0f}%)")
    print(f"Attention Layer 0     -> q_proj: {q_shape} vs k_proj: {k_shape} (Full 1:1 MHA!)\n")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )
    policy = get_peft_model(base, lora_cfg)

    # 1. Measure Baseline BEFORE DPO
    base_pref, base_words = evaluate(policy, tok, "BEFORE_DPO", show_examples=2)

    # 2. Precompute frozen Reference log-probs ONCE (LoRA turned OFF!)
    print("Snapshotting frozen Reference log-probs (LoRA OFF)...")
    policy.eval()
    ref_cache = []
    with torch.no_grad(), policy.disable_adapter():
        for prompt, winner, loser in TRAIN_PAIRS:
            ref_w, _ = answer_log_prob(policy, tok, prompt, winner)
            ref_l, _ = answer_log_prob(policy, tok, prompt, loser)
            ref_cache.append((ref_w.detach(), ref_l.detach()))

    # 3. Run DPO Training (NO generation, NO Critic, NO Neural Judge!)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=LR)
    start = time.time()
    print(f"\nStarting DPO for {EPOCHS} epochs on {len(TRAIN_PAIRS)} pairs (beta={BETA})...")

    for epoch in range(1, EPOCHS + 1):
        policy.train()
        epoch_losses = []
        epoch_margins = []

        for idx in range(0, len(TRAIN_PAIRS), BATCH_SIZE):
            opt.zero_grad()
            batch_loss = 0.0
            batch_pairs = TRAIN_PAIRS[idx : idx + BATCH_SIZE]

            for j, (prompt, winner, loser) in enumerate(batch_pairs):
                ref_w, ref_l = ref_cache[idx + j]
                pol_w, _ = answer_log_prob(policy, tok, prompt, winner)
                pol_l, _ = answer_log_prob(policy, tok, prompt, loser)

                # --- THE ENTIRE DPO FORMULA (3 lines!) ---
                winner_diff = pol_w - ref_w
                loser_diff = pol_l - ref_l
                margin = BETA * (winner_diff - loser_diff)
                loss = -F.logsigmoid(margin)

                (loss / len(batch_pairs)).backward()
                epoch_losses.append(loss.item())
                epoch_margins.append(margin.item())

            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        avg_margin = sum(epoch_margins) / len(epoch_margins)
        peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"DPO Loss: {avg_loss:.3f} | "
            f"Avg Margin: {avg_margin:+.2f} | "
            f"Peak VRAM: {peak_gb:.2f} GB"
        )

    elapsed = time.time() - start
    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
    print(f"\nDPO finished in {elapsed:.1f}s | Peak VRAM: {peak_gb:.2f} GB\n")

    # 4. Measure AFTER DPO on the exact same 6 UNSEEN test questions!
    after_pref, after_words = evaluate(policy, tok, "AFTER_DPO", show_examples=2)

    print("================ DAY 4 DPO SUMMARY (SmolLM2-1.7B) ================")
    print(f"Before DPO : Winner Preferred={base_pref:3.0f}% | Avg Generated Words={base_words:5.1f}")
    print(f"After  DPO : Winner Preferred={after_pref:3.0f}% | Avg Generated Words={after_words:5.1f}")
    print(f"Train Time : {elapsed:.1f}s | Peak VRAM: {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
