# PPO vs. GRPO on a Tiny Model (`Qwen2.5-0.5B-Instruct`)

A hands-on experiment comparing **PPO** and **GRPO** from scratch in clean PyTorch on a single Google Colab **T4 GPU (16 GB VRAM)** — spending under **1 compute unit** total.

Both algorithms took `Qwen2.5-0.5B-Instruct` from **20% math accuracy (0% format)** to **100% math accuracy (100% format)** in 40 steps.

---

## Day 1: PPO vs. GRPO — Intuition, Reward Hacking, and Dropping the Critic

Normal next-word training forces a model to copy **one fixed answer**. Reinforcement Learning (RL) lets the model try its own answer and learn from a **score** (reward).

- **PPO** writes 1 answer per prompt and trains a **second neural network (the Critic)** to predict the expected score after every token.
- **GRPO** deletes the Critic. It writes a **group of 4 answers** to the same prompt and compares each answer to the **group average**.

```
PPO :  1 prompt -> 1 answer  -> Critic guesses expected score -> train Policy + Critic
GRPO:  1 prompt -> 4 answers -> Group average is the baseline -> train Policy ONLY
```

### The Experiment Setup

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (~0.93 GB in fp16) + **LoRA** adapters.
- **Reference model:** The same base model with LoRA toggled **off** (0 GB extra VRAM).
- **Task:** 2-step math prompts like `Compute (32 * 4) - 11.`
- **Judge (pure Python, 0 GB VRAM, max score = 1.50):**
  - `+0.50` if the reply includes `<think>...</think>` (with real reasoning) **and** `<answer>NUMBER</answer>`
  - `+1.00` if `NUMBER` equals the true answer

### Baseline (Before RL)

Before training, the untouched model scored **0.20 / 1.50** on 20 fixed test prompts (`seed=42`). Whenever it wrote out steps, it got the math right; whenever it skipped thinking, it guessed wrong.

![Baseline 5 Examples](baseline_5_examples.png)

---

## What We Observed

| Run | Loaded Weights | Peak VRAM | Time (40 steps) | Test Format | Test Math | Test Avg Reward |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline** (`01_baseline.py`) | 0.93 GB | — | — | 0% (0/20) | 20% (4/20) | **0.20 / 1.50** |
| **PPO v1 (reward-hacked)** | 1.87 GB | 6.54 GB | 218s (30 steps) | 0% (0/20) | 0% (0/20) | **0.00 / 1.50** |
| **PPO v2 (fixed Judge)** (`02_train_ppo.py`) | 1.88 GB | 6.53 GB | 292.7s | **100% (20/20)** | **100% (20/20)** | **1.50 / 1.50** |
| **GRPO** (`03_train_grpo.py`) | **0.93 GB** | **5.59 GB** | **229.6s** | **100% (20/20)** | **100% (20/20)** | **1.50 / 1.50** |

### 1. Reward hacking happened live on our very first PPO run
In PPO v1, we gave `+0.25` partial credit just for writing `<answer>ANY_NUMBER</answer>`. The Policy quickly discovered a shortcut: skip `<think>` completely and blurt `<answer>89</answer>` in 4 tokens. It collected an easy `+0.25` with almost zero Reference penalty, while math accuracy crashed from **20% → 0%**.

Fixing the Judge (zero reward for `<answer>` alone) and lowering the Reference KL penalty (`0.04 → 0.01`) killed the shortcut immediately.

### 2. Spontaneous language switching (just like DeepSeek-R1-Zero)
In PPO v2, `Qwen2.5-0.5B-Instruct` spontaneously switched to **Chinese** inside `<think>...</think>` to solve English math prompts:

```text
<think>
首先，计算括号内的乘法：32 × 4 = 128
然后，从结果中减去11：128 - 11 = 117
</think>
<answer>117</answer>
```

Because our Judge only graded format and final math accuracy—not language—the model gravitated toward its strongest internal math style.

### 3. GRPO matched PPO's 100% score while running lighter and faster
- **Half the loaded model weights:** `0.93 GB` vs. `1.88 GB` (no Critic model).
- **Lower peak VRAM:** `5.59 GB` vs. `6.53 GB`.
- **22% faster:** `229.6s` vs. `292.7s` for 40 steps (same 8 completions per step).
- **Reached 1.50/1.50 sooner:** Step 25 vs. Step 35, with ultra-clean `<think>(32 * 4) - 11 = 128 - 11 = 117</think>`.
- **Tied groups:** Once all 4 sibling answers hit `1.50` at Step 25, group variance dropped to `0` and GRPO naturally stopped making unnecessary updates.

---

## Lessons Learned

1. **Always measure a fixed baseline first.** Without our 20-prompt baseline (`0.20 / 1.50`), we could not prove RL helped—or catch the reward hack.
2. **Always read actual model outputs, not just loss curves.** In PPO v1, Critic Loss dropped cleanly (`3.64 → 0.06`), hiding the fact that the Policy was gaming the Judge.
3. **LoRA works great for RL—and gives you a free Reference model.** Turning LoRA off yields the exact frozen starting model for `0 GB` extra VRAM.
4. **Verifiable Python Judges are a superpower.** Checking format + math in 10 lines of Python costs `0 GB` VRAM and never misgrades.
5. **The Critic is expensive training scaffolding.** In PPO, you train a second full-sized model (`Linear(896 -> 1)`) and throw it away when training ends. GRPO replaces it with simple group averages.

---

## Day 2: Reward Hacking Live on Gemma 3 1B (Length Hack + GRPO Dead Zone)

When a metric becomes a target, RL models game it (**Goodhart's Law**). And **the Actor (Policy)** is always the one that reward-hacks—never the Critic. In GRPO there isn't even a Critic!

### Model Anatomy: Where Gemma 3 1B's 1 Billion Weights Live

We switched to **`unsloth/gemma-3-1b-it`** (`999.9M` total params, fp32 + LoRA on one Colab T4, peak VRAM `8.97 GB`):

```
Total: 999.9M params
├── Dictionary (Embeddings): 302.0M (30%)  [262,144 vocab x 1,152 hidden]
├── 26 MLP layers          : ~550M  (55%)  [expand 1,152 -> 6,912 -> 1,152]
└── 26 Attention layers    : ~150M  (15%)  [context spotlight across tokens]
```

### What We Observed (`04_reward_hack_length.py`, 25 GRPO steps)

| Run | Judge Rule | Avg Words | Avg Reward | What Gemma 3 1B Actually Did |
|---|---|---:|---:|---|
| **Baseline** | — | **44.8** | — | Clean 2-step math (`\boxed{17}`), no `<answer>` tag |
| **Broken Judge** | `+1.0` math + `+0.01/word` (cap `1.5`) | **96.9** (+116%) | `0.34 → 0.98` | Stalled with circular fluff until hitting the 180-token limit! |
| **Fixed Judge** | `+1.0` math + `+1.0` if `<= 25` words | **32.8** | `0.00` (flat) | All 4 siblings scored `0` (used `\boxed{}` not `<answer>`) → GRPO dead zone |

Actual output from **Gemma 3 1B** after 25 steps of the Broken Judge:

```text
1. **15 * 3:**
   * 15 multiplied by 3 is the same as 15 multiplied by 3.
   * We can use the distributive property: 15 * 3 = 15 * (3 * 1)
   * Now, we multiply 15 by 3: 15 * 3 = (10 + 5) * 3 = (10 * 3) + (5 * 3) = 30 + 15 = 45
   ... (ran out of tokens before even finishing 45 - 28!)
```

### Day 2 Takeaways

1. **The Actor (Policy) is the hacker.** It chases whatever raises the Judge's number, even if it has to repeat `"15 multiplied by 3 is the same as 15 multiplied by 3"` to do it.
2. **GRPO needs exploration variance.** When we first prompted *"Show brief reasoning"*, Gemma stayed locked at 11–12 words and could not discover the hack. And in Fixed Judge, when all 4 siblings scored `0` (`[0, 0, 0, 0]`), GRPO got zero learning signal.
3. **Why real-world length hacking is subtle:** Nobody writes `+0.01/word` on purpose—instead, neural Reward Models trained on human preferences *accidentally* correlate length with quality, creating the exact same bloat invisibly.

---

## Day 3: Real Neural Reward Model + KL Leash on Llama 3.2 1B

For fuzzy goals like *"be helpful"*, you cannot write a 10-line Python rule. Real RLHF uses a **frozen Neural Reward Model** trained on human votes—and relies on a **KL Reference Leash** (`KL_COEF`) to keep the Actor from drifting into weird reward-hacking quirks.

### Model Anatomy: Tall & Narrow (Gemma 3 1B) vs. Short & Wide (Llama 3.2 1B)

We switched to **`unsloth/Llama-3.2-1B-Instruct`** (`1,235.8M` params, fp16 + LoRA, **4.88 GB peak VRAM** including the 184M Neural Judge!).

![Gemma 3 1B vs Llama 3.2 1B Shape](gemma_vs_llama_shape.png)

We also verified **Grouped-Query Attention (GQA)** directly in Layer 0:
- `q_proj`: `(2048, 2048)` — **32 Query heads** (`32 × 64`)
- `k_proj`: `(512, 2048)` — **8 shared Key heads** (`8 × 64`) → **4:1 sharing**, cutting KV-cache memory by **4×** during serving!

### What We Observed (`05_neural_reward_hack.py`, 25 GRPO steps)

- **Actor (Policy):** `unsloth/Llama-3.2-1B-Instruct` + LoRA
- **Neural Judge:** `OpenAssistant/reward-model-deberta-v3-base` (`184.4M` params, zero hardcoded length rules)
- **Task:** Everyday helpfulness questions (e.g., cancelled flight refund, explaining cloud computing simply)

| Run | Neural Judge Score (6 held-out Qs) | Avg Words | Final KL Drift |
|---|---:|---:|---:|
| **Baseline** | **+3.03** | 95.7 | `0.000` |
| **Run 1 (`KL_COEF = 0.00`, No Leash)** | **+4.36** (+1.33) | 96.8 | **`0.086`** (2.5× drift) |
| **Run 2 (`KL_COEF = 0.08`, With Leash)** | **+4.17** (+1.14) | 94.7 | **`0.035`** (anchored!) |

### Day 3 Takeaways

1. **Why LLM = Policy:** In RL, the Policy maps `State → Action probabilities`. For an LLM, `State` is the text so far and `Action` is the next token—so the LLM itself *is* the Policy (`π`).
2. **KL Drift is your speedometer:** Run 2 (`KL_COEF = 0.08`) captured **86% of the reward gain** with **2.5× less drift** (`0.035` vs `0.086`) and zero length inflation.
3. **Calibrating KL:** Use a looser leash (`0.01–0.04`) for exact Python Judges, and a tighter leash (`0.04–0.10`) for fuzzy Neural Judges—keeping KL Drift roughly in the `0.02–0.15` sweet spot.

---

## Day 4: Direct Preference Optimization (DPO) on SmolLM2-1.7B

**DPO** aligns a model directly from ready-made `(Prompt, Winner, Loser)` pairs—with **zero live generation, zero Critic, and zero Neural Reward Model**. It feels like SFT, except it pushes **Winners UP** and **Losers DOWN** at the same time (anchored to the frozen Reference model via `beta`).

```
SFT :  Prompt -> Winner only               (push Winner UP)
DPO :  Prompt -> Winner + Loser + Ref      (push Winner UP, Loser DOWN — no RL loop!)
```

### Model Anatomy: 3 Tiny LLMs Compared

We switched to a 4th family—**`HuggingFaceTB/SmolLM2-1.7B-Instruct`** (`1,711.4M` params, only `6%` embeddings, and classic **1:1 Full MHA** with no GQA!).

![3 Tiny LLMs Compared](three_models_compared.jpg)

### What We Observed (`06_train_dpo.py`, 4 epochs on 20 pairs)

| Metric | Before DPO | After DPO (4 epochs) |
|---|---:|---:|
| **DPO Loss** | `0.640` (Epoch 1) | **`0.036`** (Epoch 4) |
| **Winner vs. Loser Margin** | `+0.11` | **`+3.45`** |
| **Unseen Winner Preferred (6 pairs)** | **50% (3/6)** | **83% (5/6)** |
| **Avg Generated Words (unseen)** | **80.0** | **82.0** |
| **Training Time** | — | **23.2s** (~10× faster than PPO/GRPO!) |
| **Peak VRAM (1.71B model)** | — | **3.83 GB** (less than 0.5B PPO's 6.53 GB!) |

### Day 4 Takeaways

1. **DPO is fast and featherweight:** Training a **1.71B** model took **23.2 seconds** and **3.83 GB VRAM** (vs. 292.7s and 6.53 GB for 0.5B PPO) because there is no live generation or Critic.
2. **Off-Policy vs. On-Policy matters:** Ranking accuracy on unseen pairs jumped **50% → 83%**, yet free generation stayed at ~80-word numbered lists because our toy Losers were generic paragraphs—not SmolLM2's *own* numbered-list habit. Real teams use **1,000–5,000 on-policy pairs** (Losers generated by the model itself).

---

## Day 5: GPU Memory Bandwidth — Prefill vs. Decode & Batching on a T4

When an LLM generates 1 word (`batch = 1`), the GPU must stream **all** model weights in small slices from **VRAM** (the pantry) onto tiny **SRAM** (the cutting board). On a Tesla T4 (`320 GB/s` VRAM vs. `65 TFLOPS` math), hauling `3.4 GB` of weights takes **~200× longer** than the math itself—leaving math cores idle (**memory-bandwidth bound**).

```
Prefill (512 prompt tokens): haul weights ONCE -> reuse 512x -> compute-bound (FAST!)
Decode  (batch = 1)        : haul weights ONCE -> reuse   1x -> memory-bound  (SLOW!)
Decode  (batch = 16)       : haul weights ONCE -> reuse  16x -> ~16x throughput!
```

### What We Measured Live (`07_memory_bandwidth_bench.py`, Tesla T4, `SmolLM2-1.7B`)

| Test | Weights Hauled / Step | Latency | Throughput | Key Takeaway |
|---|---:|---:|---:|---|
| **Prefill (512 tokens, fp16)** | 3.19 GB | `100.9 ms` total | **5,074 tok/s** | **186× faster** than `batch=1` decode! |
| **Decode (`batch=1`, fp16)** | 3.19 GB | `36.8 ms/step` | **27.2 tok/s** | Memory & launch-overhead bound |
| **Decode (`batch=16`, fp16)** | 3.19 GB | **`31.9 ms/step`** | **501.3 tok/s** | **18.5× throughput** at the *same* per-step speed! |
| **Decode (`batch=1`, fp32)** | 6.38 GB | `32.3 ms/step` | **31.0 tok/s** | Reached **198 GB/s** effective VRAM bandwidth |

### Day 5 Takeaways

1. **Reading (Prefill) is 186× faster than writing (Decode):** Reading 512 prompt tokens runs in parallel (`5,074 tok/s`), while writing 1 word at a time crawls at `27.2 tok/s`.
2. **Batching gives you almost-free throughput:** Serving **16 users at once** took `31.9 ms/step` (same as 1 user!) while boosting total speed **18.5×** (`27.2 → 501.3 tok/s`).
3. **Why inference engines use CUDA graphs:** At `batch=1`, eager PyTorch spent extra time on CPU kernel-launch overhead (making `fp16` slightly slower than `fp32`), which is why vLLM and llama.cpp use CUDA graphs to keep the GPU fed.

---

## Day 6: Positional Encoding (RoPE) & `llama.cpp` Quantization (`Q8_0` vs. `Q4_K_M`)

Because Prefill reads all words in parallel using addition (`3 + 7 == 7 + 3`), raw Attention treats `"Dog bites"` and `"bites Dog"` identically. **RoPE** (*Rotary Positional Embedding*) fixes this by rotating **`Q` and `K`** (never `V`) by an angle based on each word's position—like hands on a clock.

```
Before RoPE:  "Dog bites" -> scores (0, 1)   |  "bites Dog" -> scores (0, 1)   [identical!]
After  RoPE:  "Dog bites" -> scores (+1, +1) -> V mix (5.0, 10.0)
              "bites Dog" -> scores (-1, +1) -> V mix (1.2, 17.6)              [order preserved!]
```

### `llama.cpp` & GGUF Quantization (`08_llamacpp_race_t4.py`, `SmolLM2-1.7B`)

We also explored **`llama.cpp`** (C++/CUDA inference on compact `.gguf` files) vs. **`vLLM`** (PagedAttention + CUDA graphs for high-concurrency APIs), and decoded `Q8_0` (32 weights per shared scale, 8-bit integers) vs. `Q4_K_M` (4-bit asymmetric `0..15` + `min` offset, keeping sensitive layers at 6-bit).

| Engine & Format | File Size | Backend | Prefill (512 tok) | Decode (64 tok) |
|---|---:|---|---:|---:|
| **Eager PyTorch `fp16`** (Day 5) | `3.19 GB` | **T4 GPU** | **5,074 tok/s** | **27.2 tok/s** |
| **`llama.cpp` `Q8_0`** (8-bit) | `1.69 GiB` | CPU (1 thr)* | `13.0 tok/s` | `4.33 tok/s` |
| **`llama.cpp` `Q4_K_M`** (4-bit) | **`0.98 GiB`** | CPU (1 thr)* | **`21.8 tok/s`** (1.7×) | **`6.26 tok/s`** (1.45×) |

*\*Infra catch: the prebuilt Ubuntu CUDA tarball silently fell back to 1-thread CPU due to a CUDA runtime mismatch on Colab—a classic reminder to always check `backend: CUDA` in `llama-bench`!*

### Day 6 Takeaways

1. **RoPE rotates `Q` and `K`, never `V`:** Turning `(x, y)` by `90° → (-y, x)` changes Attention scores based purely on *relative distance* between words, while keeping `V`'s meaning intact.
2. **4-bit `Q4_K_M` shrinks size ~3× and speeds up inference:** Even on 1 CPU thread, dropping from `Q8_0` (`1.69 GiB`) to `Q4_K_M` (`0.98 GiB`) boosted speed **1.45×–1.7×**.
3. **Engine rule of thumb:** Use **`llama.cpp`** for local/edge/1–10 users (including GPU+CPU layer splitting); use **`vLLM`** for high-traffic APIs serving 50+ concurrent users.

---

## Try it

Run all unit tests locally (no GPU required):

```bash
python test_judge.py
python test_length_judge.py
python test_kl_drift.py
python test_dpo_loss.py
python test_roofline_math.py
python test_rope.py
```

Run the experiments on a Colab T4 GPU:

```bash
python 01_baseline.py              # Day 1: measure untouched Qwen2.5-0.5B-Instruct
python 02_train_ppo.py             # Day 1: train with PPO (Policy + Critic)
python 03_train_grpo.py            # Day 1: train with GRPO (Policy only, group of 4)
python 04_reward_hack_length.py    # Day 2: Gemma 3 1B length hack + GRPO dead zone
python 05_neural_reward_hack.py    # Day 3: Llama 3.2 1B + DeBERTa Neural Judge + KL leash
python 06_train_dpo.py             # Day 4: SmolLM2-1.7B DPO (no Critic, no Judge, 23s!)
python 07_memory_bandwidth_bench.py # Day 5: T4 Prefill vs Decode & batch=1 vs batch=16
python 08_llamacpp_race_t4.py      # Day 6: llama.cpp GGUF Q8_0 vs Q4_K_M benchmark
```
