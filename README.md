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

## Try it

Run the Judge unit tests locally (no GPU required):

```bash
python test_judge.py
```

Run the experiments on a Colab T4 GPU:

```bash
python 01_baseline.py    # measure untouched Qwen2.5-0.5B-Instruct
python 02_train_ppo.py   # train with PPO (Policy + Critic)
python 03_train_grpo.py  # train with GRPO (Policy only, group of 4)
```
