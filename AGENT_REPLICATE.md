# Agent Replication Guide: `rl-ppo-grpo`

Exact steps to run all 6 local CPU test suites and reproduce the Day 1–Day 6 Colab T4 experiments.

## Prerequisites & Hardware

- **Local unit tests:** Python 3.10+, CPU only, PyTorch.
- **GPU experiments:** 1× NVIDIA Tesla T4 (16 GB VRAM) or better. Peak VRAM across all scripts stays under `9 GB` (`3.83 GB`–`8.97 GB`).
- **Models (ungated on Hugging Face):**
  - `Qwen/Qwen2.5-0.5B-Instruct` (Days 1)
  - `unsloth/gemma-3-1b-it` (Day 2)
  - `unsloth/Llama-3.2-1B-Instruct` + `OpenAssistant/reward-model-deberta-v3-base` (Day 3)
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Days 4–5)
  - `bartowski/SmolLM2-1.7B-Instruct-GGUF` (Day 6)

## Environment Setup

```bash
pip install -q torch transformers peft accelerate huggingface_hub
```

## Local Verification (CPU)

Run all 6 unit test files locally (no GPU required):

```bash
python test_judge.py
python test_length_judge.py
python test_kl_drift.py
python test_dpo_loss.py
python test_roofline_math.py
python test_rope.py
```

## GPU Experiments (Colab T4)

```bash
python 01_baseline.py               # Day 1: measure untouched Qwen2.5-0.5B-Instruct (20 fixed prompts, seed=42)
python 02_train_ppo.py              # Day 1: PPO (Policy + Critic, 40 steps, KL=0.01)
python 03_train_grpo.py             # Day 1: GRPO (Policy only, group of 4, 40 steps)
python 04_reward_hack_length.py     # Day 2: Gemma 3 1B length reward hack + GRPO dead zone
python 05_neural_reward_hack.py     # Day 3: Llama 3.2 1B + DeBERTa Neural Judge (KL=0.00 vs 0.08)
python 06_train_dpo.py              # Day 4: SmolLM2-1.7B DPO (4 epochs on 20 pairs, ~23s)
python 07_memory_bandwidth_bench.py # Day 5: T4 Prefill (512 tok) vs Decode (batch=1 & batch=16)
python 08_llamacpp_race_t4.py       # Day 6: llama.cpp GGUF Q8_0 vs Q4_K_M benchmark
```

## Key File Map

- `01_baseline.py` … `08_llamacpp_race_t4.py` — Self-contained Day 1–Day 6 experiment scripts.
- `test_judge.py`, `test_length_judge.py`, `test_kl_drift.py`, `test_dpo_loss.py`, `test_roofline_math.py`, `test_rope.py` — CPU unit tests verifying judges, KL drift, DPO loss, roofline math, and RoPE rotation.
- `baseline_5_examples.png`, `gemma_vs_llama_shape.png`, `three_models_compared.jpg` — Visuals used in `README.md`.
