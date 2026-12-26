# Post-Training & Inference Lab: PPO, GRPO, DPO, Roofline & Quantization

## For Humans

Six hands-on experiments on a single Colab **Tesla T4 (16 GB)** comparing **PPO**, **GRPO**, **Reward Hacking**, **DPO**, **GPU Memory Bandwidth**, and **`llama.cpp` GGUF Quantization** across four tiny LLMs (`Qwen2.5-0.5B`, `Gemma 3 1B`, `Llama 3.2 1B`, `SmolLM2-1.7B`).

### The Core Ideas

- **PPO vs. GRPO:** PPO trains a second neural network (the Critic) to estimate expected reward. GRPO deletes the Critic and scores a group of 4 tries against their own group average.
- **Reward Hacking & KL Leash:** Models game any flawed Judge (e.g. fluffing length `+116%`). A KL penalty anchors the model to its frozen starting weights.
- **DPO:** Pushes winning answers up and losing answers down directly from pairs—no live generation, no Critic, ~10× faster.
- **Serving Physics:** Prefill reads all prompt tokens in parallel (compute-bound, fast); `batch=1` decode hauls all weights per token (memory-bandwidth bound, slow).

![Baseline 5 Examples](baseline_5_examples.png)

![3 Tiny LLMs Compared](three_models_compared.jpg)

### Headline Results (Single Colab Tesla T4)

| Experiment | Model | Key Result |
|---|---|---|
| **Day 1: PPO vs. GRPO** | `Qwen2.5-0.5B` | Both hit **100% math & format** (`20% → 100%`); GRPO used **half the weights** (`0.93 GB` vs `1.88 GB`) and ran **22% faster** (`229.6s` vs `292.7s`). |
| **Day 2: Length Hack** | `Gemma 3 1B` | `+0.01/word` Judge inflated answers **+116%** (`44.8 → 96.9` words) with circular fluff; all-zero groups hit a GRPO dead zone. |
| **Day 3: Neural Judge + KL** | `Llama 3.2 1B` | DeBERTa Reward Model lifted score `+3.03 → +4.17` with `KL_COEF=0.08`, cutting KL drift **2.5×** (`0.035` vs `0.086`). |
| **Day 4: DPO** | `SmolLM2-1.7B` | Unseen preference rose **50% → 83%** in **23.2s** and **3.83 GB VRAM** (~10× faster than PPO/GRPO). |
| **Day 5: Roofline Bench** | `SmolLM2-1.7B` | Prefill (`5,074 tok/s`) ran **186× faster** than `batch=1` decode (`27.2 tok/s`); `batch=16` jumped **18.5×** (`501.3 tok/s`). |
| **Day 6: RoPE & `llama.cpp`** | `SmolLM2-1.7B` | Dropping `Q8_0` (`1.69 GiB`) → `Q4_K_M` (`0.98 GiB`) boosted speed **1.45×–1.7×**. |

## For Agents

Want to run the 6 CPU unit test suites or reproduce any of the 8 Colab T4 scripts?

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)**
