<div align="center">

# Post-Training RL: Qwen3.5-9B MixRL + DFlash

**Four-stage zero-leakage RLVR post-training, CPU orthogonal TIES merging, and 132 tok/s DFlash block-diffusion serving for [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B).**

[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-qwen3.5--9b--posttrain-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000)](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain)
[![Base Model](https://img.shields.io/badge/Base-Qwen%2FQwen3.5--9B-2563EB?style=for-the-badge)](https://huggingface.co/Qwen/Qwen3.5-9B)
[![Pass@1](https://img.shields.io/badge/964--Prompt%20Eval-70.1%25%20Pass%401-059669?style=for-the-badge)](#evaluation-results-964-unseen-prompts)
[![Colab T4](https://img.shields.io/badge/Colab%20T4%20DFlash-132.06%20tok%2Fs-0A506B?style=for-the-badge)](#serving-benchmarks-free-colab-tesla-t4)
[![Writeup](https://img.shields.io/badge/Read%20the%20Blog-bitslice.art-111113?style=for-the-badge)](https://bitslice.art/blog/post-training-qwen35-9b-mixrl)

[Weights & GGUFs](#model-weights--artifacts) · [Pipeline Architecture](#architecture) · [964-Prompt Results](#evaluation-results-964-unseen-prompts) · [Weight-Space Merge](#weight-space-merge-ortho_ties) · [DFlash Serving](#serving-benchmarks-free-colab-tesla-t4) · [Runbook](#quick-start)

</div>

---

End-to-end reasoning post-training and inference stack built for tight compute budgets (**~$34.61** total Modal L40S/A100 compute, **$0/hr** interactive inference on a free Google Colab T4).

Instead of forcing one noisy RL run to balance Olympiad math and procedural logic grids together, the pipeline trains separate specialist SAPO adapters on zero-leakage splits, solves their merge Pareto frontier on CPU via orthogonal TIES (`+25.0 pts` with zero extra backward passes), polishes with mixed-domain SAPO (`MixRL`) verified by a full-vocab KL gate (`2.58 nats`), and bakes the stacked `r=96` LoRAs into `Q4_K_M` paired with [`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash) for **4.4x** decoding speedup.

> **Writeups:**
> - [Part 1: Post-Training Qwen3.5-9B to 70.1% on 964 Unseen Prompts for ~$35](https://bitslice.art/blog/post-training-qwen35-9b-mixrl)
> - [Part 2: From 24 tok/s OOMs to 132 tok/s on a Free Colab T4: Baked LoRAs + DFlash](https://bitslice.art/blog/dflash-colab-t4-132-tok-s)

---

## Architecture

<p align="center">
  <img src="assets/visual-4-pipeline-architecture.svg" width="100%" alt="Four-stage Qwen3.5-9B post-training and DFlash serving architecture" />
</p>

| Stage | Recipe | Scale & Config | Outcome |
| --- | --- | --- | --- |
| **1. Cold-Start SFT** | Structural trace alignment | `157` steps on `2,500` verified `DeepMath-103K` traces | Stabilizes `<think>...</think>` + `\boxed{...}` (`sft_merged`) |
| **2. Specialist SAPO RL** | Domain-isolated LoRA RLVR | `math_sapo` (`70` steps) + `logic_sapo` (`16` steps), `r=32, alpha=64` | Clean reward health tracking (`sapo_temperature_pos=1.0, neg=1.05`) |
| **3. Weight-Space Merge** | CPU `ortho_ties` hill-climb | Sweep on disjoint `val_hillclimb` split (`0` GPU steps) | **66.67%** mean (`+25.0 pts` over both parents) |
| **4. MixRL + KL Gate** | Mixed polish + distribution audit | `24` SAPO steps (`lr=3e-6`, `10,240` ctx) across `19,450` prompts | **70.1%** on `964` unseen prompts (`mean_kl = 2.5787 nats`) |
| **Serving** | Offline `llama-export-lora` + DFlash | Merged `r=96` baked into `Q4_K_M` + 6-layer DFlash (`block=16`) | **132.06 tok/s** on free Colab T4 (`7,833 MiB` VRAM) |

---

## Model Weights & Artifacts

All checkpoints, baked `Q4_K_M` GGUFs, LoRA stages, `SHA256SUMS` manifests, and full per-prompt JSONL evaluation logs are published on Hugging Face at **[`Abhishekghoshalgo/qwen3.5-9b-posttrain`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain)** (base model: **[`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B)**).

| Artifact | Path on Hugging Face | Format / Size | Role |
| --- | --- | --- | --- |
| **MixRL Final (`Q4_K_M`)** | [`gguf/qwen35-9b-mixrl-q4_k_m.gguf`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/blob/main/gguf/qwen35-9b-mixrl-q4_k_m.gguf) | GGUF (`5.24 GiB`) | Ready-to-serve model with baked `r=96` 3-stage LoRA |
| **DFlash Drafter (`Q4_K_M`)** | [`gguf/dflash-q4_k_m.gguf`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/blob/main/gguf/dflash-q4_k_m.gguf) | GGUF (`730.5 MiB`) | Vocab-aligned 6-layer block-diffusion drafter ([`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash)) |
| **Stage 4 MixRL LoRA** | [`adapters/mixrl_sapo/`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/tree/main/adapters/mixrl_sapo) | PEFT (`222 MiB`) | Mixed-domain polish adapter on top of `ortho_ties` |
| **Stage 3 Merged LoRA** | [`merge_sweeps/math_logic_sapo/ortho_ties_w0.5_0.5_d0.6/`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/tree/main/merge_sweeps/math_logic_sapo/ortho_ties_w0.5_0.5_d0.6) | PEFT (`222 MiB`) | Winning orthogonal TIES merge of Math + Logic specialists |
| **Stage 2 Specialist LoRAs** | [`adapters/math_sapo/`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/tree/main/adapters/math_sapo), [`adapters/logic_sapo/`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/tree/main/adapters/logic_sapo) | PEFT (`222 MiB` each) | Domain-isolated SAPO checkpoints (`r=32, alpha=64`) |
| **Stage 1 SFT Warmup** | [`sft_lora/checkpoint-157/`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/tree/main/sft_lora/checkpoint-157) | PEFT (`222 MiB`) | Cold-start DeepMath-103K alignment checkpoint |
| **Verified Eval & KL Artifacts** | [`evals/mixrl_final_32k/`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/tree/main/evals/mixrl_final_32k), [`kl_check_mixrl_sapo.json`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/blob/main/kl_check_mixrl_sapo.json) | JSON / JSONL / `SHA256SUMS` | Raw 964-prompt completions (`23.8 MiB`) & full-vocab KL proof |

### Serve Immediately at ~132 tok/s (`llama.cpp` + DFlash)

```bash
hf download Abhishekghoshalgo/qwen3.5-9b-posttrain \
  gguf/qwen35-9b-mixrl-q4_k_m.gguf \
  gguf/dflash-q4_k_m.gguf \
  --local-dir ./weights

llama-server \
  -m ./weights/gguf/qwen35-9b-mixrl-q4_k_m.gguf \
  -md ./weights/gguf/dflash-q4_k_m.gguf \
  --spec-type draft-dflash \
  --draft-max 16 \
  -ngl 99 -fa on -c 32768 --port 8080
```

Then attach the terminal streaming client (`pip install openai rich` or project venv):

```bash
python3 prod/chat_cli.py --url http://127.0.0.1:8080/v1
```

---

## Evaluation Results (964 Unseen Prompts)

<p align="center">
  <img src="assets/visual-1-eval-964.svg" width="100%" alt="964-prompt unseen evaluation results across 9 reasoning benchmarks at 32K context" />
</p>

Evaluated with batched vLLM across **964 strict holdout prompts** (`max_tokens=32768`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `enable_thinking=True`), generating **8,021,572** output tokens in `1,281.29s` (`6,260.5 tok/s` aggregate):

| Benchmark | Correct / Total | Pass@1 | Avg Output Tokens | Truncated (`32K`) |
| --- | --- | --- | --- | --- |
| **MATH-500** | `96 / 100` | **96.0%** | `3,229.5` | `0` |
| **GSM8K** | `95 / 100` | **95.0%** | `1,403.0` | `0` |
| **Reasoning-Gym Analytical** | `99 / 125` | **79.2%** | `6,077.6` | `0` |
| **ZebraLogic** | `70 / 100` | **70.0%** | `6,763.1` | `3` |
| **Reasoning-Gym Logic** | `85 / 125` | **68.0%** | `5,023.4` | `1` |
| **AIME 2025** | `20 / 30` | **66.7%** | `16,375.3` | `3` |
| **Putnam-AXIOM Variations** | `60 / 100` | **60.0%** | `10,504.0` | `0` |
| **Putnam-AXIOM** | `55 / 100` | **55.0%** | `11,167.3` | `1` |
| **BBEH** | `96 / 184` | **52.2%** | `15,413.0` | `33` |
| **Overall Unseen Aggregate** | **`676 / 964`** | **`70.1%`** | — | **`41 / 964`** |

---

## Weight-Space Merge (`ortho_ties`)

<p align="center">
  <img src="assets/visual-2-weight-space-merge.svg" width="100%" alt="CPU weight-space merge hill-climb sweep showing ortho_ties winning at 66.67 percent" />
</p>

Instead of guessing LoRA coefficients or burning A100 hours retraining from scratch, [`prod/weight_space.py`](prod/weight_space.py) evaluates adapter algebras on CPU against a strictly disjoint `val_hillclimb` split (tracked in [`merge_sweeps/math_logic_sapo/hill_climb_results.json`](https://huggingface.co/Abhishekghoshalgo/qwen3.5-9b-posttrain/blob/main/merge_sweeps/math_logic_sapo/hill_climb_results.json)):

| Recipe | Math Acc | Logic Acc | Mean Acc | Delta vs Parents |
| --- | --- | --- | --- | --- |
| `slerp` (`t=0.5`) | 0.0% | 66.7% | 33.33% | `-8.34 pts` |
| `math_sapo` / `logic_sapo` parents | 0.0% | 83.3% | 41.67% | baseline |
| `dare_ties` (`dr=0.3, d=0.6`) | 16.7% | 66.7% | 41.67% | `+0.00 pts` |
| `svc` (`w=0.5/0.5`, `w=1.0/1.0`) | 16.7–33.3% | 66.7–83.3% | 50.00% | `+8.33 pts` |
| `ties` (`d=0.6`) | 33.3% | 83.3% | 58.33% | `+16.66 pts` |
| **`ortho_ties` (`w=0.5/0.5, d=0.6`)** | **50.0%** | **83.3%** | **66.67%** | **`+25.00 pts`** |

Post-polish full-vocab KL verification against base `Qwen/Qwen3.5-9B` across 32 sequences (`kl_check_mixrl_sapo.json`):
- **Mean KL divergence:** `2.5787 nats`
- **Max sequence KL:** `4.0364 nats`

---

## Serving Benchmarks (Free Colab Tesla T4)

<p align="center">
  <img src="assets/visual-3-dflash-t4-speedup.svg" width="100%" alt="Free Colab Tesla T4 serving throughput comparison reaching 132.06 tok/s with baked Q4_K_M and DFlash" />
</p>

Measured end-to-end on a free Google Colab Tesla T4 (`14,912 MiB` VRAM, `llama.cpp b12774`, `-ngl 99 -fa on`):

| Serving Configuration | Decode Speed | VRAM / Notes |
| --- | --- | --- |
| Base `Q4_K_M` + runtime `--lora` (`r=96`) | `24.15 tok/s` | `1.11 tok/s` prompt eval; runtime adapter GEMMs kill speed & draft accept (`21%`) |
| Baked `Q4_K_M` baseline (`llama-export-lora`) | `27.98–30.30 tok/s` | `pp512: 970 tok/s` |
| Baked `Q4_K_M` + built-in `draft-mtp` | `41.79 tok/s` | `371 / 419` (`88.5%`) draft tokens accepted |
| Baked `Q4_K_M` + DFlash (`block=8`) | `106.78 tok/s` | `437 / 586` (`74.6%`) draft tokens accepted |
| **Baked `Q4_K_M` + DFlash (`block=16`)** | **`132.06 tok/s`** | `119.34–142.61 tok/s` range, **`7,833 MiB` used** (`7,080 MiB` free), **4.4x vs baked** |

---

## Repository Map

```text
post-train-qwen3.5-9b/
├── prod/                  # Flagship 4-stage MixRL, Weight-Space Merge & DFlash suite
│   ├── modal_train.py     # Modal orchestrator (smoke_check, prepare_data, SFT, SAPO, hill_climb, kl_check, eval)
│   ├── datasets_builder.py# Disjoint SHA-256 dataset builder (DAPO-Math, DeepMath-103K, SynLogic, RG, OR1)
│   ├── weight_space.py    # Linear, TIES, DARE-TIES, SLERP, ortho_ties LoRA algebra + BF16 merge
│   ├── verifiers.py       # Balanced-brace \boxed extractor, math-verify + SymPy, ZebraLogic, BBEH graders
│   ├── observability.py   # Stepwise gradient/reward health + rollouts/rollouts_step_*.jsonl snapshots
│   ├── chat_cli.py        # Multi-stage PEFT adapter combiner + streaming OpenAI-compatible CLI client
│   ├── test_prod.py       # Offline CPU verification suite
│   └── README.md          # Complete Modal production CLI runbook
├── assets/                # Publication-grade SVG charts for benchmarks & architecture
├── pipeline/              # Earlier Putnam-AXIOM RIPO / Score Centering prototypes & formula probes
├── calculator/            # Safe Python/SymPy agentic calculator & 90-formula harness (55/55 tests)
├── chat/                  # Warm Modal L40S interactive server prototype
├── tiny-gpu/              # 4 GB VRAM llama.cpp GGUF experimentation scripts
├── docs/                  # Infrastructure & RL training lessons learned
└── logs/                  # Initial 2B/9B baseline evaluation logs
```

---

## Quick Start

### 1. Local CPU Verification (Zero GPU Required)

```bash
python3 prod/test_prod.py
python3 prod/weight_space.py
python3 calculator/calculator.py
python3 pipeline/run_pipeline.py --test
```

### 2. Full 4-Stage Modal Training Runbook (`prod/`)

```bash
modal run prod/modal_train.py::smoke_check
modal run prod/modal_train.py::prepare_data
modal run prod/modal_train.py::train_sft
modal run prod/modal_train.py::train_grpo --domain-mode math --loss-type sapo --max-steps 300 --run-tag math_sapo
modal run prod/modal_train.py::train_grpo --domain-mode logic --loss-type sapo --max-steps 300 --run-tag logic_sapo
modal run prod/modal_train.py::hill_climb_merge --adapters /outputs/adapters/math_sapo,/outputs/adapters/logic_sapo
modal run prod/modal_train.py::kl_check
modal run prod/modal_train.py::evaluate --k-samples 8 --tag final_best
```

<details>
<summary><strong>Initial Baselines & Exploration Modules (2B vs 9B, Modal Infra Notes)</strong></summary>

- Starting with `Qwen/Qwen3.5-2B` on a T4 (`$0.59/hr`) scored `10%` GSM8K / `10%` AIME / `0%` MATH-500, starving RL groups of positive variance. Moving to `Qwen/Qwen3.5-9B` (`50%` early 2K checks) unblocked gradient learning immediately.
- See [`calculator/README.md`](calculator/README.md), [`pipeline/README.md`](pipeline/README.md), [`docs/modal-lessons.md`](docs/modal-lessons.md), and [`docs/session-lessons.md`](docs/session-lessons.md) for the earlier Putnam-AXIOM formula probes (`17/17` formula knowledge verified) and calculator sandbox (`55/55` unit tests).

</details>
