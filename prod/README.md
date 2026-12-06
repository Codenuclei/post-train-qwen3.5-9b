# Production Reasoning Post-Training Pipeline (`Qwen/Qwen3.5-9B` on Modal)

End-to-end Modal post-training pipeline designed to push **`Qwen/Qwen3.5-9B`** to top accuracy across **unseen wild mathematical, logical, and analytical benchmarks** under tight GPU compute budgets.

## Architecture

- [`verifiers.py`](verifiers.py) — Balanced-brace `\boxed{...}` extractor, `</think>` splitter, `math-verify` + SymPy fallback, `reasoning-gym` procedural grader, **ZebraLogic grid verifier**, **BBEH verifier**, and anti-repetition-loop penalty.
- [`datasets_builder.py`](datasets_builder.py) — Zero-leakage multi-domain builder:
  - **Training (`math_train`, `logic_train`, `mixed_train`):** `open-r1/DAPO-Math-17k-Processed`, `zwhe99/DeepMath-103K` (hard levels $\ge 5.0$ + verified `r1_solution_1` Stage 1 SFT warmup), `Skywork/Skywork-OR1-RL-Data`, `MiniMaxAI/SynLogic` (`easy` + `hard`, 35 tasks), and `reasoning-gym` (math, logic, analytical).
  - **Disjoint Hill-Climb Validation (`val_*`):** `SynLogic` validation + deterministic 5% SHA-256 `val` slice of `DAPO-Math`/`DeepMath` + disjoint `reasoning-gym` seeds (never overlaps `train` or `eval`).
  - **Unseen Global Test Benchmarks (`eval_*`):** `opencompass/AIME2025`, `BBEH/bbeh`, `WildEval/ZebraLogic`, `Putnam-AXIOM` (`full_eval` + `variations`), `MATH-500`, `GSM8K`, `rg_logic`, `rg_analytical`.
- [`weight_space.py`](weight_space.py) — Zero-base-RAM LoRA adapter algebra (**Linear**, **TIES**, **DARE-TIES**, **SLERP**) + Pareto selection + BF16 `merge_and_unload()` materialization.
- [`observability.py`](observability.py) — Per-step signal-health metrics (`effective_batch_frac`, `group_frac_all_zero`, `truncation_rate`, per-domain accuracy) + untruncated `rollouts/rollouts_step_*.jsonl` snapshots.
- [`modal_train.py`](modal_train.py) — Full Modal pipeline with persistent Volumes (`qwen35-hf-cache`, `qwen35-vllm-cache`, `qwen35-rl-outputs`), **SAPO** default (`loss_type="sapo"`, `sapo_temperature_pos=1.0`, `sapo_temperature_neg=1.05` — or `cispo`/`dapo`), `vLLM` colocate + `Liger` chunked loss, `0xSero/model-toolkit` runtime smoke gate, full-vocab FP32/FP64 KL gate, `Maj@k` test-time voting, and atomic `SHA256SUMS` evidence sealing.

## Local CPU Verification

```bash
python3 prod/test_prod.py
python3 prod/weight_space.py
```

## Compute-Efficient Runbook on Modal

```bash
# 0. Pre-flight runtime & kernel smoke gate on L40S (~3 min)
modal run prod/modal_train.py::smoke_check

# 1. Build & seal all wild train, val_hillclimb, and unseen eval datasets on CPU
modal run prod/modal_train.py::prepare_data

# 2. (Optional) Filter mixed_train to Goldilocks 1/8..7/8 prompts + RFT traces
modal run prod/modal_train.py::filter_goldilocks --dataset-name mixed_train --max-prompts 2500

# 3. Stage 1: Cold-start SFT alignment on verified DeepMath R1 / RFT traces (merges to /outputs/sft_merged)
modal run prod/modal_train.py::train_sft

# 4a. Option A (Single unified run): Stage 2 SAPO RLVR on mixed_train
modal run prod/modal_train.py::train_grpo --domain-mode mixed --loss-type sapo --max-steps 500

# 4b. Option B (Weight-Space Programming specialists -> Pareto hill-climb on L40S):
modal run prod/modal_train.py::train_grpo --domain-mode math --loss-type sapo --max-steps 300 --run-tag math_sapo
modal run prod/modal_train.py::train_grpo --domain-mode logic --loss-type sapo --max-steps 300 --run-tag logic_sapo
modal run prod/modal_train.py::hill_climb_merge --adapters /outputs/adapters/math_sapo,/outputs/adapters/logic_sapo

# 5. Full-vocab KL(base || candidate) check + Unseen Global Benchmark Eval (Pass@1 & Maj@8)
modal run prod/modal_train.py::kl_check
modal run prod/modal_train.py::evaluate --k-samples 8 --tag final_best
```
