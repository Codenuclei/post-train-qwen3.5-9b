# Post-Training RL: Qwen3.5-9B MixRL + DFlash

End-to-end RL post-training, weight-space model merging, and quantized speculative inference for reasoning on `Qwen/Qwen3.5-9B`.

- **Training cost:** ~$34.61 on Modal (L40S / A100) across 4 zero-leakage stages
- **Unseen evaluation (964 prompts @ 32K context):** **70.1% Pass@1** (676 / 964) across 9 math & logic benchmarks
- **Weight-space merge (`ortho_ties` on CPU):** **66.67%** (`+25.0 pts` over both specialist parents, `2.58 nats` full-vocab KL)
- **Serving (`llama.cpp` + DFlash on free Colab T4):** **132.06 tok/s** (`119.34–142.61 tok/s`, `7,833 MiB` VRAM, `4.4x` over baked baseline)

---

## Repository Structure

```text
post-training-rl/
├── prod/                  # Production 4-stage MixRL + Weight-Space + DFlash CLI suite
│   ├── modal_train.py     # Modal orchestrator (SFT warmup, SAPO RLVR, KL gate, Maj@k eval)
│   ├── datasets_builder.py# Zero-leakage train / val_hillclimb / unseen eval builder
│   ├── weight_space.py    # CPU LoRA algebra (linear, TIES, DARE-TIES, SLERP, ortho_ties)
│   ├── verifiers.py       # Balanced-brace \boxed extractor, math-verify/SymPy, ZebraLogic, BBEH
│   ├── observability.py   # Per-step reward/truncation telemetry + rollouts/*.jsonl logger
│   ├── chat_cli.py        # Merged LoRA exporter & streaming CLI client over SSH tunnel
│   ├── test_prod.py       # Offline CPU verification suite
│   └── README.md          # Detailed production Modal runbook
├── pipeline/              # Initial Putnam-AXIOM exploration, formula probes & RIPO prototypes
├── calculator/            # Safe Python/SymPy agentic calculator & 90-formula tool harness (55/55 tests)
├── chat/                  # Interactive Qwen3.5-9B warm Modal L40S server
├── tiny-gpu/              # 4GB VRAM GGUF quantization & Modal T4 llama.cpp setup
├── docs/                  # Infrastructure & RL training lessons learned
└── logs/                  # Initial Qwen3.5 baseline evaluation logs
```

---

## 4-Stage Pipeline Results (`prod/`)

| Stage | Objective | Details |
| --- | --- | --- |
| **Stage 1: Cold-Start SFT** | Structural alignment | 157 steps on 2,500 verified `DeepMath-103K` traces (`</think>` + `\boxed{...}`) |
| **Stage 2: Specialist SAPO** | Domain RLVR | Separate `r=32, alpha=64` LoRA runs: `math_sapo` (70 steps) & `logic_sapo` (16 steps) |
| **Stage 3: Weight-Space Merge** | CPU hill-climb | Disjoint `val_hillclimb` sweep picks `ortho_ties` (`w=0.5/0.5, d=0.6`) with 0 GPU steps |
| **Stage 4: MixRL + KL Gate** | Multi-domain polish | 24 SAPO steps across 19,450 prompts; `mean_kl = 2.58 nats` vs base across 32 seqs |

### Weight-Space Merge Sweep (`val_hillclimb`)

| Method | Mean Accuracy | Math Acc | Logic Acc |
| --- | --- | --- | --- |
| `slerp` (`t=0.5`) | 33.33% | 0.0% | 66.7% |
| `math_sapo` / `logic_sapo` parents | 41.67% | 0.0% | 83.3% |
| `dare_ties` (`dr=0.3, d=0.6`) | 41.67% | 16.7% | 66.7% |
| `svc` (`w=0.5/0.5`, `w=1.0/1.0`) | 50.00% | 16.7–33.3% | 66.7–83.3% |
| `ties` (`d=0.6`) | 58.33% | 33.3% | 83.3% |
| **`ortho_ties` (`w=0.5/0.5, d=0.6`)** | **66.67%** | **50.0%** | **83.3%** |

### Final Unseen Benchmark Eval (964 Prompts @ 32,768 Tokens)

Evaluated via batched vLLM (`8,021,572` generated tokens in `1,281.29s` at `6,260.5 tok/s` aggregate):

| Benchmark | Correct / Total | Pass@1 |
| --- | --- | --- |
| MATH-500 | 96 / 100 | 96.0% |
| GSM8K | 95 / 100 | 95.0% |
| Reasoning-Gym Analytical | 99 / 125 | 79.2% |
| ZebraLogic | 70 / 100 | 70.0% |
| Reasoning-Gym Logic | 85 / 125 | 68.0% |
| AIME 2025 | 20 / 30 | 66.7% |
| Putnam-AXIOM Variations | 60 / 100 | 60.0% |
| Putnam-AXIOM | 55 / 100 | 55.0% |
| BBEH | 96 / 184 | 52.2% |
| **Overall Unseen Aggregate** | **676 / 964** | **70.1%** |

### Serving Benchmarks (Free Colab Tesla T4, 14,912 MiB VRAM)

Baking all three RL LoRA stages (`r=96`, 128 adapted tensors) via `llama-export-lora` (`llama.cpp b12774`) into `Q4_K_M` and pairing with `z-lab/Qwen3.5-9B-DFlash` (`block=16`):

| Serving Configuration | Decode Speed | Notes |
| --- | --- | --- |
| Base `Q4_K_M` + runtime `--lora` | 24.15 tok/s | 1.11 tok/s prompt eval, adapter GEMM overhead |
| Baked `Q4_K_M` baseline | 27.98–30.30 tok/s | `pp512: 970 tok/s` |
| Baked `Q4_K_M` + native `draft-mtp` | 41.79 tok/s | `371/419 = 88.5%` acceptance |
| Baked `Q4_K_M` + DFlash (`block=8`) | 106.78 tok/s | `437/586 = 74.6%` acceptance |
| **Baked `Q4_K_M` + DFlash (`block=16`)** | **132.06 tok/s** | `119.34–142.61 tok/s`, `7,833 MiB` VRAM (`4.4x` vs baked) |

---

## Quick Start

### Local CPU Tests (No GPU Needed)

```bash
python3 prod/test_prod.py
python3 prod/weight_space.py
python3 calculator/calculator.py
python3 pipeline/run_pipeline.py --test
```

### Production Modal Runbook (`prod/`)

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

See [prod/README.md](prod/README.md) for the full runbook and [docs/session-lessons.md](docs/session-lessons.md) for earlier Modal & 2B/9B debugging notes.
