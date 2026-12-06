"""
Production Modal Post-Training Pipeline for Qwen/Qwen3.5-9B Reasoning.

End-to-end pipeline targeting top performance across unseen mathematical, logical,
and analytical reasoning benchmarks within tight Modal GPU budgets:
  1. `smoke_check`       — Fast pre-flight runtime & kernel check (AutoModelForCausalLM,
                           Liger/Triton/DeltaNet kernels, </think> chat template, 17*19==323)
  2. `prepare_data`      — Builds zero-leakage wild train sets (DAPO-Math, DeepMath-103K,
                           Skywork-OR1, SynLogic, Reasoning-Gym), zero-cost DeepMath R1 SFT
                           warmup, disjoint `val_hillclimb`, and unseen global test benchmarks
                           (AIME2025, BBEH, ZebraLogic, Putnam-AXIOM, MATH-500, GSM8K, RG)
  3. `filter_goldilocks` — vLLM pass@k filter keeping 1/k..k-1/k learnable prompts + RFT traces
  4. `train_sft`         — Stage 1 cold-start SFT alignment (LoRA + BF16 merge)
  5. `train_grpo`        — Stage 2 RLVR (`sapo` / `cispo` / `dapo`) with vLLM colocate +
                           Liger chunked loss + TF32/BF16 + RolloutObserver + specialist mode
  6. `hill_climb_merge`  — Weight-space programming (Linear, TIES, DARE-TIES, SLERP) swept on
                           L40S via vLLM LoRARequest over disjoint `val_hillclimb` -> Pareto best
  7. `kl_check`          — Full-vocab FP32-logits / FP64-logsoftmax KL(ref || candidate) check
  8. `evaluate`          — Unseen global eval reporting Pass@1, Pass@k, Maj@k, all untruncated
                           attempts.jsonl, and atomic SHA256SUMS evidence sealing
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "qwen35-9b-reasoning-prod"
BASE_MODEL_ID = "Qwen/Qwen3.5-9B"

PROD_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = Path("/outputs")

app = modal.App(APP_NAME)

# Persistent Modal Volumes — avoids re-downloading 18GB weights or losing checkpoints
hf_cache_vol = modal.Volume.from_name("qwen35-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("qwen35-vllm-cache", create_if_missing=True)
outputs_vol = modal.Volume.from_name("qwen35-rl-outputs", create_if_missing=True)

VOLUMES = {
    "/root/.cache/huggingface": hf_cache_vol,
    "/root/.cache/vllm": vllm_cache_vol,
    "/outputs": outputs_vol,
}

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "datasets>=3.0",
        "math-verify[antlr4_13_2]>=0.5",
        "sympy>=1.13",
        "reasoning-gym[scoring]>=0.1.20",
        "transformers>=4.50",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir(PROD_DIR, remote_path="/root/prod")
)

gpu_image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.34.0")
    .entrypoint([])
    .apt_install("git", "build-essential")
    .run_commands("ln -sf $(which python3) /usr/local/bin/python || true")
    .pip_install(
        "transformers @ git+https://github.com/huggingface/transformers.git@main",
        "trl[liger] @ git+https://github.com/huggingface/trl.git@main",
        "peft>=0.15",
        "accelerate>=1.4",
        "datasets>=3.0",
        "bitsandbytes",
        "liger-kernel",
        "flash-linear-attention",
        "safetensors",
        "math-verify[antlr4_13_2]>=0.5",
        "sympy>=1.13",
        "reasoning-gym[scoring]>=0.1.20",
        "torchvision",
        "pillow",
        "wandb",
    )
    .env({
        "TOKENIZERS_PARALLELISM": "false",
        "HF_XET_HIGH_PERFORMANCE": "1",
    })
    .add_local_dir(PROD_DIR, remote_path="/root/prod")
)


def _setup_path() -> None:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")


def _enable_cuda_perf_flags() -> None:
    import torch

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    if OUTPUTS_DIR.exists():
        kcache = OUTPUTS_DIR / ".kernel_cache"
        triton_dir = kcache / "triton"
        fi_dir = kcache / "flashinfer"
        triton_dir.mkdir(parents=True, exist_ok=True)
        fi_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TRITON_CACHE_DIR", str(triton_dir))
        os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(fi_dir))

    # Avoid calling torch.cuda.is_available() here so CUDA stays uninitialized in parent before vLLM spawns workers.
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


def _filter_supported_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Drop optional kwargs unsupported by installed library version while logging any skipped keys."""
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    supported = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in supported}
    skipped = sorted(set(kwargs.keys()) - set(filtered.keys()))
    if skipped:
        print(f"[compat] Skipped unsupported {cls.__name__} kwargs: {skipped}")
    return filtered


def _create_text_llm(
    model_id: str,
    max_model_len: Optional[int] = None,
    gpu_memory_utilization: float = 0.88,
    enable_lora: bool = False,
    max_lora_rank: int = 64,
    max_num_seqs: int = 256,
    enable_prefix_caching: bool = False,
):
    """Instantiate text-only vLLM LLM for Qwen3.5 with native 262K context by default."""
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    import dataclasses
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs

    supported_fields = {f.name for f in dataclasses.fields(EngineArgs)}
    raw_kwargs: Dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_num_seqs": max_num_seqs,
        "enable_prefix_caching": enable_prefix_caching,
        "language_model_only": True,
        "enable_lora": enable_lora,
    }
    if max_model_len is not None and max_model_len > 0:
        raw_kwargs["max_model_len"] = max_model_len
    if enable_lora:
        raw_kwargs["max_lora_rank"] = max_lora_rank

    filtered = {k: v for k, v in raw_kwargs.items() if k in supported_fields or k == "model"}
    return LLM(**filtered)


def _resolve_unbounded_max_tokens(llm: Any, tokenizer: Any, prompts_text: List[str], requested_max_tokens: int) -> int:
    """When requested_max_tokens <= 0, allocate full remaining native context without truncation."""
    if requested_max_tokens > 0:
        return requested_max_tokens
    model_max_len = 262144
    try:
        model_max_len = int(llm.llm_engine.model_config.max_model_len)
    except Exception:
        pass
    max_prompt_toks = max((len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts_text), default=0)
    return max(8192, model_max_len - max_prompt_toks - 64)


def _qwen35_thinking_sampling_params(
    n: int = 1,
    max_tokens: int = 32768,
    seed: Optional[int] = 42,
):
    """Official Qwen3.5 thinking-mode sampling config (avoids greedy repetition loops)."""
    from vllm import SamplingParams

    kwargs: Dict[str, Any] = {
        "n": n,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": max_tokens,
    }
    if seed is not None and n == 1:
        kwargs["seed"] = seed
    return SamplingParams(**_filter_supported_kwargs(SamplingParams, kwargs))


def _seal_evidence_dir(target_dir: Path) -> Path:
    """Write atomic SHA256SUMS manifest over artifacts (adapted from 0xSero/model-toolkit evidence)."""
    entries: List[str] = []
    for p in sorted(target_dir.rglob("*")):
        if p.name in ("SHA256SUMS", "SHA256SUMS.tmp") or p.is_symlink() or not p.is_file():
            continue
        rel = p.relative_to(target_dir).as_posix()
        if "\n" in rel or "\r" in rel:
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        entries.append(f"{h.hexdigest()}  {rel}\n")

    tmp_path = target_dir / "SHA256SUMS.tmp"
    final_path = target_dir / "SHA256SUMS"
    with tmp_path.open("w", encoding="utf-8") as f:
        f.writelines(entries)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, final_path)
    return final_path


# ─── Step 0: Runtime & Kernel Smoke Gate ───────────────────────────────────────

@app.function(image=gpu_image, gpu="L40S", volumes=VOLUMES, timeout=1200, scaledown_window=300)
def smoke_check_job(model_id: str = BASE_MODEL_ID) -> Dict[str, Any]:
    """Fail-closed pre-flight check: GPU/kernel capability, chat template, math probe, JSON output."""
    _setup_path()
    _enable_cuda_perf_flags()
    import importlib
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    kernel_status = {}
    for mod in ("liger_kernel", "causal_conv1d", "fla", "vllm", "trl", "peft", "math_verify", "reasoning_gym"):
        try:
            m = importlib.import_module(mod)
            kernel_status[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:
            kernel_status[mod] = f"missing ({exc})"

    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    llm = _create_text_llm(model_id=model_id, gpu_memory_utilization=0.80, max_num_seqs=32)

    # Probe 1: Thinking mode arithmetic
    p_math = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Compute 17 * 19. Keep reasoning brief and end with \\boxed{...}."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # Probe 2: Non-thinking structured JSON
    p_json = tokenizer.apply_chat_template(
        [{"role": "user", "content": 'Return ONLY valid JSON: {"ok": true, "val": 323}'}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    probe_max = _resolve_unbounded_max_tokens(llm, tokenizer, [p_math, p_json], requested_max_tokens=8192)
    outs = llm.generate([p_math, p_json], _qwen35_thinking_sampling_params(n=1, max_tokens=probe_max, seed=42))
    math_resp = outs[0].outputs[0].text
    json_resp = outs[1].outputs[0].text.strip()

    from prod.verifiers import verify_math

    math_ok = verify_math(math_resp, "323")
    try:
        parsed_json = json.loads(json_resp)
        json_ok = bool(parsed_json.get("ok") is True and parsed_json.get("val") == 323)
    except Exception:
        json_ok = False

    report = {
        "status": "complete" if (math_ok and json_ok) else "failed",
        "gpu": gpu_name,
        "compute_capability": list(cap),
        "kernels": kernel_status,
        "math_probe_ok": math_ok,
        "json_probe_ok": json_ok,
        "math_preview": math_resp[-200:],
        "json_preview": json_resp[:200],
    }
    print("[smoke_check]", json.dumps(report, indent=2))
    if not (math_ok and json_ok):
        raise RuntimeError(f"Smoke check failed: {report}")
    return report


# ─── Step 1: Prepare & Validate Wild Multi-Domain Datasets ─────────────────────

@app.function(image=cpu_image, volumes=VOLUMES, timeout=3600)
def prepare_data_job(
    dapo_math_samples: int = 4000,
    deepmath_samples: int = 3000,
    skywork_math_samples: int = 3000,
    synlogic_easy_samples: int = 1500,
    synlogic_hard_samples: int = 2500,
    rg_math_per_task: int = 150,
    rg_logic_per_task: int = 400,
    rg_analytical_per_task: int = 300,
    sft_warmup_samples: int = 2500,
    seed: int = 42,
) -> Dict[str, Any]:
    _setup_path()
    from prod.datasets_builder import (
        build_deepmath_sft_warmup,
        build_eval_suite,
        build_hillclimb_val_suite,
        build_specialized_datasets,
    )
    from prod.verifiers import verify_single

    data_dir = OUTPUTS_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("[prepare_data] Building specialized + mixed wild datasets...")
    splits = build_specialized_datasets(
        dapo_math_samples=dapo_math_samples,
        deepmath_samples=deepmath_samples,
        deepmath_min_difficulty=5.0,
        skywork_math_samples=skywork_math_samples,
        rg_math_per_task=rg_math_per_task,
        synlogic_easy_samples=synlogic_easy_samples,
        synlogic_hard_samples=synlogic_hard_samples,
        rg_logic_per_task=rg_logic_per_task,
        rg_analytical_per_task=rg_analytical_per_task,
        seed=seed,
    )
    for split_name, ds in splits.items():
        ds.save_to_disk(str(data_dir / split_name))

    # Compatibility alias `wild_train` -> `mixed_train`
    splits["mixed_train"].save_to_disk(str(data_dir / "wild_train"))

    # Zero-cost Stage 1 SFT warmup from verified DeepMath R1 traces
    if sft_warmup_samples > 0:
        print(f"[prepare_data] Building DeepMath R1 SFT warmup ({sft_warmup_samples} target)...")
        sft_warmup = build_deepmath_sft_warmup(max_samples=sft_warmup_samples, min_difficulty=5.0, seed=seed)
        sft_warmup.save_to_disk(str(data_dir / "deepmath_sft_warmup"))
    else:
        sft_warmup = []

    # Verifier self-consistency gate on mixed_train
    mixed_ds = splits["mixed_train"]
    sample_n = min(200, len(mixed_ds))
    self_ok = 0
    for row in mixed_ds.select(range(sample_n)):
        gold = row["answer"]
        score, _ = verify_single(
            completion_text=f"<think>verified</think>\n\\boxed{{{gold}}}",
            answer=gold,
            verifier_type=row["verifier_type"],
            task_name=row["task_name"],
            metadata_json=row["metadata_json"],
        )
        if score >= 0.99:
            self_ok += 1

    # Disjoint hill-climb validation suite (for weight-space merge selection)
    val_suites = build_hillclimb_val_suite(math_limit=120, synlogic_limit=120, rg_val_per_task=15, seed=seed + 700)
    val_counts = {}
    for name, ds in val_suites.items():
        ds.save_to_disk(str(data_dir / f"val_{name}"))
        val_counts[name] = len(ds)

    # Strictly unseen global test benchmarks
    eval_suites = build_eval_suite(math_limit=100, rg_eval_per_task=25, bbeh_per_task=8, zebralogic_limit=100, seed=seed + 900)
    eval_counts = {}
    for name, ds in eval_suites.items():
        ds.save_to_disk(str(data_dir / f"eval_{name}"))
        eval_counts[name] = len(ds)

    summary = {
        "train_counts": {k: len(v) for k, v in splits.items()},
        "train_domains": dict(Counter(mixed_ds["domain"])),
        "deepmath_sft_warmup": len(sft_warmup),
        "verifier_self_check": f"{self_ok}/{sample_n}",
        "val_hillclimb": val_counts,
        "eval_unseen": eval_counts,
    }
    (data_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _seal_evidence_dir(data_dir)
    outputs_vol.commit()
    print("[prepare_data] Done:", json.dumps(summary, indent=2))
    return summary


# ─── Step 2: Goldilocks Difficulty Filter + Rejection-Sampling SFT Data ────────

@app.function(image=gpu_image, gpu="H100", volumes=VOLUMES, timeout=60 * 60 * 4, scaledown_window=600)
def filter_goldilocks_job(
    model_id: str = BASE_MODEL_ID,
    dataset_name: str = "mixed_train",
    max_prompts: int = 2500,
    num_samples_per_prompt: int = 8,
    max_tokens: int = 0,
) -> Dict[str, Any]:
    _setup_path()
    _enable_cuda_perf_flags()
    from datasets import Dataset, concatenate_datasets, load_from_disk
    from transformers import AutoTokenizer
    from prod.verifiers import has_clean_answer_format, repetition_ngram_ratio, verify_single

    data_dir = OUTPUTS_DIR / "data"
    train_ds = load_from_disk(str(data_dir / dataset_name))
    if max_prompts < len(train_ds):
        train_ds = train_ds.select(range(max_prompts))

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompts_text = [
        tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        for row in train_ds
    ]

    llm = _create_text_llm(
        model_id=model_id,
        gpu_memory_utilization=0.88,
        max_num_seqs=256,
    )
    gen_max = _resolve_unbounded_max_tokens(llm, tokenizer, prompts_text, max_tokens)
    sampling_params = _qwen35_thinking_sampling_params(n=num_samples_per_prompt, max_tokens=gen_max, seed=None)

    print(f"[filter_goldilocks] Sampling {num_samples_per_prompt} rollouts on {len(prompts_text)} prompts from {dataset_name}...")
    outputs = llm.generate(prompts_text, sampling_params)

    goldilocks_indices: List[int] = []
    rft_sft_records: List[Dict[str, Any]] = []
    stats = {"all_zero": 0, "goldilocks": 0, "all_one": 0}

    for idx, (row, req_out) in enumerate(zip(train_ds, outputs)):
        correct_traces: List[str] = []
        hits = 0
        for comp in req_out.outputs:
            text = comp.text
            score, _ = verify_single(
                completion_text=text,
                answer=row["answer"],
                verifier_type=row["verifier_type"],
                task_name=row["task_name"],
                metadata_json=row["metadata_json"],
            )
            if score >= 0.99:
                hits += 1
                if has_clean_answer_format(text) and repetition_ngram_ratio(text) <= 0.15:
                    correct_traces.append(text)

        pass_rate = hits / num_samples_per_prompt
        if hits == 0:
            stats["all_zero"] += 1
        elif pass_rate >= 0.9:
            stats["all_one"] += 1
        else:
            stats["goldilocks"] += 1
            goldilocks_indices.append(idx)

        if correct_traces:
            best_trace = min(correct_traces, key=len)
            rft_sft_records.append(
                {
                    "messages": list(row["prompt"]) + [{"role": "assistant", "content": best_trace}],
                    "domain": row["domain"],
                    "task_name": row["task_name"],
                }
            )

    goldilocks_ds = train_ds.select(goldilocks_indices)
    out_gold_name = "grpo_goldilocks" if dataset_name in ("mixed_train", "wild_train") else f"{dataset_name}_goldilocks"
    goldilocks_ds.save_to_disk(str(data_dir / out_gold_name))

    rft_parts: List[Dataset] = []
    if rft_sft_records:
        rft_parts.append(Dataset.from_list(rft_sft_records))
    deepmath_warmup = data_dir / "deepmath_sft_warmup"
    if deepmath_warmup.exists():
        rft_parts.append(load_from_disk(str(deepmath_warmup)))
    if rft_parts:
        combined_rft = concatenate_datasets(rft_parts).shuffle(seed=42)
        combined_rft.save_to_disk(str(data_dir / "rft_sft"))
        rft_saved = len(combined_rft)
    else:
        rft_saved = 0

    summary = {
        "dataset_name": dataset_name,
        "scanned": len(train_ds),
        "stats": stats,
        "goldilocks_saved": len(goldilocks_ds),
        "rft_sft_saved": rft_saved,
    }
    (data_dir / f"filter_summary_{dataset_name}.json").write_text(json.dumps(summary, indent=2))
    outputs_vol.commit()
    print("[filter_goldilocks] Complete:", json.dumps(summary, indent=2))
    return summary


def _make_vol_commit_callback():
    """Commit Modal Volume whenever Trainer saves a checkpoint."""
    from transformers import TrainerCallback

    class _VolCommitCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            try:
                outputs_vol.commit()
                print(f"[modal] Committed volume at global_step={state.global_step}")
            except Exception as exc:
                print(f"[modal] Volume commit warning: {exc}")
            return control

    return _VolCommitCallback()


@contextlib.contextmanager
def _patch_vllm_for_qwen35_text():
    """Ensure TRL's colocated vLLM LLM skips Qwen3.5 vision encoder profiling and Mamba prefix checkpoints."""
    import dataclasses
    import vllm as _vllm_mod
    from vllm.engine.arg_utils import EngineArgs

    supported = {f.name for f in dataclasses.fields(EngineArgs)}
    orig_llm = _vllm_mod.LLM

    class _Qwen35TextLLM(orig_llm):
        def __init__(self, *args, **kwargs):
            if "language_model_only" in supported:
                kwargs.setdefault("language_model_only", True)
            if "enable_prefix_caching" in supported:
                kwargs.setdefault("enable_prefix_caching", False)
            super().__init__(*args, **kwargs)

    _vllm_mod.LLM = _Qwen35TextLLM
    patched_trl = None
    try:
        import trl.trainer.grpo_trainer as _gt
        if hasattr(_gt, "LLM"):
            patched_trl = (_gt, _gt.LLM)
            _gt.LLM = _Qwen35TextLLM
    except Exception:
        pass
    try:
        yield
    finally:
        _vllm_mod.LLM = orig_llm
        if patched_trl is not None:
            patched_trl[0].LLM = patched_trl[1]


# ─── Step 3: Stage 1 Alignment / Cold-Start SFT ───────────────────────────────

@app.function(image=gpu_image, gpu="H100", volumes=VOLUMES, timeout=60 * 60 * 6, scaledown_window=600)
def train_sft_job(
    model_id: str = BASE_MODEL_ID,
    learning_rate: float = 1e-5,
    num_epochs: float = 1.0,
    max_seq_length: int = 12288,
    lora_r: int = 32,
) -> str:
    _setup_path()
    _enable_cuda_perf_flags()
    import torch
    from datasets import load_from_disk
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    data_dir = OUTPUTS_DIR / "data"
    rft_path = data_dir / "rft_sft"
    warmup_path = data_dir / "deepmath_sft_warmup"
    src_path = rft_path if rft_path.exists() else warmup_path
    if not src_path.exists():
        raise FileNotFoundError(
            "Neither `/outputs/data/rft_sft` nor `/outputs/data/deepmath_sft_warmup` exists. "
            "Run `prepare_data` or `filter_goldilocks` first."
        )

    sft_ds = load_from_disk(str(src_path))
    sft_out_dir = OUTPUTS_DIR / "sft_lora"
    merged_out_dir = OUTPUTS_DIR / "sft_merged"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=0.05,
    )

    sft_kwargs = _filter_supported_kwargs(
        SFTConfig,
        {
            "output_dir": str(sft_out_dir),
            "learning_rate": learning_rate,
            "num_train_epochs": num_epochs,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "bf16": True,
            "gradient_checkpointing": True,
            "use_liger_kernel": True,
            "max_length": max_seq_length,
            "logging_steps": 5,
            "save_strategy": "steps",
            "save_steps": 50,
            "save_total_limit": 2,
            "report_to": "wandb" if os.environ.get("WANDB_API_KEY") else "none",
        },
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_ds,
        args=SFTConfig(**sft_kwargs),
        peft_config=peft_config,
        callbacks=[_make_vol_commit_callback()],
    )
    trainer.train()

    merged_model = trainer.model.merge_and_unload()
    merged_out_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_out_dir))
    tokenizer.save_pretrained(str(merged_out_dir))

    _seal_evidence_dir(merged_out_dir)
    outputs_vol.commit()
    print(f"[train_sft] Merged SFT checkpoint saved to {merged_out_dir}")
    return str(merged_out_dir)


# ─── Step 4: Stage 2 Production SAPO / CISPO / DAPO Post-Training ─────────────

@app.function(image=gpu_image, gpu="H100", volumes=VOLUMES, timeout=60 * 60 * 12, scaledown_window=600)
def train_grpo_job(
    domain_mode: str = "mixed",  # "mixed" | "math" | "logic"
    loss_type: str = "sapo",     # "sapo" (2026 Qwen3.5-9B top) | "cispo" | "dapo"
    model_path: str = "",
    use_goldilocks: bool = True,
    max_steps: int = 70,
    num_generations: int = 6,
    learning_rate: float = 5e-6,
    kl_beta: float = 0.0,
    max_prompt_length: int = 4096,
    max_completion_length: int = 12288,
    steps_per_generation: int = 0,
    gradient_accumulation_steps: int = 0,
    lora_r: int = 32,
    vllm_gpu_memory_utilization: float = 0.42,
    snapshot_every: int = 10,
    run_tag: str = "",
) -> str:
    _setup_path()
    _enable_cuda_perf_flags()
    import torch
    from datasets import load_from_disk
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from prod.observability import (
        RolloutObserver,
        RolloutObserverCallback,
        make_observed_reward_funcs,
    )

    sft_merged = OUTPUTS_DIR / "sft_merged"
    resolved_model = model_path or (str(sft_merged) if sft_merged.exists() else BASE_MODEL_ID)

    data_dir = OUTPUTS_DIR / "data"
    dataset_map = {
        "mixed": ("grpo_goldilocks", "mixed_train"),
        "math": ("math_train_goldilocks", "math_train"),
        "logic": ("logic_train_goldilocks", "logic_train"),
    }
    if domain_mode not in dataset_map:
        raise ValueError(f"Unsupported domain_mode={domain_mode!r}; expected mixed|math|logic")

    gold_name, raw_name = dataset_map[domain_mode]
    gold_path = data_dir / gold_name
    raw_path = data_dir / raw_name
    if use_goldilocks and gold_path.exists():
        train_ds = load_from_disk(str(gold_path))
    elif raw_path.exists():
        train_ds = load_from_disk(str(raw_path))
        # Drop easy saturated subsets so GRPO/SAPO keeps high reward variance per step
        easy_math_tasks = {"simple_equations", "fraction_simplification", "prime_factorization", "complex_arithmetic", "gsm_symbolic"}
        filtered_ds = train_ds.filter(
            lambda r: (
                r["task_name"] not in easy_math_tasks
                and r["source"] != "MiniMaxAI/SynLogic:easy:train"
            )
        )
        if len(filtered_ds) >= 200:
            print(f"[train_grpo] Hard-curriculum filter ({domain_mode}): {len(train_ds)} -> {len(filtered_ds)} prompts")
            train_ds = filtered_ds
    else:
        raise FileNotFoundError(f"Dataset {raw_path} not found. Run `prepare_data` first.")

    slug = run_tag or f"{domain_mode}_{loss_type}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = OUTPUTS_DIR / "runs" / slug
    adapter_dir = OUTPUTS_DIR / "adapters" / slug
    merged_dir = OUTPUTS_DIR / f"grpo_merged_{slug}"
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    observer = RolloutObserver(
        output_dir=str(run_dir),
        num_generations=num_generations,
        snapshot_every=snapshot_every,
        snapshot_samples=8,
    )
    reward_funcs = make_observed_reward_funcs(observer)

    tokenizer = AutoTokenizer.from_pretrained(resolved_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=0.0,
    )

    grpo_raw_kwargs: Dict[str, Any] = {
        "output_dir": str(run_dir),
        "loss_type": loss_type,
        "beta": kl_beta,
        "epsilon": 0.2,
        "epsilon_high": 5.0 if loss_type == "cispo" else 0.28,
        "sapo_temperature_pos": 1.0,
        "sapo_temperature_neg": 1.05,
        "scale_rewards": "batch",
        "multi_objective_aggregation": "normalize_then_sum",
        "reward_weights": [1.0, 0.5],
        "mask_truncated_completions": True,

        # Colocated vLLM + Liger chunked head loss (handles ~248k Qwen3.5 vocab in BF16/FP32-loss)
        "use_vllm": True,
        "vllm_mode": "colocate",
        "vllm_gpu_memory_utilization": vllm_gpu_memory_utilization,
        "vllm_max_model_length": max(32768, max_prompt_length + max_completion_length),
        "vllm_enable_sleep_mode": True,
        "vllm_importance_sampling_correction": True,
        "vllm_importance_sampling_mode": "token_truncate",
        "use_liger_loss": True,

        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": min(5, max(1, max_steps // 6)),
        "max_grad_norm": 1.0,
        "bf16": True,
        "gradient_checkpointing": True,
        "per_device_train_batch_size": 1,
        "steps_per_generation": (steps_per_generation or max(24, num_generations * 4)),
        "gradient_accumulation_steps": (gradient_accumulation_steps or max(12, num_generations * 2)),
        "num_generations": num_generations,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "temperature": 1.0,
        "top_p": 1.0,
        "max_steps": max_steps,
        "logging_steps": 1,
        "save_steps": max(4, min(10, max_steps // 2)),
        "save_total_limit": 3,
        "report_to": "wandb" if os.environ.get("WANDB_API_KEY") else "none",
    }
    grpo_args = GRPOConfig(**_filter_supported_kwargs(GRPOConfig, grpo_raw_kwargs))

    manifest = {
        "slug": slug,
        "domain_mode": domain_mode,
        "loss_type": loss_type,
        "base_or_sft_model": resolved_model,
        "dataset_path": str(gold_path if (use_goldilocks and gold_path.exists()) else raw_path),
        "dataset_size": len(train_ds),
        "max_steps": max_steps,
        "num_generations": num_generations,
        "learning_rate": learning_rate,
        "kl_beta": kl_beta,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "steps_per_generation": grpo_args.steps_per_generation,
        "gradient_accumulation_steps": grpo_args.gradient_accumulation_steps,
        "lora_r": lora_r,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"[train_grpo] Starting {loss_type.upper()} ({domain_mode}) on {resolved_model} ({len(train_ds)} prompts)...")
    model = AutoModelForCausalLM.from_pretrained(resolved_model, torch_dtype=torch.bfloat16)

    with _patch_vllm_for_qwen35_text():
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=reward_funcs,
            args=grpo_args,
            train_dataset=train_ds,
            peft_config=peft_config,
            callbacks=[RolloutObserverCallback(observer), _make_vol_commit_callback()],
        )
        trainer.train()

    # Save LoRA adapter for Weight-Space Programming (`hill_climb_merge`)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Also save merged BF16 checkpoint for direct eval
    merged = trainer.model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    if domain_mode == "mixed":
        latest_link = OUTPUTS_DIR / "grpo_merged"
        merged.save_pretrained(str(latest_link))
        tokenizer.save_pretrained(str(latest_link))

    _seal_evidence_dir(run_dir)
    _seal_evidence_dir(adapter_dir)
    outputs_vol.commit()
    print(f"[train_grpo] Adapter saved to {adapter_dir}; merged checkpoint at {merged_dir}")
    return str(adapter_dir)


# ─── Step 5: Weight-Space Programming & Validation Hill-Climbing ───────────────

@app.function(image=gpu_image, gpu="H100", volumes=VOLUMES, timeout=60 * 60 * 4, scaledown_window=600)
def hill_climb_merge_job(
    adapter_dirs: List[str],
    base_model_path: str = "",
    max_tokens: int = 24576,
    max_val_per_suite: int = 25,
    fast_sweep: bool = False,
    out_tag: str = "best",
    eval_tag: str = "",
    eval_max_per_benchmark: int = 0,
    eval_max_tokens: int = 10240,
) -> Dict[str, Any]:
    """
    Sweep Linear, TIES, DARE-TIES, and SLERP LoRA merges on H100 using vLLM LoRARequest
    over the disjoint `val_hillclimb` split (never touching test benchmarks!), select the
    Pareto-optimal merge, and materialize a merged BF16 checkpoint at `/outputs/best_merged`.
    """
    _setup_path()
    _enable_cuda_perf_flags()
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from prod.verifiers import verify_single
    from prod.weight_space import (
        apply_merged_adapter_to_base,
        generate_merge_candidates,
        select_pareto_best,
    )

    if len(adapter_dirs) < 2:
        raise ValueError(f"Provide at least 2 adapter paths to merge, got {adapter_dirs}")

    sft_merged = OUTPUTS_DIR / "sft_merged"
    resolved_base = base_model_path or (str(sft_merged) if sft_merged.exists() else BASE_MODEL_ID)

    data_dir = OUTPUTS_DIR / "data"
    math_vals = [load_from_disk(str(p)) for p in sorted(data_dir.glob("val_*math*"))]
    logic_vals = [
        load_from_disk(str(p))
        for p in sorted(data_dir.glob("val_*"))
        if "math" not in p.name
    ]
    if not math_vals or not logic_vals:
        raise FileNotFoundError("Missing val_* splits in /outputs/data. Run `prepare_data` first.")

    from datasets import concatenate_datasets

    math_val_ds = concatenate_datasets(math_vals).select(range(min(max_val_per_suite, sum(len(d) for d in math_vals))))
    logic_val_ds = concatenate_datasets(logic_vals).select(range(min(max_val_per_suite, sum(len(d) for d in logic_vals))))

    sweep_root = OUTPUTS_DIR / "merge_sweeps" / out_tag
    weight_grid = ([(0.5, 0.5)] if fast_sweep else [(0.5, 0.5), (0.7, 0.3)]) if len(adapter_dirs) == 2 else None
    methods = ("ties", "dare_ties", "slerp", "ortho_ties", "svc") if fast_sweep else ("linear", "ties", "dare_ties", "slerp", "ortho_ties", "svc")
    candidates = generate_merge_candidates(
        adapter_paths=adapter_dirs,
        out_root=str(sweep_root),
        weight_grid=weight_grid,
        ties_densities=(0.6,),
        dare_drop_rates=(0.3,),
        slerp_ts=(0.5,),
        include_methods=methods,
        materialize=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(resolved_base)
    math_prompts = [tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in math_val_ds]
    logic_prompts = [tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in logic_val_ds]

    llm = _create_text_llm(
        model_id=resolved_base,
        gpu_memory_utilization=0.88,
        enable_lora=True,
        max_lora_rank=64,
        max_num_seqs=256,
    )
    gen_max = _resolve_unbounded_max_tokens(llm, tokenizer, math_prompts + logic_prompts, max_tokens)
    sampling = _qwen35_thinking_sampling_params(n=1, max_tokens=gen_max, seed=42)

    def _eval_lora(lora_req: Optional[LoRARequest]) -> Dict[str, float]:
        combined_out = llm.generate(math_prompts + logic_prompts, sampling, lora_request=lora_req)
        m_out = combined_out[: len(math_prompts)]
        l_out = combined_out[len(math_prompts) :]
        m_hits = sum(
            verify_single(o.outputs[0].text, r["answer"], r["verifier_type"], r["task_name"], r["metadata_json"])[0] >= 0.99
            for r, o in zip(math_val_ds, m_out)
        )
        l_hits = sum(
            verify_single(o.outputs[0].text, r["answer"], r["verifier_type"], r["task_name"], r["metadata_json"])[0] >= 0.99
            for r, o in zip(logic_val_ds, l_out)
        )
        m_acc = m_hits / max(1, len(math_val_ds))
        l_acc = l_hits / max(1, len(logic_val_ds))
        return {"math_acc": round(m_acc, 4), "logic_acc": round(l_acc, 4), "mean_acc": round(0.5 * (m_acc + l_acc), 4)}

    results: List[Dict[str, Any]] = []
    # Include unmerged individual adapters as baselines in the hill-climb comparison
    lora_id = 1
    for i, ap in enumerate(adapter_dirs):
        scores = _eval_lora(LoRARequest(f"baseline_{i}", lora_id, ap))
        lora_id += 1
        results.append({"name": f"baseline_{Path(ap).name}", "method": "baseline", "out_dir": ap, **scores})
        print(f"[hill_climb] baseline_{Path(ap).name}: {scores}")

    for cand in candidates:
        scores = _eval_lora(LoRARequest(cand["name"], lora_id, cand["out_dir"]))
        lora_id += 1
        entry = {**cand, **scores}
        results.append(entry)
        print(f"[hill_climb] {cand['name']}: {scores}")

    selection = select_pareto_best(results, metric_keys=("math_acc", "logic_acc"), tie_breaker="mean")
    winner = selection["best"]
    report = {
        "base_model": resolved_base,
        "winner": winner,
        "pareto_frontier": selection["pareto_frontier"],
        "all_candidates": results,
    }
    (sweep_root / "hill_climb_results.json").write_text(json.dumps(report, indent=2))
    _seal_evidence_dir(sweep_root)
    outputs_vol.commit()
    print("[hill_climb] Winner:", json.dumps(winner, indent=2))

    if eval_tag:
        winner_lora = LoRARequest(f"eval_{winner['name']}", lora_id, winner["out_dir"])
        report["eval_report"] = _run_vllm_eval_on_suites(
            model_path=resolved_base,
            k_samples=1,
            max_tokens=eval_max_tokens,
            max_per_benchmark=eval_max_per_benchmark,
            tag=eval_tag,
            resume=True,
            llm=llm,
            lora_request=winner_lora,
            model_label=f"{resolved_base}+{winner['name']}",
        )

    del llm
    import gc
    gc.collect()

    best_merged_dir = OUTPUTS_DIR / "best_merged"
    apply_merged_adapter_to_base(
        base_model_path=resolved_base,
        merged_adapter_dir=winner["out_dir"],
        out_merged_model_dir=str(best_merged_dir),
        max_shard_size="2GB",
    )
    _seal_evidence_dir(best_merged_dir)
    outputs_vol.commit()
    print(f"[hill_climb] Materialized sharded best_merged at {best_merged_dir}")
    return report


# ─── Step 6: Full-Vocab KL Divergence Gate (0xSero/model-toolkit) ─────────────

@app.function(image=gpu_image, gpu="H100", volumes=VOLUMES, timeout=1800, scaledown_window=300)
def kl_check_job(
    ref_model_path: str = BASE_MODEL_ID,
    cand_model_path: str = "",
    num_prompts: int = 32,
) -> Dict[str, Any]:
    """Full-vocabulary teacher-forced KL(ref || candidate) in FP32 logits + FP64 log_softmax."""
    _setup_path()
    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer

    best_merged = OUTPUTS_DIR / "best_merged"
    grpo_merged = OUTPUTS_DIR / "grpo_merged"
    resolved_cand = cand_model_path or (
        str(best_merged) if best_merged.exists() else str(grpo_merged)
    )
    if not Path(resolved_cand).exists():
        raise FileNotFoundError(f"Candidate model path not found: {resolved_cand}")

    val_files = sorted((OUTPUTS_DIR / "data").glob("val_*"))
    if not val_files:
        raise FileNotFoundError("No val_* splits found in /outputs/data.")
    panel_ds = load_from_disk(str(val_files[0]))
    panel_ds = panel_ds.select(range(min(num_prompts, len(panel_ds))))

    tok_ref = AutoTokenizer.from_pretrained(ref_model_path)
    tok_cand = AutoTokenizer.from_pretrained(resolved_cand)
    assert tok_ref.get_vocab() == tok_cand.get_vocab(), "Tokenizer vocabulary mismatch!"

    texts = [
        tok_ref.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in panel_ds
    ]

    def _collect_logprobs(model_path: str) -> List[torch.Tensor]:
        m = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
        m.eval()
        out_lps: List[torch.Tensor] = []
        with torch.no_grad():
            for txt in texts:
                ids = tok_ref(txt, return_tensors="pt").input_ids.to(m.device)
                logits = m(ids).logits[:, :-1, :].float()
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Non-finite logits detected in {model_path}")
                lp = F.log_softmax(logits.double(), dim=-1).squeeze(0).cpu()
                out_lps.append(lp)
        del m
        torch.cuda.empty_cache()
        return out_lps

    ref_lps = _collect_logprobs(ref_model_path)
    cand_lps = _collect_logprobs(resolved_cand)

    seq_kls: List[float] = []
    for lp_r, lp_c in zip(ref_lps, cand_lps):
        kl_tok = (lp_r.exp() * (lp_r - lp_c)).sum(dim=-1)
        seq_kls.append(float(kl_tok.mean().item()))

    mean_kl = sum(seq_kls) / max(1, len(seq_kls))
    report = {
        "ref_model": ref_model_path,
        "cand_model": resolved_cand,
        "num_sequences": len(seq_kls),
        "mean_kl_nats": round(mean_kl, 6),
        "max_seq_kl_nats": round(max(seq_kls), 6),
    }
    print("[kl_check]", json.dumps(report, indent=2))
    return report


# ─── Step 7: Unseen Global Evaluation (Pass@1, Pass@k, Maj@k, Evidence) ──────

def _run_vllm_eval_on_suites(
    model_path: str = "",
    k_samples: int = 1,
    max_tokens: int = 81920,
    max_per_benchmark: int = 0,
    tag: str = "latest",
    resume: bool = True,
    llm: Any = None,
    lora_request: Any = None,
    model_label: str = "",
) -> Dict[str, Any]:
    """Run streaming continuous-batching unseen evaluation on a fresh or already-loaded vLLM engine."""
    _setup_path()
    _enable_cuda_perf_flags()
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    from prod.datasets_builder import build_eval_suite
    from prod.verifiers import has_clean_answer_format, split_thinking, verify_single

    best_merged = OUTPUTS_DIR / "best_merged"
    grpo_merged = OUTPUTS_DIR / "grpo_merged"
    resolved_model = model_path or (
        str(best_merged) if best_merged.exists() else (str(grpo_merged) if grpo_merged.exists() else BASE_MODEL_ID)
    )
    reported_model = model_label or resolved_model

    data_dir = OUTPUTS_DIR / "data"
    suites: Dict[str, Any] = {}
    for eval_dir in sorted(data_dir.glob("eval_*")):
        suites[eval_dir.name.replace("eval_", "", 1)] = load_from_disk(str(eval_dir))
    if not suites:
        suites = build_eval_suite(math_limit=100, rg_eval_per_task=25)

    # Order longest competition math suites first (LPT scheduling) so all suites share
    # ONE continuous-batching vLLM pass with zero tail-wait bubbles between benchmarks.
    priority_order = [
        "aime_2025",
        "putnam_axiom",
        "putnam_axiom_variations",
        "math_500",
        "bbeh",
        "rg_analytical",
        "rg_logic",
        "zebralogic",
        "gsm8k",
    ]
    ordered_names = [n for n in priority_order if n in suites] + [n for n in sorted(suites) if n not in priority_order]

    tokenizer = AutoTokenizer.from_pretrained(resolved_model)
    flat_records: List[tuple[str, int, Dict[str, Any], str]] = []
    for name in ordered_names:
        ds = suites[name]
        if max_per_benchmark > 0 and len(ds) > max_per_benchmark:
            ds = ds.select(range(max_per_benchmark))
            suites[name] = ds
        for idx, row in enumerate(ds):
            pt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            flat_records.append((name, idx, row, pt))

    # Locate or create persistent eval directory so interrupted runs resume cleanly
    evals_root = OUTPUTS_DIR / "evals"
    evals_root.mkdir(parents=True, exist_ok=True)
    eval_run_dir = evals_root / tag if (resume and tag != "latest") else evals_root / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    if resume and tag != "latest" and not (eval_run_dir / "attempts.jsonl").exists():
        prior_dirs = sorted(
            [p for p in evals_root.glob(f"{tag}_*") if (p / "attempts.jsonl").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if prior_dirs:
            eval_run_dir = prior_dirs[0]
    eval_run_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = eval_run_dir / "attempts.jsonl"

    # Load any previously persisted completions and compact out partial lines
    saved_map: Dict[tuple[str, int, int], Dict[str, Any]] = {}
    if resume and attempts_path.exists():
        for raw_line in attempts_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (str(rec["benchmark"]), int(rec["index"]), int(rec["sample_idx"]))
                saved_map[key] = rec
            except Exception:
                continue
        if saved_map:
            tmp_compact = eval_run_dir / "attempts.jsonl.tmp"
            with tmp_compact.open("w", encoding="utf-8") as tf:
                for rec in saved_map.values():
                    tf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(tmp_compact, attempts_path)

    pending_records = [
        item
        for item in flat_records
        if not all((item[0], item[1], j) in saved_map for j in range(k_samples))
    ]
    resumed_prompts = len(flat_records) - len(pending_records)
    print(
        f"[evaluate] Total prompts={len(flat_records)} | already_saved={resumed_prompts} | "
        f"remaining={len(pending_records)} | dir={eval_run_dir}"
    )

    total_elapsed = 0.0
    if pending_records:
        if llm is None:
            llm = _create_text_llm(
                model_id=resolved_model,
                gpu_memory_utilization=0.88,
                max_num_seqs=256,
                enable_prefix_caching=False,
            )
        pending_prompts = [item[3] for item in pending_records]
        resolved_max_tokens = _resolve_unbounded_max_tokens(llm, tokenizer, pending_prompts, max_tokens)
        sampling = _qwen35_thinking_sampling_params(
            n=k_samples,
            max_tokens=resolved_max_tokens,
            seed=42 if k_samples == 1 else None,
        )

        config_record = {
            "model": reported_model,
            "k_samples": k_samples,
            "max_tokens": resolved_max_tokens,
            "requested_max_tokens": max_tokens,
            "total_prompts_batched": len(flat_records),
            "enable_prefix_caching": False,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "presence_penalty": sampling.presence_penalty,
            "enable_thinking": True,
            "tag": tag,
        }
        (eval_run_dir / "config.json").write_text(json.dumps(config_record, indent=2))
        outputs_vol.commit()

        print(
            f"[evaluate] Streaming {len(pending_records)} remaining prompts (no prefix caching, "
            f"max_tokens={resolved_max_tokens}, max_num_seqs=256) with per-completion checkpointing..."
        )
        t_all = time.time()
        last_commit = t_all
        streamed_done = 0
        streamed_tokens = 0
        req_to_meta: Dict[str, tuple[str, int, Dict[str, Any]]] = {}
        pending_iter = iter((name, idx, row) for (name, idx, row, _) in pending_records)

        with attempts_path.open("a", encoding="utf-8") as af:
            orig_add = llm.llm_engine.add_request
            orig_step = llm.llm_engine.step

            def _tracked_add(request_id, *args, **kwargs):
                req_to_meta[str(request_id)] = next(pending_iter)
                return orig_add(request_id, *args, **kwargs)

            def _tracked_step():
                nonlocal last_commit, streamed_done, streamed_tokens
                step_outputs = orig_step()
                wrote_any = False
                for req_out in step_outputs:
                    if not getattr(req_out, "finished", False):
                        continue
                    meta = req_to_meta.pop(str(req_out.request_id), None)
                    if meta is None:
                        continue
                    name, idx, row = meta
                    for j, comp in enumerate(req_out.outputs):
                        out_toks = len(getattr(comp, "token_ids", ()) or ())
                        streamed_tokens += out_toks
                        score, ext = verify_single(
                            completion_text=comp.text,
                            answer=row["answer"],
                            verifier_type=row["verifier_type"],
                            task_name=row["task_name"],
                            metadata_json=row["metadata_json"],
                        )
                        rec = {
                            "benchmark": name,
                            "index": idx,
                            "sample_idx": j,
                            "task": row["task_name"],
                            "gold": row["answer"],
                            "extracted": ext,
                            "correct": score >= 0.99,
                            "finish_reason": comp.finish_reason,
                            "output_tokens": out_toks,
                            "raw_completion": comp.text,
                        }
                        saved_map[(name, idx, j)] = rec
                        af.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        wrote_any = True
                    streamed_done += 1

                if wrote_any:
                    af.flush()
                    now = time.time()
                    if (now - last_commit) >= 20.0 or streamed_done == len(pending_records):
                        os.fsync(af.fileno())
                        outputs_vol.commit()
                        dt = max(0.1, now - t_all)
                        print(
                            f"[eval-stream] {resumed_prompts + streamed_done}/{len(flat_records)} saved "
                            f"(+{streamed_done} new, {streamed_tokens} tok, {streamed_tokens / dt:.1f} tok/s)"
                        )
                        last_commit = now
                return step_outputs

            llm.llm_engine.add_request = _tracked_add
            llm.llm_engine.step = _tracked_step
            try:
                llm.generate(pending_prompts, sampling, lora_request=lora_request)
            finally:
                llm.llm_engine.add_request = orig_add
                llm.llm_engine.step = orig_step
                af.flush()
                os.fsync(af.fileno())
                outputs_vol.commit()

        total_elapsed = max(0.01, round(time.time() - t_all, 2))
    else:
        cfg_file = eval_run_dir / "config.json"
        config_record = json.loads(cfg_file.read_text()) if cfg_file.exists() else {"model": resolved_model, "k_samples": k_samples, "tag": tag}

    # Aggregate final report from persisted saved_map (covers both resumed and new completions)
    report: Dict[str, Any] = {"status": "complete", **config_record, "total_elapsed_sec": total_elapsed, "benchmarks": {}}
    grand_out_tokens = 0

    for name in ordered_names:
        ds = suites[name]
        pass_at_1 = 0
        pass_at_k = 0
        maj_at_k = 0
        think_closed_cnt = 0
        fmt_cnt = 0
        truncated_cnt = 0
        no_answer_cnt = 0
        total_out_tokens = 0

        for idx, row in enumerate(ds):
            hits: List[bool] = []
            extracted_answers: List[str] = []
            for j in range(k_samples):
                rec = saved_map.get((name, idx, j))
                if rec is None:
                    continue
                is_hit = bool(rec.get("correct", False))
                ext = rec.get("extracted", "")
                raw_text = rec.get("raw_completion", "")
                total_out_tokens += int(rec.get("output_tokens", 0))
                hits.append(is_hit)
                if ext:
                    extracted_answers.append(ext)
                if j == 0:
                    _, _, closed = split_thinking(raw_text)
                    if closed:
                        think_closed_cnt += 1
                    if has_clean_answer_format(raw_text):
                        fmt_cnt += 1
                    if rec.get("finish_reason") == "length":
                        truncated_cnt += 1
                    if not ext:
                        no_answer_cnt += 1

            if hits and hits[0]:
                pass_at_1 += 1
            if any(hits):
                pass_at_k += 1

            if extracted_answers:
                maj_ans, _ = Counter(extracted_answers).most_common(1)[0]
                maj_score, _ = verify_single(
                    completion_text=f"</think>\n\\boxed{{{maj_ans}}}",
                    answer=row["answer"],
                    verifier_type=row["verifier_type"],
                    task_name=row["task_name"],
                    metadata_json=row["metadata_json"],
                )
                if maj_score >= 0.99:
                    maj_at_k += 1

        grand_out_tokens += total_out_tokens
        total = len(ds)
        total_attempts = max(1, total * k_samples)
        report["benchmarks"][name] = {
            "total": total,
            "pass_at_1": round(pass_at_1 / max(1, total), 4),
            "pass_at_k": round(pass_at_k / max(1, total), 4),
            "maj_at_k": round(maj_at_k / max(1, total), 4),
            "think_closed_rate": round(think_closed_cnt / max(1, total), 4),
            "format_rate": round(fmt_cnt / max(1, total), 4),
            "truncated": truncated_cnt,
            "no_answer": no_answer_cnt,
            "avg_output_tokens": round(total_out_tokens / total_attempts, 1),
        }
        print(
            f"[eval] {name}: pass@1={report['benchmarks'][name]['pass_at_1']:.1%} "
            f"maj@{k_samples}={report['benchmarks'][name]['maj_at_k']:.1%} "
            f"pass@{k_samples}={report['benchmarks'][name]['pass_at_k']:.1%} "
            f"(trunc={truncated_cnt}/{total}, avg_tok={report['benchmarks'][name]['avg_output_tokens']})"
        )

    report["total_output_tokens"] = grand_out_tokens
    report["overall_tok_per_sec"] = round(grand_out_tokens / max(0.01, total_elapsed), 1)
    print(f"[evaluate] Finished {len(flat_records)} prompts ({grand_out_tokens} tok) in {total_elapsed}s ({report['overall_tok_per_sec']} tok/s)")

    (eval_run_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    _seal_evidence_dir(eval_run_dir)
    outputs_vol.commit()
    print(f"[evaluate] Sealed report saved to {eval_run_dir}")
    return report


@app.function(image=gpu_image, gpu="H100", volumes=VOLUMES, timeout=60 * 60 * 4, scaledown_window=600)
def evaluate_job(
    model_path: str = "",
    k_samples: int = 1,
    max_tokens: int = 81920,
    max_per_benchmark: int = 0,
    tag: str = "latest",
    resume: bool = True,
) -> Dict[str, Any]:
    return _run_vllm_eval_on_suites(
        model_path=model_path,
        k_samples=k_samples,
        max_tokens=max_tokens,
        max_per_benchmark=max_per_benchmark,
        tag=tag,
        resume=resume,
    )


@app.function(
    image=cpu_image,
    volumes=VOLUMES,
    secrets=[modal.Secret.from_name("hf-token")],
    timeout=3600,
)
def push_to_hf_job(
    repo_id: str = "Abhishekghoshalgo/qwen3.5-9b-posttrain",
    subdirs: str = "sft_lora/checkpoint-157,adapters,evals",
    private: bool = True,
    include_optimizer: bool = False,
    commit_message: str = "",
) -> Dict[str, Any]:
    """Upload selected `/outputs` artifacts directly to a private Hugging Face repo (CPU-only)."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN missing inside Modal container; attach `hf-token` secret.")

    outputs_vol.reload()
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

    ignore = ["README.md"] if include_optimizer else ["README.md", "optimizer.pt", "scheduler.pt", "rng_state*.pth", "*.tmp"]
    uploaded: List[Dict[str, str]] = []
    for raw_sub in [s.strip().strip("/") for s in subdirs.split(",") if s.strip()]:
        local_path = OUTPUTS_DIR / raw_sub
        if not local_path.exists():
            print(f"[push_to_hf] Skipping missing path: {local_path}")
            continue
        msg = commit_message or f"Upload {raw_sub} from Modal qwen35-rl-outputs"
        if local_path.is_file():
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=raw_sub,
                repo_id=repo_id,
                repo_type="model",
                commit_message=msg,
            )
        else:
            api.upload_folder(
                folder_path=str(local_path),
                path_in_repo=raw_sub,
                repo_id=repo_id,
                repo_type="model",
                ignore_patterns=ignore or None,
                commit_message=msg,
            )
        uploaded.append({"subdir": raw_sub, "repo_id": repo_id})
        print(f"[push_to_hf] Uploaded /outputs/{raw_sub} -> https://huggingface.co/{repo_id}/tree/main/{raw_sub}")

    return {"repo_id": repo_id, "private": private, "uploaded": uploaded}


# ─── Modal CLI Entrypoints ─────────────────────────────────────────────────────

@app.local_entrypoint()
def smoke_check(model_id: str = BASE_MODEL_ID):
    print(json.dumps(smoke_check_job.remote(model_id=model_id), indent=2))


@app.local_entrypoint()
def prepare_data(
    dapo_math_samples: int = 4000,
    deepmath_samples: int = 3000,
    skywork_math_samples: int = 3000,
    synlogic_easy_samples: int = 1500,
    synlogic_hard_samples: int = 2500,
    sft_warmup_samples: int = 2500,
):
    res = prepare_data_job.remote(
        dapo_math_samples=dapo_math_samples,
        deepmath_samples=deepmath_samples,
        skywork_math_samples=skywork_math_samples,
        synlogic_easy_samples=synlogic_easy_samples,
        synlogic_hard_samples=synlogic_hard_samples,
        sft_warmup_samples=sft_warmup_samples,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def filter_goldilocks(
    dataset_name: str = "mixed_train",
    max_prompts: int = 2500,
    num_samples: int = 8,
    max_tokens: int = 0,
):
    res = filter_goldilocks_job.remote(
        dataset_name=dataset_name,
        max_prompts=max_prompts,
        num_samples_per_prompt=num_samples,
        max_tokens=max_tokens,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def train_sft(learning_rate: float = 1e-5, epochs: float = 1.0, max_seq_length: int = 12288, lora_r: int = 32):
    print(
        "SFT merged model:",
        train_sft_job.remote(learning_rate=learning_rate, num_epochs=epochs, max_seq_length=max_seq_length, lora_r=lora_r),
    )


@app.local_entrypoint()
def train_grpo(
    domain_mode: str = "mixed",
    loss_type: str = "sapo",
    model_path: str = "",
    use_goldilocks: bool = True,
    max_steps: int = 70,
    num_generations: int = 6,
    learning_rate: float = 5e-6,
    kl_beta: float = 0.0,
    max_completion_length: int = 12288,
    steps_per_generation: int = 0,
    gradient_accumulation_steps: int = 0,
    lora_r: int = 32,
    run_tag: str = "",
):
    print(
        "GRPO adapter:",
        train_grpo_job.remote(
            domain_mode=domain_mode,
            loss_type=loss_type,
            model_path=model_path,
            use_goldilocks=use_goldilocks,
            max_steps=max_steps,
            num_generations=num_generations,
            learning_rate=learning_rate,
            kl_beta=kl_beta,
            max_completion_length=max_completion_length,
            steps_per_generation=steps_per_generation,
            gradient_accumulation_steps=gradient_accumulation_steps,
            lora_r=lora_r,
            run_tag=run_tag,
        ),
    )


@app.local_entrypoint()
def hill_climb_merge(
    adapters: str,
    base_model_path: str = "",
    max_tokens: int = 24576,
    max_val_per_suite: int = 25,
    fast_sweep: bool = False,
    out_tag: str = "best",
    eval_tag: str = "",
    eval_max_per_benchmark: int = 0,
    eval_max_tokens: int = 10240,
):
    adapter_list = [a.strip() for a in adapters.split(",") if a.strip()]
    res = hill_climb_merge_job.remote(
        adapter_dirs=adapter_list,
        base_model_path=base_model_path,
        max_tokens=max_tokens,
        max_val_per_suite=max_val_per_suite,
        fast_sweep=fast_sweep,
        out_tag=out_tag,
        eval_tag=eval_tag,
        eval_max_per_benchmark=eval_max_per_benchmark,
        eval_max_tokens=eval_max_tokens,
    )
    print(json.dumps(res["winner"], indent=2))
    if "eval_report" in res:
        print(json.dumps(res["eval_report"]["benchmarks"], indent=2))


@app.local_entrypoint()
def kl_check(ref_model: str = BASE_MODEL_ID, cand_model: str = "", num_prompts: int = 32):
    print(json.dumps(kl_check_job.remote(ref_model_path=ref_model, cand_model_path=cand_model, num_prompts=num_prompts), indent=2))


@app.local_entrypoint()
def evaluate(
    model_path: str = "",
    k_samples: int = 1,
    max_tokens: int = 81920,
    max_per_benchmark: int = 0,
    tag: str = "latest",
    resume: bool = True,
):
    res = evaluate_job.remote(
        model_path=model_path,
        k_samples=k_samples,
        max_tokens=max_tokens,
        max_per_benchmark=max_per_benchmark,
        tag=tag,
        resume=resume,
    )
    print(json.dumps(res["benchmarks"], indent=2))


@app.local_entrypoint()
def push_to_hf(
    repo_id: str = "Abhishekghoshalgo/qwen3.5-9b-posttrain",
    subdirs: str = "sft_lora/checkpoint-157,adapters,evals",
    private: bool = True,
    include_optimizer: bool = False,
    commit_message: str = "",
):
    res = push_to_hf_job.remote(
        repo_id=repo_id,
        subdirs=subdirs,
        private=private,
        include_optimizer=include_optimizer,
        commit_message=commit_message,
    )
    print(json.dumps(res, indent=2))
