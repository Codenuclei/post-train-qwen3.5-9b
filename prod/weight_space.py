"""
Production Weight-Space Programming Module for Qwen3.5-9B PEFT LoRA & HF Checkpoints.

Provides zero-base-model-RAM LoRA adapter algebra (operating directly on
`adapter_model.safetensors` / `adapter_model.bin` tensors on CPU), BF16 base-model
materialization for `vLLM`, and structured hill-climbing candidate generation +
Pareto selection for Modal `L40S` evaluation on `val_hillclimb`.

Supported adapter algebra:
- `linear_merge_adapters`: Weighted linear / task-vector interpolation.
- `ties_merge_adapters`: TIES-Merging (magnitude trim, weighted majority sign election,
  and disjoint averaging over agreeing parameters).
- `dare_ties_merge_adapters`: DARE stochastic drop + `1 / (1 - drop_rate)` rescaling
  followed by TIES-Merging.
- `slerp_merge_adapters`: Per-tensor Spherical Linear Interpolation (SLERP) with
  automatic linear fallback for near-zero or collinear tensors.
- `apply_merged_adapter_to_base`: Merges a LoRA adapter directory into a clean BF16
  HuggingFace checkpoint ready for `vLLM`.
- `generate_merge_candidates` / `materialize_merge_candidate` / `select_pareto_best`:
  Structured recipe generator and Pareto-frontier selector for hill-climbing search.
"""
from __future__ import annotations

import copy
import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import torch

try:
    from safetensors.torch import load_file as _safetensors_load_file
    from safetensors.torch import save_file as _safetensors_save_file

    HAS_SAFETENSORS = True
except ImportError:
    _safetensors_load_file = None
    _safetensors_save_file = None
    HAS_SAFETENSORS = False


PathLike = Union[str, Path]


# ─── Serialization & Config Alignment Helpers ──────────────────────────────────

def load_adapter_weights(
    adapter_dir: PathLike,
    *,
    require_config: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Load a PEFT LoRA adapter's tensors and `adapter_config.json` on CPU.

    Supports `adapter_model.safetensors` (preferred) with automatic fallback to
    `adapter_model.bin` (`torch.load`), without loading the base model.
    """
    adapter_path = Path(adapter_dir)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_path}")

    st_file = adapter_path / "adapter_model.safetensors"
    bin_file = adapter_path / "adapter_model.bin"

    if st_file.exists():
        if not HAS_SAFETENSORS or _safetensors_load_file is None:
            if bin_file.exists():
                state_dict = _torch_load_cpu(bin_file)
            else:
                raise ImportError(
                    f"`safetensors` is not installed and no `adapter_model.bin` fallback exists in {adapter_path}."
                )
        else:
            state_dict = _safetensors_load_file(str(st_file), device="cpu")
    elif bin_file.exists():
        state_dict = _torch_load_cpu(bin_file)
    else:
        raise FileNotFoundError(
            f"Neither `adapter_model.safetensors` nor `adapter_model.bin` found in {adapter_path}"
        )

    config_path = adapter_path / "adapter_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    elif require_config:
        raise FileNotFoundError(f"`adapter_config.json` not found in {adapter_path}")
    else:
        config = {}

    return state_dict, config


def _torch_load_cpu(path: Path) -> Dict[str, torch.Tensor]:
    try:
        loaded = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        loaded = torch.load(str(path), map_location="cpu")
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected state dict in {path}, got {type(loaded).__name__}")
    return loaded


def save_adapter_weights(
    out_dir: PathLike,
    state_dict: Dict[str, torch.Tensor],
    config: Dict[str, Any],
    *,
    merge_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Save merged LoRA weights (`adapter_model.safetensors` or `.bin` fallback) and
    `adapter_config.json` into `out_dir`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    clean_state = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}

    if HAS_SAFETENSORS and _safetensors_save_file is not None:
        _safetensors_save_file(
            clean_state,
            str(out_path / "adapter_model.safetensors"),
            metadata={"format": "pt"},
        )
    else:
        warnings.warn(
            "`safetensors` is unavailable; saving merged adapter as `adapter_model.bin` via `torch.save`.",
            RuntimeWarning,
            stacklevel=2,
        )
        torch.save(clean_state, str(out_path / "adapter_model.bin"))

    if config:
        (out_path / "adapter_config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if merge_metadata is not None:
        (out_path / "merge_metadata.json").write_text(
            json.dumps(merge_metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return out_path


def _effective_lora_scale(config: Dict[str, Any]) -> Optional[float]:
    r = config.get("r")
    alpha = config.get("lora_alpha")
    if r is None or alpha is None:
        return None
    r_val = float(r)
    if r_val <= 0:
        raise ValueError(f"Invalid LoRA rank `r={r}` in adapter_config.json")
    denom = math.sqrt(r_val) if config.get("use_rslora", False) else r_val
    return float(alpha) / denom


def _is_lora_a_key(key: str) -> bool:
    return ".lora_A." in key or key.endswith(".lora_A.weight") or "lora_A" in key.split(".")


def _is_lora_b_key(key: str) -> bool:
    return ".lora_B." in key or key.endswith(".lora_B.weight") or "lora_B" in key.split(".")


def _convert_adapter_rank_and_alpha(
    state_dict: Dict[str, torch.Tensor],
    src_config: Dict[str, Any],
    target_r: Optional[int],
    target_scale: Optional[float],
) -> Dict[str, torch.Tensor]:
    """
    Convert a LoRA adapter state dict to match `(target_r, target_scale)` while
    preserving the effective linear update `delta_W = scale * B @ A`.
    """
    src_r = src_config.get("r")
    src_scale = _effective_lora_scale(src_config)

    # Compute symmetric factor so sqrt(factor) on A and B yields exact scale ratio
    factor = 1.0
    if src_scale is not None and target_scale is not None and target_scale > 0:
        factor = src_scale / target_scale
    sqrt_factor = math.sqrt(max(factor, 0.0))

    converted: Dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        t = tensor
        is_a = _is_lora_a_key(key)
        is_b = _is_lora_b_key(key)

        if (is_a or is_b) and abs(factor - 1.0) > 1e-8:
            t = (t.float() * sqrt_factor).to(dtype=tensor.dtype)

        if target_r is not None and src_r is not None and int(src_r) != int(target_r):
            if t.ndim != 2:
                converted[key] = t
                continue
            if is_a:
                if t.shape[0] > target_r:
                    raise ValueError(
                        f"Cannot pad rank {t.shape[0]} down to target_r={target_r} for {key}"
                    )
                if t.shape[0] < target_r:
                    pad = torch.zeros(
                        (target_r - t.shape[0], t.shape[1]),
                        dtype=t.dtype,
                        device=t.device,
                    )
                    t = torch.cat([t, pad], dim=0)
            elif is_b:
                if t.shape[1] > target_r:
                    raise ValueError(
                        f"Cannot pad rank {t.shape[1]} down to target_r={target_r} for {key}"
                    )
                if t.shape[1] < target_r:
                    pad = torch.zeros(
                        (t.shape[0], target_r - t.shape[1]),
                        dtype=t.dtype,
                        device=t.device,
                    )
                    t = torch.cat([t, pad], dim=1)

        converted[key] = t

    return converted


def _load_and_align_adapters(
    adapter_paths: Sequence[PathLike],
    *,
    allow_rank_mismatch: bool = True,
    strict_keys: bool = False,
) -> Tuple[List[Dict[str, torch.Tensor]], Dict[str, Any], List[str]]:
    """
    Load multiple LoRA adapters, validate/convert `adapter_config.json` rank and
    alpha compatibility, and align tensor key sets cleanly.
    """
    if len(adapter_paths) == 0:
        raise ValueError("`adapter_paths` must contain at least one adapter directory.")

    raw_states: List[Dict[str, torch.Tensor]] = []
    configs: List[Dict[str, Any]] = []
    for p in adapter_paths:
        sd, cfg = load_adapter_weights(p)
        raw_states.append(sd)
        configs.append(cfg)

    merged_config = copy.deepcopy(next((c for c in configs if c), {}))
    ranks = [int(c["r"]) for c in configs if "r" in c and c["r"] is not None]
    alphas = [float(c["lora_alpha"]) for c in configs if "lora_alpha" in c and c["lora_alpha"] is not None]
    rsloras = [bool(c.get("use_rslora", False)) for c in configs if c]

    target_r: Optional[int] = None
    if ranks:
        if len(set(ranks)) > 1:
            if not allow_rank_mismatch:
                raise ValueError(f"Mismatched LoRA ranks across adapters: {ranks}")
            target_r = max(ranks)
            warnings.warn(
                f"Mismatched LoRA ranks {ranks}; zero-padding and rescaling all adapters to rank r={target_r}.",
                UserWarning,
                stacklevel=3,
            )
            merged_config["r"] = target_r
        else:
            target_r = ranks[0]

    if len(set(alphas)) > 1 or len(set(rsloras)) > 1:
        warnings.warn(
            f"Mismatched LoRA scaling across adapters (alphas={alphas}, use_rslora={rsloras}); "
            f"rescaling adapter weights to match target config.",
            UserWarning,
            stacklevel=3,
        )

    target_scale = _effective_lora_scale(merged_config) if merged_config else None

    # Merge target_modules union if lists differ across adapters
    module_sets = [c.get("target_modules") for c in configs if isinstance(c.get("target_modules"), list)]
    if module_sets:
        union_modules: List[str] = []
        seen = set()
        for mods in module_sets:
            for m in mods:
                if m not in seen:
                    seen.add(m)
                    union_modules.append(m)
        merged_config["target_modules"] = union_modules

    aligned_states: List[Dict[str, torch.Tensor]] = []
    for sd, cfg in zip(raw_states, configs):
        needs_convert = (
            (target_r is not None and cfg.get("r") is not None and int(cfg["r"]) != target_r)
            or (
                target_scale is not None
                and _effective_lora_scale(cfg) is not None
                and abs(_effective_lora_scale(cfg) - target_scale) > 1e-8
            )
        )
        aligned_states.append(
            _convert_adapter_rank_and_alpha(sd, cfg, target_r, target_scale)
            if needs_convert
            else sd
        )

    # Align tensor keys
    key_sets = [set(sd.keys()) for sd in aligned_states]
    common_keys = set.intersection(*key_sets)
    all_keys = sorted(set.union(*key_sets))

    if len(common_keys) != len(all_keys):
        missing_report = {
            str(adapter_paths[i]): sorted(set(all_keys) - key_sets[i])
            for i in range(len(aligned_states))
            if set(all_keys) - key_sets[i]
        }
        if strict_keys:
            raise KeyError(f"Mismatched tensor keys across adapters: {missing_report}")
        warnings.warn(
            f"Adapters have non-identical tensor keys; zero-filling missing keys for: {list(missing_report.keys())}",
            UserWarning,
            stacklevel=3,
        )

    # Reference shape/dtype per key + shape verification
    ref_meta: Dict[str, Tuple[torch.Size, torch.dtype]] = {}
    for k in all_keys:
        for sd in aligned_states:
            if k in sd:
                t = sd[k]
                if k not in ref_meta:
                    ref_meta[k] = (t.shape, t.dtype)
                elif t.shape != ref_meta[k][0]:
                    raise ValueError(
                        f"Shape mismatch for tensor `{k}`: expected {ref_meta[k][0]}, got {t.shape}"
                    )

    final_states: List[Dict[str, torch.Tensor]] = []
    for sd in aligned_states:
        filled: Dict[str, torch.Tensor] = {}
        for k in all_keys:
            if k in sd:
                filled[k] = sd[k]
            else:
                shape, dtype = ref_meta[k]
                filled[k] = torch.zeros(shape, dtype=dtype)
        final_states.append(filled)

    return final_states, merged_config, all_keys


def _validate_weights(
    weights: Optional[Sequence[float]],
    n_adapters: int,
    *,
    normalize: bool = False,
) -> List[float]:
    if weights is None:
        return [1.0 / n_adapters] * n_adapters
    if len(weights) != n_adapters:
        raise ValueError(f"Expected {n_adapters} weights, got {len(weights)}")
    w_list = [float(w) for w in weights]
    if normalize:
        total = sum(w_list)
        if abs(total) < 1e-12:
            raise ValueError(f"Cannot normalize weights summing to zero: {w_list}")
        w_list = [w / total for w in w_list]
    return w_list


def _require_out_dir(out_dir: Optional[PathLike], fn_name: str) -> Path:
    if out_dir is None:
        raise ValueError(f"`out_dir` must be provided to `{fn_name}`.")
    return Path(out_dir)


# ─── Core Tensor Merge Primitives ──────────────────────────────────────────────

def _trim_tensor_by_density(t: torch.Tensor, density: float) -> torch.Tensor:
    """Keep top-`density` fraction of elements by absolute magnitude in float32."""
    tf = t.detach().float()
    if density >= 1.0:
        return tf
    flat = tf.reshape(-1)
    numel = flat.numel()
    if numel == 0:
        return tf
    keep_k = max(1, int(round(density * numel)))
    if keep_k >= numel:
        return tf
    top_idx = torch.topk(flat.abs(), k=keep_k, largest=True, sorted=False).indices
    pruned_flat = torch.zeros_like(flat)
    pruned_flat[top_idx] = flat[top_idx]
    return pruned_flat.reshape(tf.shape)


def _ties_merge_tensor_list(
    tensors: Sequence[torch.Tensor],
    weights: Sequence[float],
    density: float,
    majority_sign_method: Literal["weighted_total", "weighted_frequency"] = "weighted_total",
) -> torch.Tensor:
    """
    Core TIES-Merging on a list of same-shape tensors:
      1. Trim bottom `(1 - density)` magnitude elements per tensor.
      2. Elect majority sign across adapters weighted by `weights`.
      3. Disjoint weighted average of non-zero parameters agreeing with the elected sign.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"`density` must be in [0.0, 1.0], got {density}")

    out_dtype = tensors[0].dtype
    if density == 0.0:
        return torch.zeros_like(tensors[0], dtype=out_dtype)

    trimmed = [_trim_tensor_by_density(t, density) for t in tensors]

    stacked = torch.stack(trimmed, dim=0)  # [N, ...]
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=stacked.device)
    view_shape = (len(weights),) + (1,) * (stacked.ndim - 1)
    w_view = w_tensor.view(view_shape)

    weighted = stacked * w_view
    total_mass = weighted.sum(dim=0)

    if majority_sign_method == "weighted_total":
        elected_sign = torch.sign(total_mass)
    elif majority_sign_method == "weighted_frequency":
        freq_mass = (stacked.sign() * w_view).sum(dim=0)
        # Break exact frequency ties using total signed mass
        elected_sign = torch.where(freq_mass != 0, torch.sign(freq_mass), torch.sign(total_mass))
    else:
        raise ValueError(f"Unknown majority_sign_method: {majority_sign_method}")

    # Strictly require non-zero parameters whose sign matches non-zero elected_sign
    agree_mask = (stacked * elected_sign.unsqueeze(0)) > 0
    numerator = (weighted * agree_mask).sum(dim=0)
    denominator = (w_view * agree_mask).sum(dim=0)

    merged = torch.where(
        agree_mask.any(dim=0),
        numerator / denominator.clamp(min=1e-12),
        torch.zeros_like(numerator),
    )
    return merged.to(dtype=out_dtype)


def _slerp_tensors(
    t0: torch.Tensor,
    t1: torch.Tensor,
    t: float,
    *,
    dot_threshold: float = 0.9995,
) -> torch.Tensor:
    """
    Spherical linear interpolation (SLERP) between two same-shape tensors, with
    linear fallback when either vector has near-zero norm or vectors are nearly collinear.
    """
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"SLERP factor `t` must be in [0.0, 1.0], got {t}")

    out_dtype = t0.dtype
    v0 = t0.detach().float().reshape(-1)
    v1 = t1.detach().float().reshape(-1)

    if t == 0.0:
        return t0.detach().clone()
    if t == 1.0:
        return t1.detach().clone()

    n0 = torch.linalg.norm(v0)
    n1 = torch.linalg.norm(v1)
    if n0 < 1e-8 or n1 < 1e-8:
        merged = (1.0 - t) * v0 + t * v1
        return merged.reshape(t0.shape).to(dtype=out_dtype)

    u0 = v0 / n0
    u1 = v1 / n1
    dot = torch.clamp(torch.dot(u0, u1), -1.0, 1.0)

    if torch.abs(dot) > dot_threshold:
        merged = (1.0 - t) * v0 + t * v1
        return merged.reshape(t0.shape).to(dtype=out_dtype)

    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    if torch.abs(sin_theta) < 1e-6:
        merged = (1.0 - t) * v0 + t * v1
        return merged.reshape(t0.shape).to(dtype=out_dtype)

    coeff0 = torch.sin((1.0 - t) * theta) / sin_theta
    coeff1 = torch.sin(t * theta) / sin_theta
    interp_dir = coeff0 * u0 + coeff1 * u1
    interp_norm = (1.0 - t) * n0 + t * n1
    merged = interp_dir * interp_norm
    return merged.reshape(t0.shape).to(dtype=out_dtype)


# ─── Public Adapter Merging API ────────────────────────────────────────────────

def linear_merge_adapters(
    adapter_paths: Sequence[PathLike],
    weights: Optional[Sequence[float]] = None,
    out_dir: Optional[PathLike] = None,
    *,
    normalize_weights: bool = False,
    allow_rank_mismatch: bool = True,
    strict_keys: bool = False,
) -> str:
    """
    Weighted linear / task-vector interpolation across multiple PEFT LoRA adapters.

    Operates directly on `adapter_model.safetensors` (or `.bin` fallback) without
    loading the base model. Validates and aligns `adapter_config.json` rank/alpha
    before computing `sum(w_i * theta_i)`.

    Returns:
        Path string of `out_dir` containing the merged adapter weights and config.
    """
    target_dir = _require_out_dir(out_dir, "linear_merge_adapters")
    w_list = _validate_weights(weights, len(adapter_paths), normalize=normalize_weights)
    states, merged_config, keys = _load_and_align_adapters(
        adapter_paths,
        allow_rank_mismatch=allow_rank_mismatch,
        strict_keys=strict_keys,
    )

    merged_state: Dict[str, torch.Tensor] = {}
    for k in keys:
        out_dtype = states[0][k].dtype
        acc = torch.zeros_like(states[0][k], dtype=torch.float32)
        for sd, w in zip(states, w_list):
            if w != 0.0:
                acc.add_(sd[k].detach().float(), alpha=w)
        merged_state[k] = acc.to(dtype=out_dtype)

    saved = save_adapter_weights(
        target_dir,
        merged_state,
        merged_config,
        merge_metadata={
            "method": "linear",
            "adapter_paths": [str(p) for p in adapter_paths],
            "weights": w_list,
            "normalize_weights": normalize_weights,
        },
    )
    return str(saved)


def ties_merge_adapters(
    adapter_paths: Sequence[PathLike],
    weights: Optional[Sequence[float]] = None,
    density: float = 0.5,
    out_dir: Optional[PathLike] = None,
    *,
    majority_sign_method: Literal["weighted_total", "weighted_frequency"] = "weighted_total",
    allow_rank_mismatch: bool = True,
    strict_keys: bool = False,
) -> str:
    """
    TIES-Merging across multiple PEFT LoRA adapters without loading the base model:
      1. Trim bottom `(1 - density)` magnitude parameters per adapter (per tensor).
      2. Elect majority sign across adapters weighted by `weights`.
      3. Average only non-zero parameters agreeing with the elected sign.

    Returns:
        Path string of `out_dir` containing the merged adapter weights and config.
    """
    target_dir = _require_out_dir(out_dir, "ties_merge_adapters")
    w_list = _validate_weights(weights, len(adapter_paths), normalize=False)
    states, merged_config, keys = _load_and_align_adapters(
        adapter_paths,
        allow_rank_mismatch=allow_rank_mismatch,
        strict_keys=strict_keys,
    )

    merged_state: Dict[str, torch.Tensor] = {}
    for k in keys:
        merged_state[k] = _ties_merge_tensor_list(
            [sd[k] for sd in states],
            w_list,
            density=density,
            majority_sign_method=majority_sign_method,
        )

    saved = save_adapter_weights(
        target_dir,
        merged_state,
        merged_config,
        merge_metadata={
            "method": "ties",
            "adapter_paths": [str(p) for p in adapter_paths],
            "weights": w_list,
            "density": density,
            "majority_sign_method": majority_sign_method,
        },
    )
    return str(saved)


def dare_ties_merge_adapters(
    adapter_paths: Sequence[PathLike],
    weights: Optional[Sequence[float]] = None,
    drop_rate: float = 0.3,
    density: float = 0.5,
    seed: int = 42,
    out_dir: Optional[PathLike] = None,
    *,
    majority_sign_method: Literal["weighted_total", "weighted_frequency"] = "weighted_total",
    allow_rank_mismatch: bool = True,
    strict_keys: bool = False,
) -> str:
    """
    DARE + TIES-Merging across multiple PEFT LoRA adapters:
      1. Stochastically drop `drop_rate` parameters per adapter/tensor and rescale
         surviving parameters by `1 / (1 - drop_rate)` (unbiased expectation).
      2. Apply TIES-Merging (`density` magnitude trim, weighted sign election,
         and disjoint averaging over agreeing parameters).

    Returns:
        Path string of `out_dir` containing the merged adapter weights and config.
    """
    target_dir = _require_out_dir(out_dir, "dare_ties_merge_adapters")
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError(f"`drop_rate` must be in [0.0, 1.0), got {drop_rate}")
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"`density` must be in [0.0, 1.0], got {density}")

    w_list = _validate_weights(weights, len(adapter_paths), normalize=False)
    states, merged_config, keys = _load_and_align_adapters(
        adapter_paths,
        allow_rank_mismatch=allow_rank_mismatch,
        strict_keys=strict_keys,
    )

    keep_prob = 1.0 - drop_rate
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    merged_state: Dict[str, torch.Tensor] = {}
    for k in keys:
        dare_tensors: List[torch.Tensor] = []
        for sd in states:
            orig = sd[k]
            if drop_rate == 0.0:
                dare_tensors.append(orig)
            else:
                prob_tensor = torch.full(orig.shape, keep_prob, dtype=torch.float32)
                keep_mask = torch.bernoulli(prob_tensor, generator=gen)
                rescaled = (orig.detach().float() * keep_mask) / keep_prob
                dare_tensors.append(rescaled.to(dtype=orig.dtype))

        merged_state[k] = _ties_merge_tensor_list(
            dare_tensors,
            w_list,
            density=density,
            majority_sign_method=majority_sign_method,
        )

    saved = save_adapter_weights(
        target_dir,
        merged_state,
        merged_config,
        merge_metadata={
            "method": "dare_ties",
            "adapter_paths": [str(p) for p in adapter_paths],
            "weights": w_list,
            "drop_rate": drop_rate,
            "density": density,
            "seed": seed,
            "majority_sign_method": majority_sign_method,
        },
    )
    return str(saved)


def slerp_merge_adapters(
    path_a: PathLike,
    path_b: PathLike,
    t: float = 0.5,
    out_dir: Optional[PathLike] = None,
    *,
    dot_threshold: float = 0.9995,
    allow_rank_mismatch: bool = True,
    strict_keys: bool = False,
) -> str:
    """
    Spherical Linear Interpolation (SLERP) between two PEFT LoRA adapters.

    Interpolates direction along the unit hypersphere and linearly interpolates
    tensor norms. Falls back to linear interpolation when vectors are nearly
    collinear (`|dot| > dot_threshold`) or near-zero norm.

    Returns:
        Path string of `out_dir` containing the merged adapter weights and config.
    """
    target_dir = _require_out_dir(out_dir, "slerp_merge_adapters")
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"SLERP factor `t` must be in [0.0, 1.0], got {t}")

    states, merged_config, keys = _load_and_align_adapters(
        [path_a, path_b],
        allow_rank_mismatch=allow_rank_mismatch,
        strict_keys=strict_keys,
    )

    merged_state: Dict[str, torch.Tensor] = {}
    for k in keys:
        merged_state[k] = _slerp_tensors(
            states[0][k],
            states[1][k],
            t=t,
            dot_threshold=dot_threshold,
        )

    saved = save_adapter_weights(
        target_dir,
        merged_state,
        merged_config,
        merge_metadata={
            "method": "slerp",
            "adapter_paths": [str(path_a), str(path_b)],
            "t": t,
            "dot_threshold": dot_threshold,
        },
    )
    return str(saved)


def _ortho_ties_tensor_list(
    tensors: Sequence[torch.Tensor],
    weights: Sequence[float],
    density: float = 0.7,
) -> torch.Tensor:
    """
    Magnitude-trim each task tensor and Gram-Schmidt orthogonalize adapter i>0
    against earlier basis components to mitigate the RLVR Sparsity Curse.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"`density` must be in [0.0, 1.0], got {density}")
    out_dtype = tensors[0].dtype
    if density == 0.0:
        return torch.zeros_like(tensors[0], dtype=out_dtype)

    basis: List[torch.Tensor] = []
    merged_flat = torch.zeros(tensors[0].numel(), dtype=torch.float32)
    for t, w in zip(tensors, weights):
        vec = _trim_tensor_by_density(t, density).reshape(-1)
        ortho = vec.clone()
        for prev in basis:
            denom = float(torch.dot(prev, prev).item())
            if denom > 1e-12:
                proj = float(torch.dot(ortho, prev).item()) / denom
                ortho.sub_(prev, alpha=proj)
        if float(torch.linalg.norm(ortho).item()) > 1e-12:
            basis.append(ortho)
        if w != 0.0:
            merged_flat.add_(ortho, alpha=float(w))
    return merged_flat.reshape(tensors[0].shape).to(dtype=out_dtype)


def ortho_ties_merge_adapters(
    adapter_paths: Sequence[PathLike],
    weights: Optional[Sequence[float]] = None,
    density: float = 0.7,
    out_dir: Optional[PathLike] = None,
    *,
    allow_rank_mismatch: bool = True,
    strict_keys: bool = False,
) -> str:
    """
    Orthogonalized Sparse Task-Vector Merge (`Ortho-TIES`): trims noisy low-magnitude
    LoRA parameters and Gram-Schmidt orthogonalizes secondary specialist adapters
    relative to primary ones so RLVR updates combine without destructive sign clashes.
    """
    target_dir = _require_out_dir(out_dir, "ortho_ties_merge_adapters")
    w_list = _validate_weights(weights, len(adapter_paths), normalize=False)
    states, merged_config, keys = _load_and_align_adapters(
        adapter_paths,
        allow_rank_mismatch=allow_rank_mismatch,
        strict_keys=strict_keys,
    )

    merged_state: Dict[str, torch.Tensor] = {}
    for k in keys:
        merged_state[k] = _ortho_ties_tensor_list([sd[k] for sd in states], w_list, density=density)

    saved = save_adapter_weights(
        target_dir,
        merged_state,
        merged_config,
        merge_metadata={
            "method": "ortho_ties",
            "adapter_paths": [str(p) for p in adapter_paths],
            "weights": w_list,
            "density": density,
        },
    )
    return str(saved)


def _fast_lora_spectral_norm(b_mat: torch.Tensor, a_mat: torch.Tensor) -> float:
    """Compute top singular value of B @ A via tiny QR + (r x r) SVD on CPU."""
    qb, rb = torch.linalg.qr(b_mat.detach().float(), mode="reduced")
    qa, ra = torch.linalg.qr(a_mat.detach().float().T, mode="reduced")
    del qb, qa
    core = rb @ ra.T
    svals = torch.linalg.svdvals(core)
    return float(svals[0].item()) if svals.numel() > 0 else 0.0


def svc_merge_adapters(
    adapter_paths: Sequence[PathLike],
    weights: Optional[Sequence[float]] = None,
    out_dir: Optional[PathLike] = None,
    *,
    allow_rank_mismatch: bool = True,
    strict_keys: bool = False,
) -> str:
    """
    Singular Value Calibration (SVC) / Task Singular Vector LoRA merge:
    Combines LoRA pairs (B_i, A_i) via QR + small (n*r x n*r) SVD without materializing
    dense weight matrices, caps over-accumulated shared singular values at max_i(||w_i B_i A_i||_2),
    and projects cleanly back to rank-r (lora_A, lora_B) preserving orthogonal task directions.
    """
    target_dir = _require_out_dir(out_dir, "svc_merge_adapters")
    w_list = _validate_weights(weights, len(adapter_paths), normalize=False)
    states, merged_config, keys = _load_and_align_adapters(
        adapter_paths,
        allow_rank_mismatch=allow_rank_mismatch,
        strict_keys=strict_keys,
    )
    target_r = int(merged_config.get("r", 32))

    # Group LoRA A/B pairs by module prefix
    a_suffix = ".lora_A.weight"
    b_suffix = ".lora_B.weight"
    paired_prefixes = {
        k[: -len(a_suffix)]
        for k in keys
        if k.endswith(a_suffix) and (k[: -len(a_suffix)] + b_suffix) in keys
    }

    merged_state: Dict[str, torch.Tensor] = {}
    handled_keys = set()
    for prefix in sorted(paired_prefixes):
        ka, kb = prefix + a_suffix, prefix + b_suffix
        handled_keys.update((ka, kb))
        out_dtype_a = states[0][ka].dtype
        out_dtype_b = states[0][kb].dtype

        b_parts: List[torch.Tensor] = []
        a_parts: List[torch.Tensor] = []
        sigma_caps: List[float] = []
        for sd, w in zip(states, w_list):
            if w == 0.0:
                continue
            bm = sd[kb].detach().float()
            am = sd[ka].detach().float()
            b_parts.append(bm * float(w))
            a_parts.append(am)
            sigma_caps.append(abs(float(w)) * _fast_lora_spectral_norm(bm, am))

        if not b_parts:
            merged_state[ka] = torch.zeros_like(states[0][ka])
            merged_state[kb] = torch.zeros_like(states[0][kb])
            continue

        b_cat = torch.cat(b_parts, dim=1)  # (d_out, k_tot)
        a_cat = torch.cat(a_parts, dim=0)  # (k_tot, d_in)
        qb, rb = torch.linalg.qr(b_cat, mode="reduced")
        qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
        u_m, s_vals, vh_m = torch.linalg.svd(rb @ ra.T, full_matrices=False)

        cap = max(sigma_caps) if sigma_caps else 0.0
        if cap > 0.0:
            s_vals = torch.clamp(s_vals, max=cap)

        keep = min(target_r, s_vals.numel())
        sqrt_s = torch.sqrt(s_vals[:keep].clamp(min=0.0))
        b_new = (qb @ u_m[:, :keep]) * sqrt_s.unsqueeze(0)
        a_new = sqrt_s.unsqueeze(1) * (vh_m[:keep, :] @ qa.T)

        if keep < target_r:
            b_new = torch.cat([b_new, torch.zeros((b_new.shape[0], target_r - keep), dtype=torch.float32)], dim=1)
            a_new = torch.cat([a_new, torch.zeros((target_r - keep, a_new.shape[1]), dtype=torch.float32)], dim=0)

        merged_state[kb] = b_new.to(dtype=out_dtype_b)
        merged_state[ka] = a_new.to(dtype=out_dtype_a)

    # Fallback linear average for any non-paired tensors
    for k in keys:
        if k in handled_keys:
            continue
        out_dtype = states[0][k].dtype
        acc = torch.zeros_like(states[0][k], dtype=torch.float32)
        denom = sum(abs(w) for w in w_list) or 1.0
        for sd, w in zip(states, w_list):
            acc.add_(sd[k].detach().float(), alpha=float(w) / denom)
        merged_state[k] = acc.to(dtype=out_dtype)

    saved = save_adapter_weights(
        target_dir,
        merged_state,
        merged_config,
        merge_metadata={
            "method": "svc",
            "adapter_paths": [str(p) for p in adapter_paths],
            "weights": w_list,
        },
    )
    return str(saved)


# ─── Base Model Materialization (BF16 HF Checkpoint for vLLM) ──────────────────

def apply_merged_adapter_to_base(
    base_model_path: PathLike,
    merged_adapter_dir: PathLike,
    out_merged_model_dir: PathLike,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    max_shard_size: str = "5GB",
    device_map: Optional[Union[str, Dict[str, Any]]] = "cpu",
    low_cpu_mem_usage: bool = True,
) -> str:
    """
    Merge a winning PEFT LoRA adapter cleanly into a BF16 HuggingFace checkpoint
    ready for `vLLM` evaluation or serving.

    Loads `base_model_path` in `torch_dtype` (default `torch.bfloat16`), applies
    `PeftModel.from_pretrained(..., merged_adapter_dir)`, calls `merge_and_unload()`,
    and saves safetensors weights + tokenizer into `out_merged_model_dir`.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = Path(merged_adapter_dir)
    out_dir = Path(out_merged_model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            str(base_model_path),
            dtype=torch_dtype,
            low_cpu_mem_usage=low_cpu_mem_usage,
            device_map=device_map,
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            str(base_model_path),
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=low_cpu_mem_usage,
            device_map=device_map,
        )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload(progressbar=False)
    merged_model = merged_model.to(dtype=torch_dtype)

    merged_model.save_pretrained(
        str(out_dir),
        safe_serialization=HAS_SAFETENSORS,
        max_shard_size=max_shard_size,
    )

    # Save tokenizer from adapter dir (if customized) or base model path when available
    tok_source = adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else Path(base_model_path)
    has_local_tokenizer = (
        not tok_source.is_dir()
        or (tok_source / "tokenizer_config.json").exists()
        or (tok_source / "tokenizer.json").exists()
    )
    if has_local_tokenizer:
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(tok_source))
            tokenizer.save_pretrained(str(out_dir))
        except Exception as exc:
            warnings.warn(
                f"Could not copy tokenizer from `{tok_source}` into `{out_dir}`: {exc}",
                UserWarning,
                stacklevel=2,
            )

    meta_file = adapter_dir / "merge_metadata.json"
    lineage: Dict[str, Any] = {
        "base_model_path": str(base_model_path),
        "merged_adapter_dir": str(adapter_dir),
        "dtype": str(torch_dtype),
    }
    if meta_file.exists():
        lineage["adapter_merge_metadata"] = json.loads(meta_file.read_text(encoding="utf-8"))
    (out_dir / "merge_lineage.json").write_text(
        json.dumps(lineage, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return str(out_dir)


# ─── Hill-Climbing Candidate Generator & Pareto Selection ──────────────────────

def _default_weight_grid(n_adapters: int) -> List[Tuple[float, ...]]:
    if n_adapters < 2:
        raise ValueError(f"At least 2 adapters are required for merging, got {n_adapters}")
    if n_adapters == 2:
        return [(0.7, 0.3), (0.5, 0.5), (0.3, 0.7)]

    grid: List[Tuple[float, ...]] = [tuple([round(1.0 / n_adapters, 4)] * n_adapters)]
    # Dominant-specialist weights: 0.6 on one adapter, uniform on the remaining
    rest_w = round(0.4 / (n_adapters - 1), 4)
    for i in range(n_adapters):
        w = [rest_w] * n_adapters
        w[i] = round(1.0 - rest_w * (n_adapters - 1), 4)
        grid.append(tuple(w))
    return grid


def _format_weights_slug(weights: Sequence[float]) -> str:
    return "_".join(f"{w:g}" for w in weights)


def generate_merge_candidates(
    adapter_paths: Sequence[PathLike],
    out_root: Optional[PathLike] = None,
    *,
    weight_grid: Optional[Sequence[Sequence[float]]] = None,
    ties_densities: Sequence[float] = (0.5, 0.8),
    dare_drop_rates: Sequence[float] = (0.3,),
    slerp_ts: Sequence[float] = (0.3, 0.5, 0.7),
    include_methods: Sequence[Literal["linear", "ties", "dare_ties", "slerp", "ortho_ties", "svc"]] = (
        "linear",
        "ties",
        "dare_ties",
        "slerp",
    ),
    seed: int = 42,
    materialize: bool = False,
) -> List[Dict[str, Any]]:
    """
    Generate structured candidate merge recipes for Modal `L40S` hill-climbing
    evaluation on `val_hillclimb`.

    Default sweep covers:
      - `linear`: weights `[(0.7, 0.3), (0.5, 0.5), (0.3, 0.7)]` (for 2 adapters)
      - `ties`: each weight pair x `density` in `[0.5, 0.8]`
      - `dare_ties`: each weight pair x `drop_rate` in `[0.3]` x `density` in `[0.5, 0.8]`
      - `slerp` (when 2 adapters): `t` in `[0.3, 0.5, 0.7]`

    If `materialize=True` (requires `out_root`), executes each recipe and writes
    each merged LoRA adapter directory under `out_root/<candidate_name>`.
    """
    paths_str = [str(p) for p in adapter_paths]
    n_adapters = len(paths_str)
    if n_adapters < 2:
        raise ValueError(f"At least 2 adapters are required, got {n_adapters}")

    resolved_grid = (
        [tuple(float(x) for x in w) for w in weight_grid]
        if weight_grid is not None
        else _default_weight_grid(n_adapters)
    )
    for w in resolved_grid:
        if len(w) != n_adapters:
            raise ValueError(f"Weight tuple {w} does not match {n_adapters} adapters")

    root_path = Path(out_root) if out_root is not None else None
    if materialize and root_path is None:
        raise ValueError("`out_root` must be provided when `materialize=True`.")

    candidates: List[Dict[str, Any]] = []

    def _add_candidate(
        name: str,
        method: str,
        weights: List[float],
        params: Dict[str, Any],
    ) -> None:
        cand_out = str(root_path / name) if root_path is not None else None
        candidates.append(
            {
                "name": name,
                "method": method,
                "adapter_paths": list(paths_str),
                "weights": weights,
                "params": params,
                "out_dir": cand_out,
            }
        )

    if "linear" in include_methods:
        for w in resolved_grid:
            w_list = list(w)
            _add_candidate(
                name=f"linear_w{_format_weights_slug(w_list)}",
                method="linear",
                weights=w_list,
                params={"normalize_weights": False},
            )

    if "ties" in include_methods:
        for w in resolved_grid:
            w_list = list(w)
            for density in ties_densities:
                _add_candidate(
                    name=f"ties_w{_format_weights_slug(w_list)}_d{density:g}",
                    method="ties",
                    weights=w_list,
                    params={"density": float(density)},
                )

    if "dare_ties" in include_methods:
        for w in resolved_grid:
            w_list = list(w)
            for drop_rate in dare_drop_rates:
                for density in ties_densities:
                    _add_candidate(
                        name=(
                            f"dare_ties_w{_format_weights_slug(w_list)}"
                            f"_dr{drop_rate:g}_d{density:g}"
                        ),
                        method="dare_ties",
                        weights=w_list,
                        params={
                            "drop_rate": float(drop_rate),
                            "density": float(density),
                            "seed": int(seed),
                        },
                    )

    if "slerp" in include_methods and n_adapters == 2:
        for t in slerp_ts:
            t_val = float(t)
            _add_candidate(
                name=f"slerp_t{t_val:g}",
                method="slerp",
                weights=[round(1.0 - t_val, 6), t_val],
                params={"t": t_val},
            )

    if "ortho_ties" in include_methods:
        for w in resolved_grid:
            w_list = list(w)
            for density in ties_densities:
                _add_candidate(
                    name=f"ortho_ties_w{_format_weights_slug(w_list)}_d{density:g}",
                    method="ortho_ties",
                    weights=w_list,
                    params={"density": float(density)},
                )

    if "svc" in include_methods:
        _add_candidate(
            name=f"svc_w{_format_weights_slug([1.0] * n_adapters)}",
            method="svc",
            weights=[1.0] * n_adapters,
            params={},
        )
        for w in resolved_grid[:1]:
            w_list = list(w)
            _add_candidate(
                name=f"svc_w{_format_weights_slug(w_list)}",
                method="svc",
                weights=w_list,
                params={},
            )

    if materialize:
        for cand in candidates:
            materialize_merge_candidate(cand)

    return candidates


def materialize_merge_candidate(
    candidate: Dict[str, Any],
    out_dir: Optional[PathLike] = None,
) -> str:
    """Execute a candidate recipe produced by `generate_merge_candidates` on disk."""
    target_dir = out_dir or candidate.get("out_dir")
    if target_dir is None:
        raise ValueError(f"Candidate `{candidate.get('name')}` has no `out_dir` specified.")

    method = candidate["method"]
    adapter_paths = candidate["adapter_paths"]
    weights = candidate.get("weights")
    params = candidate.get("params", {})

    if method == "linear":
        return linear_merge_adapters(
            adapter_paths,
            weights=weights,
            out_dir=target_dir,
            normalize_weights=bool(params.get("normalize_weights", False)),
        )
    if method == "ties":
        return ties_merge_adapters(
            adapter_paths,
            weights=weights,
            density=float(params.get("density", 0.5)),
            out_dir=target_dir,
        )
    if method == "dare_ties":
        return dare_ties_merge_adapters(
            adapter_paths,
            weights=weights,
            drop_rate=float(params.get("drop_rate", 0.3)),
            density=float(params.get("density", 0.5)),
            seed=int(params.get("seed", 42)),
            out_dir=target_dir,
        )
    if method == "slerp":
        if len(adapter_paths) != 2:
            raise ValueError(f"SLERP requires exactly 2 adapters, got {len(adapter_paths)}")
        return slerp_merge_adapters(
            adapter_paths[0],
            adapter_paths[1],
            t=float(params.get("t", 0.5)),
            out_dir=target_dir,
        )
    if method == "ortho_ties":
        return ortho_ties_merge_adapters(
            adapter_paths,
            weights=weights,
            density=float(params.get("density", 0.7)),
            out_dir=target_dir,
        )
    if method == "svc":
        return svc_merge_adapters(
            adapter_paths,
            weights=weights,
            out_dir=target_dir,
        )
    raise ValueError(f"Unsupported merge method: {method}")


def select_pareto_best(
    results: Sequence[Dict[str, Any]],
    metric_keys: Sequence[str] = ("math_acc", "logic_acc"),
    *,
    tie_breaker: str = "mean",
) -> Dict[str, Any]:
    """
    Compute the non-dominated Pareto frontier over `metric_keys` (higher is better)
    and select the top-scoring checkpoint by `tie_breaker` (average of `metric_keys`
    or a named metric key).
    """
    if not results:
        raise ValueError("`results` must not be empty.")
    if not metric_keys:
        raise ValueError("`metric_keys` must not be empty.")

    frontier: List[Dict[str, Any]] = []
    for i, cand in enumerate(results):
        vals_i = [float(cand[k]) for k in metric_keys]
        dominated = False
        for j, other in enumerate(results):
            if i == j:
                continue
            vals_j = [float(other[k]) for k in metric_keys]
            if all(vj >= vi for vj, vi in zip(vals_j, vals_i)) and any(
                vj > vi for vj, vi in zip(vals_j, vals_i)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(cand)

    def _score(entry: Dict[str, Any]) -> float:
        if tie_breaker == "mean":
            return sum(float(entry[k]) for k in metric_keys) / len(metric_keys)
        return float(entry[tie_breaker])

    frontier_sorted = sorted(frontier, key=_score, reverse=True)
    return {
        "pareto_frontier": frontier_sorted,
        "best": frontier_sorted[0],
    }


# ─── Self-Contained CPU Unit Tests ─────────────────────────────────────────────

def _write_synthetic_lora_adapter(
    adapter_dir: Path,
    tensors: Dict[str, torch.Tensor],
    *,
    r: int = 4,
    lora_alpha: int = 8,
    target_modules: Optional[List[str]] = None,
    use_rslora: bool = False,
) -> Path:
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "target_modules": target_modules or ["q_proj", "v_proj"],
        "use_rslora": use_rslora,
        "bias": "none",
    }
    save_adapter_weights(adapter_dir, tensors, cfg)
    return adapter_dir


def run_self_tests() -> None:
    """Run self-contained CPU unit tests with synthetic safetensors LoRA adapters."""
    import tempfile
    import warnings as _warnings

    assert HAS_SAFETENSORS, "Expected safetensors to be installed in .venv"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        # 1. Linear merge (exact weighted interpolation)
        a_dir = _write_synthetic_lora_adapter(
            tmp / "math_lora",
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.full((4, 8), 2.0, dtype=torch.bfloat16),
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.full((8, 4), 4.0, dtype=torch.bfloat16),
            },
        )
        b_dir = _write_synthetic_lora_adapter(
            tmp / "logic_lora",
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.full((4, 8), -2.0, dtype=torch.bfloat16),
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.full((8, 4), 0.0, dtype=torch.bfloat16),
            },
        )
        lin_out = Path(linear_merge_adapters([a_dir, b_dir], [0.7, 0.3], tmp / "lin_merged"))
        assert (lin_out / "adapter_model.safetensors").exists()
        lin_sd, lin_cfg = load_adapter_weights(lin_out)
        assert lin_cfg["r"] == 4 and lin_cfg["lora_alpha"] == 8
        assert lin_sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].dtype == torch.bfloat16
        # 0.7 * 2.0 + 0.3 * (-2.0) = 0.8
        assert torch.allclose(
            lin_sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].float(),
            torch.full((4, 8), 0.8),
            atol=1e-2,
        )
        # 0.7 * 4.0 + 0.3 * 0.0 = 2.8
        assert torch.allclose(
            lin_sd["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"].float(),
            torch.full((8, 4), 2.8),
            atol=2e-2,
        )

        # 2. Rank & alpha mismatch alignment (preserves delta_W = (alpha/r) * B @ A)
        c_dir = _write_synthetic_lora_adapter(
            tmp / "mismatch_lora",
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones((2, 8), dtype=torch.float32),
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((8, 2), dtype=torch.float32),
            },
            r=2,
            lora_alpha=8,  # scale = 4.0 vs a_dir scale = 2.0 -> 2x delta_W
        )
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            mm_out = Path(linear_merge_adapters([a_dir, c_dir], [0.0, 1.0], tmp / "mm_merged"))
            assert len(caught) >= 1
        mm_sd, mm_cfg = load_adapter_weights(mm_out)
        assert mm_cfg["r"] == 4 and mm_cfg["lora_alpha"] == 8  # target scale = 2.0
        mm_delta = (mm_cfg["lora_alpha"] / mm_cfg["r"]) * (
            mm_sd["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"].float()
            @ mm_sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].float()
        )
        c_sd, c_cfg = load_adapter_weights(c_dir)
        orig_delta = (c_cfg["lora_alpha"] / c_cfg["r"]) * (
            c_sd["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"].float()
            @ c_sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].float()
        )
        assert torch.allclose(mm_delta, orig_delta, atol=1e-2)

        # 3. TIES-Merging (trim bottom 50%, weighted majority sign, disjoint average)
        t1 = _write_synthetic_lora_adapter(
            tmp / "ties_1",
            {"k.lora_A.weight": torch.tensor([[10.0, -4.0, 0.5, 0.1]], dtype=torch.float32)},
        )
        t2 = _write_synthetic_lora_adapter(
            tmp / "ties_2",
            {"k.lora_A.weight": torch.tensor([[6.0, 3.0, -0.2, -0.1]], dtype=torch.float32)},
        )
        ties_out = Path(ties_merge_adapters([t1, t2], [0.6, 0.4], density=0.5, out_dir=tmp / "ties_merged"))
        ties_sd, _ = load_adapter_weights(ties_out)
        # Keep top 50% (2 elements) per adapter:
        # t1 trimmed -> [10.0, -4.0, 0.0, 0.0]
        # t2 trimmed -> [6.0,   3.0, 0.0, 0.0]
        # col 0: 0.6*10 + 0.4*6 = 8.4 > 0 -> +1, both agree -> 8.4 / 1.0 = 8.4
        # col 1: 0.6*(-4) + 0.4*3 = -1.2 < 0 -> -1, ONLY t1 agrees -> (-4.0 * 0.6) / 0.6 = -4.0
        # col 2, 3: both trimmed -> 0.0
        expected_ties = torch.tensor([[8.4, -4.0, 0.0, 0.0]], dtype=torch.float32)
        assert torch.allclose(ties_sd["k.lora_A.weight"], expected_ties, atol=1e-5)

        # 4. DARE + TIES (deterministic seed, unbiased expectation under drop_rate, trimmed)
        dare_1 = Path(
            dare_ties_merge_adapters(
                [t1, t2], [0.5, 0.5], drop_rate=0.3, density=0.5, seed=42, out_dir=tmp / "dare_1"
            )
        )
        dare_2 = Path(
            dare_ties_merge_adapters(
                [t1, t2], [0.5, 0.5], drop_rate=0.3, density=0.5, seed=42, out_dir=tmp / "dare_2"
            )
        )
        sd_d1, _ = load_adapter_weights(dare_1)
        sd_d2, _ = load_adapter_weights(dare_2)
        assert torch.equal(sd_d1["k.lora_A.weight"], sd_d2["k.lora_A.weight"])

        # Statistical unbiasedness check for DARE rescale 1/(1-drop_rate) with density=1.0
        big_a = _write_synthetic_lora_adapter(
            tmp / "dare_big_a",
            {"k.lora_A.weight": torch.ones((64, 64), dtype=torch.float32)},
        )
        big_b = _write_synthetic_lora_adapter(
            tmp / "dare_big_b",
            {"k.lora_A.weight": torch.ones((64, 64), dtype=torch.float32)},
        )
        dare_unbiased = Path(
            dare_ties_merge_adapters(
                [big_a, big_b], [0.5, 0.5], drop_rate=0.3, density=1.0, seed=123, out_dir=tmp / "dare_big"
            )
        )
        sd_big, _ = load_adapter_weights(dare_unbiased)
        mean_val = sd_big["k.lora_A.weight"].mean().item()
        assert 1.15 < mean_val < 1.65, f"Unexpected DARE-TIES rescaled mean: {mean_val}"

        # 5. SLERP (orthogonal unit norm check + collinear fallback check)
        s_a = _write_synthetic_lora_adapter(
            tmp / "slerp_a",
            {
                "orth.lora_A.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                "col.lora_A.weight": torch.tensor([[2.0, 0.0]], dtype=torch.float32),
            },
        )
        s_b = _write_synthetic_lora_adapter(
            tmp / "slerp_b",
            {
                "orth.lora_A.weight": torch.tensor([[0.0, 1.0]], dtype=torch.float32),
                "col.lora_A.weight": torch.tensor([[4.0, 0.0]], dtype=torch.float32),
            },
        )
        slerp_out = Path(slerp_merge_adapters(s_a, s_b, t=0.5, out_dir=tmp / "slerp_merged"))
        slerp_sd, _ = load_adapter_weights(slerp_out)
        # Orthogonal unit vectors at t=0.5 -> [1/sqrt(2), 1/sqrt(2)]
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        assert torch.allclose(
            slerp_sd["orth.lora_A.weight"],
            torch.tensor([[inv_sqrt2, inv_sqrt2]]),
            atol=1e-5,
        )
        # Collinear fallback -> linear 0.5 * 2 + 0.5 * 4 = 3.0
        assert torch.allclose(
            slerp_sd["col.lora_A.weight"],
            torch.tensor([[3.0, 0.0]]),
            atol=1e-5,
        )

        # 6. Hill-climbing candidate generator + materialization + Pareto selector
        candidates = generate_merge_candidates(
            [a_dir, b_dir],
            out_root=tmp / "hillclimb",
            materialize=True,
        )
        # 3 linear + 3*2 ties + 3*1*2 dare_ties + 3 slerp = 18 recipes
        assert len(candidates) == 18, f"Expected 18 candidates, got {len(candidates)}"
        for cand in candidates:
            c_path = Path(cand["out_dir"])
            assert (c_path / "adapter_model.safetensors").exists()
            assert (c_path / "adapter_config.json").exists()

        pareto = select_pareto_best(
            [
                {"name": "c1", "math_acc": 0.80, "logic_acc": 0.50},
                {"name": "c2", "math_acc": 0.70, "logic_acc": 0.70},
                {"name": "c3_dom", "math_acc": 0.65, "logic_acc": 0.65},
            ],
            metric_keys=("math_acc", "logic_acc"),
        )
        frontier_names = {x["name"] for x in pareto["pareto_frontier"]}
        assert frontier_names == {"c1", "c2"}
        assert pareto["best"]["name"] == "c2"

        # 7. apply_merged_adapter_to_base end-to-end with tiny synthetic HF model + PEFT LoRA
        from peft import LoraConfig, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM

        base_dir = tmp / "tiny_base"
        tiny_cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        base_model = LlamaForCausalLM(tiny_cfg).to(dtype=torch.bfloat16)
        base_model.save_pretrained(str(base_dir), safe_serialization=True)

        peft_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
            lora_dropout=0.0,
        )
        peft_1 = get_peft_model(LlamaForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16), peft_cfg)
        with torch.no_grad():
            for n, p in peft_1.named_parameters():
                if "lora_A" in n:
                    p.fill_(0.25)
                elif "lora_B" in n:
                    p.fill_(0.5)
        peft_1.save_pretrained(str(tmp / "real_lora_1"))

        peft_2 = get_peft_model(LlamaForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16), peft_cfg)
        with torch.no_grad():
            for n, p in peft_2.named_parameters():
                if "lora_A" in n:
                    p.fill_(0.75)
                elif "lora_B" in n:
                    p.fill_(0.5)
        peft_2.save_pretrained(str(tmp / "real_lora_2"))

        win_adapter = linear_merge_adapters(
            [tmp / "real_lora_1", tmp / "real_lora_2"],
            weights=[0.5, 0.5],
            out_dir=tmp / "winning_adapter",
        )
        merged_hf_dir = Path(
            apply_merged_adapter_to_base(
                base_dir,
                win_adapter,
                tmp / "merged_hf_bf16",
            )
        )
        assert (merged_hf_dir / "config.json").exists()
        assert (merged_hf_dir / "model.safetensors").exists()
        assert (merged_hf_dir / "merge_lineage.json").exists()

        reloaded = LlamaForCausalLM.from_pretrained(str(merged_hf_dir), dtype=torch.bfloat16)
        orig_q = base_model.model.layers[0].self_attn.q_proj.weight.float()
        merged_q = reloaded.model.layers[0].self_attn.q_proj.weight.float()
        # Merged LoRA A=0.5, B=0.5, r=4, alpha=8 => scale=2.0 => delta = 2.0 * (4 * 0.5 * 0.5) = 2.0
        assert reloaded.model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
        assert torch.allclose(merged_q - orig_q, torch.full_like(orig_q, 2.0), atol=5e-2)

        # 8. torch.load/save adapter_model.bin fallback check
        bin_dir = tmp / "bin_adapter"
        bin_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"k.lora_A.weight": torch.ones((2, 4), dtype=torch.float32)}, str(bin_dir / "adapter_model.bin"))
        (bin_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")
        bin_sd, bin_cfg = load_adapter_weights(bin_dir)
        assert bin_cfg["r"] == 2 and torch.equal(bin_sd["k.lora_A.weight"], torch.ones((2, 4)))

        # 9. Ortho-TIES anti-conflict projection check
        o_a = _write_synthetic_lora_adapter(
            tmp / "ortho_a",
            {"k.lora_A.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32)},
        )
        o_b = _write_synthetic_lora_adapter(
            tmp / "ortho_b",
            {"k.lora_A.weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32)},
        )
        ortho_out = Path(ortho_ties_merge_adapters([o_a, o_b], [1.0, 1.0], density=1.0, out_dir=tmp / "ortho_merged"))
        ortho_sd, _ = load_adapter_weights(ortho_out)
        # ortho_b component along [1, 0] is projected out leaving [0, 2], so sum = [1, 2]
        assert torch.allclose(ortho_sd["k.lora_A.weight"], torch.tensor([[1.0, 2.0]]), atol=1e-5)

        # 10. SVC (Singular Value Calibration caps shared singular blowup while preserving orthogonal directions)
        svc_a = _write_synthetic_lora_adapter(
            tmp / "svc_a",
            {
                "layer0.lora_A.weight": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
                "layer0.lora_B.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float32),
            },
            r=2,
            lora_alpha=4,
        )
        svc_b = _write_synthetic_lora_adapter(
            tmp / "svc_b",
            {
                "layer0.lora_A.weight": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float32),
                "layer0.lora_B.weight": torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32),
            },
            r=2,
            lora_alpha=4,
        )
        svc_out = Path(svc_merge_adapters([svc_a, svc_b], [1.0, 1.0], out_dir=tmp / "svc_merged"))
        svc_sd, _ = load_adapter_weights(svc_out)
        svc_prod = svc_sd["layer0.lora_B.weight"].float() @ svc_sd["layer0.lora_A.weight"].float()
        # Shared [0,0] was capped from 2.0 -> 1.0; orthogonal rank-2 top singular values preserved <= 1.0
        assert torch.linalg.svdvals(svc_prod)[0].item() <= 1.05

    print("ALL WEIGHT_SPACE UNIT TESTS PASSED")


if __name__ == "__main__":
    run_self_tests()
