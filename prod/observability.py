"""
Production Observability & Diagnostics for GRPO / RLVR Training.

Tracks:
- Group-level signal health: frac_all_zero, frac_all_one, effective_batch_frac
- Format & thinking health: think_closed_rate, answer_tag_rate, truncation_rate
- Length dynamics: mean length for correct vs. wrong rollouts
- Per-domain accuracy breakdown (math, logic, analytical)
- Full untruncated JSONL rollout snapshots every N steps for manual auditing
- Automatic early-warning alerts for collapse / truncation / reward hacking
"""
from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

try:
    from .verifiers import (
        _completion_to_text,
        format_and_anti_loop_reward_func,
        has_clean_answer_format,
        repetition_ngram_ratio,
        split_thinking,
        verify_single,
    )
except ImportError:
    from verifiers import (
        _completion_to_text,
        format_and_anti_loop_reward_func,
        has_clean_answer_format,
        repetition_ngram_ratio,
        split_thinking,
        verify_single,
    )


@dataclass
class RolloutRecord:
    prompt_preview: str
    domain: str
    task_name: str
    source: str
    gold_answer: str
    extracted_answer: str
    raw_completion: str
    correctness: float
    format_score: float
    char_len: int
    think_closed: bool
    has_answer_tag: bool
    repetition_ratio: float


class RolloutObserver:
    """Thread-safe collector wrapped around reward evaluation to compute group metrics & dump JSONL."""

    def __init__(
        self,
        output_dir: str,
        num_generations: int = 8,
        snapshot_every: int = 10,
        snapshot_samples: int = 8,
    ):
        self.output_dir = output_dir
        self.rollout_dir = os.path.join(output_dir, "rollouts")
        self.metrics_path = os.path.join(output_dir, "metrics.jsonl")
        os.makedirs(self.rollout_dir, exist_ok=True)

        self.num_generations = max(1, num_generations)
        self.snapshot_every = max(1, snapshot_every)
        self.snapshot_samples = max(1, snapshot_samples)

        self._lock = threading.Lock()
        self._pending_records: List[RolloutRecord] = []
        self._high_zero_streak = 0
        self._high_trunc_streak = 0

    def record_batch(self, records: List[RolloutRecord]) -> None:
        with self._lock:
            self._pending_records.extend(records)

    def summarize_and_flush(self, step: int) -> Dict[str, float]:
        with self._lock:
            records = self._pending_records
            self._pending_records = []

        if not records:
            return {}

        n = len(records)
        correctness = [r.correctness for r in records]
        mean_corr = sum(correctness) / n
        mean_fmt = sum(r.format_score for r in records) / n
        think_closed_rate = sum(1 for r in records if r.think_closed) / n
        answer_tag_rate = sum(1 for r in records if r.has_answer_tag) / n
        truncation_rate = 1.0 - think_closed_rate
        rep_rate = sum(1 for r in records if r.repetition_ratio > 0.25) / n

        correct_lens = [r.char_len for r in records if r.correctness >= 0.99]
        wrong_lens = [r.char_len for r in records if r.correctness < 0.99]

        # Group-level signal health (chunks of num_generations)
        g = self.num_generations
        num_groups = max(1, n // g)
        all_zero_groups = 0
        all_one_groups = 0
        for start in range(0, num_groups * g, g):
            grp = correctness[start : start + g]
            if all(v < 0.01 for v in grp):
                all_zero_groups += 1
            elif all(v > 0.99 for v in grp):
                all_one_groups += 1

        frac_all_zero = all_zero_groups / num_groups
        frac_all_one = all_one_groups / num_groups
        effective_batch_frac = max(0.0, 1.0 - frac_all_zero - frac_all_one)

        metrics: Dict[str, float] = {
            "obs/correctness_mean": round(mean_corr, 4),
            "obs/format_score_mean": round(mean_fmt, 4),
            "obs/group_frac_all_zero": round(frac_all_zero, 4),
            "obs/group_frac_all_one": round(frac_all_one, 4),
            "obs/effective_batch_frac": round(effective_batch_frac, 4),
            "obs/think_closed_rate": round(think_closed_rate, 4),
            "obs/answer_tag_rate": round(answer_tag_rate, 4),
            "obs/truncation_rate": round(truncation_rate, 4),
            "obs/repetition_loop_rate": round(rep_rate, 4),
            "obs/len_correct_chars": round(sum(correct_lens) / max(1, len(correct_lens)), 1),
            "obs/len_wrong_chars": round(sum(wrong_lens) / max(1, len(wrong_lens)), 1),
        }

        # Per-domain breakdown
        by_domain: Dict[str, List[float]] = defaultdict(list)
        for r in records:
            by_domain[r.domain].append(r.correctness)
        for dom, vals in by_domain.items():
            metrics[f"obs/domain_{dom}_acc"] = round(sum(vals) / len(vals), 4)

        # Append structured step metrics
        with open(self.metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps({"step": step, **metrics}) + "\n")

        # Save raw untruncated rollout snapshot every N steps
        if step % self.snapshot_every == 0:
            snap_path = os.path.join(self.rollout_dir, f"rollouts_step_{step:06d}.jsonl")
            with open(snap_path, "w", encoding="utf-8") as sf:
                for r in records[: self.snapshot_samples]:
                    sf.write(json.dumps(r.__dict__, ensure_ascii=False) + "\n")

        # Early-warning diagnostics
        self._high_zero_streak = self._high_zero_streak + 1 if frac_all_zero > 0.75 else 0
        self._high_trunc_streak = self._high_trunc_streak + 1 if truncation_rate > 0.25 else 0
        if self._high_zero_streak >= 5:
            print(
                f"[ALERT step={step}] group_frac_all_zero={frac_all_zero:.2f} for 5+ logs — "
                "dataset may be too hard or cold-start SFT is needed."
            )
        if self._high_trunc_streak >= 5:
            print(
                f"[ALERT step={step}] truncation_rate={truncation_rate:.2f} for 5+ logs — "
                "increase max_completion_length or enable mask_truncated_completions=True."
            )

        return metrics


def make_observed_reward_funcs(observer: RolloutObserver) -> List[Callable[..., List[float]]]:
    """Build (correctness_reward, format_reward) wired to RolloutObserver."""

    def observed_correctness_reward(
        prompts: List[Any],
        completions: List[Any],
        answer: List[str],
        domain: Optional[List[str]] = None,
        verifier_type: Optional[List[str]] = None,
        task_name: Optional[List[str]] = None,
        metadata_json: Optional[List[str]] = None,
        source: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[float]:
        n = len(completions)
        domains = domain or ["math"] * n
        v_types = verifier_type or ["math"] * n
        t_names = task_name or [""] * n
        metas = metadata_json or ["{}"] * n
        sources = source or ["unknown"] * n

        rewards: List[float] = []
        records: List[RolloutRecord] = []

        fmt_scores = format_and_anti_loop_reward_func(completions=completions)
        for prompt, comp, gold, dom, vt, tn, mj, src, fmt_score in zip(
            prompts, completions, answer, domains, v_types, t_names, metas, sources, fmt_scores
        ):
            text = _completion_to_text(comp)
            score, extracted = verify_single(
                completion_text=text,
                answer=str(gold),
                verifier_type=vt,
                task_name=tn,
                metadata_json=mj,
            )
            _, _, think_closed = split_thinking(text)
            clean_fmt = has_clean_answer_format(text)
            rep_ratio = repetition_ngram_ratio(text, n=8)

            prompt_str = _completion_to_text(prompt)[:240]
            records.append(
                RolloutRecord(
                    prompt_preview=prompt_str,
                    domain=dom,
                    task_name=tn,
                    source=src,
                    gold_answer=str(gold),
                    extracted_answer=extracted,
                    raw_completion=text,
                    correctness=float(score),
                    format_score=float(fmt_score),
                    char_len=len(text),
                    think_closed=think_closed,
                    has_answer_tag=clean_fmt,
                    repetition_ratio=round(rep_ratio, 4),
                )
            )
            rewards.append(float(score))

        observer.record_batch(records)
        return rewards

    def observed_format_and_anti_loop_reward(
        completions: List[Any],
        **kwargs: Any,
    ) -> List[float]:
        return format_and_anti_loop_reward_func(completions=completions, **kwargs)

    return [observed_correctness_reward, observed_format_and_anti_loop_reward]


class RolloutObserverCallback(TrainerCallback):
    """Flushes RolloutObserver metrics into HuggingFace/TRL logs and W&B."""

    def __init__(self, observer: RolloutObserver):
        self.observer = observer

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        obs_metrics = self.observer.summarize_and_flush(step=state.global_step)
        if obs_metrics and logs is not None:
            logs.update(obs_metrics)
