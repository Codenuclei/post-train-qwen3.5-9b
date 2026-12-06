"""
Comprehensive Local CPU Verification Suite for `prod/`.

Run:
    python3 prod/test_prod.py
"""
from __future__ import annotations

import json
import py_compile
import tempfile
from pathlib import Path

from datasets import Dataset

from observability import RolloutObserver, make_observed_reward_funcs
from verifiers import (
    extract_answer,
    extract_last_boxed,
    format_and_anti_loop_reward_func,
    repetition_ngram_ratio,
    split_thinking,
    verify_bbeh,
    verify_single,
    verify_zebralogic,
)


def test_thinking_and_boxed_extraction():
    resp = (
        "Let us solve carefully.\n</think>\n"
        "Therefore, the exact value is \\boxed{\\frac{\\sqrt{2} + 1}{2}}."
    )
    think, final, closed = split_thinking(resp)
    assert closed is True
    assert "Let us solve" in think
    assert extract_last_boxed(final) == "\\frac{\\sqrt{2} + 1}{2}"
    assert extract_answer(resp) == "\\frac{\\sqrt{2} + 1}{2}"

    _, _, closed_trunc = split_thinking("Step 1: let x = 2... still thinking")
    assert closed_trunc is False


def test_math_logic_bbeh_zebralogic_verifiers():
    assert verify_single("</think>\n\\boxed{\\frac{\\sqrt{2}}{2}}", "sqrt(2)/2", verifier_type="math")[0] == 1.0
    assert verify_single("</think>\n\\boxed{1024}", "2**10", verifier_type="math")[0] == 1.0
    assert verify_single("</think>\n\\boxed{41}", "42", verifier_type="math")[0] == 0.0

    assert verify_single("</think>\n\\boxed{Option B}", "(b)", verifier_type="logic")[0] == 1.0
    assert verify_single("</think>\nAnswer: Yes", "True", verifier_type="logic")[0] == 1.0
    assert verify_single("</think>\n\\boxed{[1, 3, 2]}", "[1,3,2]", verifier_type="logic")[0] == 1.0

    assert verify_bbeh("proved", "proved") is True
    assert verify_bbeh("proven", "proved") is True
    assert verify_bbeh("disproved", "proved") is False
    assert verify_single("</think>\n\\boxed{disproved}", "disproved", verifier_type="bbeh")[0] == 1.0

    gold_grid = {
        "header": ["House", "Name", "Color"],
        "rows": [["1", "Alice", "blue"], ["2", "Bob", "green"]],
    }
    pred_json = json.dumps({"header": ["House", "Color", "Name"], "rows": [["1", "blue", "Alice"], ["2", "green", "Bob"]]})
    zl = verify_zebralogic(pred_json, gold_grid)
    assert zl["puzzle_correct"] is True and zl["cell_accuracy"] == 1.0
    assert verify_single("</think>\n```json\n" + pred_json + "\n```", json.dumps(gold_grid), verifier_type="zebralogic")[0] == 1.0


def test_anti_reward_hacking():
    good = "Careful step.\n</think>\n\\boxed{42}"
    looping = " ".join(["wait let me recheck that step again"] * 20)
    assert repetition_ngram_ratio(good, n=8) == 0.0
    assert repetition_ngram_ratio(looping, n=8) > 0.25

    fmt_scores = format_and_anti_loop_reward_func([good, looping])
    assert fmt_scores[0] == 0.10
    assert fmt_scores[1] < 0.0


def test_trl_reward_signature_and_observability():
    with tempfile.TemporaryDirectory() as tmp:
        obs = RolloutObserver(output_dir=tmp, num_generations=4, snapshot_every=1, snapshot_samples=4)
        corr_fn, fmt_fn = make_observed_reward_funcs(obs)

        prompts = [[{"role": "user", "content": f"Q{i}"}] for i in range(4)]
        completions = [
            "think\n</think>\n\\boxed{42}",
            "think\n</think>\n\\boxed{41}",
            "truncated no end tag",
            "think\n</think>\n\\boxed{42}",
        ]
        ds = Dataset.from_dict(
            {
                "prompt": prompts,
                "answer": ["42"] * 4,
                "domain": ["math", "math", "logic", "analytical"],
                "verifier_type": ["math", "math", "logic", "math"],
                "task_name": ["dapo", "dapo", "syllogism", "countdown"],
                "metadata_json": ["{}"] * 4,
                "source": ["test"] * 4,
            }
        )
        rewards = corr_fn(
            prompts=ds["prompt"],
            completions=completions,
            answer=ds["answer"],
            domain=ds["domain"],
            verifier_type=ds["verifier_type"],
            task_name=ds["task_name"],
            metadata_json=ds["metadata_json"],
            source=ds["source"],
        )
        assert rewards == [1.0, 0.0, 0.0, 1.0]
        assert len(fmt_fn(completions=completions)) == 4

        metrics = obs.summarize_and_flush(step=1)
        assert metrics["obs/correctness_mean"] == 0.5
        assert metrics["obs/effective_batch_frac"] == 1.0
        assert (Path(tmp) / "metrics.jsonl").exists()
        assert (Path(tmp) / "rollouts" / "rollouts_step_000001.jsonl").exists()


def test_modal_and_modules_compile():
    prod_dir = Path(__file__).resolve().parent
    for fname in ["__init__.py", "verifiers.py", "datasets_builder.py", "observability.py", "weight_space.py", "modal_train.py"]:
        py_compile.compile(str(prod_dir / fname), doraise=True)


if __name__ == "__main__":
    test_thinking_and_boxed_extraction()
    test_math_logic_bbeh_zebralogic_verifiers()
    test_anti_reward_hacking()
    test_trl_reward_signature_and_observability()
    test_modal_and_modules_compile()
    print("ALL PROD PIPELINE TESTS PASSED")
