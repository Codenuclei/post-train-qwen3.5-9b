"""
Unified Verifiable Reward Engine (Math + Logical + Analytical + ZebraLogic + BBEH).

Handles:
1. Stripping <think>...</think> reasoning blocks before answer extraction.
2. Balanced-brace extraction for \\boxed{...} (handles nested \\frac, \\sqrt, matrices, JSON).
3. Math verification via HuggingFace `math-verify` + safe SymPy numerical fallback.
4. Algorithmic verification via `reasoning-gym` (`get_score_answer_fn` + `cascade_score`).
5. ZebraLogic grid verification (puzzle-level exact + cell-level accuracy from JSON/Markdown/text).
6. BBEH verification (proved/disproved/unknown, booleans, MCQ, numbers, lists, strings).
7. Analytical / logical structured matching (booleans, MCQ letters, ordered lists, sets).
8. Anti-reward-hacking format & repetition checks.
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


# ─── Text & Answer Extraction ──────────────────────────────────────────────────

THINK_END_TAG = "</think>"
THINK_START_TAG = "<think>"


def split_thinking(text: str) -> Tuple[str, str, bool]:
    """Split response into (thinking_text, final_answer_text, think_closed).

    Qwen3.5-9B defaults to thinking mode and often starts directly inside thinking
    (prompt ends with `<think>\\n`, so completion may contain `... </think>\\n<final>`).
    """
    if not text:
        return "", "", False

    if THINK_END_TAG in text:
        idx = text.rfind(THINK_END_TAG)
        think_part = text[:idx]
        if THINK_START_TAG in think_part:
            think_part = think_part.split(THINK_START_TAG, 1)[1]
        final_part = text[idx + len(THINK_END_TAG) :].strip()
        return think_part.strip(), final_part, True

    # Thinking never closed (likely truncated or skipped tags)
    return text.strip(), text.strip(), False


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract content of the LAST \\boxed{...} using balanced brace matching.

    Fixes regex `[^}]*` truncation on nested expressions like \\boxed{\\frac{1}{2}}.
    """
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None

    start = idx + len(marker)
    depth = 1
    i = start
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def extract_answer(response: str) -> str:
    """Extract the final candidate answer from a model completion."""
    _, final_part, think_closed = split_thinking(response)
    search_space = final_part if think_closed and final_part else response

    # 1. Balanced \boxed{...}
    boxed = extract_last_boxed(search_space)
    if boxed is not None:
        return boxed

    # 2. Explicit <answer>...</answer>
    ans_tag = re.findall(r"<answer>\s*(.*?)\s*</answer>", search_space, re.DOTALL | re.IGNORECASE)
    if ans_tag:
        return ans_tag[-1].strip()

    # 3. "Answer: ..." or "#### ..." on last matching line
    for pat in (
        r"(?im)^[ \t]*(?:final[ \t]+)?answer[ \t]*[:=][ \t]*(.+?)[ \t]*$",
        r"(?m)####[ \t]*(.+?)[ \t]*$",
    ):
        matches = re.findall(pat, search_space)
        if matches:
            candidate = matches[-1].strip()
            boxed_inner = extract_last_boxed(candidate)
            return boxed_inner if boxed_inner is not None else candidate

    # 4. Fallback: last non-empty line of final_part
    lines = [ln.strip() for ln in search_space.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def has_clean_answer_format(response: str) -> bool:
    """True when response closes </think> (if opened/expected) and uses \\boxed{} or Answer:."""
    _, final_part, think_closed = split_thinking(response)
    if not think_closed or not final_part:
        return False
    if extract_last_boxed(final_part) is not None:
        return True
    if re.search(r"(?im)^[ \t]*(?:final[ \t]+)?answer[ \t]*:", final_part):
        return True
    if re.search(r"<answer>.*?</answer>", final_part, re.DOTALL | re.IGNORECASE):
        return True
    return False


# ─── Degenerate Loop / Repetition Guard ────────────────────────────────────────

def repetition_ngram_ratio(text: str, n: int = 8) -> float:
    """Return fraction of repeated n-grams (0.0 = unique, ->1.0 = severe looping)."""
    tokens = text.split()
    if len(tokens) < n * 2:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / max(len(ngrams), 1)


# ─── Domain Verifiers ──────────────────────────────────────────────────────────

def verify_math(prediction: str, gold: str, tol: float = 1e-4) -> bool:
    """Verify mathematical equivalence using `math-verify` + SymPy numeric fallback."""
    if not prediction or not gold:
        return False

    pred_boxed = extract_last_boxed(prediction) or prediction.strip()
    gold_boxed = extract_last_boxed(gold) or gold.strip()

    # Exact fast-path
    if pred_boxed == gold_boxed:
        return True

    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        configs = [LatexExtractionConfig(), ExprExtractionConfig()]
        gold_parsed = parse(f"\\boxed{{{gold_boxed}}}" if "\\boxed" not in gold else gold, extraction_config=configs)
        pred_parsed = parse(f"\\boxed{{{pred_boxed}}}" if "\\boxed" not in prediction else prediction, extraction_config=configs)
        if gold_parsed and pred_parsed and verify(gold_parsed, pred_parsed):
            return True
    except Exception:
        gold_parsed, pred_parsed = [], []

    # Numeric fallback via sympy
    try:
        import sympy as sp

        def _to_float(val: Any) -> Optional[float]:
            if isinstance(val, (int, float)):
                return float(val)
            try:
                expr = sp.sympify(str(val))
                return float(expr.evalf())
            except Exception:
                return None

        g_floats = [f for item in (gold_parsed or [gold_boxed]) if (f := _to_float(item)) is not None]
        p_floats = [f for item in (pred_parsed or [pred_boxed]) if (f := _to_float(item)) is not None]
        for gf in g_floats:
            for pf in p_floats:
                if abs(gf - pf) <= tol * max(1.0, abs(gf)):
                    return True
    except Exception:
        pass

    return False


def _normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"^\$+|\$+$", "", s)
    for wrapper in (r"^\\text\{(.*)\}$", r"^\\mathrm\{(.*)\}$", r"^\\textbf\{(.*)\}$"):
        m = re.fullmatch(wrapper, s)
        if m:
            s = m.group(1).strip()
    s = re.sub(r"^\*\*|\*\*$", "", s)
    s = s.strip("`'\"")
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".")


def verify_logical_or_analytical(prediction: str, gold: str) -> bool:
    """Verify deterministic logical/analytical answers (booleans, MCQ, lists, exact)."""
    if not prediction or not gold:
        return False

    p = _normalize_text(prediction)
    g = _normalize_text(gold)
    if p == g:
        return True

    # Multiple-choice single letter normalization: "(A)" / "Option A" / "A."
    g_mcq = re.fullmatch(r"\(?([a-h])\)?", g)
    if g_mcq:
        target = g_mcq.group(1)
        p_mcq = re.match(r"^(?:option\s*)?\(?([a-h])\)?(?:[\s.:]|$)", p)
        if p_mcq and p_mcq.group(1) == target:
            return True

    # Yes/No / True/False equivalence
    bool_map = {"yes": "true", "no": "false", "valid": "true", "invalid": "false"}
    if bool_map.get(p, p) == bool_map.get(g, g) and bool_map.get(g, g) in ("true", "false"):
        return True

    # Comma-separated or JSON list normalization
    if (g.startswith("[") and g.endswith("]")) or "," in g:
        try:
            g_norm = re.sub(r"\s+", "", g)
            p_norm = re.sub(r"\s+", "", p)
            if g_norm == p_norm:
                return True
        except Exception:
            pass

    return verify_math(prediction, gold)


def verify_bbeh(prediction: str, gold: str) -> bool:
    """Verify BBEH answers across proved/disproved/unknown, booleans, MCQ, numbers, lists, and strings."""
    if not prediction or not gold:
        return False

    # If a full completion or tagged answer was passed, extract the final answer first
    candidate = prediction
    if THINK_END_TAG in prediction or "\\boxed{" in prediction or "<answer>" in prediction.lower():
        extracted = extract_answer(prediction)
        if extracted:
            candidate = extracted

    p = _normalize_text(candidate)
    g = _normalize_text(gold)
    if not p or not g:
        return False
    if p == g:
        return True

    # Proof-state canonicalization (kept distinct from boolean true/false)
    proof_map = {
        "proved": "proved",
        "proven": "proved",
        "disproved": "disproved",
        "disproven": "disproved",
        "refuted": "disproved",
        "unknown": "unknown",
        "undetermined": "unknown",
        "uncertain": "unknown",
        "inconclusive": "unknown",
        "neither": "unknown",
    }
    if g in proof_map:
        p_head = re.split(r"[\s,;:.]+", p)[0]
        return proof_map.get(p, proof_map.get(p_head, p)) == proof_map[g]

    # Boolean / validity canonicalization
    bool_map = {
        "true": "true",
        "yes": "true",
        "correct": "true",
        "valid": "true",
        "false": "false",
        "no": "false",
        "incorrect": "false",
        "invalid": "false",
    }
    if g in bool_map:
        p_head = re.split(r"[\s,;:.]+", p)[0]
        if bool_map.get(p, bool_map.get(p_head)) == bool_map[g]:
            return True

    # Multiple-choice option matching: "(A)", "[A]", "A", "Option A", or "(A) option text"
    g_mcq = re.fullmatch(r"[\(\[]?([a-z])[\)\]]?(?:\s+.*)?", g)
    if g_mcq and len(g_mcq.group(1)) == 1 and (len(g) <= 4 or g.startswith(("(", "["))):
        target = g_mcq.group(1)
        p_mcq = re.match(r"^(?:option\s*)?[\(\[]?([a-z])[\)\]]?(?:[\s.:,)]|$)", p)
        if p_mcq and p_mcq.group(1) == target:
            return True

    # Comma-formatted numbers and numeric/symbolic math equivalence
    p_num = re.sub(r"(?<=\d),(?=\d{3}\b)", "", p)
    g_num = re.sub(r"(?<=\d),(?=\d{3}\b)", "", g)
    if p_num == g_num:
        return True

    # List / comma-separated canonicalization: "[1, 2, 3]" == "1, 2, 3"
    def _strip_brackets(s: str) -> str:
        if len(s) >= 2 and ((s[0] == "[" and s[-1] == "]") or (s[0] == "(" and s[-1] == ")")):
            return s[1:-1].strip()
        return s

    g_items = [x.strip() for x in _strip_brackets(g).split(",") if x.strip()]
    p_items = [x.strip() for x in _strip_brackets(p).split(",") if x.strip()]
    if len(g_items) > 1 and g_items == p_items:
        return True

    return verify_math(p_num, g_num)


# ─── ZebraLogic Grid Verifier ─────────────────────────────────────────────────

def _norm_zebra_header(h: Any) -> str:
    s = str(h).strip().lower()
    s = re.sub(r"[*_`\"']", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _norm_zebra_cell(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip().lower()
    s = re.sub(r"[*_`\"']", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".")


def _norm_house_key(val: Any) -> str:
    s = _norm_zebra_cell(val)
    m = re.search(r"(\d+)", s)
    return m.group(1) if m else s


def _parse_solution_dict(solution_json: Any) -> Tuple[List[str], List[List[str]]]:
    """Normalize WildEval/ZebraLogic `solution` into (header, rows)."""
    sol = solution_json
    if isinstance(sol, str):
        try:
            sol = json.loads(sol)
        except Exception:
            sol = ast.literal_eval(sol)
    if isinstance(sol, dict) and "solution" in sol and isinstance(sol["solution"], dict):
        sol = sol["solution"]
    if not isinstance(sol, dict):
        raise ValueError("ZebraLogic solution must be a dict or JSON string with 'header' and 'rows'.")
    header = [str(h) for h in sol.get("header", [])]
    rows = [[str(c) for c in r] for r in sol.get("rows", [])]
    return header, rows


def _try_parse_json_obj(text: str) -> Optional[Any]:
    """Attempt to load JSON or Python-literal structure from text, scanning balanced {} or []."""
    cleaned = text.strip()
    if not cleaned:
        return None
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(cleaned)
        except Exception:
            pass

    # Scan for balanced JSON object or array inside prose
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        while start != -1:
            depth = 0
            in_str = False
            escape = False
            for idx in range(start, len(cleaned)):
                ch = cleaned[idx]
                if escape:
                    escape = False
                    continue
                if ch == "\\" and in_str:
                    escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        snippet = cleaned[start : idx + 1]
                        for loader in (json.loads, ast.literal_eval):
                            try:
                                return loader(snippet)
                            except Exception:
                                pass
                        break
            start = cleaned.find(open_ch, start + 1)
    return None


def _parse_markdown_table(text: str) -> Optional[Tuple[Optional[List[str]], List[List[str]]]]:
    """Extract the last Markdown/pipe table from text as (optional_header, data_rows)."""
    lines = text.splitlines()
    blocks: List[List[str]] = []
    cur: List[str] = []
    for ln in lines:
        if "|" in ln:
            cur.append(ln.strip())
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)

    for block in reversed(blocks):
        parsed_rows: List[List[str]] = []
        for ln in block:
            # Skip markdown alignment rows like | :--- | :---: |
            if re.fullmatch(r"[\s|:\-]+", ln):
                continue
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if any(cells):
                parsed_rows.append(cells)
        if len(parsed_rows) >= 2:
            return parsed_rows[0], parsed_rows[1:]
        if len(parsed_rows) == 1:
            return None, parsed_rows
    return None


def _extract_zebra_candidates(prediction: str) -> List[str]:
    """Generate ordered candidate substrings from a ZebraLogic prediction."""
    _, final_part, think_closed = split_thinking(prediction)
    base = final_part if think_closed and final_part else prediction
    candidates: List[str] = []

    boxed = extract_last_boxed(base)
    if boxed:
        candidates.append(boxed)

    for tag_match in reversed(re.findall(r"<answer>\s*(.*?)\s*</answer>", base, re.DOTALL | re.IGNORECASE)):
        candidates.append(tag_match.strip())

    for fence in reversed(re.findall(r"```(?:json|markdown|md|text)?\s*(.*?)\s*```", base, re.DOTALL | re.IGNORECASE)):
        candidates.append(fence.strip())

    candidates.append(base.strip())
    if base != prediction:
        candidates.append(prediction.strip())
    return [c for c in candidates if c]


def _parsed_obj_to_grid(
    obj: Any,
    gold_header: List[str],
) -> Optional[Tuple[Optional[List[str]], List[List[str]]]]:
    """Convert a parsed JSON structure into (header, rows)."""
    if isinstance(obj, dict) and "solution" in obj and isinstance(obj["solution"], dict):
        obj = obj["solution"]

    if isinstance(obj, dict) and "rows" in obj and isinstance(obj["rows"], list):
        hdr = [str(h) for h in obj["header"]] if isinstance(obj.get("header"), list) else None
        rows = [[str(c) for c in r] for r in obj["rows"] if isinstance(r, list)]
        if rows:
            return hdr, rows

    gold_norm = [_norm_zebra_header(h) for h in gold_header]

    # Row-keyed dict: {"House 1": {"Name": "Alice", ...}, "House 2": ...} or {"1": {...}}
    if isinstance(obj, dict) and obj:
        vals = list(obj.values())
        if all(isinstance(v, dict) for v in vals):
            has_house_col = bool(gold_norm and gold_norm[0] == "house")
            cols = gold_header[1:] if has_house_col else gold_header
            rows_out: List[List[str]] = []
            for row_key, row_dict in obj.items():
                key_map = {_norm_zebra_header(k): str(v) for k, v in row_dict.items()}
                row_vals = [key_map.get(_norm_zebra_header(c), "") for c in cols]
                if has_house_col:
                    house_val = key_map.get("house", str(row_key))
                    rows_out.append([str(house_val)] + row_vals)
                else:
                    rows_out.append(row_vals)
            return gold_header, rows_out

    # List of row dicts: [{"House": "1", "Name": "Alice", ...}, ...]
    if isinstance(obj, list) and obj and all(isinstance(r, dict) for r in obj):
        rows_out = []
        for row_dict in obj:
            key_map = {_norm_zebra_header(k): str(v) for k, v in row_dict.items()}
            rows_out.append([key_map.get(_norm_zebra_header(c), "") for c in gold_header])
        return gold_header, rows_out

    # List of lists
    if isinstance(obj, list) and obj and all(isinstance(r, list) for r in obj):
        first_norm = [_norm_zebra_header(x) for x in obj[0]]
        if first_norm == gold_norm or len(set(first_norm) & set(gold_norm)) >= max(2, len(gold_norm) // 2):
            return [str(x) for x in obj[0]], [[str(c) for c in r] for r in obj[1:]]
        return None, [[str(c) for c in r] for r in obj]

    return None


def _parse_kv_lines(text: str, gold_header: List[str]) -> Optional[Tuple[Optional[List[str]], List[List[str]]]]:
    """Fallback parser for line-by-line formats like 'House 1: Name=Alice, Color=red'."""
    gold_norm = [_norm_zebra_header(h) for h in gold_header]
    rows_out: List[List[str]] = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        m = re.match(r"^(?:house|row)?\s*#?(\d+)\s*[:.\-]\s*(.+)$", ln, re.IGNORECASE)
        if not m:
            continue
        house_id, rest = m.group(1), m.group(2)
        # Check key=value / key: value pairs
        kv_pairs = re.findall(r"([A-Za-z0-9_ \-]+?)\s*[:=]\s*([^,|;]+)", rest)
        if kv_pairs:
            kv_map = {_norm_zebra_header(k): v.strip() for k, v in kv_pairs}
            if gold_norm and gold_norm[0] == "house":
                kv_map.setdefault("house", house_id)
            row_vals = [kv_map.get(h, "") for h in gold_norm]
            rows_out.append(row_vals)
        else:
            parts = [p.strip() for p in re.split(r"\s*[,|]\s*", rest) if p.strip()]
            if parts:
                if gold_norm and gold_norm[0] == "house" and len(parts) == len(gold_header) - 1:
                    rows_out.append([house_id] + parts)
                else:
                    rows_out.append(parts)
    if rows_out:
        return gold_header, rows_out
    return None


def verify_zebralogic(prediction: str, solution_json: Any) -> Dict[str, Any]:
    """Verify a WildEval/ZebraLogic grid prediction against `solution` dict/JSON.

    Supports JSON (`{"header": ..., "rows": ...}`, row-keyed dicts, list of dicts),
    Markdown tables, and line-by-line House descriptions.

    Returns:
        dict with `puzzle_correct` (bool), `cell_accuracy` (float in [0, 1]),
        `correct_cells` (int), `total_cells` (int), and `parsed_rows` (int).
    """
    gold_header, gold_rows = _parse_solution_dict(solution_json)
    gold_norm_header = [_norm_zebra_header(h) for h in gold_header]
    has_house_col = bool(gold_norm_header and gold_norm_header[0] == "house")
    eval_col_indices = list(range(1, len(gold_header))) if has_house_col else list(range(len(gold_header)))
    total_cells = len(gold_rows) * len(eval_col_indices)

    empty_result = {
        "puzzle_correct": False,
        "cell_accuracy": 0.0,
        "correct_cells": 0,
        "total_cells": total_cells,
        "parsed_rows": 0,
    }
    if not prediction or not gold_rows or total_cells == 0:
        return empty_result

    pred_header: Optional[List[str]] = None
    pred_rows: Optional[List[List[str]]] = None

    for cand in _extract_zebra_candidates(prediction):
        obj = _try_parse_json_obj(cand)
        if obj is not None:
            parsed = _parsed_obj_to_grid(obj, gold_header)
            if parsed is not None and parsed[1]:
                pred_header, pred_rows = parsed
                break
        md_parsed = _parse_markdown_table(cand)
        if md_parsed is not None and md_parsed[1]:
            pred_header, pred_rows = md_parsed
            break
        kv_parsed = _parse_kv_lines(cand, gold_header)
        if kv_parsed is not None and kv_parsed[1]:
            pred_header, pred_rows = kv_parsed
            break

    if not pred_rows:
        return empty_result

    # Determine column alignment from pred_header -> gold_header
    col_map: Dict[int, int] = {}
    if pred_header:
        pred_norm = [_norm_zebra_header(h) for h in pred_header]
        # Verify pred_header actually looks like headers rather than a data row
        overlap = sum(1 for h in pred_norm if h in gold_norm_header)
        if overlap >= max(1, min(len(gold_norm_header), 2)):
            for gi, gh in enumerate(gold_norm_header):
                if gh in pred_norm:
                    col_map[gi] = pred_norm.index(gh)
        else:
            # First line of table was actually a data row (no header row emitted)
            pred_rows = [pred_header] + pred_rows
            pred_header = None

    if not col_map:
        # Positional mapping (handle omitted House column if len(row) == len(gold_header) - 1)
        row_width = len(pred_rows[0])
        if has_house_col and row_width == len(gold_header) - 1:
            for gi in range(1, len(gold_header)):
                col_map[gi] = gi - 1
        else:
            for gi in range(min(len(gold_header), row_width)):
                col_map[gi] = gi

    # Match rows by House key when available, otherwise by row position
    pred_by_house: Dict[str, List[str]] = {}
    if has_house_col and 0 in col_map:
        house_pi = col_map[0]
        for prow in pred_rows:
            if house_pi < len(prow):
                hk = _norm_house_key(prow[house_pi])
                if hk and hk not in pred_by_house:
                    pred_by_house[hk] = prow

    correct_cells = 0
    for r_idx, grow in enumerate(gold_rows):
        prow: Optional[List[str]] = None
        if pred_by_house:
            hk = _norm_house_key(grow[0])
            prow = pred_by_house.get(hk)
        elif r_idx < len(pred_rows):
            prow = pred_rows[r_idx]

        if prow is None:
            continue
        for gi in eval_col_indices:
            pi = col_map.get(gi)
            if pi is None or pi >= len(prow):
                continue
            if _norm_zebra_cell(prow[pi]) == _norm_zebra_cell(grow[gi]):
                correct_cells += 1

    cell_acc = correct_cells / total_cells
    puzzle_correct = (correct_cells == total_cells) and (len(pred_rows) == len(gold_rows))
    return {
        "puzzle_correct": puzzle_correct,
        "cell_accuracy": round(cell_acc, 4),
        "correct_cells": correct_cells,
        "total_cells": total_cells,
        "parsed_rows": len(pred_rows),
    }


def verify_reasoning_gym(
    prediction: str,
    task_name: str,
    entry: Dict[str, Any],
) -> float:
    """Score an answer using `reasoning-gym`'s procedural algorithmic verifier."""
    try:
        from reasoning_gym import cascade_score, get_score_answer_fn

        score_fn = get_score_answer_fn(task_name)
        score = float(score_fn(prediction, entry))
        if score >= 1.0:
            return 1.0
        # Cascade fallback handles benign LaTeX/text wrappers when task allows
        if cascade_score is not None and entry.get("answer"):
            if float(cascade_score(answer=prediction, expected=str(entry["answer"]))) >= 1.0:
                return 1.0
        return max(0.0, min(1.0, score))
    except Exception:
        # Fallback if reasoning-gym isn't installed locally
        return 1.0 if verify_logical_or_analytical(prediction, str(entry.get("answer", ""))) else 0.0


def verify_single(
    completion_text: str,
    answer: str,
    verifier_type: str = "math",
    task_name: str = "",
    metadata_json: str = "{}",
) -> Tuple[float, str]:
    """Verify one completion and return (score in [0, 1], extracted_answer)."""
    if verifier_type in ("zebralogic", "zebra_logic"):
        res = verify_zebralogic(completion_text, answer)
        _, final_part, think_closed = split_thinking(completion_text)
        extracted = extract_last_boxed(final_part if think_closed and final_part else completion_text) or (
            final_part if think_closed and final_part else completion_text.strip()
        )
        return (1.0 if res["puzzle_correct"] else 0.0), extracted

    extracted = extract_answer(completion_text)
    if not extracted:
        return 0.0, ""

    if verifier_type == "reasoning_gym" and task_name:
        try:
            meta = json.loads(metadata_json) if isinstance(metadata_json, str) else (metadata_json or {})
        except Exception:
            meta = {}
        entry = {"answer": answer, "metadata": meta}
        score = verify_reasoning_gym(extracted, task_name=task_name, entry=entry)
        if score < 1.0 and answer:
            # Some RG tasks require raw final text (e.g., knights_knaves sentence); try final_part too
            _, final_part, think_closed = split_thinking(completion_text)
            if think_closed and final_part and final_part != extracted:
                alt_score = verify_reasoning_gym(final_part, task_name=task_name, entry=entry)
                score = max(score, alt_score)
        return score, extracted

    if verifier_type == "bbeh":
        ok = verify_bbeh(extracted, str(answer))
        return (1.0 if ok else 0.0), extracted

    if verifier_type == "logic":
        ok = verify_logical_or_analytical(extracted, str(answer))
        return (1.0 if ok else 0.0), extracted

    # Default: math
    ok = verify_math(extracted, str(answer))
    return (1.0 if ok else 0.0), extracted


# ─── TRL GRPOTrainer-Compatible Reward Functions ───────────────────────────────

def _completion_to_text(completion: Any) -> str:
    """Normalize TRL completions (str or list[dict] chat messages) into raw text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return str(completion)


def correctness_reward_func(
    completions: List[Any],
    answer: List[str],
    verifier_type: Optional[List[str]] = None,
    task_name: Optional[List[str]] = None,
    metadata_json: Optional[List[str]] = None,
    **kwargs: Any,
) -> List[float]:
    """Primary verifiable accuracy reward in [0.0, 1.0] for TRL GRPOTrainer."""
    n = len(completions)
    v_types = verifier_type or ["math"] * n
    t_names = task_name or [""] * n
    metas = metadata_json or ["{}"] * n

    rewards: List[float] = []
    for comp, gold, vt, tn, mj in zip(completions, answer, v_types, t_names, metas):
        text = _completion_to_text(comp)
        score, _ = verify_single(
            completion_text=text,
            answer=str(gold),
            verifier_type=vt,
            task_name=tn,
            metadata_json=mj,
        )
        rewards.append(float(score))
    return rewards


def format_and_anti_loop_reward_func(
    completions: List[Any],
    **kwargs: Any,
) -> List[float]:
    """Secondary shaping reward in [-0.40, +0.10]:
    +0.10 if </think> is closed cleanly with final answer and low repetition (<= 0.15);
    -0.10 if </think> is never closed (penalizes mid-thought truncation);
    -0.30 if severe repetition loop (> 0.25 8-gram repetition) is detected.
    """
    rewards: List[float] = []
    for comp in completions:
        text = _completion_to_text(comp)
        score = 0.0
        _, _, closed = split_thinking(text)
        rep_ratio = repetition_ngram_ratio(text, n=8)
        if has_clean_answer_format(text) and rep_ratio <= 0.15:
            score += 0.10
        if not closed:
            score -= 0.10
        if rep_ratio > 0.25:
            score -= 0.30
        rewards.append(score)
    return rewards
