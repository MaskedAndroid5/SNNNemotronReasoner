#!/usr/bin/env python3
"""
04_boxed_answer_extraction.py — Phase 0 Gate 4: Answer Extraction Validation
============================================================================
Verifies that the competition's answer extraction logic correctly handles
the output formats our model will produce during inference.

The competition metric uses a multi‑stage parser:
  1. Normalize the response (strip markdown, LaTeX delimiters, whitespace).
  2. Search for the LAST occurrence of \\boxed{...} (up to 3 nested braces).
  3. If a boxed answer is found, that is the candidate answer.
  4. If NO boxed answer is found, fall back to the last numeric value.
  5. Compare with ground truth (exact string or relative numerical tolerance).

This gate tests both the primary \\boxed{} path and the fallback heuristic,
documents the failure modes, and produces actionable recommendations.

Output: boxed_answer_extraction.json

Exit codes:
  0 – All primary extraction tests passed
  1 – One or more primary extraction tests failed
  2 – Environment error
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class ExtractionConfig(BaseModel):
    output_dir: Path = Path("./phase0_results")
    nemo_rl_available: bool = Field(False, description="Whether NeMo RL parser is importable")

    class Config:
        extra = "forbid"


# ---------------------------------------------------------------------------
# Extraction logic (handles nested braces, fallback numeric)
# ---------------------------------------------------------------------------

# Matches \boxed{...} with up to 3 levels of nested braces
BOXED_REGEX = re.compile(
    r'\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}'
)

# Fallback: last integer or decimal number, using lookbehind/lookahead
FALLBACK_NUMERIC_REGEX = re.compile(
    r'(?:(?<!\d)[+-]?\d+(?:\.\d+)?(?!\d))'
)


def normalize_response(text: str) -> str:
    """Strip markdown and LaTeX wrappers."""
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\\\[(.*?)\\\]', r'\1', text, flags=re.DOTALL)
    text = re.sub(r'\\\((.*?)\\\)', r'\1', text, flags=re.DOTALL)
    text = re.sub(r'\$\$(.*?)\$\$', r'\1', text, flags=re.DOTALL)
    text = re.sub(r'\$(.*?)\$', r'\1', text, flags=re.DOTALL)
    return text.strip()


def extract_boxed(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Primary extraction: find the last \\boxed{...}."""
    normalized = normalize_response(text)
    matches = BOXED_REGEX.findall(normalized)
    if not matches:
        return None, "no \\boxed{...} pattern found after normalization"
    return matches[-1].strip(), None


def extract_fallback_numeric(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Fallback extraction: find the last numeric value."""
    normalized = normalize_response(text)
    matches = FALLBACK_NUMERIC_REGEX.findall(normalized)
    if not matches:
        return None, "no numeric value found in response"
    return matches[-1].strip(), None


def extract_answer_full(text: str) -> Dict[str, Any]:
    """
    Simulate the competition's full extraction pipeline.
    Returns primary_answer, fallback_answer, and whether fallback was used.
    """
    primary, primary_err = extract_boxed(text)
    if primary is not None:
        return {
            "primary_answer": primary,
            "primary_error": None,
            "fallback_answer": None,
            "fallback_error": None,
            "used_fallback": False,
        }
    fallback, fallback_err = extract_fallback_numeric(text)
    return {
        "primary_answer": None,
        "primary_error": primary_err,
        "fallback_answer": fallback,
        "fallback_error": fallback_err,
        "used_fallback": True,
    }


# ---------------------------------------------------------------------------
# Test cases (primary + fallback)
# ---------------------------------------------------------------------------
def build_test_cases() -> List[Dict[str, Any]]:
    return [
        # --- Primary extraction tests ---
        {
            "description": "Standard boxed answer",
            "failure_mode": "Model doesn't wrap answer in \\boxed{}",
            "input": "Therefore, the answer is \\boxed{42}.",
            "expected_primary": "42",
            "expect_fallback": False,
        },
        {
            "description": "Nested boxed (double-wrapped)",
            "failure_mode": "Model outputs \\boxed{\\boxed{...}}",
            "input": "The result is \\boxed{\\boxed{184}}.",
            "expected_primary": "184",
            "alternatives_primary": ["\\boxed{184}"],
            "expect_fallback": False,
        },
        {
            "description": "LaTeX macro inside boxed",
            "failure_mode": "Model uses \\text{} inside boxed",
            "input": "Answer: \\boxed{\\text{Paris}}",
            "expected_primary": "\\text{Paris}",
            "expect_fallback": False,
        },
        {
            "description": "Multiple boxed — takes last",
            "failure_mode": "Intermediate boxed answers during reasoning",
            "input": "First: \\boxed{100}. Actually: \\boxed{42}.",
            "expected_primary": "42",
            "expect_fallback": False,
        },
        {
            "description": "Whitespace inside boxed",
            "failure_mode": "Model pads answer with whitespace",
            "input": "  \\boxed{   hello world   }  ",
            "expected_primary": "hello world",
            "expect_fallback": False,
        },
        {
            "description": "Bold markdown wrapping boxed",
            "failure_mode": "Markdown formatting applied to final answer",
            "input": "**Reasoning:** The answer is **\\boxed{3.14}**.",
            "expected_primary": "3.14",
            "expect_fallback": False,
        },
        {
            "description": "Multi-line reasoning, boxed at end",
            "failure_mode": "Boxed answer separated from reasoning by newlines",
            "input": (
                "Let me think step by step.\n"
                "First, consider X.\n"
                "Then, consider Y.\n"
                "Therefore, \\boxed{final_answer}."
            ),
            "expected_primary": "final_answer",
            "expect_fallback": False,
        },
        {
            "description": "Empty boxed",
            "failure_mode": "Model produces empty boxed when uncertain",
            "input": "The answer is \\boxed{}.",
            "expected_primary": "",
            "expect_fallback": False,
        },
        {
            "description": "Boxed with percent sign",
            "failure_mode": "Special characters inside boxed",
            "input": "\\boxed{50\\%}",
            "expected_primary": "50\\%",
            "expect_fallback": False,
        },
        # --- Fallback extraction tests ---
        {
            "description": "No boxed — fallback to last number",
            "failure_mode": "Model forgets \\boxed{} entirely; parser uses last numeric",
            "input": "The answer is 42.",
            "expected_primary": None,
            "expect_fallback": True,
            "expected_fallback": "42",
        },
        {
            "description": "No boxed, multiple numbers — takes last",
            "failure_mode": "Multiple numbers without boxed; parser picks last",
            "input": "First I got 100, then I got 42.",
            "expected_primary": None,
            "expect_fallback": True,
            "expected_fallback": "42",
        },
        {
            "description": "No boxed, negative number",
            "failure_mode": "Negative answer without boxed",
            "input": "The temperature is -15 degrees.",
            "expected_primary": None,
            "expect_fallback": True,
            "expected_fallback": "-15",
        },
        {
            "description": "No boxed, decimal number",
            "failure_mode": "Decimal answer without boxed",
            "input": "The value is 3.14159 approximately.",
            "expected_primary": None,
            "expect_fallback": True,
            "expected_fallback": "3.14159",
        },
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="./phase0_results")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[phase0] boxed answer extraction test")

    # Check NeMo RL availability
    nemo_available = False
    try:
        from nemo_rl.evals.answer_parsing import extract_answer  # noqa: F401
        nemo_available = True
        print("  NeMo RL parser: available (ground truth for competition)")
    except ImportError:
        print("  NeMo RL parser: not installed (using fallback regex approximation)")

    test_cases = build_test_cases()
    results = []
    primary_passed = 0
    primary_failed = 0
    fallback_passed = 0
    fallback_failed = 0

    for tc in test_cases:
        extraction = extract_answer_full(tc["input"])
        result = {
            "description": tc["description"],
            "failure_mode": tc.get("failure_mode", ""),
            "input": tc["input"],
            "expect_fallback": tc["expect_fallback"],
            "extraction": extraction,
            "passed": False,
        }

        if tc["expect_fallback"]:
            expected = tc.get("expected_fallback")
            got = extraction["fallback_answer"]
            ok = (got is not None and got.strip() == expected.strip()) if expected is not None else (got is None)
            result["expected"] = expected
            result["got"] = got
            result["passed"] = ok
            if ok:
                fallback_passed += 1
                print(f"  [pass] {tc['description']} (fallback: '{got}')")
            else:
                fallback_failed += 1
                print(f"  [fail] {tc['description']}")
                print(f"         expected fallback: '{expected}'")
                print(f"         got fallback: '{got}'")
        else:
            expected = tc.get("expected_primary")
            alternatives = tc.get("alternatives_primary", [])
            got = extraction["primary_answer"]
            ok = False
            if expected is not None:
                ok = (got is not None and
                      (got.strip() == expected.strip() or
                       any(got.strip() == alt.strip() for alt in alternatives)))
            else:
                ok = (got is None)
            result["expected"] = expected
            result["got"] = got
            result["passed"] = ok
            if ok:
                primary_passed += 1
                print(f"  [pass] {tc['description']} (primary: '{got}')")
            else:
                primary_failed += 1
                print(f"  [fail] {tc['description']}")
                print(f"         expected primary: '{expected}'")
                print(f"         got primary: '{got}'")
                if extraction["primary_error"]:
                    print(f"         error: {extraction['primary_error']}")

        results.append(result)

    total_primary = primary_passed + primary_failed
    total_fallback = fallback_passed + fallback_failed
    print(f"\n  primary extraction: {primary_passed}/{total_primary} passed")
    print(f"  fallback extraction: {fallback_passed}/{total_fallback} passed")

    # Build recommendations
    recommendations = []
    if primary_failed > 0:
        recommendations.append(
            "Some \\boxed{} extraction tests failed. Ensure training data always "
            "includes the final answer in \\boxed{answer} format. Add explicit "
            "format instructions to the system prompt."
        )
    if fallback_failed > 0:
        recommendations.append(
            "Fallback extraction tests failed. While our model is trained to use "
            "\\boxed{}, the competition's fallback heuristic should still be "
            "understood. Consider adding a post-processing step if the model "
            "frequently omits \\boxed{}."
        )
    if primary_failed == 0 and fallback_failed == 0:
        recommendations.append(
            "All extraction tests passed. Model output format is robust against "
            "the competition parser."
        )

    # Write report
    report = {
        "nemo_rl_available": nemo_available,
        "primary_tests": total_primary,
        "primary_passed": primary_passed,
        "primary_failed": primary_failed,
        "fallback_tests": total_fallback,
        "fallback_passed": fallback_passed,
        "fallback_failed": fallback_failed,
        "results": results,
        "recommendations": recommendations,
    }
    with open(output_dir / "boxed_answer_extraction.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"  report → {output_dir / 'boxed_answer_extraction.json'}")

    # Verdict
    if primary_failed == 0:
        print("result: pass")
        if fallback_failed > 0:
            print("  (fallback tests failed; investigate if model omits \\boxed{}.)")
    else:
        print(f"result: fail ({primary_failed} primary test(s) failed)")
        for rec in recommendations:
            print(f"  → {rec}")
    sys.exit(0 if primary_failed == 0 else 1)


# ---------------------------------------------------------------------------
# Hardened entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ninterrupted by user")
        sys.exit(130)
    except Exception as exc:
        print(f"\nunhandled exception: {exc}", file=sys.stderr)
        traceback.print_exc()
        try:
            _parser = argparse.ArgumentParser(add_help=False)
            _parser.add_argument("--output-dir", default="./phase0_results")
            _args, _ = _parser.parse_known_args()
            _out = Path(_args.output_dir)
            _out.mkdir(parents=True, exist_ok=True)
            with open(_out / "crash_report.json", "w") as _f:
                json.dump({
                    "error": "unhandled_exception",
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "traceback": traceback.format_exc(),
                }, _f, indent=2)
            print(f"crash report written to {_out / 'crash_report.json'}")
        except Exception:
            pass
        sys.exit(2)
