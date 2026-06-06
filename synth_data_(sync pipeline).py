
 #!/usr/bin/env python3
"""
generate_synthetic_data_v2.py — Phase 1: Synthetic Data (Async Pipeline Edition)
================================================================================
... (docstring unchanged, but updated to reflect fixes) ...
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import (Any, Dict, List, Optional, Protocol, Tuple)

from pydantic import BaseModel, Field, validator

# ---------------------------------------------------------------------------
# Optional API imports
# ---------------------------------------------------------------------------
try:
    import openai
except ImportError:
    openai = None

try:
    import anthropic
except ImportError:
    anthropic = None

# Optional tokenizer for precise token counting
try:
    import tiktoken
except ImportError:
    tiktoken = None

# Local taxonomy
from reasoning_taxonomy import get_agent, list_agents, generate_prompt

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "gpt-4"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.95
DEFAULT_CONCURRENCY = 8
CHECKPOINT_INTERVAL = 20  # save after every N completed examples

BOXED_PATTERN = re.compile(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")

# Cost per 1K tokens (input, output)
COST_MAP = {
    "gpt-4": (0.03, 0.06),
    "gpt-3.5-turbo": (0.0015, 0.002),
    "claude-sonnet-4-20250514": (0.003, 0.015),
}

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ProblemSpec(BaseModel):
    agent: str
    variables: Dict[str, str] = Field(...)
    ground_truth: str

    @validator("variables")
    def check_required(cls, v, values):
        if "agent" not in values:
            return v
        agent = get_agent(values["agent"])
        required = set(agent.required_variables())
        missing = required - set(v.keys())
        if missing:
            raise ValueError(f"Missing required variables: {missing}")
        return v

    class Config:
        extra = "forbid"


class GeneratedExample(BaseModel):
    agent: str
    variables: Dict[str, str]
    ground_truth: str
    generated_trace: str
    extracted_answer: str
    word_count: int
    token_count: int
    xml_valid: bool
    latency_ms: float


class FailureReport(BaseModel):
    index: int
    agent: str
    variables: Optional[Dict[str, str]] = None
    ground_truth: Optional[str] = None
    error_category: str
    detail: str = ""
    last_output_snippet: Optional[str] = None


class RunReport(BaseModel):
    agent: str
    backend: str
    model: str
    requested: int
    generated: int
    failed: int
    failure_categories: Dict[str, int]
    latency_stats: Dict[str, float]
    token_usage: Dict[str, int]
    cost_estimate: float
    elapsed_sec: float
    checkpoint_path: Optional[str] = None


# ---------------------------------------------------------------------------
# Async generator protocol (renamed to avoid conflict)
# ---------------------------------------------------------------------------

class LLMGenerator(Protocol):
    async def generate(
        self,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Tuple[str, int, int]:
        ...


# ---------------------------------------------------------------------------
# Concrete async back‑ends
# ---------------------------------------------------------------------------

class AsyncOpenAIGenerator:
    def __init__(self, api_key: Optional[str] = None):
        self.client = openai.AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY")
        )

    async def generate(self, system, user, model, max_tokens, temperature, top_p):
        resp = await self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        text = resp.choices[0].message.content
        inp = resp.usage.prompt_tokens if resp.usage else 0
        out = resp.usage.completion_tokens if resp.usage else 0
        return text, inp, out


class AsyncAnthropicGenerator:
    def __init__(self, api_key: Optional[str] = None):
        self.client = anthropic.AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

    async def generate(self, system, user, model, max_tokens, temperature, top_p):
        resp = await self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        # Safely extract text from the first content block
        if not resp.content or not isinstance(resp.content[0], anthropic.types.TextBlock):
            raise ValueError("Unexpected response format from Anthropic")
        text = resp.content[0].text
        inp = resp.usage.input_tokens if resp.usage else 0
        out = resp.usage.output_tokens if resp.usage else 0
        return text, inp, out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def count_tokens(text: str, model: str) -> int:
    """Count tokens using tiktoken for OpenAI models, else word estimate."""
    if tiktoken and model.startswith("gpt"):
        try:
            enc = tiktoken.encoding_for_model(model)
            return len(enc.encode(text))
        except Exception:
            pass
    # Fallback: approximate 1 token ≈ 0.75 words
    return int(len(text.split()) * 1.33)


def validate_trace(
    text: str, ground_truth: str, agent_name: str, max_tokens: int, model: str
) -> Tuple[bool, str, str, int]:
    """
    Returns (is_valid, extracted_answer, error_category, token_count).
    """
    agent = get_agent(agent_name)
    tag_names = list(agent.output_tags.keys())

    token_count = count_tokens(text, model)
    if token_count > max_tokens:
        return False, "", "token_overflow", token_count

    # XML check
    for tag in tag_names:
        opens = len(re.findall(rf"<{tag}\b[^>]*>", text))
        closes = len(re.findall(rf"</{tag}>", text))
        if opens != closes:
            return False, "", "xml_malformed", token_count

    # Boxed answer
    matches = BOXED_PATTERN.findall(text)
    if not matches:
        return False, "", "no_boxed", token_count
    extracted = matches[-1].strip()

    if extracted != ground_truth.strip():
        return False, extracted, "answer_mismatch", token_count

    if "<compatible>" not in text and "<incompatible" not in text:
        return False, extracted, "no_consistency_tag", token_count

    if agent_name == "code_reasoning" and "<assert" not in text:
        return False, extracted, "missing_assert", token_count

    return True, extracted, "", token_count


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

async def generate_one(
    sem: asyncio.Semaphore,
    generator: LLMGenerator,
    agent_name: str,
    problem: ProblemSpec,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    retries: int,
    index: int,
) -> Tuple[Optional[GeneratedExample], Optional[FailureReport], int, int]:
    agent = get_agent(agent_name)
    messages = generate_prompt(agent_name, **problem.variables)
    last_text = ""
    total_inp = 0
    total_out = 0

    async with sem:
        for attempt in range(1, retries + 1):
            t0 = time.perf_counter()
            try:
                text, inp_tok, out_tok = await generator.generate(
                    messages["system"],
                    messages["user"],
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
                total_inp += inp_tok
                total_out += out_tok
            except Exception as exc:
                fail = FailureReport(
                    index=index,
                    agent=agent_name,
                    variables=problem.variables,
                    ground_truth=problem.ground_truth,
                    error_category="api_error",
                    detail=str(exc),
                )
                return None, fail, total_inp, total_out

            if text is None:
                await asyncio.sleep(2 ** attempt)
                continue

            last_text = text
            valid, extracted, err_cat, tok_cnt = validate_trace(
                text, problem.ground_truth, agent_name, max_tokens, model
            )
            latency = (time.perf_counter() - t0) * 1000

            if valid:
                ex = GeneratedExample(
                    agent=agent_name,
                    variables=problem.variables,
                    ground_truth=problem.ground_truth,
                    generated_trace=text,
                    extracted_answer=extracted,
                    word_count=len(text.split()),
                    token_count=tok_cnt,
                    xml_valid=True,
                    latency_ms=latency,
                )
                return ex, None, total_inp, total_out
            else:
                if attempt == retries:
                    fail = FailureReport(
                        index=index,
                        agent=agent_name,
                        variables=problem.variables,
                        ground_truth=problem.ground_truth,
                        error_category=err_cat,
                        detail="Max retries exceeded",
                        last_output_snippet=last_text[:200],
                    )
                    return None, fail, total_inp, total_out
                await asyncio.sleep(2 ** attempt)  # exponential backoff

    fail = FailureReport(
        index=index,
        agent=agent_name,
        error_category="unknown",
        detail="Retry loop exhausted unexpectedly",
    )
    return None, fail, total_inp, total_out


def _verify_checkpoint_integrity(ckpt_path: Path, examples_path: Path) -> int:
    """
    Compare checkpoint index against actual file line count using file locking
    to prevent races. Returns the reconciled start index.
    """
    with open(ckpt_path, "r") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_SH)
        try:
            ckpt = json.load(f)
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    ckpt_idx = ckpt.get("last_completed_index", 0)

    file_lines = 0
    if examples_path.exists():
        with open(examples_path, "r") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                for line in f:
                    if line.strip():
                        file_lines += 1
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    if ckpt_idx != file_lines:
        reconciled = max(ckpt_idx, file_lines)
        print(
            f"WARNING: Checkpoint says {ckpt_idx} completed, but "
            f"examples.jsonl has {file_lines} valid lines. "
            f"Resuming from index {reconciled}."
        )
        with open(ckpt_path, "w") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                json.dump(
                    {"last_completed_index": reconciled,
                     "timestamp": datetime.now().isoformat()},
                    f,
                )
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return reconciled

    return ckpt_idx


def _count_valid_lines(file_path: Path) -> int:
    """Count non-empty lines that parse as valid JSON objects."""
    cnt = 0
    if file_path.exists():
        with open(file_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    json.loads(line)
                    cnt += 1
                except json.JSONDecodeError:
                    pass
    return cnt


def _build_existing_report(
    output_dir: Path, agent_name: str, backend: str, model: str
) -> RunReport:
    n_examples = _count_valid_lines(output_dir / "examples.jsonl")
    n_failures = _count_valid_lines(output_dir / "failures.json")
    return RunReport(
        agent=agent_name,
        backend=backend,
        model=model,
        requested=n_examples + n_failures,
        generated=n_examples,
        failed=n_failures,
        failure_categories={},
        latency_stats={},
        token_usage={},
        cost_estimate=0.0,
        elapsed_sec=0.0,
    )


def _compute_latency_percentiles(latencies: List[float]) -> Dict[str, float]:
    if not latencies:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    sorted_lats = sorted(latencies)
    n = len(sorted_lats)

    def percentile(p: float) -> float:
        k = (n - 1) * p
        f = int(k)
        c = k - f
        if f + 1 < n:
            return sorted_lats[f] + c * (sorted_lats[f + 1] - sorted_lats[f])
        return sorted_lats[f]

    return {
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
    }


async def run_pipeline(
    agent_name: str,
    problems: List[ProblemSpec],
    generator: LLMGenerator,
    backend: str,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    concurrency: int,
    retries: int,
    output_dir: Path,
) -> RunReport:
    sem = asyncio.Semaphore(concurrency)
    examples: List[GeneratedExample] = []
    failures: List[FailureReport] = []
    total_inp = 0
    total_out = 0
    latencies: List[float] = []

    ckpt_path = output_dir / "checkpoint.json"
    examples_path = output_dir / "examples.jsonl"
    failures_path = output_dir / "failures.json"

    start_idx = 0
    if ckpt_path.exists():
        start_idx = _verify_checkpoint_integrity(ckpt_path, examples_path)
        print(f"Resuming from index: {start_idx}")

    pending = problems[start_idx:]
    if not pending:
        print("All examples already completed. Nothing to do.")
        return _build_existing_report(output_dir, agent_name, backend, model)

    tasks = [
        generate_one(
            sem, generator, agent_name, problems[idx],
            model, max_tokens, temperature, top_p, retries,
            index=idx,
        )
        for idx in range(start_idx, len(problems))
    ]

    t_start = time.perf_counter()
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for offset, result in enumerate(results):
        idx = start_idx + offset

        if isinstance(result, Exception):
            fail = FailureReport(
                index=idx,
                agent=agent_name,
                variables=problems[idx].variables,
                ground_truth=problems[idx].ground_truth,
                error_category="pipeline_error",
                detail=str(result),
            )
            failures.append(fail)
            with open(failures_path, "a") as f:
                f.write(fail.json() + "\n")
            print(f"  [{idx+1}/{len(problems)}] FAIL [pipeline_error]")
            continue

        ex, fail, inp_tok, out_tok = result
        total_inp += inp_tok
        total_out += out_tok

        if ex is not None:
            examples.append(ex)
            latencies.append(ex.latency_ms)
            with open(examples_path, "a") as f:
                f.write(ex.json() + "\n")
            print(
                f"  [{idx+1}/{len(problems)}] OK "
                f"({ex.word_count} words, {ex.token_count} tokens, {ex.latency_ms:.0f}ms)"
            )
        else:
            failures.append(fail)
            with open(failures_path, "a") as f:
                f.write(fail.json() + "\n")
            print(f"  [{idx+1}/{len(problems)}] FAIL [{fail.error_category}]")

        completed = start_idx + offset + 1
        if completed % CHECKPOINT_INTERVAL == 0:
            with open(ckpt_path, "w") as f:
                json.dump(
                    {"last_completed_index": completed,
                     "timestamp": datetime.now().isoformat()},
                    f,
                )

    elapsed = time.perf_counter() - t_start

    inp_cost, out_cost = COST_MAP.get(model, (0, 0))
    cost_est = (total_inp / 1000) * inp_cost + (total_out / 1000) * out_cost

    latency_stats = _compute_latency_percentiles(latencies)

    report = RunReport(
        agent=agent_name,
        backend=backend,
        model=model,
        requested=len(problems),
        generated=len(examples),
        failed=len(failures),
        failure_categories=dict(Counter(f.error_category for f in failures)),
        latency_stats=latency_stats,
        token_usage={"input": total_inp, "output": total_out},
        cost_estimate=cost_est,
        elapsed_sec=round(elapsed, 1),
        checkpoint_path=str(ckpt_path),
    )

    with open(ckpt_path, "w") as f:
        json.dump(
            {"last_completed_index": len(problems),
             "timestamp": datetime.now().isoformat()},
            f,
        )
    with open(output_dir / "run_report.json", "w") as f:
        f.write(report.json(indent=2))

    # Clean up checkpoint only after successful full run
    ckpt_path.unlink(missing_ok=True)

    return report


# ---------------------------------------------------------------------------
# Problem generators (unchanged)
# ---------------------------------------------------------------------------

def _problem_factory(
    agent: str, templates: List[Dict[str, str]], num: int
) -> List[ProblemSpec]:
    specs = []
    for i in range(num):
        tmpl = templates[i % len(templates)]
        variables = {k: v for k, v in tmpl.items() if k != "ground_truth"}
        specs.append(
            ProblemSpec(agent=agent, variables=variables, ground_truth=tmpl["ground_truth"])
        )
    return specs


AGENT_TEMPLATES = {
    "logical_deduction": [
        {"premises": "All A are B.\nAll B are C.", "question": "Are all A C?", "ground_truth": "Yes"},
        {"premises": "Some A are B.\nNo B are C.", "question": "Are some A C?", "ground_truth": "No"},
        {"premises": "If it rains, the ground is wet.\nIt is raining.", "question": "Is the ground wet?", "ground_truth": "Yes"},
        {"premises": "All dogs are mammals.\nAll mammals are animals.\nFido is a dog.", "question": "Is Fido an animal?", "ground_truth": "Yes"},
        {"premises": "Either the butler did it or the maid did it.\nThe maid did not do it.", "question": "Did the butler do it?", "ground_truth": "Yes"},
        {"premises": "All birds can fly.\nPenguins are birds.\nPenguins cannot fly.", "question": "Can penguins fly?", "ground_truth": "Inconsistent"},
    ],
    "mathematical_reasoning": [
        {"premises": "x + y = 10\nx - y = 2", "question": "What is x?", "ground_truth": "6"},
        {"premises": "2x + 3 = 7", "question": "Solve for x.", "ground_truth": "2"},
        {"premises": "A rectangle has length 5 and width 3.", "question": "What is its area?", "ground_tru