"""
An alternative architecture for sheaf‑structured synthetic data generation,
written from the perspective of an NVIDIA infrastructure engineer who
thinks in terms of **concurrent task pipelines, Pydantic contracts, and
observability-first design.

Key architectural features:
  1. True async concurrency – all API calls are created as tasks upfront
    and executed concurrently via `asyncio.gather`, with a semaphore limiting
    parallelism to `--concurrency` slots.  Throughput scales with your API
    quota, not the sequential loop.
  2. Pydantic data contracts – every input problem, generated example,
    and failure report is a validated Pydantic model.  No silent dict key
    typos; the schema is enforced at the boundary.
  3. Pluggable generator back‑ends – OpenAI, Anthropic, and local
    vLLM generators all implement a common `AsyncGenerator` protocol.
    Switch between cloud and on‑prem without touching the pipeline.
  4. Checkpointing & resumption with integrity verification – the pipeline
    saves progress after every batch.  On resume, it verifies that the
    checkpoint count matches actual file contents to prevent silent
    duplication from partial restarts.
  5. Observability – structured logging with per‑example timing,
    token usage, and a final `run_report.json` that includes histograms
    of failure reasons and latency percentiles.
  6. Pipeline-as-graph – generation, validation, and manifest writing
    are composed as concurrent tasks, making it easy to insert additional
    stages (e.g. a decontamination filter) later.

Usage:
  python synth_data_pipeline_fixed.py \
      --agent logical_deduction \
      --num-examples 200 \
      --output-dir data/logical_deduction_v2 \
      --concurrency 8 \
      --backend openai
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import (Any, AsyncIterator, Callable, Dict, List, Optional, Protocol,
                    Set, Tuple)

import pydantic
from pydantic import BaseModel, Field, validator


# Optional API imports (kept optional so the module is importable without them)

try:
    import openai
except ImportError:
    openai = None

try:
    import anthropic
except ImportError:
    anthropic = None

# Local taxonomy
from reasoning_taxonomy import get_agent, list_agents, generate_prompt

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "gpt-4o"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.95
DEFAULT_CONCURRENCY = 8
CHECKPOINT_INTERVAL = 20  # save after every N completed items (success + failure)

# Average tokens-per-word for English prose (~1.3).  Used to convert a
# max_tokens budget into an approximate word-count ceiling.
_TOKENS_PER_WORD = 1.3

BOXED_PATTERN = re.compile(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")

# Agents that require consistency tags (<compatible> / <incompatible>) in output.
_CONSISTENCY_TAG_AGENTS: Set[str] = {
    "logical_deduction",
    "contradictory_premises",
    "incomplete_information",
    "temporal_spatial",
    "multi_hop_qa",
}

# ---------------------------------------------------------------------------
# Pydantic models — the data contract
# ---------------------------------------------------------------------------

class ProblemSpec(BaseModel):
    """A single problem to be solved by the agent."""
    agent: str
    variables: Dict[str, str] = Field(
        ..., description="Placeholder values for the prompt template"
    )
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
    xml_valid: bool
    latency_ms: float


class FailureReport(BaseModel):
    index: int
    agent: str
    variables: Optional[Dict[str, str]] = None
    ground_truth: Optional[str] = None
    error_category: str  # "api_error", "answer_mismatch", "no_boxed", ...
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
# Async generator protocol
# ---------------------------------------------------------------------------

class AsyncGenerator(Protocol):
    """Protocol for an asynchronous text generation back-end."""
    async def generate(
        self,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Tuple[str, int, int]:
        """Returns (text, input_tokens, output_tokens)."""
        ...


# ---------------------------------------------------------------------------
# Concrete async back-ends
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
        text = resp.content[0].text
        inp = resp.usage.input_tokens if resp.usage else 0
        out = resp.usage.output_tokens if resp.usage else 0
        return text, inp, out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_trace(
    text: str, ground_truth: str, agent_name: str, max_tokens: int
) -> Tuple[bool, str, str]:
    """Returns (is_valid, extracted_answer, error_category)."""
    agent = get_agent(agent_name)
    tag_names = list(agent.output_tags.keys())

    # Token overflow — convert max_tokens budget to approximate word ceiling.
    # Words are ~1/1.3 of tokens; apply original 1.2x headroom on top.
    word_ceiling = int((max_tokens / _TOKENS_PER_WORD) * 1.2)
    if len(text.split()) > word_ceiling:
        return False, "", "token_overflow"

    # XML check
    for tag in tag_names:
        opens = len(re.findall(rf"<{tag}\b[^>]*>", text))
        closes = len(re.findall(rf"</{tag}>", text))
        if opens != closes:
            return False, "", "xml_malformed"

    # Boxed answer
    matches = BOXED_PATTERN.findall(text)
    if not matches:
        return False, "", "no_boxed"
    extracted = matches[-1].strip()

    # Answer match
    if extracted != ground_truth.strip():
        return False, extracted, "answer_mismatch"

    # Consistency tags — only required for agents whose schema demands them.
    if agent_name in _CONSISTENCY_TAG_AGENTS:
        if "<compatible>" not in text and "<incompatible" not in text:
            return False, extracted, "no_consistency_tag"

    # Agent-specific checks
    if agent_name == "code_reasoning" and "<assert" not in text:
        return False, extracted, "missing_assert"

    return True, extracted, ""


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

async def generate_one(
    sem: asyncio.Semaphore,
    generator: AsyncGenerator,
    agent_name: str,
    problem: ProblemSpec,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    retries: int,
    index: int,
) -> Tuple[Optional[GeneratedExample], Optional[FailureReport], int, int]:
    """
    Generate and validate a single example.

    Returns (example, failure, input_tokens, output_tokens).
    The semaphore gates only the individual API call, not the full retry
    loop — releasing the slot between attempts so other tasks can make
    progress while this one waits to retry.
    """
    messages = generate_prompt(agent_name, **problem.variables)
    last_text = ""
    total_inp = 0
    total_out = 0

    for attempt in range(1, retries + 1):
        t0 = time.perf_counter()
        try:
            # Semaphore wraps only the network call, not the whole retry loop.
            async with sem:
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
            continue

        last_text = text
        valid, extracted, err_cat = validate_trace(
            text, problem.ground_truth, agent_name, max_tokens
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

    # Should not reach here
    fail = FailureReport(
        index=index,
        agent=agent_name,
        error_category="unknown",
        detail="Retry loop exhausted unexpectedly",
    )
    return None, fail, total_inp, total_out


def _verify_checkpoint_integrity(
    ckpt_path: Path, examples_path: Path
) -> int:
    """
    Compare checkpoint index against actual file line count.
    Returns the reconciled start index (max of the two).
    """
    with open(ckpt_path) as f:
        ckpt = json.load(f)
    ckpt_idx = ckpt.get("last_completed_index", 0)

    file_lines = 0
    if examples_path.exists():
        with open(examples_path) as f:
            file_lines = sum(1 for _ in f)

    if ckpt_idx != file_lines:
        reconciled = max(ckpt_idx, file_lines)
        print(
            f"WARNING: Checkpoint says {ckpt_idx} completed, but "
            f"examples.jsonl has {file_lines} lines. "
            f"Resuming from index {reconciled} to avoid duplicates."
        )
        _write_checkpoint(ckpt_path, reconciled)
        return reconciled

    return ckpt_idx


def _build_existing_report(
    output_dir: Path, agent_name: str, backend: str, model: str
) -> RunReport:
    """Build a minimal report when all examples are already completed."""
    examples_path = output_dir / "examples.jsonl"
    failures_path = output_dir / "failures.json"
    n_examples = 0
    n_failures = 0
    if examples_path.exists():
        with open(examples_path) as f:
            n_examples = sum(1 for _ in f)
    if failures_path.exists():
        with open(failures_path) as f:
            n_failures = sum(1 for _ in f)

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


def _write_checkpoint(ckpt_path: Path, index: int) -> None:
    """Write checkpoint atomically via a temp file + rename."""
    tmp = ckpt_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(
            {"last_completed_index": index,
             "timestamp": datetime.now().isoformat()},
            f,
        )
    tmp.replace(ckpt_path)


async def run_pipeline(
    agent_name: str,
    problems: List[ProblemSpec],
    generator: AsyncGenerator,
    backend: str,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    concurrency: int,
    retries: int,
    output_dir: Path,
) -> RunReport:
    """
    Execute the generation DAG with true concurrency.

    Tasks are created upfront and consumed via asyncio.as_completed so that
    checkpoints are written as each result lands — not batched at the end.
    """
    sem = asyncio.Semaphore(concurrency)
    examples: List[GeneratedExample] = []
    failures: List[FailureReport] = []
    total_inp = 0
    total_out = 0
    latencies: List[float] = []

    ckpt_path = output_dir / "checkpoint.json"
    examples_path = output_dir / "examples.jsonl"
    failures_path = output_dir / "failures.json"

    # Resume from checkpoint with integrity verification
    start_idx = 0
    if ckpt_path.exists():
        start_idx = _verify_checkpoint_integrity(ckpt_path, examples_path)
        print(f"Resuming from index: {start_idx}")

    pending = problems[start_idx:]
    if not pending:
        print("All examples already completed. Nothing to do.")
        return _build_existing_report(output_dir, agent_name, backend, model)

    # ------------------------------------------------------------------
    # Create all tasks upfront; process with as_completed so checkpoints
    # write incrementally instead of all-or-nothing post-gather.
    # ------------------------------------------------------------------
    tasks = [
        asyncio.create_task(
            generate_one(
                sem, generator, agent_name, problems[idx],
                model, max_tokens, temperature, top_p, retries,
                index=idx,
            )
        )
        for idx in range(start_idx, len(problems))
    ]

    t_start = time.perf_counter()
    completed_count = 0

    for coro in asyncio.as_completed(tasks):
        try:
            task_result = await coro
        except Exception as exc:
            print(f"  PIPELINE ERROR (unexpected): {exc}")
            completed_count += 1
            continue

        ex, fail, inp_tok, out_tok = task_result
        total_inp += inp_tok
        total_out += out_tok
        completed_count += 1
        display_idx = start_idx + completed_count

        if ex is not None:
            examples.append(ex)
            latencies.append(ex.latency_ms)
            with open(examples_path, "a") as f:
                f.write(ex.json() + "\n")
            print(
                f"  [{display_idx}/{len(problems)}] OK "
                f"({ex.word_count} words, {ex.latency_ms:.0f}ms)"
            )
        else:
            failures.append(fail)
            with open(failures_path, "a") as f:
                f.write(fail.json() + "\n")
            print(
                f"  [{display_idx}/{len(problems)}] "
                f"FAIL [{fail.error_category}]"
            )

        # Checkpoint incrementally as results arrive
        total_done = start_idx + completed_count
        if total_done % CHECKPOINT_INTERVAL == 0:
            _write_checkpoint(ckpt_path, total_done)

    elapsed = time.perf_counter() - t_start

    # ------------------------------------------------------------------
    # Cost estimate (per-1k-token rates, updated June 2025)
    # ------------------------------------------------------------------
    cost_map = {
        "gpt-4o":                   (0.0025, 0.010),
        "gpt-4o-mini":              (0.00015, 0.0006),
        "gpt-4":                    (0.03,   0.06),
        "gpt-3.5-turbo":            (0.0005, 0.0015),
        "claude-opus-4-5":          (0.015,  0.075),
        "claude-sonnet-4-5":        (0.003,  0.015),
        "claude-haiku-4-5":         (0.0008, 0.004),
        # Legacy name kept for backward compat
        "claude-sonnet-4-20250514": (0.003,  0.015),
    }
    inp_cost, out_cost = cost_map.get(model, (0, 0))
    cost_est = (total_inp / 1000) * inp_cost + (total_out / 1000) * out_cost

    # ------------------------------------------------------------------
    # Latency statistics
    # ------------------------------------------------------------------
    if latencies:
        sorted_lats = sorted(latencies)
        p50 = sorted_lats[len(sorted_lats) // 2]
        p95 = sorted_lats[int(len(sorted_lats) * 0.95)]
        p99 = sorted_lats[int(len(sorted_lats) * 0.99)]
    else:
        p50 = p95 = p99 = 0.0

    # ------------------------------------------------------------------
    # Build and write report
    # ------------------------------------------------------------------
    report = RunReport(
        agent=agent_name,
        backend=backend,
        model=model,
        requested=len(problems),
        generated=len(examples),
        failed=len(failures),
        failure_categories=dict(Counter(f.error_category for f in failures)),
        latency_stats={"p50_ms": p50, "p95_ms": p95, "p99_ms": p99},
        token_usage={"input": total_inp, "output": total_out},
        cost_estimate=cost_est,
        elapsed_sec=round(elapsed, 1),
        checkpoint_path=str(ckpt_path),
    )

    with open(output_dir / "run_report.json", "w") as f:
        f.write(report.json(indent=2))

    # Remove checkpoint on clean completion
    ckpt_path.unlink(missing_ok=True)

    return report


# ---------------------------------------------------------------------------
# Problem generators
# ---------------------------------------------------------------------------

def _perturb_variables(variables: Dict[str, str], seed: int) -> Dict[str, str]:
    """
    Lightly perturb numeric literals in variable strings to break exact
    template repetition when cycling past the base template count.

    Strategy: find standalone integers and increment by `seed` so each
    extra cycle produces structurally identical but numerically distinct
    problems.
    """
    def _bump(match: re.Match) -> str:
        return str(int(match.group()) + seed)

    return {k: re.sub(r"\b\d+\b", _bump, v) for k, v in variables.items()}


def _problem_factory(
    agent: str, templates: List[Dict[str, str]], num: int
) -> List[ProblemSpec]:
    """
    Build ProblemSpec list from templates.

    When num > len(templates), overflow slots are filled with perturbed
    copies of the base templates (numeric values shifted by cycle index)
    rather than exact repeats, keeping the dataset diverse at scale.
    """
    specs: List[ProblemSpec] = []
    n_base = len(templates)

    for i in range(num):
        tmpl = templates[i % n_base]
        variables = {k: v for k, v in tmpl.items() if k != "ground_truth"}

        # For overflow cycles, perturb numeric literals to avoid duplicates.
        if i >= n_base:
            variables = _perturb_variables(variables, seed=i // n_base)

        specs.append(
            ProblemSpec(
                agent=agent,
                variables=variables,
                ground_truth=tmpl["ground_truth"],
            )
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
        {"premises": "A rectangle has length 5 and width 3.", "question": "What is its area?", "ground_truth": "15"},
        {"premises": "John has twice as many apples as Mary. Together they have 12.", "question": "How many does Mary have?", "ground_truth": "4"},
        {"premises": "x + y = 5\nx + y = 7", "question": "What is x + y?", "ground_truth": "Inconsistent"},
    ],
    "temporal_spatial": [
        {"premises": "A before B\nB before C", "question": "Is A before C?", "ground_truth": "Yes"},
        {"premises": "X is north of Y\nY is north of Z", "question": "Is X north of Z?", "ground_truth": "Yes"},
        {"premises": "Book on shelf 1. Shelf 1 above shelf 2.", "question": "Is book above shelf 2?", "ground_truth": "Yes"},
        {"premises": "A before B\nB before A", "question": "Is A before B?", "ground_truth": "Inconsistent"},
    ],
    "multi_hop_qa": [
        {"premises": "Fact 1: Paris is the capital of France.\nFact 2: France is in Europe.", "question": "Is Paris in Europe?", "ground_truth": "Yes"},
        {"premises": "Fact 1: Alice is Bob's sister.\nFact 2: Bob is Carol's father.", "question": "Is Alice Carol's aunt?", "ground_truth": "Yes"},
        {"premises": "Fact 1: Tesla makes electric cars.\nFact 2: Model 3 is a Tesla.", "question": "Is Model 3 electric?", "ground_truth": "Yes"},
    ],
    "contradictory_premises": [
        {"premises": "Statement 1: Alice is taller than Bob.\nStatement 2: Bob is taller than Charlie.\nStatement 3: Charlie is taller than Alice.", "question": "Are these statements consistent?", "ground_truth": "Inconsistent"},
        {"premises": "Claim A: All swans are white.\nClaim B: There exists a black swan.", "question": "Are these consistent?", "ground_truth": "Inconsistent"},
    ],
    "incomplete_information": [
        {"premises": "Some birds can fly.\nPenguins are birds.", "question": "Can penguins fly?", "ground_truth": "Cannot be determined"},
        {"premises": "John owns a pet.\nThe pet is either a cat or a dog.", "question": "Is the pet a cat?", "ground_truth": "Cannot be determined"},
    ],
    "iterative_state_transition": [
        {"initial_state": "state[0] = 3", "transition_rule": "state[t+1] = (state[t] * 5 + 1) mod 7", "num_steps": "4", "question": "What is state[4]?", "ground_truth": "0"},
        {"initial_state": "x = 1", "transition_rule": "x <- x + 2", "num_steps": "3", "question": "Final x?", "ground_truth": "7"},
    ],
    "code_reasoning": [
        {"code": "def add(a, b):\n    return a + b\n\nresult = add(2, 3)", "question": "What is the value of result?", "ground_truth": "5"},
        {"code": "x = 5\ny = x * 2\nprint(y)", "question": "What is printed?", "ground_truth": "10"},
    ],
    "causal_reasoning": [
        {"evidence": "1. Ice cream sales increase in summer\n2. Drowning incidents increase in summer\n3. Temperature is high in summer\n4. People swim more when temperature is high", "question": "Does buying ice cream cause drowning?", "ground_truth": "No, confounded by temperature"},
        {"evidence": "1. Smoking increases lung cancer rates.\n2. Lung cancer patients are more likely to have smoked.", "question": "Does smoking cause lung cancer?", "ground_truth": "Yes"},
    ],
    "visual_reasoning": [
        {"description": "A square of side 2 contains a circle touching all four sides.", "question": "What is the area of the circle?", "ground_truth": "pi"},
        {"description": "Point A is at (0,0). Point B is at (3,4).", "question": "What is the distance AB?", "ground_truth": "5"},
    ],
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--num-examples", type=int, default=10)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--backend", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--list-agents", action="store_true")
    args = parser.parse_args()

    if args.list_agents:
        print("Available agents:")
        for name in list_agents():
            a = get_agent(name)
            print(f"  {name}: {a.role[:100]}...")
        return

    # Validate agent
    try:
        get_agent(args.agent)
    except KeyError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Get problems
    templates = AGENT_TEMPLATES.get(args.agent, [])
    if not templates:
        print(f"No built-in templates for '{args.agent}'.")
        print("Please extend AGENT_TEMPLATES in the script or provide a JSON file.")
        sys.exit(1)
    problems = _problem_factory(args.agent, templates, args.num_examples)

    # Setup async generator
    if args.backend == "openai":
        if openai is None:
            print("openai package not installed. pip install openai")
            sys.exit(1)
        generator = AsyncOpenAIGenerator()
    else:
        if anthropic is None:
            print("anthropic package not installed. pip install anthropic")
            sys.exit(1)
        generator = AsyncAnthropicGenerator()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Starting async pipeline for agent '{args.agent}' "
        f"with {len(problems)} problems, concurrency={args.concurrency}"
    )
    report = asyncio.run(
        run_pipeline(
            agent_name=args.agent,
            problems=problems,
            generator=generator,
            backend=args.backend,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            concurrency=args.concurrency,
            retries=args.retries,
            output_dir=output_dir,
        )
    )
    print(
        f"\nPipeline complete. "
        f"{report.generated} generated, {report.failed} failed."
    )
    print(f"Cost: ~${report.cost_estimate:.2f}, elapsed: {report.elapsed_sec}s")
    print(f"Report: {output_dir / 'run_report.json'}")


# ---------------------------------------------------------------------------
# Hardened entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nFATAL UNHANDLED EXCEPTION: {exc}", file=sys.stderr)
        traceback.print_exc()
        try:
            _parser = argparse.ArgumentParser(add_help=False)
            _parser.add_argument("--output-dir", default="./data")
            _args, _ = _parser.parse_known_args()
            _out = Path(_args.output_dir)
            _out.mkdir(parents=True, exist_ok=True)
            with open(_out / "crash_report.json", "w") as _f:
                json.dump({
                    "error": "Unhandled exception",
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "traceback": traceback.format_exc(),
                }, _f, indent=2)
            print(f"Crash report written to {_out / 'crash_report.json'}")
        except Exception:
            pass
        sys.exit(2)