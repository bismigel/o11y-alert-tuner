#!/usr/bin/env python3
"""Benchmark any OpenAI-compatible endpoint against the held-out eval set.

Defaults to local Ollama (``http://localhost:11434/v1`` with ``qwen3:4b-instruct-2507-q4_K_M``).
Outputs a Markdown table to stdout, saves detailed per-case results to
``eval/results/<name>.json``, and refreshes ``eval/results/benchmark.md``.

Example:
    python eval/run_eval.py
    python eval/run_eval.py --base-url https://api.deepseek.com \
        --model deepseek-flash --api-key "$DEEPSEEK_API_KEY"
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.grader import grade_response  # noqa: E402
from alert_tuner.io import (  # noqa: E402
    build_messages,
    load_system_prompt,
    read_jsonl,
    slugify,
)
from alert_tuner.paths import DATA_DIR, EVAL_RESULTS_DIR, SYSTEM_PROMPT_PATH  # noqa: E402
from alert_tuner.promql import promtool_available  # noqa: E402
from eval.patch_quality import PatchQuality, score_patch  # noqa: E402

try:
    from openai import OpenAI

    _OPENAI_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without the dependency
    OpenAI = None  # type: ignore[assignment]
    _OPENAI_AVAILABLE = False

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
#: Keys kept in ``case["predicted"]``, in the schema order of ``prompts/system.txt``.
PAYLOAD_KEYS = ("classification", "action", "diagnosis", "patch")
#: Sample 0 (the proposal) stays deterministic; the extra samples measure stability.
DEFAULT_SAMPLE_TEMPERATURE = 0.7
#: Cost is rounded to cents/100 so re-runs of the same tokens reproduce byte for byte.
COST_DECIMALS = 4


def _positive_int(value: str) -> int:
    """argparse type for ``--samples``: an integer >= 1 (a bad value exits with 2)."""
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from None
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {parsed}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate an OpenAI-compatible model on the alert tuning benchmark."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "eval_inputs.jsonl",
        help="Held-out evaluation JSONL (default: data/eval_inputs.jsonl).",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (default: $OPENAI_API_KEY, then $DEEPSEEK_API_KEY, then 'ollama').",
    )
    parser.add_argument("--system-prompt", type=Path, default=SYSTEM_PROMPT_PATH)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=EVAL_RESULTS_DIR,
        help=f"Directory for detailed results (default: {EVAL_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--results-name",
        default=None,
        help="Result file stem (default: slugified model name).",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Send the DeepSeek thinking-disabled option (teacher comparison).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--samples",
        type=_positive_int,
        default=1,
        help="Requests per case (default: 1). Sample 0 uses --temperature, the rest "
        "use --sample-temperature; with N > 1 the run also reports Pass^N, Pass@N "
        "and consensus.",
    )
    parser.add_argument(
        "--sample-temperature",
        type=float,
        default=DEFAULT_SAMPLE_TEMPERATURE,
        help=f"Temperature for samples 1..N-1 when --samples > 1 "
        f"(default: {DEFAULT_SAMPLE_TEMPERATURE}).",
    )
    parser.add_argument(
        "--price-in-per-m",
        type=float,
        default=None,
        help="USD per million prompt tokens; with --price-out-per-m adds a cost estimate.",
    )
    parser.add_argument(
        "--price-out-per-m",
        type=float,
        default=None,
        help="USD per million completion tokens; with --price-in-per-m adds a cost estimate.",
    )
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--probe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Check the endpoint with a tiny request first (default: on).",
    )
    return parser


def _resolve_api_key(args: argparse.Namespace) -> str:
    if args.api_key:
        return args.api_key
    return (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or "ollama"
    )


def _pct(numerator: int, denominator: int) -> float:
    return round(100.0 * numerator / denominator, 1) if denominator else 0.0


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _is_safe_healthy(predicted: dict[str, Any] | None) -> bool:
    return bool(
        predicted
        and predicted.get("classification") == "healthy"
        and predicted.get("action") == "noop"
        and predicted.get("patch") is None
    )


class _Sample(NamedTuple):
    """One graded request: text/grade for sample 0, tokens for every sample."""

    text: str
    result: Any
    error: str | None
    latency_ms: float
    usage: dict[str, int] | None


def _run_sample(
    *,
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    alert_name: str,
    temperature: float,
    max_tokens: int,
    no_thinking: bool,
) -> _Sample:
    """Make one chat request and grade it.

    Returns ``(text, grade_result, error, latency_ms, usage)``; ``usage`` is
    ``None`` when the request failed or the server omitted token accounting.
    """
    started = time.perf_counter()
    response: Any = None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **({"extra_body": {"thinking": {"type": "disabled"}}} if no_thinking else {}),
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        text = response.choices[0].message.content or ""
        result = grade_response(text, alert_name=alert_name)
        error: str | None = None
    except Exception as exc:  # noqa: BLE001 - one bad case must not abort the run
        latency_ms = (time.perf_counter() - started) * 1000.0
        text = ""
        result = None
        error = f"{type(exc).__name__}: {exc}"
    return _Sample(text, result, error, latency_ms, _read_usage(response))


def _read_usage(response: Any) -> dict[str, int] | None:
    """Extract ``prompt_tokens``/``completion_tokens``; ``None`` if the server omits them."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    if prompt_tokens is None and completion_tokens is None:
        return None
    return {
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
    }


def _payload_order(key: str) -> int:
    """Schema-declaration order for the keys kept in ``predicted``."""
    return PAYLOAD_KEYS.index(key) if key in PAYLOAD_KEYS else len(PAYLOAD_KEYS)


def _predicted_from(result: Any) -> dict[str, Any] | None:
    if result is None or not isinstance(result.payload, dict):
        return None
    return {
        key: result.payload.get(key)
        for key in sorted(result.payload, key=_payload_order)
    }


def _sample_summary(
    result: Any,
    error: str | None,
    latency_ms: float,
    expected_classification: Any,
) -> dict[str, Any]:
    """One entry of ``case["samples"]``; raw text is deliberately not stored."""
    predicted = _predicted_from(result)
    correct: bool | None = None
    if predicted is not None:
        correct = predicted.get("classification") == expected_classification
    classification = predicted.get("classification") if predicted else None
    return {
        "predicted_classification": classification,
        "correct": correct,
        "error": error,
        "latency_ms": round(latency_ms, 1),
        "prompt_tokens": None,
        "completion_tokens": None,
        "healthy_safe": _healthy_sample(classification, predicted),
    }


def evaluate_case(
    record: dict[str, Any],
    *,
    client: Any,
    model: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    no_thinking: bool = False,
    samples: int = 1,
    sample_temperature: float = DEFAULT_SAMPLE_TEMPERATURE,
) -> tuple[dict[str, Any], list[tuple[int, int] | None]]:
    """Evaluate one case with ``samples`` requests.

    Returns the case dict (what lands in the results JSON) and the token
    accounting of each request, ``(prompt, completion)`` or ``None`` when the
    server reported none. The tokens are handed to :func:`compute_metrics`
    instead of being stored in the results file.
    """
    record_input = record.get("input")
    metadata = record.get("metadata") or {}
    expected_classification = metadata.get("expected_classification")
    expected_action = metadata.get("expected_action")

    if not isinstance(record_input, dict):
        case = {
            "id": record.get("id"),
            "category": metadata.get("category"),
            "expected": {
                "classification": expected_classification,
                "action": expected_action,
            },
            "predicted": None,
            "grade": None,
            "error": "input is missing or not an object",
            "latency_ms": 0.0,
            "raw_response": "",
        }
        if samples > 1:
            case["samples"] = [
                _sample_summary(None, case["error"], 0.0, expected_classification)
                for _ in range(samples)
            ]
        return case, [None] * samples

    alert_name = "TunedAlert"
    rule = record_input.get("alert_rule")
    if isinstance(rule, dict) and isinstance(rule.get("alert"), str):
        alert_name = rule["alert"]

    messages = build_messages(record_input, system_prompt)
    outcomes: list[_Sample] = []
    for index in range(samples):
        outcomes.append(
            _run_sample(
                client=client,
                model=model,
                messages=messages,
                alert_name=alert_name,
                temperature=temperature if index == 0 else sample_temperature,
                max_tokens=max_tokens,
                no_thinking=no_thinking,
            )
        )

    # The case fields describe sample 0 so every downstream script keeps working.
    sample0 = outcomes[0]
    text, result, error, latency_ms = (
        sample0.text,
        sample0.result,
        sample0.error,
        sample0.latency_ms,
    )
    predicted = _predicted_from(result)

    case = {
        "id": record.get("id"),
        "category": metadata.get("category"),
        "expected": {
            "classification": expected_classification,
            "action": expected_action,
        },
        "predicted": predicted,
        "grade": result.to_dict() if result is not None else None,
        "error": error,
        "latency_ms": round(latency_ms, 1),
        "raw_response": text[:4000],
        "patch_quality": patch_quality_for_case(
            rule, predicted, expected_classification
        ).to_dict(),
    }
    if samples > 1:
        case["samples"] = [
            _sample_summary(sample.result, sample.error, sample.latency_ms,
                            expected_classification)
            for sample in outcomes
        ]
    usage: list[tuple[int, int] | None] = [
        (sample.usage["prompt_tokens"], sample.usage["completion_tokens"])
        if sample.usage is not None
        else None
        for sample in outcomes
    ]
    return case, usage


def patch_quality_for_case(
    alert_rule: Any,
    predicted: dict[str, Any] | None,
    expected_classification: Any,
) -> PatchQuality:
    """Score the patch of one case (healthy/non-graded cases are not applicable)."""
    rule = alert_rule if isinstance(alert_rule, dict) else {}
    if expected_classification == "healthy":
        return score_patch(rule, {"classification": "healthy", "patch": None})
    if predicted is None:
        return PatchQuality(False, {}, False, 0.0, ["no graded response"])
    return score_patch(rule, predicted)


def compute_metrics(
    cases: list[dict[str, Any]],
    *,
    usage: list[tuple[int, int] | None] | None = None,
) -> dict[str, Any]:
    """Run-level metrics.

    ``usage`` is the token accounting of every request made, in case order
    (``(prompt, completion)`` pairs, ``None`` when the server reported none).
    ``evaluate_case`` deliberately does not keep tokens in the results JSON, so
    the caller passes them here; when it is omitted (N == 1 replays of saved
    results) the token totals are reported as zero / all missing.
    """
    total = len(cases)
    json_valid = sum(
        1 for case in cases if case["grade"] and case["grade"]["json_valid"]
    )
    schema_valid = sum(
        1 for case in cases if case["grade"] and case["grade"]["schema_valid"]
    )
    rule_valid = sum(
        1 for case in cases if case["grade"] and case["grade"]["rule_valid"] is True
    )
    classification_correct = sum(
        1
        for case in cases
        if case["predicted"]
        and case["predicted"].get("classification") == case["expected"]["classification"]
    )
    healthy_cases = [
        case for case in cases if case["expected"]["classification"] == "healthy"
    ]
    healthy_safe = sum(1 for case in healthy_cases if _is_safe_healthy(case["predicted"]))
    api_errors = sum(1 for case in cases if case["error"] is not None)
    latencies = [case["latency_ms"] for case in cases if case["error"] is None]
    modes = Counter(
        case["grade"]["validation_mode"]
        for case in cases
        if case["grade"] is not None
    )
    patch_cases = [
        case
        for case in cases
        if case["expected"]["classification"]
        and case["expected"]["classification"] != "healthy"
    ]
    patch_ok = sum(
        1
        for case in patch_cases
        if case["grade"]
        and case["grade"]["schema_valid"]
        and (case.get("patch_quality") or {}).get("all_ok") is True
    )

    metrics: dict[str, Any] = {
        "total": total,
        "api_errors": api_errors,
        "json_valid_count": json_valid,
        "json_valid_pct": _pct(json_valid, total),
        "schema_valid_count": schema_valid,
        "schema_valid_pct": _pct(schema_valid, total),
        "promtool_pass_count": rule_valid,
        "promtool_pass_pct": _pct(rule_valid, total),
        "classification_correct": classification_correct,
        "classification_accuracy_pct": _pct(classification_correct, total),
        "healthy_total": len(healthy_cases),
        "healthy_safe_count": healthy_safe,
        "healthy_safety_pct": _pct(healthy_safe, len(healthy_cases)),
        "patch_ok_count": patch_ok,
        "patch_ok_total": len(patch_cases),
        "patch_ok_pct": _pct(patch_ok, len(patch_cases)),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p50_latency_ms": round(_percentile(latencies, 0.50), 1),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 1),
        "validation_modes": dict(modes),
        **_usage_metrics(cases, usage),
    }
    if any("samples" in case for case in cases):
        metrics.update(_consistency_metrics(cases, healthy_cases))
    return metrics


def _usage_metrics(
    cases: list[dict[str, Any]],
    usage: list[tuple[int, int] | None] | None,
) -> dict[str, Any]:
    """Token totals over every request made, plus the missing-usage count."""
    if usage is None:
        # Nothing was reported: fall back to one request per case, none counted.
        usage = [None] * len(cases)
    prompt_tokens = 0
    completion_tokens = 0
    missing = 0
    for entry in usage:
        if entry is None:
            missing += 1
            continue
        prompt_tokens += int(entry[0] or 0)
        completion_tokens += int(entry[1] or 0)
    requests = len(usage)
    return {
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": completion_tokens,
        "usage_missing_count": missing,
        "avg_completion_tokens": (
            round(completion_tokens / requests, 1) if requests else 0.0
        ),
    }


def _consistency_metrics(
    cases: list[dict[str, Any]], healthy_cases: list[dict[str, Any]]
) -> dict[str, Any]:
    """Pass^N, Pass@N, consensus and all-samples healthy safety."""
    total = len(cases)
    per_case = [case.get("samples") or [] for case in cases]
    samples_per_case = max((len(entries) for entries in per_case), default=0)

    pass_all = sum(
        1
        for entries in per_case
        if entries and all(entry.get("correct") is True for entry in entries)
    )
    pass_any = sum(
        1
        for entries in per_case
        if any(entry.get("correct") is True for entry in entries)
    )
    consensus = sum(
        1
        for case in cases
        if _consensus_class(case.get("samples") or [])
        == case["expected"]["classification"]
    )
    healthy_safe_all = sum(
        1 for case in healthy_cases if _all_samples_healthy(case.get("samples") or [])
    )

    return {
        "samples_per_case": samples_per_case,
        "pass_all_count": pass_all,
        "pass_all_pct": _pct(pass_all, total),
        "pass_any_count": pass_any,
        "pass_any_pct": _pct(pass_any, total),
        "consensus_count": consensus,
        "consensus_pct": _pct(consensus, total),
        "healthy_safe_all_count": healthy_safe_all,
        "healthy_safe_all_pct": _pct(healthy_safe_all, len(healthy_cases)),
    }


def _consensus_class(entries: list[dict[str, Any]]) -> str | None:
    """Strict-majority class over the valid samples; ``None`` for a tie or no samples."""
    valid = [
        entry["predicted_classification"]
        for entry in entries
        if entry.get("error") is None and entry.get("predicted_classification")
    ]
    if not valid:
        return None
    classification, count = Counter(valid).most_common(1)[0]
    return classification if 2 * count > len(valid) else None


def _healthy_sample(
    classification: Any, predicted: dict[str, Any] | None
) -> bool:
    """Per-sample twin of :func:`_is_safe_healthy` (healthy + noop + no patch).

    ``samples`` does not carry the patch, so the sample records this boolean at
    capture time; an errored or invalid sample has no predicted payload and so
    is never safe.
    """
    return _is_safe_healthy(predicted) if predicted is not None else False


def _all_samples_healthy(entries: list[dict[str, Any]]) -> bool:
    """All N samples non-alarming; an errored or invalid sample counts as alarming.

    ``healthy_safe`` is recorded per sample by :func:`evaluate_case`; entries
    without it (hand-built sample dicts) fall back to the classification-only
    reading, since ``prediction``/``action``/``patch`` are not stored per sample.
    """
    if not entries:
        return False
    return all(
        entry.get("error") is None
        and (
            entry.get("healthy_safe")
            if entry.get("healthy_safe") is not None
            else entry.get("predicted_classification") == "healthy"
        )
        is True
        for entry in entries
    )


def _table_header() -> list[str]:
    return [
        "| Run | Model | Cases | JSON valid % | promtool pass % | Schema valid % | "
        "Class acc % | Healthy safety % | Patch OK % | Avg latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]


def _table_row(name: str, model: str, metrics: dict[str, Any]) -> str:
    return (
        f"| {name} | `{model}` | {metrics['total']} | "
        f"{metrics['json_valid_pct']:.1f} | {metrics['promtool_pass_pct']:.1f} | "
        f"{metrics['schema_valid_pct']:.1f} | {metrics['classification_accuracy_pct']:.1f} | "
        f"{metrics['healthy_safety_pct']:.1f} | "
        f"{metrics.get('patch_ok_pct', 0.0):.1f} | {metrics['avg_latency_ms']:.1f} |"
    )


def render_benchmark(runs: list[dict[str, Any]]) -> str:
    lines = ["# o11y-alert-tuner benchmark", "", *_table_header()]
    for data in runs:
        run = data["run"]
        lines.append(_table_row(run.get("name", "-"), run.get("model", "-"), data["metrics"]))
    lines.extend(
        [
            "",
            "Notes:",
            "- `promtool pass %` counts cases whose rendered rule validated; a valid "
            "healthy/noop response is a pass.",
            "- `Healthy safety %` is the share of expected-healthy alerts left untouched "
            "as `healthy`/`noop`/`null`.",
            "- `Patch OK %` is the share of non-healthy expected cases whose response was "
            "schema-valid and whose patch passed every applicable static patch-quality "
            "check (see `eval/patch_quality.py`; an invalid response counts as not OK).",
            "- `Avg latency` excludes request errors.",
        ]
    )
    return "\n".join(lines) + "\n"


def _collect_runs(results_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and "run" in data and "metrics" in data:
            runs.append(data)

    runs.sort(key=lambda item: item["run"].get("timestamp", ""))
    return runs


def _consistency_header() -> list[str]:
    return [
        "| Run | Model | N | Pass^N % | Pass@N % | consensus % | "
        "healthy-safe-all % | prompt tokens | completion tokens | cost USD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]


def render_consistency(runs: list[dict[str, Any]]) -> str:
    """The ``--samples N`` table; runs made with N == 1 are not listed."""
    lines = ["# o11y-alert-tuner benchmark: class consistency", "", *_consistency_header()]
    for data in runs:
        run = data["run"]
        metrics = data["metrics"]
        samples = metrics.get("samples_per_case")
        if not samples or samples < 2:
            continue
        cost = metrics.get("cost_usd")
        lines.append(
            f"| {run.get('name', '-')} | `{run.get('model', '-')}` | {samples} | "
            f"{metrics.get('pass_all_pct', 0.0):.1f} | "
            f"{metrics.get('pass_any_pct', 0.0):.1f} | "
            f"{metrics.get('consensus_pct', 0.0):.1f} | "
            f"{metrics.get('healthy_safe_all_pct', 0.0):.1f} | "
            f"{metrics.get('prompt_tokens_total', 0)} | "
            f"{metrics.get('completion_tokens_total', 0)} | "
            f"{f'{cost:.4f}' if cost is not None else '-'} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- `Pass^N %` is the share of cases where **all** N samples classify "
            "correctly (an errored or invalid sample counts as incorrect).",
            "- `Pass@N %` is the share of cases where **at least one** sample is correct.",
            "- `consensus %` is the share of cases where the strict-majority class over "
            "the valid samples equals the expected class (a tie, or no valid sample, "
            "is incorrect).",
            "- `healthy-safe-all %` is the share of expected-healthy cases left "
            "`healthy`/`noop`/`null` by **every** sample.",
            "- `cost USD` is only shown when `--price-in-per-m` and "
            "`--price-out-per-m` were both given.",
        ]
    )
    return "\n".join(lines) + "\n"


def _add_cost(
    metrics: dict[str, Any],
    *,
    price_in_per_m: float | None,
    price_out_per_m: float | None,
) -> None:
    """Add `cost_usd`/`cost_usd_per_case` only when both prices are known."""
    if price_in_per_m is None or price_out_per_m is None:
        return
    cost = (
        metrics["prompt_tokens_total"] / 1_000_000 * price_in_per_m
        + metrics["completion_tokens_total"] / 1_000_000 * price_out_per_m
    )
    metrics["cost_usd"] = round(cost, COST_DECIMALS)
    metrics["cost_usd_per_case"] = (
        round(cost / metrics["total"], COST_DECIMALS) if metrics["total"] else 0.0
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.concurrency < 1:
        print("error: --concurrency must be >= 1", file=sys.stderr)
        return 2
    if args.limit < 0:
        print("error: --limit must be >= 0", file=sys.stderr)
        return 2
    if not _OPENAI_AVAILABLE:
        print(
            "error: the 'openai' package is required. Run `make setup` or "
            "`pip install openai`.",
            file=sys.stderr,
        )
        return 2
    if not args.input.is_file():
        print(
            f"error: eval input not found: {args.input}. Run `make generate` first.",
            file=sys.stderr,
        )
        return 2

    try:
        system_prompt = load_system_prompt(args.system_prompt)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    records = read_jsonl(args.input)
    if args.limit:
        records = records[: args.limit]
    if not records:
        print("error: eval input is empty", file=sys.stderr)
        return 2

    results_name = slugify(args.results_name or args.model)
    if args.samples > 1 and results_name.endswith("-consistency"):
        print(
            "error: the '-consistency' suffix is reserved for the table file name; "
            "pick another --results-name",
            file=sys.stderr,
        )
        return 2
    started_at = datetime.now(UTC)
    client = OpenAI(
        base_url=args.base_url,
        api_key=_resolve_api_key(args),
        timeout=args.timeout,
        max_retries=2,
    )

    if args.probe:
        try:
            client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": "Reply with the single word: ok"}],
                max_tokens=5,
                temperature=0.0,
                timeout=min(30.0, args.timeout),
            )
        except Exception as exc:  # noqa: BLE001 - fail fast with actionable advice
            print(
                "error: endpoint probe failed "
                f"({type(exc).__name__}: {exc}).\n"
                f"  base_url: {args.base_url}\n"
                f"  model:    {args.model}\n"
                "For local Ollama, run `ollama serve` and `ollama pull "
                f"{args.model}`. For a remote proxy, check the API key. "
                "Use --no-probe to skip this check.",
                file=sys.stderr,
            )
            return 2

    def worker(record: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[int, int] | None]]:
        return evaluate_case(
            record,
            client=client,
            model=args.model,
            system_prompt=system_prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            no_thinking=args.no_thinking,
            samples=args.samples,
            sample_temperature=args.sample_temperature,
        )

    cases: list[dict[str, Any]] = []
    usage: list[tuple[int, int] | None] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        for case, case_usage in tqdm(
            executor.map(worker, records),
            total=len(records),
            desc="eval",
            unit="case",
        ):
            cases.append(case)
            usage.extend(case_usage)

    metrics = compute_metrics(cases, usage=usage)
    _add_cost(
        metrics,
        price_in_per_m=args.price_in_per_m,
        price_out_per_m=args.price_out_per_m,
    )
    result_payload = {
        "run": {
            "name": results_name,
            "model": args.model,
            "base_url": args.base_url,
            "input": str(args.input),
            "system_prompt": str(args.system_prompt),
            "timestamp": started_at.isoformat(),
            "concurrency": args.concurrency,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "promtool_available": promtool_available(),
            "validation_modes": metrics["validation_modes"],
        },
        "metrics": metrics,
        "cases": cases,
    }
    # Only recorded for multi-sample runs so N == 1 metadata stays as it was.
    if args.samples > 1:
        result_payload["run"]["samples_per_case"] = args.samples
        result_payload["run"]["sample_temperature"] = args.sample_temperature

    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{results_name}.json"
    _write_json(json_path, result_payload)

    runs = _collect_runs(results_dir)
    benchmark = render_benchmark(runs)
    (results_dir / "benchmark.md").write_text(benchmark, encoding="utf-8")
    consistency_path: Path | None = None
    if args.samples > 1:
        # Named `<name>-consistency.md` so it can never be overwritten by (or
        # shadow) the per-run Markdown file, and so `_collect_runs` (which reads
        # every *.json) never mistakes it for results.
        consistency_path = results_dir / f"{results_name}-consistency.md"
        consistency_path.write_text(render_consistency(runs), encoding="utf-8")
    current_table = "\n".join(
        [
            *_table_header(),
            _table_row(results_name, args.model, metrics),
            "",
            f"promtool available: {promtool_available()}",
            f"validation modes: {metrics['validation_modes']}",
        ]
    )
    (results_dir / f"{results_name}.md").write_text(current_table + "\n", encoding="utf-8")

    print()
    print(benchmark, end="")
    print(f"\nDetailed results: {json_path}")
    print(f"Benchmark table:  {results_dir / 'benchmark.md'}")
    if consistency_path is not None:
        print(render_consistency(runs), end="")
        print(f"Consistency table: {consistency_path}")

    if metrics["total"] and metrics["api_errors"] == metrics["total"]:
        print(
            "error: every request failed; the endpoint or model is unusable.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
