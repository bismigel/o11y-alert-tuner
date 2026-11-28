#!/usr/bin/env python3
"""Read-only checker for a distilled training JSONL against its scenario inputs.

Reports, without touching any file:

1. **grade**      -- every assistant reply passes :func:`alert_tuner.grader.grade_response`
                     (strict, no salvage), with the validation-mode breakdown.
2. **labels**     -- assistant ``classification`` / ``action`` match the ground truth
                     of the matching input; rows whose prompt matches no input are
                     reported as ``unmatched``.
3. **duplicates** -- rows minus unique user prompts.
4. **balance**    -- assistant classification counts (informational).
5. **coverage**   -- inputs with no row (informational).

Exit code 0 only when checks 1-3 are clean and ``unmatched`` is 0; 1 on failures;
2 when an input path cannot be read.

Examples:
    python scripts/verify_data.py
    python scripts/verify_data.py --train data/train_verified.jsonl \\
        --inputs data/train_inputs.jsonl --examples 3
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.grader import (  # noqa: E402
    CLASSIFICATIONS,
    format_grade_errors,
    grade_response,
)
from alert_tuner.io import build_user_message, iter_jsonl  # noqa: E402
from alert_tuner.paths import DATA_DIR  # noqa: E402

DEFAULT_TRAIN = DATA_DIR / "train_verified.jsonl"
DEFAULT_INPUTS = DATA_DIR / "train_inputs.jsonl"
DEFAULT_ALERT_NAME = "TunedAlert"
MAX_EXAMPLES = 5


@dataclass
class Check:
    """One reported check: a failing count plus up to ``limit`` example labels."""

    label: str
    failures: int = 0
    examples: list[str] = field(default_factory=list)
    limit: int = MAX_EXAMPLES

    def add(self, example: str) -> None:
        self.failures += 1
        if len(self.examples) < self.limit:
            self.examples.append(example)

    def add_many(self, example: str, count: int) -> None:
        """Record ``count`` failures described by a single example label."""
        self.failures += count
        if count and len(self.examples) < self.limit:
            self.examples.append(example)


@dataclass
class Verdict:
    """Aggregated results of a verification run."""

    rows: int = 0
    inputs: int = 0
    grade: Check = field(default_factory=lambda: Check("grade"))
    labels: Check = field(default_factory=lambda: Check("labels"))
    duplicates: Check = field(default_factory=lambda: Check("duplicates"))
    unmatched: Check = field(default_factory=lambda: Check("unmatched"))
    validation_modes: Counter[str] = field(default_factory=Counter)
    classification_counts: Counter[str] = field(default_factory=Counter)
    missing_inputs: list[str] = field(default_factory=list)

    @property
    def failing(self) -> bool:
        return bool(
            self.grade.failures
            or self.labels.failures
            or self.duplicates.failures
            or self.unmatched.failures
        )


def _expected_prompt(record_input: Any) -> str | None:
    if not isinstance(record_input, dict):
        return None
    return build_user_message(record_input)


def _strip_user_prefix(content: str) -> str:
    """Drop the fixed textual prefix so a drifted header still joins by payload."""
    _, separator, body = content.partition("\n\n")
    return body if separator else content


def index_inputs(inputs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map rendered user prompt -> input record (first occurrence wins)."""
    indexed: dict[str, dict[str, Any]] = {}
    for record in inputs:
        prompt = _expected_prompt(record.get("input"))
        if prompt is not None:
            indexed.setdefault(prompt, record)
    return indexed


def _alert_name(match: dict[str, Any] | None) -> str:
    if match is None:
        return DEFAULT_ALERT_NAME
    record_input = match.get("input")
    if isinstance(record_input, dict):
        rule = record_input.get("alert_rule")
        if isinstance(rule, dict) and isinstance(rule.get("alert"), str):
            return rule["alert"]
    return DEFAULT_ALERT_NAME


def _extract_messages(row: dict[str, Any]) -> tuple[str, str] | str:
    """Return ``(user_content, assistant_content)`` or a malformed-row reason."""
    messages = row.get("messages")
    if not isinstance(messages, list):
        return "messages is missing or not a list"

    user_contents: list[str] = []
    assistant_contents: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            return "a message is not an object"
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            return "a message content is not a string"
        if role == "user":
            user_contents.append(content)
        elif role == "assistant":
            assistant_contents.append(content)

    if len(user_contents) != 1:
        return f"expected exactly one user message, found {len(user_contents)}"
    if len(assistant_contents) != 1:
        return f"expected exactly one assistant message, found {len(assistant_contents)}"
    return user_contents[0], assistant_contents[0]


def _parse_reply(text: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _row_label(index: int, match: dict[str, Any] | None) -> str:
    if match is not None and isinstance(match.get("id"), str):
        return f"row {index} (id={match['id']})"
    return f"row {index}"


def verify(
    rows: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
    *,
    limit: int = MAX_EXAMPLES,
) -> Verdict:
    """Run every check over already-loaded rows and inputs."""
    verdict = Verdict(rows=len(rows), inputs=len(inputs))
    for check in (verdict.grade, verdict.labels, verdict.duplicates, verdict.unmatched):
        check.limit = limit
    indexed = index_inputs(inputs)
    by_body = {_strip_user_prefix(prompt): record for prompt, record in indexed.items()}
    matched_inputs: set[str] = set()
    prompt_counts: Counter[str] = Counter()
    first_row_index: dict[str, int] = {}

    for index, row in enumerate(rows):
        extracted = _extract_messages(row) if isinstance(row, dict) else "row is not an object"
        if isinstance(extracted, str):
            verdict.grade.add(f"row {index} ({extracted})")
            continue

        user_content, assistant_content = extracted
        prompt_counts[user_content] += 1
        first_row_index.setdefault(user_content, index)

        match = indexed.get(user_content)
        if match is None:
            # Tolerate only a drifted textual prefix; the JSON payload must still match.
            match = by_body.get(_strip_user_prefix(user_content))
        if match is None:
            verdict.unmatched.add(_row_label(index, None))
        else:
            matched_inputs.add(build_user_message(match["input"]))

        result = grade_response(assistant_content, alert_name=_alert_name(match))
        verdict.validation_modes[result.validation_mode] += 1
        if not result.ok:
            verdict.grade.add(f"{_row_label(index, match)}: {format_grade_errors(result)}")
            # A non-JSON reply cannot be labelled; count it under grade only.
            if result.payload is None:
                continue

        payload = _parse_reply(assistant_content) or {}
        classification = payload.get("classification")
        verdict.classification_counts[
            classification if isinstance(classification, str) else "<missing>"
        ] += 1

        if match is None:
            continue
        metadata = match.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        label = _row_label(index, match)
        if classification != metadata.get("expected_classification"):
            verdict.labels.add(
                f"{label}: classification {classification!r} != "
                f"expected {metadata.get('expected_classification')!r}"
            )
        if payload.get("action") != metadata.get("expected_action"):
            verdict.labels.add(
                f"{label}: action {payload.get('action')!r} != "
                f"expected {metadata.get('expected_action')!r}"
            )

    for prompt, count in prompt_counts.items():
        if count <= 1:
            continue
        match = indexed.get(prompt) or by_body.get(_strip_user_prefix(prompt))
        verdict.duplicates.add_many(
            f"{_row_label(first_row_index[prompt], match)}: prompt seen {count} times",
            count - 1,
        )

    for prompt, record in indexed.items():
        if prompt in matched_inputs:
            continue
        record_id = record.get("id") if isinstance(record.get("id"), str) else prompt[:40]
        verdict.missing_inputs.append(record_id)

    return verdict


def _format_examples(examples: list[str]) -> list[str]:
    # Collapse embedded newlines (e.g. promtool output) so each example stays one line.
    return [f"    - {' '.join(example.split())}" for example in examples]


def _heading(check: Check, summary: str) -> str:
    status = "FAIL" if check.failures else "ok  "
    return f"[{status}] {check.label}: {summary}"


def render_report(
    verdict: Verdict,
    *,
    train_path: Path,
    inputs_path: Path,
) -> str:
    """Human-readable report; deterministic so it is easy to diff."""
    lines: list[str] = [
        "verify_data: distilled chat JSONL check (read-only)",
        f"  train  : {train_path}",
        f"  inputs : {inputs_path}",
        f"  rows   : {verdict.rows}",
        f"  inputs : {verdict.inputs}",
        "",
    ]

    modes = ", ".join(
        f"{mode}={verdict.validation_modes.get(mode, 0)}"
        for mode in ("promtool", "fallback", "none")
    )
    lines.append(
        _heading(verdict.grade, f"{verdict.grade.failures} failing of {verdict.rows} rows")
    )
    lines.append(f"  validation_mode: {modes}")
    lines.extend(_format_examples(verdict.grade.examples))

    lines.append(_heading(verdict.labels, f"{verdict.labels.failures} mismatches"))
    lines.extend(_format_examples(verdict.labels.examples))

    lines.append(_heading(verdict.duplicates, f"{verdict.duplicates.failures} duplicate rows"))
    lines.extend(_format_examples(verdict.duplicates.examples))

    lines.append(_heading(verdict.unmatched, f"{verdict.unmatched.failures} rows match no input"))
    lines.extend(_format_examples(verdict.unmatched.examples))

    lines.append("")
    balance = ", ".join(
        f"{name}={verdict.classification_counts.get(name, 0)}" for name in CLASSIFICATIONS
    )
    other = sum(
        count
        for name, count in verdict.classification_counts.items()
        if name not in CLASSIFICATIONS
    )
    if other:
        balance = f"{balance}, other={other}"
    lines.append(f"[info] balance (assistant classification): {balance}")

    missing = len(verdict.missing_inputs)
    lines.append(f"[info] coverage: {missing} inputs have no row")
    if verdict.missing_inputs:
        lines.extend(f"    - {record_id}" for record_id in verdict.missing_inputs[:MAX_EXAMPLES])

    lines.append("")
    lines.append("result: FAIL" if verdict.failing else "result: OK")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check a distilled chat JSONL against its scenario inputs: grading, "
            "label accuracy, duplicates, class balance and coverage. Read-only."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=DEFAULT_TRAIN,
        help=f"Chat-format JSONL to check (default: {DEFAULT_TRAIN}).",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_INPUTS,
        help=f"Scenario inputs with ground truth (default: {DEFAULT_INPUTS}).",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=MAX_EXAMPLES,
        help=f"Maximum examples shown per failing check (default: {MAX_EXAMPLES}).",
    )
    return parser


def _load(path: Path, label: str) -> list[dict[str, Any]] | None:
    try:
        return list(iter_jsonl(path))
    except (OSError, ValueError) as exc:
        print(f"error: cannot read {label} file {path}: {exc}", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    limit = max(0, min(MAX_EXAMPLES, args.examples))

    rows = _load(args.train, "--train")
    if rows is None:
        return 2
    inputs = _load(args.inputs, "--inputs")
    if inputs is None:
        return 2

    verdict = verify(rows, inputs, limit=limit)
    print(render_report(verdict, train_path=args.train, inputs_path=args.inputs))
    return 1 if verdict.failing else 0


if __name__ == "__main__":
    raise SystemExit(main())
