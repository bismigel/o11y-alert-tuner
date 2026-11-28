#!/usr/bin/env python3
"""Generate synthetic Prometheus alert scenarios for training and evaluation.

Examples:
    python scripts/generate_inputs.py
    python scripts/generate_inputs.py --train-count 20 --eval-count 10 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.io import write_jsonl  # noqa: E402
from alert_tuner.paths import DATA_DIR  # noqa: E402
from alert_tuner.promql import DURATION_PATTERN, check_promql  # noqa: E402
from alert_tuner.scenarios import (  # noqa: E402
    CLASSES,
    EXPECTED_ACTIONS,
    build_splits,
)

REQUIRED_INPUT_KEYS = {"alert_rule", "stats_30d", "ack_notes"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Prometheus alert tuning scenarios."
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=1000,
        help="Number of training cases (default: 1000).",
    )
    parser.add_argument(
        "--eval-count",
        type=int,
        default=100,
        help="Number of held-out evaluation cases (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed; the same seed produces the same scenarios (default: 42).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Output directory (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--reference-date",
        default=None,
        help="Anchor date for last_fired timestamps in YYYY-MM-DD form (default: today, UTC).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print samples without writing files.",
    )
    return parser.parse_args(argv)


def _parse_reference(value: str | None) -> datetime:
    if value is None:
        today = datetime.now(UTC).date()
    else:
        try:
            today = date.fromisoformat(value)
        except ValueError:
            today = datetime.fromisoformat(value).date()
    return datetime.combine(today, time.min, tzinfo=UTC)


def _validate_records(records: list[dict[str, Any]], label: str) -> list[str]:
    issues: list[str] = []
    seen_ids: set[str] = set()

    for record in records:
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id:
            issues.append(f"{label}: record without a string id")
            continue
        if record_id in seen_ids:
            issues.append(f"{label}: duplicate id {record_id}")
        seen_ids.add(record_id)

        record_input = record.get("input")
        metadata = record.get("metadata")
        if not isinstance(record_input, dict) or not isinstance(metadata, dict):
            issues.append(f"{label}/{record_id}: missing input or metadata object")
            continue
        if set(record_input) != REQUIRED_INPUT_KEYS:
            issues.append(
                f"{label}/{record_id}: unexpected input keys {sorted(record_input)}"
            )

        serialized_input = json.dumps(record_input, sort_keys=True)
        if "expected_classification" in serialized_input or "expected_action" in serialized_input:
            issues.append(f"{label}/{record_id}: ground truth leaked into the model input")

        expected_class = metadata.get("expected_classification")
        expected_action = metadata.get("expected_action")
        if expected_class not in CLASSES:
            issues.append(f"{label}/{record_id}: invalid expected_classification")
        elif expected_action != EXPECTED_ACTIONS[expected_class]:
            issues.append(f"{label}/{record_id}: inconsistent expected_action")

        rule = record_input.get("alert_rule")
        stats = record_input.get("stats_30d")
        if not isinstance(rule, dict) or not isinstance(stats, dict):
            issues.append(f"{label}/{record_id}: malformed alert_rule or stats_30d")
            continue

        expr = rule.get("expr", "")
        problems = check_promql(expr)
        for problem in problems:
            issues.append(f"{label}/{record_id}: invalid rule PromQL: {problem}")

        for_duration = rule.get("for", "")
        if not isinstance(for_duration, str) or not DURATION_PATTERN.fullmatch(for_duration):
            issues.append(f"{label}/{record_id}: invalid 'for' duration {for_duration!r}")

        fires = stats.get("fires")
        paged = stats.get("paged_incidents")
        true_positives = stats.get("true_positive_incidents")
        fpr = stats.get("false_positive_rate")
        if not all(isinstance(value, int) for value in (fires, paged, true_positives)):
            issues.append(f"{label}/{record_id}: stats counts must be integers")
        else:
            if not (paged <= fires and true_positives <= paged):
                issues.append(f"{label}/{record_id}: incoherent incident counts")
        if not isinstance(fpr, (int, float)) or not 0.0 <= fpr <= 1.0:
            issues.append(f"{label}/{record_id}: false_positive_rate out of range")

    return issues


def _counts(records: list[dict[str, Any]]) -> dict[str, int]:
    return dict(
        Counter(record["metadata"]["expected_classification"] for record in records)
    )


def _format_counts(records: list[dict[str, Any]]) -> str:
    counts = _counts(records)
    return ", ".join(f"{name}={counts.get(name, 0)}" for name in CLASSES)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.train_count == 0 and args.eval_count == 0:
        print("error: --train-count and --eval-count cannot both be zero", file=sys.stderr)
        return 2

    try:
        reference = _parse_reference(args.reference_date)
        train, eval_ = build_splits(
            args.train_count,
            args.eval_count,
            seed=args.seed,
            reference_date=reference,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    issues = [
        *_validate_records(train, "train"),
        *_validate_records(eval_, "eval"),
    ]
    if issues:
        print(f"Generated data failed validation ({len(issues)} issue(s)):", file=sys.stderr)
        for issue in issues[:20]:
            print(f"  - {issue}", file=sys.stderr)
        return 2

    train_inputs = {json.dumps(record["input"], sort_keys=True) for record in train}
    eval_inputs = {json.dumps(record["input"], sort_keys=True) for record in eval_}
    overlap = train_inputs & eval_inputs
    if overlap:
        print(
            f"error: {len(overlap)} train/eval input overlap(s) detected",
            file=sys.stderr,
        )
        return 2

    print(f"seed={args.seed} reference_date={reference.date().isoformat()}")
    print(f"train: {len(train):4d} cases ({_format_counts(train)})")
    print(f"eval : {len(eval_):4d} cases ({_format_counts(eval_)})")
    print("train/eval input overlap: 0")

    if args.dry_run:
        print("\nDry run: no files written. Sample training cases:")
        seen: set[str] = set()
        for record in train:
            classification = record["metadata"]["expected_classification"]
            if classification in seen:
                continue
            seen.add(classification)
            print(f"\n--- {classification} / {record['id']} ---")
            print(json.dumps(record, indent=2, ensure_ascii=False))
        return 0

    out_dir: Path = args.out_dir
    train_path = out_dir / "train_inputs.jsonl"
    eval_path = out_dir / "eval_inputs.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(eval_path, eval_)

    print(f"\nwrote {len(train)} cases -> {train_path}")
    print(f"wrote {len(eval_)} cases -> {eval_path}")
    print("\nNext steps:")
    print("  export DEEPSEEK_API_KEY=...   # teacher distillation")
    print("  make distill")
    print("  make eval-baseline            # local Ollama baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
