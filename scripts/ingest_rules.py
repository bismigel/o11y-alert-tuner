#!/usr/bin/env python3
"""Turn real community alert rules into scenario inputs.

The rule collection is ``rules.yml`` from github.com/samber/awesome-prometheus-alerts
(CC BY 4.0).  Rules are read from a local path; nothing is downloaded.  Each real
rule is paired with synthetic 30-day statistics and ack notes for every class,
and the ground-truth label still comes from the generator.  Output records use
the same format as ``data/train_inputs.jsonl``.

Examples:
    python scripts/ingest_rules.py --dry-run
    python scripts/ingest_rules.py --holdout-groups "Databases,Observability"
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from alert_tuner.grader import SEVERITIES  # noqa: E402
from alert_tuner.io import slugify, write_jsonl  # noqa: E402
from alert_tuner.paths import DATA_DIR  # noqa: E402
from alert_tuner.promql import DURATION_PATTERN, check_promql  # noqa: E402
from alert_tuner.scenarios import (  # noqa: E402
    CLASSES,
    DIFFICULTY,
    ENVIRONMENTS,
    EXPECTED_ACTIONS,
    REGIONS,
    SLO_TIERS,
    _ack_notes,
    _stats_for,
)

SOURCE = "awesome-prometheus-alerts"
REQUIRED_INPUT_KEYS = {"alert_rule", "stats_30d", "ack_notes"}
SKIP_REASONS = ("malformed", "promql", "duration", "severity", "duplicate")
DEFAULT_RULES = Path("data/external/awesome-prometheus-alerts/rules.yml")
DEFAULT_HOLDOUT_OUT = DATA_DIR / "real_rules_holdout_inputs.jsonl"
DEFAULT_REFERENCE_DATE = "2026-11-26"
DEFAULT_TRAIN_OUT = DATA_DIR / "real_rules_train_inputs.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest awesome-prometheus-alerts rules into scenario inputs."
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=DEFAULT_RULES,
        help=f"Path to the awesome-prometheus-alerts rules.yml (default: {DEFAULT_RULES}).",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=DEFAULT_TRAIN_OUT,
        help=f"Output JSONL for non hold-out groups (default: {DEFAULT_TRAIN_OUT}).",
    )
    parser.add_argument(
        "--holdout-out",
        type=Path,
        default=DEFAULT_HOLDOUT_OUT,
        help="Output JSONL for hold-out groups (not written without --holdout-groups).",
    )
    parser.add_argument(
        "--holdout-groups",
        default="",
        help="Comma-separated group names held out of training (case-insensitive).",
    )
    parser.add_argument(
        "--classes",
        default=",".join(CLASSES),
        help=f"Comma-separated classes to emit (default: {','.join(CLASSES)}).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Cap records per class in each output file (default: no limit).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="RNG seed; the same seed produces the same records (default: 1234).",
    )
    parser.add_argument(
        "--reference-date",
        default=DEFAULT_REFERENCE_DATE,
        help=(
            "Anchor date for last_fired timestamps in YYYY-MM-DD form "
            f"(default: {DEFAULT_REFERENCE_DATE})."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print a summary without writing files.",
    )
    return parser.parse_args(argv)


def _camel_case(name: str) -> str:
    """`"Prometheus target missing"` -> `"PrometheusTargetMissing"`."""
    parts = re.findall(r"[0-9A-Za-z]+", name)
    return "".join(part[:1].upper() + part[1:] for part in parts)


def _as_str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _load_groups(path: Path) -> list[Any] | None:
    """Return the raw `groups` list, or None when the file is unusable."""
    if not path.is_file():
        print(f"error: rules file not found: {path}", file=sys.stderr)
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        print(f"error: cannot parse {path}: {exc}", file=sys.stderr)
        return None
    if not isinstance(data, dict) or not isinstance(data.get("groups"), list):
        print(f"error: {path} has no top-level 'groups' list", file=sys.stderr)
        return None
    return data["groups"]


def _iter_rules(groups: list[Any]):
    """Yield (group name, raw rule) for every rule dict in the document."""
    for group in groups:
        if not isinstance(group, dict):
            continue
        group_name = _as_str(group.get("name"))
        for service in _list(group.get("services")):
            if not isinstance(service, dict):
                continue
            service_name = _as_str(service.get("name"))
            for exporter in _list(service.get("exporters")):
                if not isinstance(exporter, dict):
                    continue
                exporter_slug = _as_str(exporter.get("slug")) or service_name
                for rule in _list(exporter.get("rules")):
                    yield group_name, exporter_slug, rule


def _prepare(
    raw: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate a raw rule and return its alert/expr/for/severity, or a skip reason."""
    name = _as_str(raw.get("name"))
    expr = _as_str(raw.get("query")).strip()
    alert = _camel_case(name)
    if not name or not alert or not expr:
        return None, "malformed"

    if check_promql(expr):
        return None, "promql"

    duration = raw.get("for")
    duration = "0m" if duration is None or duration == "" else duration
    if not isinstance(duration, str) or not DURATION_PATTERN.fullmatch(duration):
        return None, "duration"

    severity = raw.get("severity")
    if not isinstance(severity, str) or severity.strip() not in SEVERITIES:
        return None, "severity"

    return {
        "name": name,
        "description": _as_str(raw.get("description")),
        "alert": alert,
        "expr": expr,
        "for": duration,
        "severity": severity.strip(),
    }, None


def _build_rule(
    prepared: dict[str, Any],
    group_name: str,
    exporter_slug: str,
    label_rng: random.Random,
) -> dict[str, Any]:
    team = slugify(group_name)
    return {
        "alert": prepared["alert"],
        "expr": prepared["expr"],
        "for": prepared["for"],
        "labels": {
            "severity": prepared["severity"],
            "team": team,
            "service": slugify(exporter_slug),
            "environment": label_rng.choice(ENVIRONMENTS),
            "cluster": label_rng.choice(REGIONS),
            "slo_tier": label_rng.choice(SLO_TIERS),
        },
        "annotations": {
            "summary": prepared["name"],
            "description": prepared["description"],
            "runbook_url": (
                f"https://runbooks.internal.example/{team}/{slugify(prepared['name'])}"
            ),
        },
    }


def _rule_id(group_name: str, exporter_slug: str, name: str) -> str:
    return slugify(f"{group_name}-{exporter_slug}-{name}")


def _collect(
    groups: list[Any], seed: int
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str], list[str]]:
    """Return kept rules, skip counts, kept counts per group, and every group name."""
    kept: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    group_counts: Counter[str] = Counter()
    group_names: list[str] = []
    for group in groups:
        if isinstance(group, dict):
            group_names.append(_as_str(group.get("name")))

    seen: set[tuple[str, str]] = set()
    used_ids: set[str] = set()

    for group_name, exporter_slug, raw in _iter_rules(groups):
        if not isinstance(raw, dict):
            skipped["malformed"] += 1
            continue

        prepared, reason = _prepare(raw)
        if prepared is None:
            skipped[reason or "malformed"] += 1
            continue

        key = (prepared["alert"], prepared["expr"])
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)

        base_id = _rule_id(group_name, exporter_slug, prepared["name"])
        rule_id = base_id
        suffix = 2
        while rule_id in used_ids:
            rule_id = f"{base_id}-{suffix}"
            suffix += 1
        used_ids.add(rule_id)

        group_counts[group_name] += 1
        kept.append(
            {
                "rule_id": rule_id,
                "group": group_name,
                "category": slugify(group_name),
                "rule_name": prepared["name"],
                "alert_rule": _build_rule(
                    prepared,
                    group_name,
                    exporter_slug,
                    random.Random(f"{seed}|{rule_id}"),
                ),
            }
        )

    # Preserve first-seen order while dropping duplicate/empty group names.
    unique_groups = list(dict.fromkeys(name for name in group_names if name))
    return kept, skipped, group_counts, unique_groups


def _records_for(
    rule: dict[str, Any],
    classes: tuple[str, ...],
    seed: int,
    reference: datetime,
) -> list[dict[str, Any]]:
    label_rule = rule["alert_rule"]
    labels = label_rule["labels"]
    records: list[dict[str, Any]] = []
    for classification in classes:
        rng = random.Random(f"{seed}|{classification}|{rule['rule_id']}")
        records.append(
            {
                "id": f"{classification}-{rule['rule_id']}",
                "input": {
                    "alert_rule": label_rule,
                    "stats_30d": _stats_for(rng, classification, reference),
                    "ack_notes": _ack_notes(
                        rng,
                        classification,
                        service=labels["service"],
                        environment=labels["environment"],
                    ),
                },
                "metadata": {
                    "scenario_id": f"{classification}-{rule['rule_id']}",
                    "category": rule["category"],
                    "expected_classification": classification,
                    "expected_action": EXPECTED_ACTIONS[classification],
                    "difficulty": DIFFICULTY[classification],
                    "source": SOURCE,
                    "group": rule["group"],
                    "rule_name": rule["rule_name"],
                },
            }
        )
    return records


def _cap(
    records: list[dict[str, Any]],
    classes: tuple[str, ...],
    max_per_class: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Order records per class by id; cap after a seeded shuffle when asked."""
    ordered: list[dict[str, Any]] = []
    for classification in classes:
        subset = [
            record
            for record in records
            if record["metadata"]["expected_classification"] == classification
        ]
        subset.sort(key=lambda record: record["id"])
        if max_per_class is not None:
            rng = random.Random(f"{seed}|{classification}")
            rng.shuffle(subset)
            subset = sorted(subset[:max_per_class], key=lambda record: record["id"])
        ordered.extend(subset)
    return ordered


def _counts(records: list[dict[str, Any]], classes: tuple[str, ...]) -> dict[str, int]:
    counter = Counter(record["metadata"]["expected_classification"] for record in records)
    return {name: counter.get(name, 0) for name in classes}


def _format_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{name}={value}" for name, value in counts.items())


def _parse_classes(value: str) -> tuple[str, ...] | None:
    classes = tuple(
        dict.fromkeys(part.strip().lower() for part in value.split(",") if part.strip())
    )
    invalid = [name for name in classes if name not in CLASSES]
    if not classes or invalid:
        return None
    return classes


def _parse_holdout(value: str) -> set[str]:
    return {part.strip().lower() for part in value.split(",") if part.strip()}


def _parse_reference(value: str) -> datetime | None:
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return datetime.combine(parsed, time(12, 0), tzinfo=UTC)


def _validate_records(records: list[dict[str, Any]], label: str) -> list[str]:
    issues: list[str] = []
    for record in records:
        record_id = record.get("id")
        record_input = record.get("input")
        if not isinstance(record_input, dict):
            issues.append(f"{label}/{record_id}: missing input object")
            continue
        if set(record_input) != REQUIRED_INPUT_KEYS:
            issues.append(f"{label}/{record_id}: unexpected input keys {sorted(record_input)}")
    return issues


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    classes = _parse_classes(args.classes)
    if classes is None:
        print(
            f"error: --classes must be a subset of {','.join(CLASSES)}",
            file=sys.stderr,
        )
        return 2
    if args.max_per_class is not None and args.max_per_class < 0:
        print("error: --max-per-class must be non-negative", file=sys.stderr)
        return 2
    reference = _parse_reference(args.reference_date)
    if reference is None:
        print(
            f"error: --reference-date must be YYYY-MM-DD, got {args.reference_date!r}",
            file=sys.stderr,
        )
        return 2

    groups = _load_groups(args.rules)
    if groups is None:
        return 2

    rules_read = sum(1 for _ in _iter_rules(groups))
    kept, skipped, group_counts, group_names = _collect(groups, args.seed)

    holdout = _parse_holdout(args.holdout_groups)
    train_rules = [rule for rule in kept if rule["group"].lower() not in holdout]
    holdout_rules = [rule for rule in kept if rule["group"].lower() in holdout]

    train: list[dict[str, Any]] = []
    for rule in train_rules:
        train.extend(_records_for(rule, classes, args.seed, reference))
    holdout_records: list[dict[str, Any]] = []
    for rule in holdout_rules:
        holdout_records.extend(_records_for(rule, classes, args.seed, reference))

    train = _cap(train, classes, args.max_per_class, args.seed)
    holdout_records = _cap(holdout_records, classes, args.max_per_class, args.seed)

    issues = [
        *_validate_records(train, "train"),
        *_validate_records(holdout_records, "holdout"),
    ]
    if issues:
        print(f"Ingested data failed validation ({len(issues)} issue(s)):", file=sys.stderr)
        for issue in issues[:20]:
            print(f"  - {issue}", file=sys.stderr)
        return 2

    print(f"rules file: {args.rules}")
    print(f"seed={args.seed} reference_date={args.reference_date} classes={','.join(classes)}")
    print(f"rules read : {rules_read:4d}")
    print(f"rules kept : {len(kept):4d}")
    for reason in SKIP_REASONS:
        print(f"  skipped {reason:<9}: {skipped.get(reason, 0)}")

    print("\ngroups (kept rules):")
    everything = list(dict.fromkeys([*group_names, *group_counts]))
    for group_name in sorted(everything):
        marker = " [hold-out]" if group_name.lower() in holdout else ""
        print(f"  {group_name:<32} {group_counts.get(group_name, 0):4d}{marker}")

    print(f"\nhold-out groups requested: {', '.join(sorted(holdout)) or '(none)'}")
    print(f"train records  : {len(train):4d} ({_format_counts(_counts(train, classes))})")
    if holdout:
        print(
            f"holdout records: {len(holdout_records):4d} "
            f"({_format_counts(_counts(holdout_records, classes))})"
        )
    else:
        print(
            f"holdout records: {len(holdout_records):4d} "
            f"({_format_counts(_counts(holdout_records, classes))}); "
            "--holdout-out not written"
        )

    if args.dry_run:
        print("\nDry run: no files written.")
        return 0

    write_jsonl(args.train_out, train)
    print(f"\nwrote {len(train)} records -> {args.train_out}")
    if holdout:
        write_jsonl(args.holdout_out, holdout_records)
        print(f"wrote {len(holdout_records)} records -> {args.holdout_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
