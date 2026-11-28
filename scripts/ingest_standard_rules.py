#!/usr/bin/env python3
"""Turn standard Prometheus rule files into scenario inputs.

Unlike :mod:`scripts.ingest_rules`, which reads the ``rules.yml`` collection of
github.com/samber/awesome-prometheus-alerts, this script reads ordinary rule
files as shipped by projects and clusters: a plain ``{groups: [...]}`` document
or a ``PrometheusRule`` custom resource (``{spec: {groups: [...]}}``), possibly
multi-document.  The rule keeps its **real** labels and annotations, which look
like what live clusters have; only the missing ones (``team``, ``service``,
``environment``, ``cluster``) are filled in.  Each kept rule is paired with
synthetic 30-day statistics and ack notes for every class, so output records use
the same format as ``data/train_inputs.jsonl``.

Rule files are read from local paths under ``--root``; nothing is downloaded.
``--avoid`` files (for example the awesome-prometheus-alerts hold-out) are never
duplicated here, which keeps a hold-out set leak-free.

Examples:
    python scripts/ingest_standard_rules.py --dry-run
    python scripts/ingest_standard_rules.py \\
        --avoid data/real_rules_holdout_inputs.jsonl \\
        --avoid data/real_rules_train_inputs.jsonl
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from alert_tuner.grader import SEVERITIES  # noqa: E402
from alert_tuner.io import iter_jsonl, slugify, write_jsonl  # noqa: E402
from alert_tuner.paths import DATA_DIR  # noqa: E402
from alert_tuner.promql import DURATION_PATTERN, check_promql  # noqa: E402
from alert_tuner.scenarios import (  # noqa: E402
    CLASSES,
    DIFFICULTY,
    ENVIRONMENTS,
    EXPECTED_ACTIONS,
    REGIONS,
    _ack_notes,
    _stats_for,
)
from scripts.ingest_rules import (  # noqa: E402
    _as_str,
    _cap,
    _counts,
    _format_counts,
    _parse_classes,
    _parse_reference,
    _validate_records,
)

DEFAULT_HOLDOUT_OUT = DATA_DIR / "std_rules_holdout_inputs.jsonl"
DEFAULT_REFERENCE_DATE = "2026-11-26"
DEFAULT_ROOT = Path("data/external/standard-rules")
DEFAULT_TRAIN_OUT = DATA_DIR / "std_rules_train_inputs.jsonl"
DEFAULT_HOLDOUT_SOURCES = "thanos"
DEFAULT_LICENSE = "Apache-2.0"
SOURCE_PREFIX = "std-rules"
SUFFIXES = (".yml", ".yaml")
SKIP_REASONS = ("malformed", "promql", "duration", "severity", "overlap", "duplicate")
# Labels copied from the rule as-is; anything else (only if absent) is filled in.
EXTRA_LABELS = ("team", "service", "environment", "cluster")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest standard Prometheus rule files into scenario inputs."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Directory holding <source>/*.y*ml rule files (default: {DEFAULT_ROOT}).",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=DEFAULT_TRAIN_OUT,
        help=f"Output JSONL for non hold-out sources (default: {DEFAULT_TRAIN_OUT}).",
    )
    parser.add_argument(
        "--holdout-out",
        type=Path,
        default=DEFAULT_HOLDOUT_OUT,
        help=f"Output JSONL for hold-out sources (default: {DEFAULT_HOLDOUT_OUT}).",
    )
    parser.add_argument(
        "--holdout-sources",
        default=DEFAULT_HOLDOUT_SOURCES,
        help=(
            "Comma-separated source names held out of training "
            f"(default: {DEFAULT_HOLDOUT_SOURCES})."
        ),
    )
    parser.add_argument(
        "--avoid",
        type=Path,
        action="append",
        default=None,
        help="JSONL of scenario inputs whose rules must not be duplicated (repeatable).",
    )
    parser.add_argument(
        "--classes",
        default=",".join(CLASSES),
        help=f"Comma-separated classes to emit (default: {','.join(CLASSES)}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=4321,
        help="RNG seed; the same seed produces the same records (default: 4321).",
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


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _normalise_expr(expr: str) -> str:
    """Collapse whitespace so the same expression always yields the same key."""
    return " ".join(expr.split())


def _string_map(value: Any) -> dict[str, str]:
    """Keep only string keys with string values from a mapping."""
    if not isinstance(value, dict):
        return {}
    return {
        key: item
        for key, item in value.items()
        if isinstance(key, str) and isinstance(item, str)
    }


def _rule_files(root: Path, source: str) -> list[Path]:
    if not root.is_dir():
        return []
    source_dir = root / source
    if not source_dir.is_dir():
        return []
    return sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUFFIXES
    )


def _discover_sources(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith((".", "_"))
    )


def _iter_documents(path: Path, stats: Counter[str]) -> Iterator[dict[str, Any]]:
    """Yield the mapping documents of one file, warning and counting parse failures."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        _warn(f"cannot read {path}: {exc}")
        stats["unreadable"] += 1
        return
    try:
        documents = list(yaml.safe_load_all(text))
    except yaml.YAMLError as exc:
        _warn(f"cannot parse {path}, skipping file: {exc}")
        stats["unparsable"] += 1
        return
    parsed = 0
    for document in documents:
        if document is None:
            continue
        if not isinstance(document, dict):
            _warn(f"{path}: document is not a mapping, skipped")
            stats["malformed_documents"] += 1
            continue
        parsed += 1
        yield document
    if parsed == 0:
        _warn(f"{path}: no usable documents, skipped")
        stats["unparsable"] += 1


def _groups_of(document: dict[str, Any]) -> list[Any] | None:
    """Return the `groups` list of a rule file or a PrometheusRule, if any."""
    groups = document.get("groups")
    if isinstance(groups, list):
        return groups
    spec = document.get("spec")
    if isinstance(spec, dict) and isinstance(spec.get("groups"), list):
        return spec["groups"]
    return None


def _iter_rules(root: Path, source: str, stats: Counter[str]) -> Iterator[tuple[str, Any]]:
    """Yield (group name, raw rule) for every alerting rule of a source."""
    for path in _rule_files(root, source):
        stats["files"] += 1
        for document in _iter_documents(path, stats):
            groups = _groups_of(document)
            if groups is None:
                _warn(f"{path}: document has no 'groups' list, skipped")
                stats["malformed_documents"] += 1
                continue
            for group in groups:
                if not isinstance(group, dict):
                    stats["malformed_documents"] += 1
                    continue
                group_name = _as_str(group.get("name"))
                for rule in _list(group.get("rules")):
                    if not isinstance(rule, dict):
                        continue
                    if "alert" not in rule:
                        if "record" in rule:
                            stats["recording_rules"] += 1
                        else:
                            stats["malformed"] += 1
                        continue
                    stats["rules"] += 1
                    yield group_name, rule


def _prepare(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Validate a raw alerting rule; return its alert/expr/for/labels or a skip reason."""
    alert = raw.get("alert")
    if not isinstance(alert, str) or not alert.strip():
        return None, "malformed"
    alert = alert.strip()

    expr = str(raw.get("expr") or "").strip()
    if not expr or check_promql(expr):
        return None, "promql"

    duration = raw.get("for")
    duration = "0m" if duration is None or duration == "" else duration
    if not isinstance(duration, str) or not DURATION_PATTERN.fullmatch(duration.strip()):
        return None, "duration"
    duration = duration.strip()

    labels = _string_map(raw.get("labels"))
    severity = labels.get("severity", "").strip()
    if severity not in SEVERITIES:
        return None, "severity"

    return {
        "alert": alert,
        "expr": expr,
        "for": duration,
        "labels": labels,
        "severity": severity,
        "annotations": _string_map(raw.get("annotations")),
    }, None


def _rule_id(source: str, group_name: str, alert: str) -> str:
    return slugify(f"{source}-{group_name}-{alert}")


def _build_rule(
    prepared: dict[str, Any],
    source: str,
    group_name: str,
    label_rng: random.Random,
) -> dict[str, Any]:
    """Copy the rule's real labels/annotations and fill in only what is missing."""
    labels = dict(prepared["labels"])
    labels["severity"] = prepared["severity"]
    defaults = {
        "team": source,
        "service": slugify(group_name),
        "environment": label_rng.choice(ENVIRONMENTS),
        "cluster": label_rng.choice(REGIONS),
    }
    for key in EXTRA_LABELS:
        if key not in labels:
            labels[key] = defaults[key]

    annotations = dict(prepared["annotations"]) or {"summary": prepared["alert"]}
    return {
        "alert": prepared["alert"],
        "expr": prepared["expr"],
        "for": prepared["for"],
        "labels": labels,
        "annotations": annotations,
    }


def _avoid_rule(record: dict[str, Any]) -> tuple[str, str] | None:
    """Extract (alert name, normalised expr) from a scenario-input record."""
    record_input = record.get("input")
    if not isinstance(record_input, dict):
        return None
    alert_rule = record_input.get("alert_rule")
    if not isinstance(alert_rule, dict):
        return None
    alert = _as_str(alert_rule.get("alert"))
    expr = _normalise_expr(_as_str(alert_rule.get("expr")))
    return alert, expr


def _load_avoid(paths: list[Path]) -> tuple[set[str], set[str]]:
    """Return the set of normalised exprs and the set of alert names to avoid."""
    exprs: set[str] = set()
    names: set[str] = set()
    for path in paths:
        if not path.is_file():
            _warn(f"--avoid file not found, ignored: {path}")
            continue
        found = 0
        for record in iter_jsonl(path):
            rule = _avoid_rule(record)
            if rule is None:
                continue
            alert, expr = rule
            if alert:
                names.add(alert)
            if expr:
                exprs.add(expr)
            found += 1
        print(f"avoid file : {path} ({found} records)")
    return exprs, names


def _collect(
    root: Path,
    sources: list[str],
    seed: int,
    avoid_exprs: set[str],
    avoid_names: set[str],
    stats: Counter[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Return the kept rules (with their source) and skip counts per reason and source."""
    kept: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    used_ids: set[str] = set()

    for source in sources:
        for group_name, raw in _iter_rules(root, source, stats):
            prepared, reason = _prepare(raw)
            if prepared is None:
                skipped[f"{source}:{reason or 'malformed'}"] += 1
                continue

            key = (prepared["alert"], _normalise_expr(prepared["expr"]))
            if key[1] in avoid_exprs or key[0] in avoid_names:
                skipped[f"{source}:overlap"] += 1
                continue
            if key in seen:
                skipped[f"{source}:duplicate"] += 1
                continue
            seen.add(key)

            base_id = _rule_id(source, group_name, prepared["alert"])
            rule_id = base_id
            suffix = 2
            while rule_id in used_ids:
                rule_id = f"{base_id}-{suffix}"
                suffix += 1
            used_ids.add(rule_id)

            kept.append(
                {
                    "rule_id": rule_id,
                    "source": source,
                    "group": group_name,
                    "category": slugify(group_name),
                    "rule_name": prepared["alert"],
                    "alert_rule": _build_rule(
                        prepared,
                        source,
                        group_name,
                        random.Random(f"{seed}|{rule_id}"),
                    ),
                }
            )
    return kept, skipped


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
                    "source": f"{SOURCE_PREFIX}:{rule['source']}",
                    "group": rule["group"],
                    "rule_name": rule["rule_name"],
                    "license": DEFAULT_LICENSE,
                },
            }
        )
    return records


def _skip_total(skipped: Counter[str], reason: str) -> int:
    """Sum one skip reason across every source."""
    suffix = f":{reason}"
    return sum(count for key, count in skipped.items() if key.endswith(suffix))


def _parse_list(value: str) -> list[str]:
    return list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))


def _print_summary(
    *,
    args: argparse.Namespace,
    classes: tuple[str, ...],
    sources: list[str],
    holdout: set[str],
    stats: Counter[str],
    skipped: Counter[str],
    kept: list[dict[str, Any]],
    train: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
) -> None:
    print(f"root       : {args.root}")
    print(f"seed={args.seed} reference_date={args.reference_date} classes={','.join(classes)}")
    print(f"files read : {stats['files']:4d}")
    print(f"rules read : {stats['rules']:4d}")
    print(f"recording  : {stats['recording_rules']:4d} (skipped)")
    print(f"rules kept : {len(kept):4d}")
    for reason in SKIP_REASONS:
        print(f"  skipped {reason:<9}: {_skip_total(skipped, reason)}")
    if stats["unparsable"] or stats["unreadable"]:
        print(f"  unreadable files: {stats['unreadable']}")
        print(f"  unparsable files: {stats['unparsable']}")

    print("\nsources:")
    for source in sources:
        kept_count = sum(1 for rule in kept if rule["source"] == source)
        details = ", ".join(
            f"{reason}={skipped[f'{source}:{reason}']}"
            for reason in SKIP_REASONS
            if skipped.get(f"{source}:{reason}")
        )
        marker = " [hold-out]" if source.lower() in holdout else ""
        suffix = f" ({details})" if details else ""
        print(f"  {source:<20} kept={kept_count:4d}{suffix}{marker}")

    print(f"\nhold-out sources: {', '.join(sorted(holdout)) or '(none)'}")
    print(f"train records  : {len(train):4d} ({_format_counts(_counts(train, classes))})")
    print(
        f"holdout records: {len(holdout_records):4d} "
        f"({_format_counts(_counts(holdout_records, classes))})"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    classes = _parse_classes(args.classes)
    if classes is None:
        print(
            f"error: --classes must be a subset of {','.join(CLASSES)}",
            file=sys.stderr,
        )
        return 2
    reference = _parse_reference(args.reference_date)
    if reference is None:
        print(
            f"error: --reference-date must be YYYY-MM-DD, got {args.reference_date!r}",
            file=sys.stderr,
        )
        return 2

    if not args.root.is_dir():
        print(f"error: rules directory not found: {args.root}", file=sys.stderr)
        return 2
    sources = _discover_sources(args.root)
    if not sources:
        print(f"error: no <source>/*.y*ml directories under {args.root}", file=sys.stderr)
        return 2

    holdout = {name.lower() for name in _parse_list(args.holdout_sources)}
    unknown = sorted(name for name in holdout if name not in {s.lower() for s in sources})
    if unknown:
        _warn(f"--holdout-sources names no directory under {args.root}: {', '.join(unknown)}")
    avoid_exprs, avoid_names = _load_avoid(list(args.avoid or []))

    stats: Counter[str] = Counter()
    kept, skipped = _collect(args.root, sources, args.seed, avoid_exprs, avoid_names, stats)

    train_rules = [rule for rule in kept if rule["source"].lower() not in holdout]
    holdout_rules = [rule for rule in kept if rule["source"].lower() in holdout]

    train: list[dict[str, Any]] = []
    for rule in train_rules:
        train.extend(_records_for(rule, classes, args.seed, reference))
    holdout_records: list[dict[str, Any]] = []
    for rule in holdout_rules:
        holdout_records.extend(_records_for(rule, classes, args.seed, reference))

    train = _cap(train, classes, None, args.seed)
    holdout_records = _cap(holdout_records, classes, None, args.seed)

    issues = [
        *_validate_records(train, "train"),
        *_validate_records(holdout_records, "holdout"),
    ]
    if issues:
        print(f"Ingested data failed validation ({len(issues)} issue(s)):", file=sys.stderr)
        for issue in issues[:20]:
            print(f"  - {issue}", file=sys.stderr)
        return 2

    _print_summary(
        args=args,
        classes=classes,
        sources=sources,
        holdout=holdout,
        stats=stats,
        skipped=skipped,
        kept=kept,
        train=train,
        holdout_records=holdout_records,
    )
    if not holdout:
        print("(--holdout-out not written: no hold-out source requested)")

    if args.dry_run:
        print("\nDry run: no files written.")
        return 0

    write_jsonl(args.train_out, train)
    print(f"\nwrote {len(train)} records -> {args.train_out}")
    write_holdout = bool(holdout) and bool(holdout_records)
    if write_holdout:
        write_jsonl(args.holdout_out, holdout_records)
        print(f"wrote {len(holdout_records)} records -> {args.holdout_out}")
    elif holdout:
        print(f"(--holdout-out not written: no rule kept for {', '.join(sorted(holdout))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
