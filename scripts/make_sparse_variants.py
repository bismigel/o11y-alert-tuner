#!/usr/bin/env python3
"""Turn class-labelled training inputs into "young cluster" sparse variants.

Real clusters we want to tune are young: a few days of history, no paging or
false-positive bookkeeping and no ack notes.  Live inputs therefore look like
``window_days: 1.83, paged_incidents: null, true_positive_incidents: null,
false_positive_rate: null, silences: 0, ack_notes: []`` while our training data
only ever has 30-day windows and complete bookkeeping, so the model is unstable
on them.

This script rewrites the ``stats_30d`` block of existing records to such sparse
shapes **without changing the class label**: ``metadata.expected_classification``
and ``metadata.expected_action`` are copied unchanged and the ``alert_rule`` is
untouched.  Only the statistics are transformed; the output keeps the existing
"distill input" record shape so it can be merged into any training input file.

Examples:
    python scripts/make_sparse_variants.py \\
        --input data/train_inputs.jsonl \\
        --input data/real_rules_train_inputs.jsonl \\
        --out data/sparse_inputs.jsonl --per-class 250 --seed 7 \\
        --exclude-group Databases
    python scripts/make_sparse_variants.py --input data/train_inputs.jsonl \\
        --out /tmp/sparse.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.io import read_jsonl, write_jsonl  # noqa: E402
from alert_tuner.scenarios import CLASSES  # noqa: E402

REQUIRED_INPUT_KEYS = {"alert_rule", "stats_30d", "ack_notes"}

# Window ranges (days) a young cluster can plausibly report per class.
WINDOW_RANGES: dict[str, tuple[float, float]] = {
    "flapping": (1.0, 14.0),
    "noisy": (1.0, 14.0),
    "healthy": (1.0, 14.0),
    # A dead alert is only knowable on a longer window.
    "dead": (7.0, 14.0),
}

FIRES_FILLERS: dict[str, int] = {"flapping": 8, "noisy": 12}
FLAPS_FILLERS: dict[str, int] = {"flapping": 3}
# Healthy: a quiet new alert; drawn uniformly from this multiset.
HEALTHY_FIRES_CHOICES = (0, 0, 0, 1, 1, 2, 3)
HEALTHY_MAX_DISTINCT_SERIES = 300
DEFAULT_OLD_WINDOW_DAYS = 30

PAGING_NULL_PROB = 0.85
SILENCES_ZERO_PROB = 0.8
SILENCES_MAX = 2
ACK_NOTES_EMPTY_PROB = 0.85
RESOLVED_GAP_PROB = 0.3

ID_SUFFIX = "-sparse"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite existing class-labelled inputs as young-cluster sparse variants "
            "(window_days 1-14, mostly null paging fields, mostly empty ack notes)."
        )
    )
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        required=True,
        dest="inputs",
        help="Input JSONL of distill-shaped records (repeatable).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSONL path for the sparse variants (required unless --dry-run).",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=250,
        help="Maximum records kept per class (default: 250).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed; the same seed and inputs give the same output (default: 42).",
    )
    parser.add_argument(
        "--reference-date",
        default=None,
        help="Reference date for last_fired in YYYY-MM-DD form (default: today, UTC).",
    )
    parser.add_argument(
        "--exclude-group",
        action="append",
        default=[],
        dest="exclude_groups",
        help=(
            "Drop records whose metadata.group equals this group (repeatable, "
            "case-insensitive). Use Databases for the hold-out."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate the variants, print the count table, write nothing.",
    )
    args = parser.parse_args(argv)

    if args.per_class < 0:
        parser.error("--per-class must be >= 0")
    for path in args.inputs:
        if not path.is_file():
            parser.error(f"--input {path} is not a file")
    if args.out is None and not args.dry_run:
        parser.error("--out is required unless --dry-run is set")
    return args


def _parse_reference(value: str | None) -> datetime:
    """Reference timestamp: midnight UTC of the given day, or of today."""
    if value is None:
        reference_day = datetime.now(UTC).date()
    else:
        try:
            reference_day = date.fromisoformat(value)
        except ValueError:
            try:
                reference_day = datetime.fromisoformat(value).date()
            except ValueError as exc:
                raise ValueError(
                    f"--reference-date {value!r} is not YYYY-MM-DD"
                ) from exc
    return datetime.combine(reference_day, time.min, tzinfo=UTC)


def _iso(timestamp: datetime) -> str:
    return timestamp.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _round_count(value: float) -> int:
    return max(0, round(value))


def _old_window_days(stats: dict[str, Any]) -> float:
    old = stats.get("window_days")
    if isinstance(old, bool) or not isinstance(old, (int, float)) or old <= 0:
        return float(DEFAULT_OLD_WINDOW_DAYS)
    return float(old)


def _old_count(stats: dict[str, Any], key: str) -> int:
    value = stats.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _draw_window(record_rng: random.Random, classification: str) -> float:
    low, high = WINDOW_RANGES[classification]
    return round(record_rng.uniform(low, high), 2)


def _draw_fires(record_rng: random.Random, old_fires: int, scale: float, cls: str) -> int:
    if cls == "dead":
        return 0
    if cls == "healthy":
        return record_rng.choice(HEALTHY_FIRES_CHOICES)
    fires = _round_count(old_fires * scale)
    return max(fires, FIRES_FILLERS.get(cls, 0))


def _draw_flaps(
    record_rng: random.Random, old_flaps: int, scale: float, cls: str, fires: int
) -> int:
    if cls in {"dead", "healthy"}:
        return 0
    flaps = _round_count(old_flaps * scale)
    if cls == "flapping":
        flaps = max(flaps, FLAPS_FILLERS["flapping"])
    elif cls == "noisy":
        flaps = min(flaps, 1)
    return max(0, min(flaps, fires))


def _draw_paging(old_stats: dict[str, Any], fires: int, scale: float) -> tuple[Any, Any, Any]:
    """Paging fields consistent with the scaled fires (used by the 15% branch)."""
    paged = min(fires, _round_count(_old_count(old_stats, "paged_incidents") * scale))
    true_positives = min(
        paged, _round_count(_old_count(old_stats, "true_positive_incidents") * scale)
    )
    false_positive_rate = round(1.0 - true_positives / paged, 2) if paged else None
    return paged, true_positives, false_positive_rate


def _draw_last_fired(
    record_rng: random.Random, reference: datetime, fires: int, window_days: float
) -> str | None:
    if fires == 0:
        return None
    max_minutes = max(5, int(window_days * 24 * 60))
    # The reference is the start of the reference day, so anchor at 12:00Z.
    anchor = reference + timedelta(hours=12)
    minutes_ago = record_rng.randint(5, max_minutes)
    return _iso(anchor - timedelta(minutes=minutes_ago))


def _draw_silences(record_rng: random.Random, old_stats: dict[str, Any]) -> int:
    if record_rng.random() < SILENCES_ZERO_PROB:
        return 0
    return min(_old_count(old_stats, "silences"), SILENCES_MAX)


def _make_sparse(record: dict[str, Any], *, seed: int, reference: datetime) -> dict[str, Any]:
    """Rewrite one input record's statistics; the rule and labels stay untouched."""
    record_id = record["id"]
    metadata = record["metadata"]
    cls = metadata["expected_classification"]
    if cls not in WINDOW_RANGES:
        raise ValueError(f"{record_id}: unknown expected_classification {cls!r}")

    record_rng = random.Random(f"{seed}|{record_id}")
    old_input = record["input"]
    old_stats = old_input["stats_30d"]

    window_days = _draw_window(record_rng, cls)
    scale = window_days / _old_window_days(old_stats)
    fires = _draw_fires(record_rng, _old_count(old_stats, "fires"), scale, cls)
    flaps = _draw_flaps(record_rng, _old_count(old_stats, "flaps"), scale, cls, fires)
    resolved = max(0, fires - (1 if fires and record_rng.random() < RESOLVED_GAP_PROB else 0))

    mean_duration = old_stats.get("mean_fire_duration_minutes")
    if cls == "healthy" and fires == 0:
        mean_duration = 0.0

    distinct_series = old_stats.get("distinct_series")
    if cls == "healthy" and isinstance(distinct_series, (int, float)):
        distinct_series = min(distinct_series, HEALTHY_MAX_DISTINCT_SERIES)

    last_fired = _draw_last_fired(record_rng, reference, fires, window_days)
    # One draw per record: the three paging fields are null together.
    if record_rng.random() < PAGING_NULL_PROB:
        paged, true_positives, false_positive_rate = None, None, None
    else:
        paged, true_positives, false_positive_rate = _draw_paging(old_stats, fires, scale)

    ack_notes = old_input.get("ack_notes") or []
    if record_rng.random() < ACK_NOTES_EMPTY_PROB:
        ack_notes = []
    else:
        ack_notes = list(ack_notes)

    sparse_stats = {
        "window_days": window_days,
        "fires": fires,
        "resolved": resolved,
        "flaps": flaps,
        "paged_incidents": paged,
        "true_positive_incidents": true_positives,
        "false_positive_rate": false_positive_rate,
        "mean_fire_duration_minutes": mean_duration,
        "silences": _draw_silences(record_rng, old_stats),
        "distinct_series": distinct_series,
        "last_fired": last_fired,
    }

    sparse_metadata = copy.deepcopy(metadata)
    old_source = sparse_metadata.get("source")
    sparse_metadata["source"] = f"{old_source}+sparse" if old_source else "sparse"
    sparse_metadata["scenario_id"] = record_id
    sparse_metadata["sparse"] = True

    return {
        "id": f"{record_id}{ID_SUFFIX}",
        "input": {
            "alert_rule": copy.deepcopy(old_input["alert_rule"]),
            "stats_30d": sparse_stats,
            "ack_notes": ack_notes,
        },
        "metadata": sparse_metadata,
    }


def _check_record(record: dict[str, Any]) -> list[str]:
    """Return validation problems for one output record (empty when clean)."""
    record_id = record.get("id")
    problems: list[str] = []

    record_input = record.get("input")
    stats = record_input.get("stats_30d") if isinstance(record_input, dict) else None
    metadata = record.get("metadata")
    if not isinstance(record_input, dict) or not isinstance(stats, dict):
        return [f"{record_id}: missing input/stats_30d object"]
    if not isinstance(metadata, dict):
        return [f"{record_id}: missing metadata object"]

    if set(record_input) != REQUIRED_INPUT_KEYS:
        problems.append(f"{record_id}: unexpected input keys {sorted(record_input)}")

    fires = stats.get("fires")
    flaps = stats.get("flaps")
    window_days = stats.get("window_days")
    last_fired = stats.get("last_fired")

    fires_ok = isinstance(fires, int) and not isinstance(fires, bool) and fires >= 0
    flaps_ok = isinstance(flaps, int) and not isinstance(flaps, bool) and flaps >= 0
    if not fires_ok:
        problems.append(f"{record_id}: fires must be an int >= 0, got {fires!r}")
    if not flaps_ok:
        problems.append(f"{record_id}: flaps must be an int >= 0, got {flaps!r}")
    if fires_ok and flaps_ok and flaps > fires:
        problems.append(f"{record_id}: flaps {flaps} > fires {fires}")
    if (
        isinstance(window_days, bool)
        or not isinstance(window_days, (int, float))
        or not 1.0 <= float(window_days) <= 14.0
    ):
        problems.append(
            f"{record_id}: window_days must be a number in [1.0, 14.0], got {window_days!r}"
        )
    if fires_ok and (last_fired is None) != (fires == 0):
        problems.append(f"{record_id}: last_fired must be null iff fires == 0")
    return problems


def _class_of(record: dict[str, Any]) -> str | None:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        return None
    cls = metadata.get("expected_classification")
    return cls if isinstance(cls, str) else None


def select_records(
    records: list[dict[str, Any]],
    *,
    per_class: int,
    seed: int,
    exclude_groups: list[str] | set[str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int], Counter[str]]:
    """Group records by class and keep up to ``per_class`` of each, seeded-shuffled.

    Returns the selected records per class (in class order, then output order),
    how many records were available per class after group exclusion, and a
    counter of the excluded groups seen.  A record is used at most once.
    """
    excluded = {group.casefold() for group in exclude_groups}
    pooled: dict[str, list[dict[str, Any]]] = {cls: [] for cls in CLASSES}
    seen: set[str] = set()
    excluded_counts: Counter[str] = Counter()

    for record in records:
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id:
            continue
        cls = _class_of(record)
        metadata = record.get("metadata")
        group = metadata.get("group") if isinstance(metadata, dict) else None
        if isinstance(group, str) and group.casefold() in excluded:
            excluded_counts[group] += 1
            continue
        if cls not in pooled or record_id in seen:
            continue
        seen.add(record_id)
        pooled[cls].append(record)

    available = {cls: len(pooled[cls]) for cls in CLASSES}
    selected: dict[str, list[dict[str, Any]]] = {}
    for cls in CLASSES:
        shuffled = list(pooled[cls])
        random.Random(f"{seed}|select|{cls}").shuffle(shuffled)
        selected[cls] = shuffled[:per_class]
    return selected, available, excluded_counts


def format_counts_table(
    available: dict[str, int],
    selected: dict[str, int],
    per_class: int,
) -> list[str]:
    lines = [
        f"{'class':<10}{'available':>10}{'selected':>10}{'short':>8}",
        "-" * 38,
    ]
    for cls in CLASSES:
        have = available.get(cls, 0)
        took = selected.get(cls, 0)
        short = "yes" if have < per_class else ""
        lines.append(f"{cls:<10}{have:>10}{took:>10}{short:>8}")
    lines.append("-" * 38)
    lines.append(
        f"{'total':<10}{sum(available.values()):>10}{sum(selected.values()):>10}"
    )
    return lines


def _report_shortages(available: dict[str, int], per_class: int) -> list[str]:
    messages = []
    for cls in CLASSES:
        have = available.get(cls, 0)
        if have < per_class:
            messages.append(
                f"  warning: {cls}: only {have} record(s) available for --per-class {per_class}"
            )
    return messages


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        reference = _parse_reference(args.reference_date)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    records: list[dict[str, Any]] = []
    for path in args.inputs:
        try:
            records.extend(read_jsonl(path))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    selected, available_all, excluded_counts = select_records(
        records,
        per_class=args.per_class,
        seed=args.seed,
        exclude_groups=args.exclude_groups,
    )
    available = {cls: len(selected[cls]) for cls in CLASSES}

    outputs: list[dict[str, Any]] = []
    issues: list[str] = []
    for cls in CLASSES:
        for record in selected[cls]:
            try:
                sparse = _make_sparse(record, seed=args.seed, reference=reference)
            except (KeyError, ValueError) as exc:
                issues.append(f"{record.get('id')}: cannot transform: {exc}")
                continue
            for problem in _check_record(sparse):
                issues.append(problem)
            if sparse["metadata"].get("expected_classification") != cls:
                issues.append(f"{sparse['id']}: class label changed")
            outputs.append(sparse)

    if issues:
        print(f"Sparse variants failed validation ({len(issues)} issue(s)):", file=sys.stderr)
        for issue in issues[:20]:
            print(f"  - {issue}", file=sys.stderr)
        return 2

    print(
        f"seed={args.seed} reference_date={reference.date().isoformat()} "
        f"per_class={args.per_class}"
    )
    if args.exclude_groups:
        print(f"excluded groups: {', '.join(args.exclude_groups)}")
        for group, count in sorted(excluded_counts.items()):
            print(f"  dropped {count} record(s) from group {group!r}")

    print()
    print("\n".join(format_counts_table(available_all, available, args.per_class)))
    for message in _report_shortages(available_all, args.per_class):
        print(message, file=sys.stderr)

    if args.dry_run:
        print(f"\nDry run: {len(outputs)} record(s) built and validated, nothing written.")
        return 0

    if args.out is None:
        print("error: --out is required unless --dry-run is set", file=sys.stderr)
        return 2
    write_jsonl(args.out, outputs)
    print(f"\nwrote {len(outputs)} sparse variants -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
