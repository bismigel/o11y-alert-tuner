#!/usr/bin/env python3
"""Build the T13 "hard" evaluation set with deterministic, regime-based labels.

The synthetic eval set (``data/eval_inputs.jsonl``) is saturated: statistics come
from per-class ranges that the model has memorised, so class accuracy is 100%
and healthy rows only ever fire for 6-30 minutes with a handful of series.  Real
alerts have long durations, very few fires, many series and young windows.

This script builds an evaluation set whose labels follow explicit per-day firing
**rate regimes** on realistic statistics, using rules the model was never trained
on: hold-out rule files and the user's own live rules.  The ``alert_rule`` block
is copied verbatim; only ``stats_30d`` and ``ack_notes`` are generated.

Regimes (each produces ``--per-regime`` records; rules are drawn round-robin
from the deduplicated pool, so a rule appears at most once per regime):

===============  ========  ======  =======  =============  ==============  ======  ======
regime           class     window  rate/d   flaps          mean dur (min)  series  notes
===============  ========  ======  =======  =============  ==============  ======  ======
healthy_long     healthy   2-14    0.2-1.2  0 (80%) else 1 30-480          1-300   fires >= 1
healthy_quiet    healthy   1.5-14  n/a      0              5-60 (0.0 @ 0)  1-60    fires 0-2*
healthy_busy_ok  healthy   7-30    0.3-0.9  0-1            8-45            20-300  the trap
flapping_clear   flapping  2-14    6-30     35-80% of f    0.5-6           1-30    flaps >= 3
noisy_clear      noisy     2-14    10-60    0-6% of f      3-30            5-80
dead_clear       dead      14-30   0        0              0.0             0       last null
===============  ========  ======  =======  =============  ==============  ======  ======

(*) healthy_quiet always matches >= 1 series; dead matches 0 series (watching nothing).

``fires = round(rate_per_day * window_days)`` (rounded up to 1 for
``healthy_long``); ``resolved`` is ``fires`` or ``fires - 1``.  Shared across
every regime: ``silences`` is 0 with probability
0.85 and 1-2 otherwise; ``paged_incidents`` / ``true_positive_incidents`` /
``false_positive_rate`` are null with probability 0.8 (else consistent small
numbers); ``ack_notes`` are empty with probability 0.85, otherwise one generic
neutral note that never mentions the class; ``last_fired`` is null iff
``fires == 0`` and otherwise an ISO ``Z`` timestamp inside the window before the
reference date.  With the defaults (``--per-regime 40``) the set has 240 records:
120 healthy and 40 each of flapping, noisy and dead.

Examples:
    python scripts/make_hard_eval.py \\
        --rules data/real_rules_holdout_inputs.jsonl \\
        --rules data/std_rules_holdout_inputs.jsonl \\
        --rules data/live_inputs.jsonl \\
        --per-regime 40 --seed 99 --out data/hard_eval.jsonl
    python scripts/make_hard_eval.py --rules data/live_inputs.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.io import read_jsonl, slugify, write_jsonl  # noqa: E402
from alert_tuner.live import STATS_KEYS  # noqa: E402
from alert_tuner.scenarios import CLASSES, DIFFICULTY, EXPECTED_ACTIONS  # noqa: E402

REQUIRED_INPUT_KEYS = {"alert_rule", "stats_30d", "ack_notes"}
SOURCE = "hard-eval"
DEFAULT_REFERENCE_DATE = "2026-11-27"
DEFAULT_PER_REGIME = 40
DEFAULT_SEED = 99
MIN_WINDOW_DAYS = 1.5
MAX_WINDOW_DAYS = 30.0
SAMPLES_PER_REGIME = 2

# Shared shape of the generated statistics (drawn before the regime-specific
# fields so that short rule pools reproduce the intended proportions).
SILENCES_ZERO_PROB = 0.85
SILENCES_MAX = 2
PAGING_NULL_PROB = 0.8
ACK_NOTES_EMPTY_PROB = 0.85
RESOLVED_GAP_PROB = 0.5
# Neutral notes: they describe on-call behaviour, never a class.
GENERIC_ACK_NOTES = (
    "Acked by the on-call engineer; no follow-up recorded.",
    "Reviewed during the weekly alert hygiene pass.",
    "Acknowledged in the roster handover.",
    "Seen in the team channel; nothing added.",
)

# regime -> (class, window_days range, rate_per_day range, flap/fires ratio range)
REGIMES: dict[str, tuple[str, tuple[float, float], tuple[float, float], tuple[float, float]]] = {
    "healthy_long": ("healthy", (2.0, 14.0), (0.2, 1.2), (0.0, 0.0)),
    "healthy_quiet": ("healthy", (1.5, 14.0), (0.0, 2.0), (0.0, 0.0)),
    "healthy_busy_ok": ("healthy", (7.0, 30.0), (0.3, 0.9), (0.0, 0.0)),
    "flapping_clear": ("flapping", (2.0, 14.0), (6.0, 30.0), (0.35, 0.8)),
    "noisy_clear": ("noisy", (2.0, 14.0), (10.0, 60.0), (0.0, 0.06)),
    "dead_clear": ("dead", (14.0, 30.0), (0.0, 0.0), (0.0, 0.0)),
}
REGIME_ORDER: tuple[str, ...] = tuple(REGIMES)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a hard evaluation set whose labels follow explicit per-day-rate "
            "regimes on realistic statistics, using unseen (hold-out/live) rules."
        )
    )
    parser.add_argument(
        "--rules",
        action="append",
        type=Path,
        required=True,
        dest="rule_files",
        help="JSONL of rule-only inputs (repeatable); only input.alert_rule is used.",
    )
    parser.add_argument(
        "--per-regime",
        type=int,
        default=DEFAULT_PER_REGIME,
        help=f"Records per regime (default: {DEFAULT_PER_REGIME}).",
    )
    parser.add_argument(
        "--regime-counts",
        default="",
        help=(
            "Per-regime overrides, e.g. noisy_clear=800,healthy_long=600 (other regimes use "
            "--per-regime). Used to oversample the regimes a model fails on."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"RNG seed; the same seed and rules give the same output (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSONL path (required unless --dry-run).",
    )
    parser.add_argument(
        "--reference-date",
        default=DEFAULT_REFERENCE_DATE,
        help=(
            f"Reference date for last_fired in YYYY-MM-DD form (default: {DEFAULT_REFERENCE_DATE})."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate, print counts and two samples per regime, write nothing.",
    )
    args = parser.parse_args(argv)

    if args.per_regime < 0:
        parser.error("--per-regime must be >= 0")
    for path in args.rule_files:
        if not path.is_file():
            parser.error(f"--rules {path} is not a file")
    if args.out is None and not args.dry_run:
        parser.error("--out is required unless --dry-run is set")
    return args


def _parse_reference(value: str) -> datetime:
    """Reference timestamp: midnight UTC of the given day."""
    try:
        reference_day = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"--reference-date {value!r} is not YYYY-MM-DD") from exc
    return datetime(reference_day.year, reference_day.month, reference_day.day, tzinfo=UTC)


def _iso(timestamp: datetime) -> str:
    return timestamp.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Rule pool
# ---------------------------------------------------------------------------


def _normalise_expr(expr: str) -> str:
    return " ".join(expr.split())


def rule_key(alert_rule: Mapping[str, Any]) -> tuple[str, str]:
    """Dedupe key: alert name plus whitespace-normalised expression."""
    alert = alert_rule.get("alert")
    expr = alert_rule.get("expr")
    alert_name = alert.strip() if isinstance(alert, str) else ""
    expression = _normalise_expr(expr) if isinstance(expr, str) else ""
    return alert_name, expression


def load_rules(paths: Iterable[Path]) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Read ``input.alert_rule`` blocks from every file, deduplicating on rule_key.

    Returns the unique rules in first-seen order and how many unique rules each
    file contributed.
    """
    rules: list[dict[str, Any]] = []
    per_file: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()

    for path in paths:
        for record in read_jsonl(path):
            record_input = record.get("input")
            alert_rule = record_input.get("alert_rule") if isinstance(record_input, dict) else None
            if not isinstance(alert_rule, dict) or not alert_rule:
                continue
            key = rule_key(alert_rule)
            if not key[0] and not key[1]:
                continue
            if key in seen:
                continue
            seen.add(key)
            per_file[str(path)] += 1
            rules.append(copy.deepcopy(alert_rule))

    return rules, per_file


# ---------------------------------------------------------------------------
# Per-record statistics
# ---------------------------------------------------------------------------


def _paging(record_rng: random.Random, fires: int) -> tuple[int | None, int | None, float | None]:
    """Paging fields: mostly unknown (null), otherwise small consistent numbers."""
    if record_rng.random() < PAGING_NULL_PROB:
        return None, None, None
    paged = min(fires, record_rng.randint(0, min(3, fires)))
    true_positives = min(paged, record_rng.randint(0, paged))
    false_positive_rate = round(1.0 - true_positives / paged, 2) if paged else 0.0
    return paged, true_positives, false_positive_rate


def _last_fired(
    record_rng: random.Random, reference: datetime, fires: int, window_days: float
) -> str | None:
    """An ISO ``Z`` timestamp inside the window, or null when the rule never fired."""
    if fires == 0:
        return None
    window_hours = max(1.0, window_days * 24.0)
    hours_ago = record_rng.uniform(1.0, window_hours)
    return _iso(reference - timedelta(hours=hours_ago))


def _flaps(
    record_rng: random.Random,
    regime: str,
    fires: int,
    flap_ratio: tuple[float, float],
) -> int:
    if regime == "healthy_long":
        flaps = 1 if record_rng.random() >= 0.8 else 0
    elif regime == "healthy_busy_ok":
        flaps = record_rng.choice((0, 1))
    elif regime == "flapping_clear":
        flaps = max(3, round(fires * record_rng.uniform(*flap_ratio)))
    elif regime == "noisy_clear":
        flaps = round(fires * record_rng.uniform(*flap_ratio))
    else:  # healthy_quiet, dead_clear
        flaps = 0
    return max(0, min(flaps, fires))


def _fires(record_rng: random.Random, regime: str, window_days: float, rate: float) -> int:
    if regime == "dead_clear":
        return 0
    if regime == "healthy_quiet":
        # Quiet but watching: the series count is always >= 2 here (see _distinct_series), so
        # zero fires is a healthy quiet alert; "dead" is zero fires over <= 1 series.
        return record_rng.choice((0, 0, 1, 1, 2))
    fires = round(rate * window_days)
    if regime == "healthy_long":
        return max(1, fires)
    return fires


def _mean_duration(record_rng: random.Random, regime: str, fires: int) -> float:
    if regime == "healthy_quiet":
        return 0.0 if fires == 0 else round(record_rng.uniform(5.0, 60.0), 1)
    if regime == "dead_clear":
        return 0.0
    low, high = {
        "healthy_long": (30.0, 480.0),
        "healthy_busy_ok": (8.0, 45.0),
        "flapping_clear": (0.5, 6.0),
        "noisy_clear": (3.0, 30.0),
    }[regime]
    return round(record_rng.uniform(low, high), 1)


def _distinct_series(record_rng: random.Random, regime: str) -> int:
    low, high = {
        "healthy_long": (1, 300),
        "healthy_quiet": (1, 60),
        "healthy_busy_ok": (20, 300),
        "flapping_clear": (1, 30),
        "noisy_clear": (5, 80),
        "dead_clear": (0, 0),
    }[regime]
    return record_rng.randint(low, high)


def build_record(
    rule: dict[str, Any],
    rule_id: str,
    regime: str,
    index: int,
    *,
    seed: int,
    reference: datetime,
) -> dict[str, Any]:
    """One hard-eval record: the rule verbatim, statistics drawn from the regime."""
    classification, window_range, rate_range, flap_ratio = REGIMES[regime]
    record_rng = random.Random(f"{seed}|{regime}|{rule_id}")

    window_days = round(record_rng.uniform(*window_range), 2)
    rate_per_day = record_rng.uniform(*rate_range)
    fires = _fires(record_rng, regime, window_days, rate_per_day)
    flaps = _flaps(record_rng, regime, fires, flap_ratio)
    resolved = fires - 1 if fires and record_rng.random() < RESOLVED_GAP_PROB else fires
    paged, true_positives, false_positive_rate = _paging(record_rng, fires)
    silences = (
        0 if record_rng.random() < SILENCES_ZERO_PROB else record_rng.randint(1, SILENCES_MAX)
    )
    ack_notes = (
        [] if record_rng.random() < ACK_NOTES_EMPTY_PROB else [record_rng.choice(GENERIC_ACK_NOTES)]
    )

    stats = {
        "window_days": window_days,
        "fires": fires,
        "resolved": resolved,
        "flaps": flaps,
        "paged_incidents": paged,
        "true_positive_incidents": true_positives,
        "false_positive_rate": false_positive_rate,
        "mean_fire_duration_minutes": _mean_duration(record_rng, regime, fires),
        "silences": silences,
        "distinct_series": _distinct_series(record_rng, regime),
        "last_fired": _last_fired(record_rng, reference, fires, window_days),
    }

    scenario_id = slugify(f"hard-{regime}-{index:03d}-{rule_id}")
    return {
        "id": scenario_id,
        "input": {
            "alert_rule": copy.deepcopy(rule),
            "stats_30d": {key: stats[key] for key in STATS_KEYS},
            "ack_notes": ack_notes,
        },
        "metadata": {
            "scenario_id": scenario_id,
            "expected_classification": classification,
            "expected_action": EXPECTED_ACTIONS[classification],
            "difficulty": DIFFICULTY[classification],
            "regime": regime,
            "source": SOURCE,
            "rule_id": rule_id,
            "rate_per_day": round(rate_per_day, 3),
        },
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def check_record(record: dict[str, Any]) -> list[str]:
    """Return validation problems for one output record (empty when clean)."""
    record_id = record.get("id")
    problems: list[str] = []

    record_input = record.get("input")
    metadata = record.get("metadata")
    if not isinstance(record_input, dict) or not isinstance(metadata, dict):
        return [f"{record_id}: missing input or metadata object"]
    stats = record_input.get("stats_30d")
    if not isinstance(stats, dict):
        return [f"{record_id}: missing input.stats_30d object"]

    if set(record_input) != REQUIRED_INPUT_KEYS:
        problems.append(f"{record_id}: input keys must be {sorted(REQUIRED_INPUT_KEYS)}")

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
    if fires_ok and (last_fired is None) != (fires == 0):
        problems.append(f"{record_id}: last_fired must be null iff fires == 0")
    if (
        isinstance(window_days, bool)
        or not isinstance(window_days, (int, float))
        or not MIN_WINDOW_DAYS <= float(window_days) <= MAX_WINDOW_DAYS
    ):
        problems.append(
            f"{record_id}: window_days must be a number in "
            f"[{MIN_WINDOW_DAYS}, {MAX_WINDOW_DAYS}], got {window_days!r}"
        )

    classification = metadata.get("expected_classification")
    if classification not in CLASSES:
        problems.append(f"{record_id}: unexpected expected_classification {classification!r}")
    elif metadata.get("expected_action") != EXPECTED_ACTIONS[classification]:
        problems.append(f"{record_id}: expected_action does not match the class")
    if metadata.get("regime") not in REGIMES:
        problems.append(f"{record_id}: unknown regime {metadata.get('regime')!r}")
    return problems


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def _parse_regime_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for part in filter(None, (item.strip() for item in text.split(","))):
        name, _, number = part.partition("=")
        if name not in REGIMES or not number.isdigit():
            raise ValueError(f"--regime-counts: bad entry {part!r} (regimes: {', '.join(REGIMES)})")
        counts[name] = int(number)
    return counts


def build_records(
    rules: list[dict[str, Any]],
    *,
    per_regime: int,
    seed: int,
    reference: datetime,
    regime_counts: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Draw rules round-robin from the pool, once per regime, and build records."""
    records: list[dict[str, Any]] = []
    for regime in REGIME_ORDER:
        for index in range((regime_counts or {}).get(regime, per_regime)):
            rule = rules[index % len(rules)]
            alert_rule = rule["alert"]
            expression = rule["expr"]
            rule_id = slugify(f"{alert_rule}-{expression[:80]}")
            records.append(
                build_record(
                    rule,
                    rule_id,
                    regime,
                    index,
                    seed=seed,
                    reference=reference,
                )
            )
    return records


def format_counts(records: list[dict[str, Any]]) -> list[str]:
    per_regime = Counter(record["metadata"]["regime"] for record in records)
    per_class = Counter(record["metadata"]["expected_classification"] for record in records)
    lines = [f"{'regime':<16}{'class':<10}{'records':>8}", "-" * 34]
    for regime in REGIME_ORDER:
        classification = REGIMES[regime][0]
        lines.append(f"{regime:<16}{classification:<10}{per_regime.get(regime, 0):>8}")
    lines.append("-" * 34)
    for classification in CLASSES:
        lines.append(f"{'':<16}{classification:<10}{per_class.get(classification, 0):>8}")
    lines.append(f"{'total':<26}{len(records):>8}")
    return lines


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        reference = _parse_reference(args.reference_date)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        rules, per_file = load_rules(args.rule_files)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"seed={args.seed} reference_date={reference.date().isoformat()} "
        f"per_regime={args.per_regime}"
    )
    for path, count in per_file.items():
        print(f"  {path}: {count} unique rule(s)")
    print(f"rule pool: {len(rules)} unique rule(s)")

    if not rules:
        print("error: no alert rules found in --rules files", file=sys.stderr)
        return 2
    if args.per_regime > len(rules):
        print(
            f"  note: --per-regime {args.per_regime} > {len(rules)} rule(s); "
            "rules repeat across a regime",
            file=sys.stderr,
        )

    try:
        regime_counts = _parse_regime_counts(args.regime_counts)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    records = build_records(
        rules,
        per_regime=args.per_regime,
        seed=args.seed,
        reference=reference,
        regime_counts=regime_counts,
    )

    issues: list[str] = []
    for record in records:
        issues.extend(check_record(record))
    if issues:
        print(f"Hard eval set failed validation ({len(issues)} issue(s)):", file=sys.stderr)
        for issue in issues[:20]:
            print(f"  - {issue}", file=sys.stderr)
        return 2

    print()
    print("\n".join(format_counts(records)))

    if args.dry_run:
        for regime in REGIME_ORDER:
            samples = [r for r in records if r["metadata"]["regime"] == regime]
            print(f"\n{regime} samples:")
            for sample in samples[:SAMPLES_PER_REGIME]:
                print(json.dumps(sample, ensure_ascii=False))
        print(f"\nDry run: {len(records)} record(s) built and validated, nothing written.")
        return 0

    if args.out is None:
        print("error: --out is required unless --dry-run is set", file=sys.stderr)
        return 2
    write_jsonl(args.out, records)
    print(f"\nwrote {len(records)} hard eval records -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
