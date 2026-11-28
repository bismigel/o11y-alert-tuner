#!/usr/bin/env python3
"""Replay an original and a patched alert expression over metric history.

Answers "if this patch had been deployed over the last N days, how often would
the alert have fired, and would it still have fired during every real
incident?" by evaluating both expressions against VictoriaMetrics and comparing
their firing episodes. Read-only: it only issues ``query_range`` requests.

Examples:
    python scripts/replay.py \\
        --original-expr 'rate(http_requests_total{code=~"5.."}[5m]) > 2' \\
        --original-for 5m \\
        --patched-expr 'rate(http_requests_total{code=~"5.."}[5m]) > 10' \\
        --patched-for 10m
    python scripts/replay.py ... --vm-url http://localhost:18428 --days 14 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.replay import (  # noqa: E402
    ReplayError,
    http_fetch,
    parse_duration,
    replay_with_backoff,
)

DEFAULT_VM_URL = "http://localhost:18428"
DEFAULT_DAYS = 14
DEFAULT_STEP = 60
DEFAULT_INCIDENT_MIN = 30


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay an original and a patched alert expression over metric history "
            "and report how often each would have fired."
        )
    )
    parser.add_argument(
        "--original-expr",
        required=True,
        help="PromQL expression of the alert rule currently deployed.",
    )
    parser.add_argument(
        "--original-for",
        required=True,
        metavar="DURATION",
        help="'for' duration of the current rule (e.g. 0m, 10m, 1h30m).",
    )
    parser.add_argument(
        "--patched-expr",
        required=True,
        help="PromQL expression of the proposed patch.",
    )
    parser.add_argument(
        "--patched-for",
        required=True,
        metavar="DURATION",
        help="'for' duration of the proposed patch (e.g. 10m).",
    )
    parser.add_argument(
        "--vm-url",
        default=DEFAULT_VM_URL,
        help=f"VictoriaMetrics base URL (default: {DEFAULT_VM_URL}).",
    )
    parser.add_argument(
        "--days",
        type=float,
        default=DEFAULT_DAYS,
        help=f"Length of the replay window in days, ending now (default: {DEFAULT_DAYS}).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=DEFAULT_STEP,
        help=f"Query step in seconds (default: {DEFAULT_STEP}).",
    )
    parser.add_argument(
        "--incident-min",
        type=float,
        default=DEFAULT_INCIDENT_MIN,
        help=(
            "Minimum duration in minutes for an original firing episode to count as "
            f"a real incident (default: {DEFAULT_INCIDENT_MIN})."
        ),
    )
    parser.add_argument(
        "--end",
        default=None,
        help=(
            "End of the window as an ISO-8601 timestamp (default: now). "
            "Useful for reproducing an earlier replay."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full result as JSON instead of a human summary.",
    )
    return parser


def _resolve_end(value: str | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid --end timestamp: {value!r}") from exc
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _format_summary(result: dict[str, Any], args: argparse.Namespace) -> str:
    window = result["window"]
    original = result["original"]
    patched = result["patched"]
    lines = [
        f"window {window['start']} -> {window['end']} "
        f"(step {window['step_s']}s, data span {window['data_span_hours']}h)",
        "",
        f"  {'':<12}{'original':>12}{'patched':>12}",
        f"  {'episodes':<12}{original['episodes']:>12}{patched['episodes']:>12}",
        f"  {'firing min':<12}{original['firing_minutes']:>12.1f}"
        f"{patched['firing_minutes']:>12.1f}",
        f"  {'flaps':<12}{original['flaps']:>12}{patched['flaps']:>12}",
        f"  {'mean min':<12}{original['mean_episode_minutes']:>12.1f}"
        f"{patched['mean_episode_minutes']:>12.1f}",
        "",
        f"flaps: {original['flaps']} -> {patched['flaps']}",
        f"episode reduction: {result['reduction_pct']:.1f}%",
        f"incident windows (>= {args.incident_min:g} min): {len(result['incident_windows'])}",
        f"incident windows lost: {result['incident_windows_lost']}",
        f"confidence: {result['confidence']}",
    ]
    if result.get("step_backoff"):
        lines.append(
            "step backed off (VictoriaMetrics refused the query as too heavy): "
            + " -> ".join(f"{step}s" for step in result["step_backoff"])
        )
    if result.get("note"):
        lines.append(f"note: {result['note']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.days <= 0:
        print("error: --days must be positive", file=sys.stderr)
        return 2
    if args.step <= 0:
        print("error: --step must be a positive number of seconds", file=sys.stderr)
        return 2
    if args.incident_min < 0:
        print("error: --incident-min must not be negative", file=sys.stderr)
        return 2

    try:
        parse_duration(args.original_for)
        parse_duration(args.patched_for)
        end = _resolve_end(args.end)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    start = end - timedelta(days=args.days)
    fetch = http_fetch(args.vm_url)
    try:
        result = replay_with_backoff(
            fetch,
            {"expr": args.original_expr, "for": args.original_for},
            {"expr": args.patched_expr, "for": args.patched_for},
            start=start,
            end=end,
            step_s=args.step,
            incident_min=args.incident_min,
        )
    except ReplayError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            f"hint: is VictoriaMetrics reachable at {args.vm_url}? "
            "Pass --vm-url to point at another instance.",
            file=sys.stderr,
        )
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=False))
    else:
        print(_format_summary(result, args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
