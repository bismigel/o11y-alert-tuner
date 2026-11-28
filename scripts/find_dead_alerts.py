#!/usr/bin/env python3
"""List alerts that can never fire because a selector matches no series.

Reads live-input records (``data/live_inputs.jsonl``, as written by
``scripts/ingest_live.py``) and checks every vector selector of every alerting
expression against the series index of the metric store over the last three
days.  The probe is the plain ``/api/v1/series`` API with an absolute ``start``,
which Prometheus and VictoriaMetrics both accept.

Strictly read-only: the metric store is only ever queried with HTTP GET against
``/api/v1/series``.  Nothing is written except the optional ``--json`` report.

Examples:
    python scripts/find_dead_alerts.py
    python scripts/find_dead_alerts.py --inputs data/live_inputs.jsonl --only-quiet
    python scripts/find_dead_alerts.py --vm-url http://localhost:18428 --json out.json
    python scripts/find_dead_alerts.py --prometheus-url http://localhost:9090
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.deadcheck import (  # noqa: E402
    CAN_FIRE,
    DEAD_METRIC_ABSENT,
    DEAD_SELECTOR_NO_MATCH,
    UNKNOWN,
    check_expression,
    http_series_count,
)
from alert_tuner.deadcheck import SeriesCount as _SeriesCount  # noqa: E402

SeriesCount = _SeriesCount
from alert_tuner.io import iter_jsonl  # noqa: E402
from alert_tuner.paths import DATA_DIR  # noqa: E402

VERDICTS = (CAN_FIRE, DEAD_METRIC_ABSENT, DEAD_SELECTOR_NO_MATCH, UNKNOWN)

#: The series index used when neither an explicit flag nor ``--prometheus-url``
#: is given.
DEFAULT_VM_URL = "http://localhost:18428"

#: Hook for tests: maps a metric-store URL to a series-count callable.
SERIES_COUNT_FACTORY: Callable[[str], SeriesCount] = http_series_count

HEADERS = ("ALERT", "VERDICT", "SELECTOR", "WHY")


def resolve_url(args: argparse.Namespace) -> str:
    """``--prometheus-url`` (alias of ``--vm-url``) or the default metric store."""
    if args.prometheus_url is not None:
        return args.prometheus_url
    if args.vm_url is not None:
        return args.vm_url
    return DEFAULT_VM_URL


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Determine which alerting rules can never fire because a metric or a "
            "label selector matches no series (read-only)."
        )
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=DATA_DIR / "live_inputs.jsonl",
        help="live-input JSONL (default: data/live_inputs.jsonl).",
    )
    parser.add_argument(
        "--vm-url",
        default=None,
        help=(
            "VictoriaMetrics base URL, serving /api/v1/series "
            f"(default: {DEFAULT_VM_URL})."
        ),
    )
    parser.add_argument(
        "--prometheus-url",
        default=None,
        metavar="URL",
        help=(
            "plain Prometheus base URL, serving /api/v1/series; alias of --vm-url and "
            "cannot be combined with it."
        ),
    )
    parser.add_argument(
        "--only-quiet",
        action="store_true",
        help="only check alerts whose stats_30d.fires is 0.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        dest="json_out",
        help="write the full report as JSON to this path.",
    )
    args = parser.parse_args(argv)
    if args.prometheus_url is not None and args.vm_url is not None:
        parser.error("--prometheus-url cannot be combined with --vm-url")
    return args


def _section(record: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """``record["input"][key]`` when it is a mapping, else an empty mapping."""
    source = record.get("input")
    value = source.get(key) if isinstance(source, Mapping) else None
    return value if isinstance(value, Mapping) else {}


def _alert_name(record: Mapping[str, Any], fallback: str) -> str:
    alert = _section(record, "alert_rule").get("alert")
    if isinstance(alert, str) and alert:
        return alert
    return fallback


def _alert_expr(record: Mapping[str, Any]) -> str | None:
    expr = _section(record, "alert_rule").get("expr")
    if isinstance(expr, str) and expr.strip():
        return expr
    return None


def _fires(record: Mapping[str, Any]) -> Any:
    return _section(record, "stats_30d").get("fires")


def collect_rows(
    records: Sequence[Mapping[str, Any]],
    series_count: SeriesCount,
    *,
    only_quiet: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Check every record; return one row per selector and the number skipped."""
    rows: list[dict[str, Any]] = []
    skipped = 0
    for index, record in enumerate(records, start=1):
        expr = _alert_expr(record)
        if expr is None:
            skipped += 1
            continue
        if only_quiet and _fires(record) != 0:
            skipped += 1
            continue
        alert = _alert_name(record, str(record.get("id") or f"record-{index}"))
        finding = check_expression(expr, series_count)
        base = {
            "alert": alert,
            "id": record.get("id"),
            "expr": expr,
            "verdict": finding.verdict,
            "explain": finding.explain,
        }
        if not finding.selectors:
            rows.append({**base, "selector": None, "status": None, "series_count": None})
            continue
        for item in finding.selectors:
            rows.append(
                {
                    **base,
                    "selector": item.selector.text,
                    "status": item.status,
                    "series_count": item.series_count,
                }
            )
    return rows, skipped


def _table(rows: Sequence[Mapping[str, Any]]) -> str:
    cells = [
        (
            str(row.get("alert") or "-"),
            str(row.get("verdict") or "-"),
            str(row.get("selector") or "-"),
            str(row.get("explain") or "-"),
        )
        for row in rows
    ]
    widths = [len(header) for header in HEADERS]
    for cell in cells:
        widths = [max(width, len(value)) for width, value in zip(widths, cell, strict=True)]

    def line(values: Sequence[str]) -> str:
        padded = (value.ljust(width) for value, width in zip(values, widths, strict=True))
        return " | ".join(padded).rstrip()

    lines = [line(HEADERS), "-+-".join("-" * width for width in widths)]
    lines.extend(line(cell) for cell in cells)
    return "\n".join(lines)


def summarise(rows: Sequence[Mapping[str, Any]], *, skipped: int) -> dict[str, Any]:
    per_alert: dict[str, str] = {}
    for row in rows:
        key = str(row.get("id") or row.get("alert"))
        per_alert.setdefault(key, str(row["verdict"]))
    counts = {verdict: 0 for verdict in VERDICTS}
    for verdict in per_alert.values():
        counts[verdict] = counts.get(verdict, 0) + 1
    return {
        "alerts_checked": len(per_alert),
        "alerts_skipped": skipped,
        "rows": len(rows),
        "verdicts": counts,
    }


def _summary_lines(summary: Mapping[str, Any]) -> list[str]:
    verdicts = summary["verdicts"]
    lines = [
        "",
        f"alerts checked: {summary['alerts_checked']} "
        f"(skipped: {summary['alerts_skipped']}, selector rows: {summary['rows']})",
        "verdicts: " + ", ".join(f"{verdict}={verdicts.get(verdict, 0)}" for verdict in VERDICTS),
    ]
    dead = verdicts.get(DEAD_METRIC_ABSENT, 0) + verdicts.get(DEAD_SELECTOR_NO_MATCH, 0)
    lines.append(f"structurally dead: {dead}")
    return lines


def main(argv: list[str] | None = None, *, series_count: SeriesCount | None = None) -> int:
    args = parse_args(argv)
    series_url = resolve_url(args)
    try:
        records = list(iter_jsonl(args.inputs))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    counter = series_count if series_count is not None else SERIES_COUNT_FACTORY(series_url)
    rows, skipped = collect_rows(records, counter, only_quiet=args.only_quiet)
    summary = summarise(rows, skipped=skipped)

    if rows:
        print(_table(rows))
    else:
        print("no alerts to check")
    for line in _summary_lines(summary):
        print(line)

    if args.json_out is not None:
        report = {
            "source": str(args.inputs),
            "vm_url": series_url,
            "only_quiet": args.only_quiet,
            "summary": summary,
            "alerts": rows,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\nwrote {len(rows)} selector rows -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
