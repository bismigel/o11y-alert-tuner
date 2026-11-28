#!/usr/bin/env python3
"""Ingest live alerting rules + ALERTS history into model inputs.

Read-only GET requests against the rules evaluator (vmalert or plain Prometheus,
``/api/v1/rules``), the metric store (VictoriaMetrics or Prometheus,
``/api/v1/query_range`` over ``ALERTS``) and Alertmanager (``/api/v2/silences``).
Writes JSONL in the same shape as ``data/train_inputs.jsonl`` plus a CSV for the
human labeller. No label is produced here: a human fills
``expected_classification`` later.

Examples:
    python scripts/ingest_live.py
    python scripts/ingest_live.py --days 7 --step 120 --dry-run
    python scripts/ingest_live.py --vmalert-url http://localhost:18880
    python scripts/ingest_live.py --prometheus-url http://localhost:9090
    python scripts/ingest_live.py --prometheus-url http://localhost:9090 \\
        --no-alertmanager --series-source selectors
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.io import write_jsonl  # noqa: E402
from alert_tuner.live import (  # noqa: E402
    DEFAULT_STEP,
    DEFAULT_WINDOW_DAYS,
    SERIES_SOURCE_AUTO,
    SERIES_SOURCES,
    LiveIngestError,
    csv_rows,
    ingest,
    summary_lines,
)
from alert_tuner.paths import DATA_DIR  # noqa: E402

#: URLs used when neither an explicit flag nor ``--prometheus-url`` is given.
DEFAULT_VMALERT_URL = "http://localhost:18880"
DEFAULT_VM_URL = "http://localhost:18428"
DEFAULT_ALERTMANAGER_URL = "http://localhost:19093"


def resolve_urls(args: argparse.Namespace) -> tuple[str, str]:
    """``(rules_url, query_url)`` from the flags, or an argparse error (exit 2)."""
    if args.prometheus_url is not None:
        return args.prometheus_url, args.prometheus_url
    return (
        args.vmalert_url if args.vmalert_url is not None else DEFAULT_VMALERT_URL,
        args.vm_url if args.vm_url is not None else DEFAULT_VM_URL,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read live alerting rules from the rules evaluator (vmalert or Prometheus) "
            "and their firing history from the metric store (VictoriaMetrics or "
            "Prometheus), and write model input records (no labels)."
        )
    )
    parser.add_argument(
        "--vmalert-url",
        default=None,
        help=(
            "vmalert base URL, serving /api/v1/rules "
            f"(default: {DEFAULT_VMALERT_URL})."
        ),
    )
    parser.add_argument(
        "--vm-url",
        default=None,
        help=(
            "VictoriaMetrics base URL, serving /api/v1/query_range "
            f"(default: {DEFAULT_VM_URL})."
        ),
    )
    parser.add_argument(
        "--prometheus-url",
        default=None,
        metavar="URL",
        help=(
            "plain Prometheus base URL used for both rules and queries; cannot be "
            "combined with --vmalert-url or --vm-url."
        ),
    )
    parser.add_argument(
        "--alertmanager-url",
        default=DEFAULT_ALERTMANAGER_URL,
        help=f"Alertmanager base URL (default: {DEFAULT_ALERTMANAGER_URL}).",
    )
    parser.add_argument(
        "--no-alertmanager",
        action="store_true",
        help=(
            "do not query Alertmanager; silences unknown, recorded as 0 (the value the "
            "model saw in training)."
        ),
    )
    parser.add_argument(
        "--series-source",
        choices=SERIES_SOURCES,
        default=SERIES_SOURCE_AUTO,
        help=(
            "where stats_30d.distinct_series comes from: 'auto' uses the rule's "
            "lastSeriesFetched when the engine reports one (vmalert) and counts the "
            "expression's selectors otherwise (Prometheus); 'rule' uses only the rule "
            "field (null when absent); 'selectors' always counts them over the query "
            "URL's /api/v1/series (default: auto)."
        ),
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_WINDOW_DAYS,
        help=(
            "Requested history window in days; clamped to the observed span "
            f"(default: {DEFAULT_WINDOW_DAYS})."
        ),
    )
    parser.add_argument(
        "--step",
        type=int,
        default=DEFAULT_STEP,
        help=f"Query range step in seconds (default: {DEFAULT_STEP}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DATA_DIR / "live_inputs.jsonl",
        help="JSONL output path (default: data/live_inputs.jsonl).",
    )
    parser.add_argument(
        "--labels-out",
        type=Path,
        default=DATA_DIR / "live_labels.csv",
        help="CSV output path for the human labeller (default: data/live_labels.csv).",
    )
    parser.add_argument(
        "--overwrite-labels",
        action="store_true",
        help="Replace an existing --labels-out file (hand-filled labels are lost). "
        "Without it an existing file is kept and the new rows go to <name>.new.csv.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and summarise without writing files.",
    )
    args = parser.parse_args(argv)
    if args.prometheus_url is not None and (
        args.vmalert_url is not None or args.vm_url is not None
    ):
        parser.error("--prometheus-url cannot be combined with --vmalert-url or --vm-url")
    return args


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)
    tmp_path.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rules_url, query_url = resolve_urls(args)

    try:
        result = ingest(
            vmalert_url=rules_url,
            vm_url=query_url,
            alertmanager_url=args.alertmanager_url,
            days=args.days,
            step=args.step,
            collect_silences=not args.no_alertmanager,
            series_source=args.series_source,
        )
    except LiveIngestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for line in summary_lines(result):
        print(line)

    if args.dry_run:
        print("\nDry run: no files written. First record:")
        if result.records:
            print(json.dumps(result.records[0], indent=2, ensure_ascii=False))
        else:
            print("(no alerting rules returned by the rules API)")
        return 0

    write_jsonl(args.out, result.records)
    if args.labels_out.exists() and not args.overwrite_labels:
        kept = args.labels_out
        args.labels_out = kept.with_name(kept.stem + ".new.csv")
        print(f"\nnote: {kept} exists and was kept (use --overwrite-labels to replace it)")
    _write_csv(args.labels_out, csv_rows(result.records))
    print(f"\nwrote {len(result.records)} records -> {args.out}")
    print(f"wrote {len(result.records)} labeller rows -> {args.labels_out}")
    print(
        "\nNext: fill expected_classification in the CSV "
        "(flapping / noisy / dead / healthy), then distill and evaluate."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
