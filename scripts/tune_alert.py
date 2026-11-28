#!/usr/bin/env python3
"""Run one alert (or all of them) through the tuning pipeline: model -> patch ->
checks -> replay -> bundle -> dry-run PR.

The run is read-only: the GitOps repository is never written, nothing is pushed
and the Forgejo API is never called.  The output is a proposal bundle plus the
PR text a human would open with ``scripts/open_pr.py --execute``.

Examples:
    python scripts/tune_alert.py --all --limit 5 --out-dir data/tune_out
    python scripts/tune_alert.py --alert KubePodCrashLooping --alert NodeDiskFull
    python scripts/tune_alert.py --all --include-quiet --model o11y-alert-tuner-4b \\
        --model-version v0.1.0
    python scripts/tune_alert.py --all --prometheus-url http://localhost:9090 \\
        --no-alertmanager
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner import live  # noqa: E402
from alert_tuner.live import SERIES_SOURCE_AUTO, SERIES_SOURCES  # noqa: E402
from alert_tuner.pipeline import (  # noqa: E402
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_DAYS,
    DEFAULT_INPUTS,
    DEFAULT_MIN_FIRES,
    DEFAULT_MIN_FIRES_PER_DAY,
    DEFAULT_MODEL,
    DEFAULT_MODEL_VERSION,
    DEFAULT_OUT_DIR,
    DEFAULT_REPO,
    DEFAULT_RULES_GLOB,
    DEFAULT_SAMPLES,
    DEFAULT_VM_URL,
    DEFAULT_VMALERT_URL,
    InputError,
    ModelUnreachable,
    Runner,
    load_records,
    make_chat,
    run,
    select_records,
)

#: Exit codes.
EXIT_OK = 0
EXIT_BAD_INPUT = 2


def resolve_urls(args: argparse.Namespace) -> tuple[str, str]:
    """``(rules_url, query_url)`` from the flags, or an argparse error (exit 2)."""
    if args.prometheus_url is not None:
        return args.prometheus_url, args.prometheus_url
    rules_url = args.vmalert_url or os.environ.get("VMALERT_URL") or DEFAULT_VMALERT_URL
    return (
        rules_url,
        args.vm_url if args.vm_url is not None else DEFAULT_VM_URL,
    )


def apply_series_source(
    records: list[dict],
    *,
    source: str,
    query_url: str,
    series_count: live.SeriesCount | None = None,
) -> int:
    """Re-derive ``stats_30d.distinct_series`` of ``records`` in place.

    ``auto`` counts the expression's selectors only where the ingested value is
    null (that is what ``--series-source auto`` did at ingest time); ``rule``
    keeps the ingested value (the rule field, or null, decided by
    ``ingest_live.py``); ``selectors`` always recounts.  Returns the number of
    records recounted.
    """
    if source == live.SERIES_SOURCE_RULE:
        return 0
    lookup = series_count if series_count is not None else live.default_series_count(query_url)
    recounted = 0
    for record in records:
        source_input = record.get("input")
        if not isinstance(source_input, dict):
            continue
        rule = source_input.get("alert_rule")
        stats = source_input.get("stats_30d")
        if not isinstance(rule, dict) or not isinstance(stats, dict):
            continue
        expr = rule.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            continue
        if source == live.SERIES_SOURCE_AUTO and stats.get("distinct_series") is not None:
            continue
        stats["distinct_series"] = live.selector_series_count(expr, lookup)
        recounted += 1
    return recounted


def apply_no_alertmanager(records: list[dict]) -> int:
    """Record ``stats_30d.silences = 0`` because Alertmanager is not consulted."""
    changed = 0
    for record in records:
        source_input = record.get("input")
        if not isinstance(source_input, dict):
            continue
        stats = source_input.get("stats_30d")
        if isinstance(stats, dict):
            stats["silences"] = 0
            changed += 1
    return changed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tune_alert.py",
        description=(
            "Tune alerting rules with the model: for each selected alert, ask for a "
            "proposal, verify it, replay it over recorded history and write a PR "
            "bundle. Dry run only: nothing is written to the GitOps repository and "
            "no pull request is opened."
        ),
    )
    selection = parser.add_argument_group("selection")
    selection.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_INPUTS,
        metavar="FILE",
        help=f"live-inputs JSONL (default: {DEFAULT_INPUTS}).",
    )
    selection.add_argument(
        "--alert",
        action="append",
        default=[],
        metavar="NAME",
        help="tune this alert (repeatable).",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help="tune every alert in --inputs (quiet ones only with --include-quiet).",
    )
    selection.add_argument(
        "--limit",
        type=int,
        default=0,
        metavar="N",
        help="process at most N alerts (default: no limit).",
    )
    selection.add_argument(
        "--include-quiet",
        action="store_true",
        help=(
            "also process rules whose stats_30d.fires is 0 (a dead candidate gets a "
            "metric-existence check, no model call)."
        ),
    )

    evidence = parser.add_argument_group("evidence gate")
    evidence.add_argument(
        "--min-fires",
        type=int,
        default=DEFAULT_MIN_FIRES,
        metavar="N",
        help=(
            "stop an alert that fired fewer than N times in its window, without "
            f"asking the model (default: {DEFAULT_MIN_FIRES})."
        ),
    )
    evidence.add_argument(
        "--min-fires-per-day",
        type=float,
        default=DEFAULT_MIN_FIRES_PER_DAY,
        metavar="RATE",
        help=(
            "stop an alert that fires less than RATE times per day (default: "
            f"{DEFAULT_MIN_FIRES_PER_DAY:g})."
        ),
    )
    evidence.add_argument(
        "--no-evidence-gate",
        action="store_true",
        help=(
            "disable the firing-statistics gate; for evaluation only (a healthy "
            "alert could then reach the model with too little evidence)."
        ),
    )

    model = parser.add_argument_group("model")
    model.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL}).",
    )
    model.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"model name (default: {DEFAULT_MODEL}).",
    )
    model.add_argument(
        "--model-version",
        default=DEFAULT_MODEL_VERSION,
        help=f"model version recorded in the bundle (default: {DEFAULT_MODEL_VERSION}).",
    )
    model.add_argument(
        "--api-key",
        default=DEFAULT_API_KEY,
        help=f"API key sent to the endpoint (default: {DEFAULT_API_KEY}).",
    )
    model.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help=(
            "samples per alert; sample 0 at temperature 0 is the proposal, the rest "
            f"at 0.7 measure class stability (default: {DEFAULT_SAMPLES})."
        ),
    )

    gitops = parser.add_argument_group("gitops and replay")
    gitops.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        metavar="DIR",
        help=f"local clone of the rules repository, read only (default: {DEFAULT_REPO}).",
    )
    gitops.add_argument(
        "--rules-glob",
        default=DEFAULT_RULES_GLOB,
        help=f"rules files inside --repo (default: {DEFAULT_RULES_GLOB}).",
    )
    gitops.add_argument(
        "--vm-url",
        default=None,
        help=(
            "VictoriaMetrics base URL for replay, serving /api/v1/query_range "
            f"(default: {DEFAULT_VM_URL})."
        ),
    )
    gitops.add_argument(
        "--prometheus-url",
        default=None,
        metavar="URL",
        help=(
            "plain Prometheus base URL used for both rules and queries (replay and "
            "metric checks); cannot be combined with --vmalert-url or --vm-url."
        ),
    )
    gitops.add_argument(
        "--no-alertmanager",
        action="store_true",
        help=(
            "do not query Alertmanager; silences unknown, recorded as 0 (the value the "
            "model saw in training)."
        ),
    )
    gitops.add_argument(
        "--series-source",
        choices=SERIES_SOURCES,
        default=SERIES_SOURCE_AUTO,
        help=(
            "where stats_30d.distinct_series comes from when the records are loaded: "
            "'auto' keeps the value computed by ingest_live.py and counts the "
            "expression's selectors where it is null; 'rule' keeps the ingested value "
            "only (null stays null); 'selectors' always recounts them over the query "
            "URL's /api/v1/series (default: auto)."
        ),
    )
    gitops.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help=f"replay window length in days, ending now (default: {DEFAULT_DAYS}).",
    )
    gitops.add_argument(
        "--vmalert-url",
        default=None,
        help=(
            "vmalert base URL rendered in the PR's verify step; also the rules URL for "
            f"ingest (default: $VMALERT_URL or {DEFAULT_VMALERT_URL})."
        ),
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        metavar="DIR",
        help=f"where bundles, issues and PR text are written (default: {DEFAULT_OUT_DIR}).",
    )
    return parser


def finalize(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Post-parse checks and URL resolution (an argparse error exits with 2)."""
    if args.prometheus_url is not None and (
        args.vmalert_url is not None or args.vm_url is not None
    ):
        parser.error("--prometheus-url cannot be combined with --vmalert-url or --vm-url")
    args.rules_url, args.query_url = resolve_urls(args)
    return args


def build_runner(args: argparse.Namespace) -> Runner:
    """The runner described by the arguments (tests replace this)."""
    rules_url, query_url = resolve_urls(args)
    return Runner(
        repo=Path(args.repo).expanduser(),
        rules_glob=args.rules_glob,
        chat=make_chat(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
        ),
        samples=args.samples,
        days=args.days,
        model_name=args.model,
        model_version=args.model_version,
        vm_url=query_url,
        vmalert_url=rules_url,
        prometheus=args.prometheus_url is not None,
        out_dir=args.out_dir,
        evidence_gate_enabled=not args.no_evidence_gate,
        min_fires=args.min_fires,
        min_fires_per_day=args.min_fires_per_day,
    )


def build_runner_series_count(args: argparse.Namespace) -> live.SeriesCount | None:
    """Series-count callable for ``--series-source`` (tests replace this)."""
    return live.default_series_count(args.query_url)


def _validate(args: argparse.Namespace) -> str | None:
    """Return an error message for unusable arguments, else ``None``."""
    if not args.all and not args.alert:
        return "select what to tune with --alert NAME (repeatable) or --all"
    if args.samples < 1:
        return "--samples must be at least 1"
    if args.limit < 0:
        return "--limit must not be negative"
    if args.days <= 0:
        return "--days must be positive"
    if args.min_fires < 0:
        return "--min-fires must not be negative"
    if args.min_fires_per_day < 0:
        return "--min-fires-per-day must not be negative"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = finalize(parser, parser.parse_args(argv))

    problem = _validate(args)
    if problem is not None:
        print(f"error: {problem}", file=sys.stderr)
        return EXIT_BAD_INPUT

    try:
        records = load_records(args.inputs)
        apply_series_source(
            records,
            source=args.series_source,
            query_url=args.query_url,
            series_count=(
                None
                if args.series_source == live.SERIES_SOURCE_RULE
                else build_runner_series_count(args)
            ),
        )
        if args.no_alertmanager:
            apply_no_alertmanager(records)
        selected = select_records(
            records,
            alerts=args.alert,
            include_quiet=args.include_quiet,
            limit=args.limit,
        )
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    runner = build_runner(args)

    try:
        run(selected, runner=runner)
    except ModelUnreachable as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            f"hint: is an OpenAI-compatible server listening on {args.base_url} "
            f"with model {args.model!r}?",
            file=sys.stderr,
        )
        return EXIT_BAD_INPUT
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
