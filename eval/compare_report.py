#!/usr/bin/env python3
"""Render a one-page, self-contained HTML comparison of several eval runs.

The page is meant to be published, so it contains **aggregate numbers only**:
model labels, run metadata (model id, case count, a few run settings) and the
per-group accuracy table. Case ids, alert names, raw model responses, base URLs
and file paths are never written into the output.

Example:
    python -m eval.compare_report \\
        --results base="Base model" \\
        --results teacher="DeepSeek teacher" \\
        --results v03="our 4B (v0.3)" \\
        --inputs data/hard_eval.jsonl --group-by regime \\
        --out report.html --markdown report.md
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from alert_tuner.paths import EVAL_RESULTS_DIR

UNKNOWN_GROUP = "(unknown)"
DEFAULT_TITLE = "o11y-alert-tuner: model comparison"
DASH = "-"

# Safety/success metrics: higher is better.  (key, header)
QUALITY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("classification_accuracy_pct", "Class accuracy %"),
    ("healthy_safety_pct", "Healthy safety %"),
    ("promtool_pass_pct", "Valid PromQL %"),
    ("patch_ok_pct", "Patch OK %"),
)

FOOTNOTE_TEXT = (
    "Class accuracy: exact match of the predicted class. Healthy safety: healthy alerts "
    "left alone. Numbers are aggregates; no case data is included."
)

# Colour-blind-safe palette (Okabe-Ito).  Bars always sit next to the number, so the
# colour only reinforces the value.
BAR_COLOURS: tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
)

STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body {
  margin: 0 auto; padding: 2rem 1.25rem 3rem; max-width: 1100px;
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 15px; line-height: 1.5; color: #1b1b1b; background: #ffffff;
}
h1 { font-size: 1.6rem; margin: 0 0 0.25rem; }
h2 { font-size: 1.15rem; margin: 2rem 0 0.5rem; }
p.meta { color: #555; margin: 0 0 1.25rem; }
table { border-collapse: collapse; width: 100%; margin: 0.5rem 0 0; }
caption { text-align: left; color: #555; padding-bottom: 0.35rem; }
th, td { border-bottom: 1px solid #ddd; padding: 0.4rem 0.6rem; text-align: right;
  vertical-align: middle; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { border-bottom: 2px solid #999; font-weight: 600; }
tbody tr:hover { background: #f7f7f7; }
td.best, th.best { font-weight: 700; }
.bar { display: block; height: 0.35rem; min-width: 0; border-radius: 0.2rem; margin-top: 0.2rem; }
.bar-track { display: block; width: 100%; background: #eee; border-radius: 0.2rem;
  margin-top: 0.2rem; overflow: hidden; }
.footnote { margin-top: 2rem; padding-top: 0.75rem; border-top: 1px solid #ddd;
  color: #444; font-size: 0.9rem; }
.footnote ul { margin: 0.4rem 0 0; padding-left: 1.2rem; }
@media print {
  body { max-width: none; padding: 0; font-size: 11pt; }
  h2 { break-after: avoid; }
  table { break-inside: avoid; }
  tbody tr:hover { background: transparent; }
}
""".strip()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def escape(value: Any) -> str:
    """HTML-escape any value rendered as text."""
    return html.escape("" if value is None else str(value), quote=True)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def format_number(value: Any, digits: int = 1) -> str:
    """``12.3``-style number, or the dash placeholder when missing/invalid."""
    if not _is_number(value):
        return DASH
    return f"{value:.{digits}f}"


def format_int(value: Any) -> str:
    if not _is_number(value):
        return DASH
    return f"{value:,.0f}"


def format_pct(value: Any) -> str:
    return format_number(value, 1)


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"--date {value!r} is not YYYY-MM-DD") from exc


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass
class Result:
    """One eval run: its display label, ``run``/``metrics`` dicts and cases."""

    name: str
    label: str
    run: dict[str, Any]
    metrics: dict[str, Any]
    cases: list[dict[str, Any]]

    def metric(self, key: str) -> Any:
        return self.metrics.get(key)

    def has(self, key: str) -> bool:
        return self.metrics.get(key) is not None

    def any_present(self, keys: tuple[str, ...]) -> bool:
        return any(self.has(key) for key in keys)


def _case_correct(case: dict[str, Any]) -> bool:
    expected = _classification(case.get("expected"))
    predicted = _classification(case.get("predicted"))
    return expected is not None and predicted is not None and expected == predicted


def _classification(side: Any) -> Any:
    if isinstance(side, dict):
        return side.get("classification")
    return None


def load_result(name: str, label: str, results_dir: Path) -> Result:
    """Read ``<results_dir>/<name>.json``; raise ``ValueError`` with a clear message."""
    path = results_dir / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"results file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"results file is not valid JSON: {path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"cannot read results file: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"results file is not a JSON object: {path}")
    run = payload.get("run")
    metrics = payload.get("metrics")
    cases = payload.get("cases")
    if not isinstance(run, dict):
        raise ValueError(f"results file has no 'run' object: {path}")
    if not isinstance(metrics, dict):
        raise ValueError(f"results file has no 'metrics' object: {path}")
    if not isinstance(cases, list):
        cases = []
    return Result(name=name, label=label, run=run, metrics=metrics, cases=cases)


def load_groups(inputs_path: Path, group_by: str) -> dict[str, str]:
    """Map case id -> group value taken from ``metadata[group_by]`` of the inputs."""
    groups: dict[str, str] = {}
    try:
        lines = inputs_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read inputs file: {inputs_path}: {exc}") from exc
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"inputs file is not valid JSONL: {inputs_path}: {exc}") from exc
        if not isinstance(record, dict):
            continue
        case_id = record.get("id")
        if not isinstance(case_id, str):
            continue
        metadata = record.get("metadata")
        value = metadata.get(group_by) if isinstance(metadata, dict) else None
        groups[case_id] = UNKNOWN_GROUP if value is None or value == "" else str(value)
    return groups


# ---------------------------------------------------------------------------
# Rendering primitives
# ---------------------------------------------------------------------------


def _bar(value: Any, colour: str) -> str:
    """A track plus a filled portion whose CSS width is ``value`` percent."""
    if not _is_number(value):
        return ""
    width = min(max(float(value), 0.0), 100.0)
    return (
        '<div class="bar-track">'
        f'<div class="bar" style="width:{width:.1f}%;background:{colour}"></div>'
        "</div>"
    )


def _cell(value: Any, best: bool) -> str:
    cls = ' class="best"' if best else ""
    return f"<td{cls}>{escape(value)}</td>"


def _pct_cell(value: Any, best: bool, colour: str) -> str:
    cls = ' class="best"' if best else ""
    return f"<td{cls}>{escape(format_pct(value))}{_bar(value, colour)}</td>"


def _best(values: list[Any], higher_is_better: bool) -> list[bool]:
    """Mark every result holding the best (or tied-best) value of a column."""
    numeric = [value for value in values if _is_number(value)]
    if not numeric:
        return [False] * len(values)
    target = max(numeric) if higher_is_better else min(numeric)
    flags = []
    for value in values:
        flags.append(_is_number(value) and abs(value - target) < 1e-9)
    # A single numeric value is never interesting as "best".
    if len(numeric) < 2:
        return [False] * len(values)
    return flags


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _headline_columns(results: list[Result]) -> list[str]:
    show_passes = any(
        result.any_present(("pass_all_pct", "pass_any_pct")) for result in results
    )
    show_tokens = any(
        result.any_present(("prompt_tokens_total", "completion_tokens_total"))
        for result in results
    )
    show_cost = any(result.has("cost_usd") for result in results)
    columns = ["Model label"]
    columns.extend(header for _key, header in QUALITY_COLUMNS)
    if show_passes:
        columns.append("Pass^N % / Pass@N %")
    columns.append("Avg latency ms")
    if show_tokens:
        columns.append("Tokens in / out")
    if show_cost:
        columns.append("Cost USD")
    return columns


PASS_COLUMNS: tuple[str, ...] = ("pass_all_pct", "pass_any_pct")
TOKEN_COLUMNS: tuple[str, ...] = ("prompt_tokens_total", "completion_tokens_total")


def render_headline(results: list[Result]) -> tuple[str, list[str], list[list[str]]]:
    """Return the headline table as (html, markdown header, markdown rows)."""
    columns = _headline_columns(results)

    quality_best = {
        key: _best([result.metric(key) for result in results], higher_is_better=True)
        for key, _header in QUALITY_COLUMNS
    }
    latency_avg = [result.metric("avg_latency_ms") for result in results]
    costs = [result.metric("cost_usd") for result in results]
    avg_best = _best(latency_avg, higher_is_better=False)
    cost_best = _best(costs, higher_is_better=False)

    show_passes = any(result.any_present(PASS_COLUMNS) for result in results)
    show_tokens = any(result.any_present(TOKEN_COLUMNS) for result in results)
    show_cost = any(result.has("cost_usd") for result in results)

    def tokens_text(result: Result) -> str:
        return (
            f"{format_int(result.metric('prompt_tokens_total'))} / "
            f"{format_int(result.metric('completion_tokens_total'))}"
        )

    def cost_text(result: Result) -> str:
        return format_number(result.metric("cost_usd"), digits=2)

    # Markdown rows carry the same numbers; the best cell is bold.
    md_header = ["Model label", *columns[1:]]
    md_rows: list[list[str]] = []
    for index, result in enumerate(results):
        row = [result.label]
        for key, _header in QUALITY_COLUMNS:
            text = format_pct(result.metric(key))
            row.append(f"**{text}**" if quality_best[key][index] else text)
        if show_passes:
            row.append(_passes_text(result))
        avg_text = format_number(result.metric("avg_latency_ms"))
        row.append(f"**{avg_text}**" if avg_best[index] else avg_text)
        if show_tokens:
            row.append(tokens_text(result))
        if show_cost:
            text = cost_text(result)
            row.append(f"**{text}**" if cost_best[index] else text)
        md_rows.append(row)

    lower_is_better = {"Avg latency ms", "Cost USD"}
    lines = [
        '<table class="headline">',
        "<caption>Headline metrics (best value per column in bold)</caption>",
        "<thead>",
        "<tr>",
    ]
    for header in columns:
        hint = " (lower is better)" if header in lower_is_better else ""
        lines.append(f'<th scope="col">{escape(header)}{escape(hint)}</th>')
    lines.extend(["</tr>", "</thead>", "<tbody>"])
    for index, result in enumerate(results):
        colour = BAR_COLOURS[index % len(BAR_COLOURS)]
        cells = [f"<td>{escape(result.label)}</td>"]
        for key, _header in QUALITY_COLUMNS:
            cells.append(_pct_cell(result.metric(key), quality_best[key][index], colour))
        if show_passes:
            cells.append(_cell(_passes_text(result), False))
        cells.append(_cell(format_number(result.metric("avg_latency_ms")), avg_best[index]))
        if show_tokens:
            cells.append(_cell(tokens_text(result), False))
        if show_cost:
            cells.append(_cell(cost_text(result), cost_best[index]))
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines), md_header, md_rows


def _passes_text(result: Result) -> str:
    has_all = result.has("pass_all_pct")
    has_any = result.has("pass_any_pct")
    if not has_all and not has_any:
        return DASH
    return (
        f"{format_pct(result.metric('pass_all_pct'))} / "
        f"{format_pct(result.metric('pass_any_pct'))}"
    )


def _group_stats(result: Result, groups: dict[str, str]) -> dict[str, list[int]]:
    """group -> [n, correct] for one model."""
    stats: dict[str, list[int]] = {}
    for case in result.cases:
        if not isinstance(case, dict):
            continue
        group = groups.get(str(case.get("id")), UNKNOWN_GROUP)
        bucket = stats.setdefault(group, [0, 0])
        bucket[0] += 1
        if _case_correct(case):
            bucket[1] += 1
    return stats


def render_group_table(
    results: list[Result], groups: dict[str, str], group_by: str
) -> tuple[str, list[str], list[list[str]]]:
    """Per-group class accuracy table; groups keep first-appearance order."""
    per_model = [_group_stats(result, groups) for result in results]
    order: list[str] = []
    for stats in per_model:
        order.extend(group for group in stats if group not in order)
    first = per_model[0] if per_model else {}

    md_header = [group_by, "n", *(result.label for result in results)]
    md_rows: list[list[str]] = []
    html_rows: list[str] = []
    for group in order:
        n = first.get(group, [0])[0]
        md_row = [group, str(n)]
        cells = [f"<td>{escape(group)}</td>", f'<td class="n">{escape(n)}</td>']
        for index in range(len(results)):
            entry = per_model[index].get(group)
            if entry is None or entry[0] == 0:
                md_row.append(DASH)
                cells.append(f"<td>{DASH}</td>")
                continue
            count, correct = entry
            pct = round(100.0 * correct / count, 1)
            md_row.append(format_pct(pct))
            colour = BAR_COLOURS[index % len(BAR_COLOURS)]
            cells.append(_pct_cell(pct, False, colour))
        md_rows.append(md_row)
        html_rows.append("<tr>" + "".join(cells) + "</tr>")

    lines = ['<table class="groups">']
    lines.append(
        f"<caption>Class accuracy % by {escape(group_by)} (n = cases in the first run)"
        "</caption>"
    )
    lines.append("<thead><tr>")
    lines.append(f'<th scope="col">{escape(group_by)}</th><th scope="col">n</th>')
    for result in results:
        lines.append(f'<th scope="col">{escape(result.label)}</th>')
    lines.extend(["</tr></thead>", "<tbody>"])
    lines.extend(html_rows)
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines), md_header, md_rows


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------


def _run_details(result: Result) -> str:
    """One footnote bullet per run: its label and, when present, the model id.

    Deliberately nothing else: the page is published, so base URLs, hostnames,
    file paths and per-case data never reach it.
    """
    model = result.run.get("model")
    line = f"<strong>{escape(result.label)}</strong>"
    if isinstance(model, str) and model:
        line += f": model id {escape(model)}"
    return f"<li>{line}</li>"


def render_html(
    results: list[Result],
    *,
    title: str,
    report_date: date,
    group_table: str | None = None,
) -> str:
    case_count = None
    if results:
        first_total = results[0].metric("total")
        if _is_number(first_total):
            case_count = format_int(first_total)

    headline_html, _md_header, _md_rows = render_headline(results)

    body: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title>",
        f"<style>\n{STYLE}\n</style>",
        "</head>",
        "<body>",
        f"<h1>{escape(title)}</h1>",
        '<p class="meta">'
        f"Generated {report_date.isoformat()} (UTC)"
        + (f" · {case_count} evaluation cases" if case_count is not None else "")
        + "</p>",
        "<h2>Headline</h2>",
        headline_html,
    ]
    if group_table is not None:
        body.extend(["<h2>By group</h2>", group_table])
    details = [_run_details(result) for result in results]
    body.append('<div class="footnote">')
    body.append(f"<p>{escape(FOOTNOTE_TEXT)}</p>")
    if details:
        body.extend(["<ul>", *details, "</ul>"])
    body.append("</div>")
    body.extend(["</body>", "</html>"])
    return "\n".join(body) + "\n"


def render_markdown(
    results: list[Result],
    *,
    title: str,
    report_date: date,
    group_table: tuple[list[str], list[list[str]]] | None = None,
    group_by: str | None = None,
) -> str:
    _html, md_header, md_rows = render_headline(results)
    lines = [f"# {title}", ""]
    case_count = results[0].metric("total") if results else None
    meta = f"Generated {report_date.isoformat()} (UTC)"
    if _is_number(case_count):
        meta += f" · {format_int(case_count)} evaluation cases"
    lines.extend([meta, "", "## Headline", ""])
    lines.extend(_markdown_table(md_header, md_rows))
    if group_table is not None:
        header, rows = group_table
        label = group_by or "group"
        lines.extend(["", f"## Class accuracy % by {label}", ""])
        lines.extend(_markdown_table(header, rows))
    lines.extend(["", "---", "", FOOTNOTE_TEXT, ""])
    return "\n".join(lines)


def _markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(cell(value) for value in header) + " |"]
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_pair(value: str) -> tuple[str, str]:
    name, sep, label = value.partition("=")
    if not sep or not name.strip() or not label.strip():
        raise ValueError(f"--results expects NAME=LABEL, got {value!r}")
    return name.strip(), label.strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.compare_report",
        description=(
            "Render a self-contained HTML page comparing eval runs "
            "(aggregate numbers only; no case data)."
        ),
    )
    parser.add_argument(
        "--results",
        action="append",
        required=True,
        metavar="NAME=LABEL",
        help="Results file name and its display label (repeatable, keeps the given order).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=EVAL_RESULTS_DIR,
        help=f"Directory holding NAME.json results files (default: {EVAL_RESULTS_DIR}).",
    )
    parser.add_argument("--out", type=Path, required=True, help="HTML output path.")
    parser.add_argument(
        "--inputs",
        type=Path,
        default=None,
        help="Inputs JSONL used for the group table (required with --group-by).",
    )
    parser.add_argument(
        "--group-by",
        default=None,
        metavar="KEY",
        help="Metadata key to group cases by (requires inputs; enable --inputs).",
    )
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="Also write the tables as GitHub markdown to this path.",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Generation date YYYY-MM-DD (default: today in UTC; for deterministic output).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.group_by and not args.inputs:
        parser.error("--group-by requires --inputs FILE")

    try:
        pairs = [_parse_pair(value) for value in args.results]
    except ValueError as exc:
        parser.error(str(exc))

    try:
        report_date = _parse_date(args.date) if args.date else datetime.now(UTC).date()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    results: list[Result] = []
    try:
        for name, label in pairs:
            results.append(load_result(name, label, args.results_dir))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    groups: dict[str, str] | None = None
    if args.group_by:
        try:
            groups = load_groups(args.inputs, args.group_by)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    group_html: str | None = None
    markdown_groups: tuple[list[str], list[list[str]]] | None = None
    if groups is not None:
        group_html, md_header, md_rows = render_group_table(results, groups, args.group_by)
        markdown_groups = (md_header, md_rows)

    page = render_html(
        results,
        title=args.title,
        report_date=report_date,
        group_table=group_html,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(page.encode("utf-8"))

    if args.markdown is not None:
        markdown = render_markdown(
            results,
            title=args.title,
            report_date=report_date,
            group_table=markdown_groups,
            group_by=args.group_by,
        )
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_bytes(markdown.encode("utf-8"))

    print(f"wrote {args.out}" + (f" and {args.markdown}" if args.markdown else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
