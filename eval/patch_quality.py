#!/usr/bin/env python3
"""Static, offline patch-quality heuristic for o11y-alert-tuner responses.

The grader (``eval/grader.py``) only says whether a patch is *valid*.  This
module asks the cheaper question of whether it looks like a *sensible fix* for
the diagnosed class: does it change something, keep the metrics it alerts on,
keep its comparison, avoid raising severity, actually damp sensitivity for
flapping/noisy rules, repair dead rules structurally, and stay close to the
original expression.

Everything here is deterministic and string-based: no metric history, no model,
no network.  Results are therefore indicative, not authoritative; the real
check is replaying the rule against metric history (``scripts/replay.py``).

Usage::

    python -m eval.patch_quality --results eval/results/<name>.json \\
        --inputs data/eval_inputs.jsonl
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.promql import (  # noqa: E402
    DURATION_PATTERN,
    _tokenize,  # noqa: SLF001 - reuse the PromQL lexer instead of duplicating it
)

__all__ = [
    "CHECKS",
    "CLASS_CHECKS",
    "METRIC_OK_METRIC",
    "PatchQuality",
    "format_results_report",
    "main",
    "rescore_results",
    "score_patch",
]

SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}
_HEALTHY = "healthy"
_DAMPING_CLASSES = frozenset({"flapping", "noisy"})

# Control tokens the shared regex lexer emits as IDENT (functions never are:
# they always carry a ``(``) or as PUNCT.
_KEYWORDS = frozenset(
    {
        "by",
        "without",
        "on",
        "ignoring",
        "group_left",
        "group_right",
        "and",
        "or",
        "unless",
        "bool",
        "offset",
        "inf",
        "nan",
    }
)
_AGGREGATORS = frozenset({"sum", "min", "max", "avg", "count", "group", "stddev", "stdvar"})
_GROUPING = frozenset({"by", "without", "on", "ignoring", "group_left", "group_right"})
_MATCHER_OPS = frozenset({"=", "!=", "=~", "!~"})
_TOP_LEVEL_COMPARISONS = frozenset({">", "<", ">=", "<=", "==", "!="})
_DURATION_UNITS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "y": 31536000}
_DURATION_PIECE = re.compile(r"(\d+)(ms|s|m|h|d|w|y)")
_METRIC_IDENT = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")

# call guards are matched as substrings (lower-case), keyword guards as tokens
_GUARD_CALLS = (
    "clamp_min(",
    "avg_over_time(",
    "max_over_time(",
    "min_over_time(",
    "sum_over_time(",
)
_GUARD_KEYWORDS = ("unless", "and")

CHECKS = (
    "changes_something",
    "same_metrics",
    "comparison_kept",
    "severity_not_raised",
    "damps_sensitivity",
    "fixes_dead",
    "minimal_change",
)

# which checks apply, per classification
CLASS_CHECKS: dict[str, tuple[str, ...]] = {
    "flapping": (
        "changes_something",
        "same_metrics",
        "comparison_kept",
        "severity_not_raised",
        "damps_sensitivity",
        "minimal_change",
    ),
    "noisy": (
        "changes_something",
        "same_metrics",
        "comparison_kept",
        "severity_not_raised",
        "damps_sensitivity",
        "minimal_change",
    ),
    "dead": (
        "changes_something",
        "comparison_kept",
        "severity_not_raised",
        "fixes_dead",
        "minimal_change",
    ),
    "healthy": (),
}

# summary key for the run-level metric; also the Markdown column name
METRIC_OK_METRIC = "patch_ok_pct"


class PatchQuality(NamedTuple):
    """Result of :func:`score_patch` (``to_dict`` gives the documented shape)."""

    applicable: bool
    checks: dict[str, bool]
    all_ok: bool
    score: float
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "applicable": self.applicable,
            "checks": dict(self.checks),
            "all_ok": self.all_ok,
            "score": self.score,
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _normalise(expr: str) -> str:
    return " ".join(expr.split())


def _parse_duration(text: str) -> float | None:
    """Prometheus duration (``5m``, ``1h30m``) to seconds; None if invalid."""
    if not isinstance(text, str) or not text or not DURATION_PATTERN.fullmatch(text):
        return None
    total = 0.0
    position = 0
    for match in _DURATION_PIECE.finditer(text):
        if match.start() != position:
            return None
        total += int(match.group(1)) * _DURATION_UNITS[match.group(2)]
        position = match.end()
    return total if position == len(text) else None


def _tokens(expr: str) -> list[tuple[str, str]]:
    if not isinstance(expr, str) or not expr.strip():
        return []
    tokens, _issues = _tokenize(expr)
    return [(token.kind, token.value) for token in tokens]


def _closing(tokens: Sequence[tuple[str, str]], start: int) -> int | None:
    """Index of the bracket closing ``tokens[start]`` (or None)."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    opener = tokens[start][1]
    closer = pairs[opener]
    depth = 0
    for index in range(start, len(tokens)):
        kind, value = tokens[index]
        if kind != "PUNCT":
            continue
        if value == opener:
            depth += 1
        elif value == closer:
            depth -= 1
            if depth == 0:
                return index
    return None


def _inside_brackets(
    tokens: Sequence[tuple[str, str]], *, selectors_count: bool = False
) -> list[bool]:
    """Flag every token nested in ``()`` or ``[]`` (and ``{}`` if requested)."""
    openers = "([{" if selectors_count else "(["
    closers = ")]}" if selectors_count else ")]"
    depth = 0
    flags: list[bool] = []
    for kind, value in tokens:
        if kind == "PUNCT" and value in openers:
            flags.append(True)
            depth += 1
        elif kind == "PUNCT" and value in closers:
            depth = max(depth - 1, 0)
            flags.append(False)
        else:
            flags.append(depth > 0)
    return flags


def _grouping_label_positions(tokens: Sequence[tuple[str, str]]) -> set[int]:
    """Token positions inside a ``by``/``without``/``on``/... label list."""
    positions: set[int] = set()
    index = 0
    while index < len(tokens):
        kind, value = tokens[index]
        following = tokens[index + 1][1] if index + 1 < len(tokens) else ""
        if kind == "IDENT" and value in _GROUPING and following == "(":
            close = _closing(tokens, index + 1)
            if close is not None:
                positions.update(range(index + 2, close))
                index = close + 1
                continue
        index += 1
    return positions


def metric_names(expr: str) -> list[str]:
    """Metric identifiers in ``expr``, in order of appearance.

    Label names, ``by``/``without``/``on``/``ignoring``/``group_*`` label
    lists, keywords, aggregators and anything called as a function are not
    metrics.
    """
    tokens = _tokens(expr)
    grouping_labels = _grouping_label_positions(tokens)
    names: list[str] = []
    for index, (kind, value) in enumerate(tokens):
        if kind != "IDENT" or value in _KEYWORDS or value in _AGGREGATORS:
            continue
        if _METRIC_IDENT.fullmatch(value) is None:
            continue
        following = tokens[index + 1][1] if index + 1 < len(tokens) else ""
        if following == "(":
            continue
        if index in grouping_labels:
            continue
        if (
            index + 1 < len(tokens)
            and tokens[index + 1][0] == "OP"
            and tokens[index + 1][1] in _MATCHER_OPS
        ):
            continue
        names.append(value)
    return names


def range_windows(expr: str) -> list[float]:
    """Range-selector windows in seconds (``[5m]`` -> 300.0)."""
    tokens = _tokens(expr)
    windows: list[float] = []
    for index, (kind, value) in enumerate(tokens):
        if kind != "PUNCT" or value != "[":
            continue
        close = _closing(tokens, index)
        if close is None:
            continue
        text = "".join(inner for _kind, inner in tokens[index + 1 : close])
        piece = text.split(":", 1)[0]
        seconds = _parse_duration(piece)
        if seconds is not None:
            windows.append(seconds)
    return windows


def comparison_operators(expr: str) -> list[tuple[int, str]]:
    """Top-level comparison operators as ``(token index, operator)`` pairs.

    Comparisons nested in any bracket (``()``, ``[]``, ``{}``) are ignored.
    """
    tokens = _tokens(expr)
    outside = _inside_brackets(tokens, selectors_count=True)
    return [
        (index, value)
        for index, (kind, value) in enumerate(tokens)
        if kind == "OP" and value in _TOP_LEVEL_COMPARISONS and not outside[index]
    ]


def _top_level_threshold(expr: str) -> tuple[str, float] | None:
    """``(operator, value)`` for the top-level comparison with a numeric threshold."""
    tokens = _tokens(expr)
    outside = _inside_brackets(tokens, selectors_count=True)
    chosen: tuple[str, float] | None = None
    for index, operator in comparison_operators(expr):
        if index + 1 >= len(tokens):
            continue
        next_kind, next_value = tokens[index + 1]
        if next_kind != "NUMBER" or outside[index] or outside[index + 1]:
            continue
        try:
            chosen = (operator, float(next_value))
        except ValueError:  # pragma: no cover - NUMBER tokens always parse
            continue
    return chosen


# --------------------------------------------------------------------------- #
# the scorer
# --------------------------------------------------------------------------- #
def _original_rule(alert_rule: Mapping[str, Any]) -> dict[str, Any]:
    labels = alert_rule.get("labels")
    severity = labels.get("severity") if isinstance(labels, Mapping) else None
    return {
        "expr": alert_rule.get("expr") if isinstance(alert_rule.get("expr"), str) else None,
        "for": alert_rule.get("for") if isinstance(alert_rule.get("for"), str) else None,
        "severity": severity if isinstance(severity, str) else None,
    }


def score_patch(alert_rule: Mapping[str, Any], payload: Mapping[str, Any] | None) -> PatchQuality:
    """Heuristically score the patch in ``payload`` against the original rule."""
    notes: list[str] = []
    payload = payload if isinstance(payload, Mapping) else {}
    classification = payload.get("classification")
    patch = payload.get("patch")

    if classification == _HEALTHY:
        notes.append("healthy classification: no patch is expected")
        return PatchQuality(False, {}, True, 1.0, notes)
    if patch is None:
        notes.append("no patch proposed")
        return PatchQuality(False, {}, True, 1.0, notes)
    if not isinstance(patch, Mapping):
        notes.append("patch is not an object")
        return PatchQuality(False, {}, True, 1.0, notes)

    original = _original_rule(alert_rule if isinstance(alert_rule, Mapping) else {})
    original_expr = original["expr"]
    patched_expr = patch.get("expr") if isinstance(patch.get("expr"), str) else None
    patched_for = patch.get("for") if isinstance(patch.get("for"), str) else None
    patched_severity = patch.get("severity") if isinstance(patch.get("severity"), str) else None

    expr_changed = (
        original_expr is not None
        and patched_expr is not None
        and (_normalise(original_expr) != _normalise(patched_expr))
    )
    for_changed = (
        original["for"] is not None
        and patched_for is not None
        and (_parse_duration(original["for"]) != _parse_duration(patched_for))
    )
    severity_changed = (
        original["severity"] is not None
        and patched_severity is not None
        and (original["severity"] != patched_severity)
    )

    checks: dict[str, bool] = {}

    # 1. changes_something
    checks["changes_something"] = bool(expr_changed or for_changed or severity_changed)
    if not checks["changes_something"]:
        notes.append("patch leaves expr, for and severity unchanged")

    # 2. same_metrics (skipped for dead rules, which may legitimately fix a typo)
    if classification != "dead":
        if original_expr is None or patched_expr is None:
            checks["same_metrics"] = False
            notes.append("cannot compare metrics: missing expr")
        else:
            dropped = [
                name
                for name in metric_names(original_expr)
                if name not in set(metric_names(patched_expr))
            ]
            checks["same_metrics"] = not dropped
            if dropped:
                notes.append(f"patched expr drops metric(s): {', '.join(sorted(set(dropped)))}")

    # 3. comparison_kept
    if original_expr is not None and comparison_operators(original_expr):
        kept = patched_expr is not None and bool(comparison_operators(patched_expr))
        checks["comparison_kept"] = kept
        if not kept:
            notes.append("patched expr lost the top-level comparison operator")

    # 4. severity_not_raised
    original_severity = original["severity"]
    if original_severity is not None and patched_severity is not None:
        original_rank = SEVERITY_RANK.get(original_severity)
        patched_rank = SEVERITY_RANK.get(patched_severity)
        if original_rank is None or patched_rank is None:
            checks["severity_not_raised"] = False
            notes.append("unknown severity in rule or patch")
        else:
            checks["severity_not_raised"] = patched_rank <= original_rank
            if patched_rank > original_rank:
                notes.append(f"severity raised {original_severity} -> {patched_severity}")
            elif patched_rank < original_rank:
                notes.append(
                    f"severity downgraded {original_severity} -> {patched_severity} "
                    "(open_pr gates downgrades separately)"
                )

    # 5. damps_sensitivity
    if classification in _DAMPING_CLASSES:
        reasons: list[str] = []
        original_for = _parse_duration(original["for"] or "")
        patched_for_seconds = _parse_duration(patched_for or "")
        if (
            original_for is not None
            and patched_for_seconds is not None
            and patched_for_seconds > original_for
        ):
            reasons.append("for increased")
        if original_expr is not None and patched_expr is not None:
            original_windows = range_windows(original_expr)
            patched_windows = range_windows(patched_expr)
            if (
                patched_windows
                and original_windows
                and max(patched_windows) > max(original_windows)
            ):
                reasons.append("range window widened")
            before = _top_level_threshold(original_expr)
            after = _top_level_threshold(patched_expr)
            if before is not None and after is not None and before[0] == after[0]:
                operator, old_value = before
                new_value = after[1]
                if operator in {">", ">="} and new_value > old_value:
                    reasons.append(f"threshold raised {old_value} -> {new_value}")
                elif operator in {"<", "<="} and new_value < old_value:
                    reasons.append(f"threshold lowered {old_value} -> {new_value}")
            for label, added in _added_guards(original_expr, patched_expr):
                if added:
                    reasons.append(f"guard added: {label}")
        checks["damps_sensitivity"] = bool(reasons)
        if reasons:
            notes.append("damps sensitivity via " + ", ".join(reasons))
        else:
            notes.append(
                "no damping: for/range/threshold unchanged and no guard added "
                "(severity-only changes do not count)"
            )

    # 6. fixes_dead
    if classification == "dead":
        checks["fixes_dead"] = bool(expr_changed)
        if not checks["fixes_dead"]:
            notes.append("dead rule needs an expr change; for/severity alone cannot fix it")

    # 7. minimal_change
    if original_expr is None or patched_expr is None:
        checks["minimal_change"] = False
        notes.append("cannot compare expressions: missing expr")
    elif not expr_changed:
        checks["minimal_change"] = True
    else:
        original_tokens = [value for _kind, value in _tokens(original_expr)]
        patched_tokens = [value for _kind, value in _tokens(patched_expr)]
        ratio = difflib.SequenceMatcher(None, original_tokens, patched_tokens).ratio()
        checks["minimal_change"] = ratio >= 0.5
        if not checks["minimal_change"]:
            notes.append(f"expr rewritten almost from scratch (token similarity {ratio:.2f})")

    ordered = {name: True for name in CHECKS}
    ordered.update(checks)
    for name in CLASS_CHECKS[classification]:
        ordered.setdefault(name, False)
    ordered = {name: ordered[name] for name in CHECKS if name in CLASS_CHECKS[classification]}
    score = sum(ordered.values()) / len(ordered) if ordered else 1.0
    all_ok = all(ordered.values())
    failures = [name for name, ok in ordered.items() if not ok]
    if failures:
        notes.append("failing checks: " + ", ".join(failures))
    return PatchQuality(True, ordered, all_ok, round(score, 4), notes)


def _added_guards(original_expr: str, patched_expr: str) -> list[tuple[str, bool]]:
    """``(guard label, present in the patch but not the original)`` pairs."""
    original_lower = original_expr.lower()
    patched_lower = patched_expr.lower()
    added = [(call, call in patched_lower and call not in original_lower) for call in _GUARD_CALLS]
    for keyword in _GUARD_KEYWORDS:
        added.append(
            (
                keyword,
                _has_keyword(patched_expr, keyword) and not _has_keyword(original_expr, keyword),
            )
        )
    return added


def _has_keyword(expr: str, keyword: str) -> bool:
    """True when ``keyword`` appears as a standalone PromQL token."""
    return any(kind == "IDENT" and value == keyword for kind, value in _tokens(expr))


# --------------------------------------------------------------------------- #
# results-file re-scoring
# --------------------------------------------------------------------------- #
def _record_index(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for position, record in enumerate(records):
        record_id = record.get("id")
        if record_id is not None:
            index[str(record_id)] = record
        index.setdefault(str(position), record)
    return index


def _quality_for(
    alert_rule: Mapping[str, Any],
    predicted: Mapping[str, Any] | None,
    expected_classification: str | None,
) -> PatchQuality:
    if expected_classification == _HEALTHY:
        # Same convention as run_eval: healthy alerts are not scored here.
        return score_patch(alert_rule, {"classification": _HEALTHY, "patch": None})
    if predicted is None:
        return PatchQuality(False, {}, False, 0.0, ["no graded response"])
    return score_patch(alert_rule or {}, predicted)


def rescore_results(
    results: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Re-score every case of a ``run_eval`` results payload."""
    index = _record_index(records)
    per_case: list[dict[str, Any]] = []
    counter: Counter[str] = Counter()
    denominator = 0
    ok_count = 0
    for position, case in enumerate(results.get("cases") or []):
        expected = (case.get("expected") or {}).get("classification")
        record = index.get(str(case.get("id")))
        if record is None:
            record = index.get(str(position), {})
        alert_rule = (record.get("input") or {}).get("alert_rule") or {}
        expected = expected or (record.get("metadata") or {}).get("expected_classification")
        quality = _quality_for(alert_rule, case.get("predicted"), expected)
        per_case.append({"id": case.get("id"), **quality.to_dict()})
        if expected == _HEALTHY or expected is None:
            continue
        denominator += 1
        if quality.all_ok:
            ok_count += 1
        else:
            for name, ok in quality.checks.items():
                if not ok:
                    counter[name] += 1
    return {
        "patch_ok_count": ok_count,
        "patch_ok_total": denominator,
        "patch_ok_pct": round(100.0 * ok_count / denominator, 1) if denominator else 0.0,
        "failure_histogram": dict(counter.most_common()),
        "cases": per_case,
    }


def format_results_report(
    name: str, rescored: Mapping[str, Any], *, results_path: str | None = None
) -> str:
    lines = [
        f"Patch OK: {rescored['patch_ok_pct']:.1f}%"
        f" ({rescored['patch_ok_count']}/{rescored['patch_ok_total']} non-healthy cases)"
    ]
    if results_path:
        lines[0] += f" - {name} ({results_path})"
    elif name:
        lines[0] += f" - {name}"
    failing: list[dict[str, Any]] = [
        case for case in rescored["cases"] if case["applicable"] and not case["all_ok"]
    ]
    if not failing:
        lines.append("no failing checks")
        return "\n".join(lines)
    lines.append(f"failing checks (a case can fail several): {len(failing)} case(s)")
    for check, count in rescored["failure_histogram"].items():
        lines.append(f"  {count:4d}  {check}")
    lines.append("cases:")
    for case in failing:
        failed = ", ".join(name for name, ok in case["checks"].items() if not ok)
        lines.append(f"  {case['id']}: {failed}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Re-score the static patch-quality metric of an eval/results/*.json file "
            "and print the failing-checks histogram."
        )
    )
    parser.add_argument("--results", type=Path, required=True, help="Results JSON.")
    parser.add_argument(
        "--inputs",
        type=Path,
        default=None,
        help="Eval JSONL with the original inputs (e.g. data/eval_inputs.jsonl).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.results.is_file():
        print(f"error: results file not found: {args.results}", file=sys.stderr)
        return 2
    try:
        results = json.loads(args.results.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read results file: {exc}", file=sys.stderr)
        return 2
    if not isinstance(results, dict) or not isinstance(results.get("cases"), list):
        print("error: results file has no per-case 'cases' list", file=sys.stderr)
        return 2

    records: list[dict[str, Any]] = []
    if args.inputs is not None:
        if not args.inputs.is_file():
            print(f"error: inputs file not found: {args.inputs}", file=sys.stderr)
            return 2
        from alert_tuner.io import read_jsonl

        records = read_jsonl(args.inputs)

    rescored = rescore_results(results, records)
    name = str((results.get("run") or {}).get("name") or args.results.stem)
    print(format_results_report(name, rescored, results_path=str(args.results)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
