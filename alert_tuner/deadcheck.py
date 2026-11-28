"""Deterministic "can this alert ever fire?" detector, at selector level.

Dead alerts are not decidable from firing statistics: a rule can be silence for
months because one operand of it refers to a metric or a label selector that
matches no series at all.  This module answers the structural question instead:
for every instant/range vector selector of a PromQL expression, ask how many
series it matches over the last three days, then explain what an empty selector
means for the expression as a whole.

Three failure shapes are distinguished:

* ``metric_absent`` -- the metric name has no series at all; in a vector
  combination (``+``, ``/``, ``and``, ``*`` ...) one empty operand silences the
  entire expression;
* ``selector_matches_nothing`` -- the metric exists but the label selector
  matches none of its series (often a typo, or an error-state metric that only
  exists while the failure occurs);
* ``unknown`` -- the series count could not be established.

The default backend is the read-only ``/api/v1/series`` endpoint of a Prometheus-
compatible query API (Prometheus or VictoriaMetrics); everything is injectable so
the tests never touch the network.

Usage::

    from alert_tuner.deadcheck import check_expression, victoriametrics_series_count

    finding = check_expression(expr, victoriametrics_series_count("http://localhost:18428"))
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from alert_tuner.promql import _tokenize

__all__ = [
    "ABSENT_FUNCTIONS",
    "LOOKBACK",
    "LOOKBACK_DAYS",
    "Finding",
    "Selector",
    "SelectorFinding",
    "check_expression",
    "explain_finding",
    "extract_selectors",
    "http_series_count",
    "read_any_series",
    "victoriametrics_series_count",
]

SeriesCount = Callable[[str], "int | None"]

LOOKBACK_DAYS = 3
"""History window (in days) used for every series-count probe."""

LOOKBACK = f"{LOOKBACK_DAYS}d"
"""The same window, as a PromQL duration (for messages and documentation)."""

SECONDS_PER_DAY = 86400

ABSENT_FUNCTIONS = frozenset({"absent", "absent_over_time"})
"""Functions whose argument is *expected* to match no series."""

# Operators for which one empty operand makes the whole expression empty.
# Comparisons, ``or`` and ``unless`` are not included: they do not need both sides.
SILENCING_OPERATORS = frozenset({"+", "-", "*", "/", "%", "^", "and"})

_MATCHER_OPS = frozenset({"=", "!=", "=~", "!~"})
_GROUPING = frozenset({"by", "without", "on", "ignoring", "group_left", "group_right"})
# Control tokens that can never denote a metric (see eval.patch_quality).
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
# absence probes and scalar constructors do not read series
_NON_READING_FUNCTIONS = ABSENT_FUNCTIONS | frozenset(
    {"vector", "scalar", "time", "pi", "label_replace", "label_join"}
)

# verdicts
CAN_FIRE = "can_fire"
DEAD_METRIC_ABSENT = "dead_metric_absent"
DEAD_SELECTOR_NO_MATCH = "dead_selector_no_match"
UNKNOWN = "unknown"

# per-selector statuses
OK = "ok"
METRIC_ABSENT = "metric_absent"
SELECTOR_MATCHES_NOTHING = "selector_matches_nothing"

COUNTER_HINT = (
    "counters that have no series until their first event: "
    "wrap the numerator in (... or vector(0))"
)
ERROR_STATE_HINT = (
    "the label selector matches none of the existing series; verify it is not an "
    "error-state metric that only exists while the failure occurs"
)


@dataclass(frozen=True)
class Selector:
    """One instant or range vector selector found in a PromQL expression."""

    metric: str | None
    matchers: str
    text: str
    in_absent: bool = False


@dataclass(frozen=True)
class SelectorFinding:
    """Series-check result for one selector."""

    selector: Selector
    status: str
    series_count: int | None
    explain: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "selector": self.selector.text,
            "metric": self.selector.metric,
            "status": self.status,
            "series_count": self.series_count,
            "explain": self.explain,
        }


@dataclass(frozen=True)
class Finding:
    """Overall verdict for one expression."""

    verdict: str
    explain: str
    selectors: tuple[SelectorFinding, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "explain": self.explain,
            "selectors": [item.to_dict() for item in self.selectors],
        }


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def _matching(tokens: Any, start: int, open_value: str, close_value: str) -> int | None:
    depth = 0
    for index in range(start, len(tokens)):
        value = tokens[index].value
        if value == open_value:
            depth += 1
        elif value == close_value:
            depth -= 1
            if depth == 0:
                return index
    return None


def _render_metric_selector(metric: str | None, matchers: list[str]) -> tuple[str | None, str]:
    """Metric plus matchers; a literal ``__name__="..."`` matcher names the metric."""
    name = metric
    kept: list[str] = []
    for matcher in matchers:
        operator, separator, value = matcher.partition("=")
        if not separator or operator.strip() != "__name__":
            kept.append(matcher)
            continue
        negated = value.startswith("~")
        literal = value[1:] if negated else value
        if name is None and not negated and literal.startswith('"') and literal.endswith('"'):
            name = literal[1:-1]
            continue
        kept.append(matcher)
    return name, ", ".join(kept)


def _label_list_positions(tokens: Any) -> set[int]:
    """Token positions that are grouping label names (``by``/``on``/``group_*``)."""
    positions: set[int] = set()
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.kind == "IDENT" and token.value in _GROUPING:
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if following is not None and following.value == "(":
                close = _matching(tokens, index + 1, "(", ")")
                if close is not None:
                    positions.update(range(index + 1, close + 1))
                    index = close + 1
                    continue
        index += 1
    return positions


def extract_selectors(expr: str) -> list[Selector]:
    """Every instant/range vector selector in ``expr``, in order of appearance.

    Range suffixes, subqueries and ``offset`` are stripped; ``matchers`` holds the
    label matchers (without the braces, verbatim) and ``metric`` the metric name
    (``None`` for a bare ``{...}`` selector).  ``in_absent`` marks selectors that
    are the argument of ``absent(...)`` / ``absent_over_time(...)``.
    """
    if not isinstance(expr, str) or not expr.strip():
        return []
    tokens, _issues = _tokenize(expr)
    grouping_labels = _label_list_positions(tokens)

    selectors: list[Selector] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        matchers: list[str] | None = None
        end = index

        if token.kind == "PUNCT" and token.value == "{":
            close = _matching(tokens, index, "{", "}")
            matchers = _matcher_texts(tokens, index + 1, close)
            end = len(tokens) - 1 if close is None else close
            selectors.append(_build_selector(None, matchers, tokens, index, end))
            index = end + 1
            continue

        if token.kind == "IDENT" and _is_metric_token(tokens, index, grouping_labels):
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if following is not None and following.kind == "PUNCT" and following.value == "{":
                close = _matching(tokens, index + 1, "{", "}")
                matchers = _matcher_texts(tokens, index + 2, close)
                end = len(tokens) - 1 if close is None else close
            selectors.append(_build_selector(token.value, matchers or [], tokens, index, end))
            index = end + 1
            continue

        index += 1

    return selectors


def _build_selector(
    metric: str | None,
    matchers: list[str],
    tokens: Any,
    start: int,
    end: int,
) -> Selector:
    name, inner = _render_metric_selector(metric, matchers)
    text = name if not inner else (f"{name}{{{inner}}}" if name else f"{{{inner}}}")
    return Selector(
        metric=name,
        matchers=inner,
        text=text,
        in_absent=_in_absent_argument(tokens, start),
    )


def _matcher_texts(tokens: Any, start: int, close: int | None) -> list[str]:
    if close is None:
        close = len(tokens)
    groups: list[str] = []
    current: list[str] = []
    for token in tokens[start:close]:
        if token.kind == "PUNCT" and token.value == ",":
            if current:
                groups.append(_join_matcher(current))
            current = []
            continue
        current.append(token.value)
    if current:
        groups.append(_join_matcher(current))
    return [group for group in groups if group]


def _join_matcher(values: list[str]) -> str:
    """Re-assemble one matcher verbatim (label names, operators and strings)."""
    return "".join(values).strip()


def _is_metric_token(tokens: Any, index: int, grouping_labels: set[int]) -> bool:
    kind = tokens[index].kind
    value = tokens[index].value
    if kind != "IDENT":
        return False
    if value.lower() in _KEYWORDS or value.lower() in _AGGREGATORS:
        return False
    if index in grouping_labels:
        return False
    previous = tokens[index - 1] if index > 0 else None
    if previous is not None and previous.kind == "IDENT" and previous.value.lower() in _GROUPING:
        return False
    following = tokens[index + 1] if index + 1 < len(tokens) else None
    # function call: never a metric
    if following is not None and following.kind == "PUNCT" and following.value == "(":
        return False
    # label name of a matcher: ident followed by a match operator
    if following is not None and following.kind == "OP" and following.value in _MATCHER_OPS:
        return False
    return True


def _in_absent_argument(tokens: Any, start: int) -> bool:
    """True when ``tokens[start]`` starts the argument of ``absent(...)``."""
    depth = 0
    index = start - 1
    while index >= 0:
        token = tokens[index]
        if token.kind == "PUNCT" and token.value in ")]}":
            depth += 1
        elif token.kind == "PUNCT" and token.value in "([{":
            if depth == 0:
                if token.value != "(":
                    return False
                previous = tokens[index - 1] if index > 0 else None
                return (
                    previous is not None
                    and previous.kind == "IDENT"
                    and previous.value.lower() in ABSENT_FUNCTIONS
                )
            depth -= 1
        index -= 1
    return False


# ---------------------------------------------------------------------------
# Expression shape
# ---------------------------------------------------------------------------


def _silent_operand_info(tokens: Any) -> tuple[bool, set[str]]:
    """Whether the expression combines operands, and with which operators.

    Binary operators are looked for at any parenthesis depth (aggregations hide
    them) but never inside a ``{...}`` selector or a ``[...]`` range, where
    ``=``/``=~`` and durations live.
    """
    operators: set[str] = set()
    selector_depth = 0
    for token in tokens:
        if token.kind == "PUNCT" and token.value in "{[":
            selector_depth += 1
            continue
        if token.kind == "PUNCT" and token.value in "}]":
            selector_depth = max(selector_depth - 1, 0)
            continue
        if selector_depth > 0:
            continue
        if token.kind == "OP" and token.value in SILENCING_OPERATORS:
            operators.add(token.value)
        elif token.kind == "IDENT" and token.value.lower() in SILENCING_OPERATORS:
            operators.add(token.value.lower())
    return bool(operators), operators


def _counter_hints(expr: str) -> dict[str, str]:
    """Metric name -> hint, for ``_total`` metrics inside rate-like functions."""
    hints: dict[str, str] = {}
    tokens, _issues = _tokenize(expr)
    for index, token in enumerate(tokens):
        if token.kind != "IDENT" or token.value.lower() not in {"rate", "irate", "increase"}:
            continue
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if following is None or following.value != "(":
            continue
        close = _matching(tokens, index + 1, "(", ")")
        end = len(tokens) if close is None else close
        depth = 0
        for inner in tokens[index + 2 : end]:
            if inner.kind == "PUNCT" and inner.value in "([{":
                depth += 1
                continue
            if inner.kind == "PUNCT" and inner.value in ")]}":
                depth = max(depth - 1, 0)
                continue
            if depth > 0:
                continue
            if inner.kind == "IDENT" and inner.value.lower().endswith("_total"):
                hints.setdefault(inner.value, COUNTER_HINT)
    return hints


def read_any_series(tokens: Any) -> bool:
    """True when the expression reads at least one series (or builds one).

    An expression made only of absent() probes and literals (``vector(0)``,
    ``abs(absent(up))``) is a probe, not an alert on live data: it cannot be
    judged dead, so callers report it as unknown.
    """
    grouping_labels = _label_list_positions(tokens)
    absent_depth = _absent_closure_depth(tokens)
    bracket_depth = 0
    for index, token in enumerate(tokens):
        inside_absent = absent_depth.get(bracket_depth, 0) > 0
        if token.kind == "PUNCT" and token.value in "([{":
            if not inside_absent and token.value in "{[":
                return True  # a selector, even a bare {__name__=~"..."}
            bracket_depth += 1
            continue
        if token.kind == "PUNCT" and token.value in ")]}":
            bracket_depth = max(bracket_depth - 1, 0)
            continue
        if token.kind != "IDENT" or inside_absent:
            continue
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if following is not None and following.kind == "PUNCT" and following.value == "(":
            name = token.value.lower()
            if name in _NON_READING_FUNCTIONS or name in _KEYWORDS:
                continue
            return True  # any other function reads series or builds a vector
        if index in grouping_labels:
            continue
        if _is_metric_token(tokens, index, grouping_labels):
            return True
    return False


def _absent_closure_depth(tokens: Any) -> dict[int, int]:
    """Plain-bracket depth inside each ``absent(`` / ``absent_over_time(`` call.

    Returns ``{depth: number_of_enclosing_absent_calls}`` for the depths that are
    inside at least one probe.
    """
    counts: dict[int, int] = {}
    for index, token in enumerate(tokens):
        if token.kind != "IDENT" or token.value.lower() not in ABSENT_FUNCTIONS:
            continue
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if following is None or following.value != "(":
            continue
        close = _matching(tokens, index + 1, "(", ")")
        end = len(tokens) - 1 if close is None else close
        depth = 0
        for inner in tokens[index + 1 : end + 1]:
            if inner.kind == "PUNCT" and inner.value in "([{":
                depth += 1
                counts[depth] = counts.get(depth, 0) + 1
            elif inner.kind == "PUNCT" and inner.value in ")]}":
                depth = max(depth - 1, 0)
    return counts


def _looks_like_error_state(selector: Selector) -> bool:
    """Heuristic: does the selector name an error/failure condition?"""
    normalized = selector.matchers.replace(" ", "").lower()
    name = (selector.metric or "").lower()
    return any(
        marker in candidate
        for candidate in (normalized, name)
        for marker in ("error", "fail", 'status=~"5')
    )


def _error_state_hint(selector: Selector) -> str:
    if _looks_like_error_state(selector):
        return (
            "the label selector matches none of the existing series; this looks like "
            "an error-state series that only exists while the failure occurs, which "
            "cannot alert on its own"
        )
    return ERROR_STATE_HINT


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------


def _cached_series_count(series_count: SeriesCount) -> SeriesCount:
    cache: dict[str, int | None] = {}

    def lookup(selector_text: str) -> int | None:
        if selector_text not in cache:
            cache[selector_text] = series_count(selector_text)
        return cache[selector_text]

    return lookup


def check_expression(expr: str, series_count: SeriesCount) -> Finding:
    """Check every selector of ``expr`` against ``series_count(selector_text)``.

    ``series_count`` returns the number of series a selector matches over the
    last three days, or ``None`` when that cannot be established.
    """
    lookup = _cached_series_count(series_count)
    tokens, _issues = _tokenize(expr)
    combining, _operators = _silent_operand_info(tokens)
    counter_hints = _counter_hints(expr)

    findings: list[SelectorFinding] = []
    for selector in extract_selectors(expr):
        if selector.in_absent:
            continue
        findings.append(_check_selector(selector, lookup))

    dead = [item for item in findings if item.status == METRIC_ABSENT]
    no_match = [item for item in findings if item.status == SELECTOR_MATCHES_NOTHING]
    unknown = [item for item in findings if item.series_count is None]

    if dead:
        verdict = DEAD_METRIC_ABSENT
    elif no_match:
        verdict = DEAD_SELECTOR_NO_MATCH
    elif unknown or not read_any_series(tokens):
        verdict = UNKNOWN
    else:
        verdict = CAN_FIRE

    explain = _explain(verdict, findings, combining=combining, counter_hints=counter_hints)
    return Finding(verdict=verdict, explain=explain, selectors=tuple(findings))


def _check_selector(selector: Selector, lookup: SeriesCount) -> SelectorFinding:
    if selector.metric is not None:
        count = lookup(f'{{__name__="{selector.metric}"}}')
        if count == 0:
            return SelectorFinding(
                selector=selector,
                status=METRIC_ABSENT,
                series_count=0,
                explain=f"metric {selector.metric} has no series over the last {LOOKBACK}",
            )
        if count is None:
            return SelectorFinding(
                selector=selector,
                status=OK,
                series_count=None,
                explain=f"could not count series for {selector.text}",
            )
    count = lookup(selector.text)
    if count is None:
        return SelectorFinding(
            selector=selector,
            status=OK,
            series_count=None,
            explain=f"could not count series for {selector.text}",
        )
    if count == 0:
        return SelectorFinding(
            selector=selector,
            status=SELECTOR_MATCHES_NOTHING,
            series_count=0,
            explain=f"selector {selector.text} matches 0 series over the last {LOOKBACK}",
        )
    return SelectorFinding(
        selector=selector,
        status=OK,
        series_count=count,
        explain=f"{selector.text} matches {count} series",
    )


def _explain(
    verdict: str,
    findings: list[SelectorFinding],
    *,
    combining: bool,
    counter_hints: dict[str, str],
) -> str:
    if verdict == CAN_FIRE:
        if not findings:
            return "no vector selector to check (the expression does not read any series)"
        return "; ".join(
            f"{item.selector.text} matches {item.series_count} series" for item in findings
        )

    if verdict == UNKNOWN:
        if not findings:
            return "no vector selector to check (the expression does not read any series)"
        return "series count unknown for " + ", ".join(item.selector.text for item in findings)

    parts: list[str] = []
    if verdict == DEAD_METRIC_ABSENT:
        for item in findings:
            if item.status != METRIC_ABSENT:
                continue
            name = item.selector.metric
            sentence = f"metric {name} does not exist (0 series over the last {LOOKBACK})."
            if combining:
                sentence += (
                    " This expression combines operands with an operator where one empty "
                    "operand silences the whole expression."
                )
            hint = counter_hints.get(name or "")
            if hint:
                sentence += f" Hint: {hint}."
            parts.append(sentence)
        for item in findings:
            if item.status == SELECTOR_MATCHES_NOTHING:
                parts.append(
                    f"selector {item.selector.text} matches nothing; "
                    f"{_error_state_hint(item.selector)}."
                )
    else:
        for item in findings:
            if item.status != SELECTOR_MATCHES_NOTHING:
                continue
            parts.append(f"selector {item.selector.text} matches nothing; {ERROR_STATE_HINT}.")
            if _looks_like_error_state(item.selector):
                parts.append(
                    "this looks like an error-state series that only exists while the "
                    "failure occurs, which cannot alert on its own."
                )
    return " ".join(parts)


def explain_finding(finding: Finding) -> str:
    """Human-readable one-liner for a finding."""
    return f"{finding.verdict}: {finding.explain}"


# ---------------------------------------------------------------------------
# Prometheus-compatible series backend
# ---------------------------------------------------------------------------


def series_lookback_start(moment: float) -> int:
    """Absolute unix ``start`` of the lookback window that ends at ``moment``.

    Prometheus rejects VictoriaMetrics' relative ``start=-3d`` (HTTP 400); a
    decimal unix timestamp is understood by both engines.
    """
    return int(moment) - LOOKBACK_DAYS * SECONDS_PER_DAY


def victoriametrics_series_count(
    vm_url: str,
    *,
    timeout: float = 30.0,
    now: Callable[[], float] = time.time,
) -> SeriesCount:
    """Return a caching ``series_count`` backed by a Prometheus-compatible API.

    Despite the historical name (kept for compatibility, see
    :data:`http_series_count`) the probe works against VictoriaMetrics *and*
    plain Prometheus.  One ``GET {vm_url}/api/v1/series?match[]=<selector>``
    with an absolute ``start`` (``now - 3 days`` as unix seconds) per distinct
    selector; the response is ``{"data": [{"__name__": ...}, ...]}``.  Any error
    (network, HTTP, malformed JSON) yields ``None`` = unknown.  Read-only: GET,
    no parameters other than the matcher and the start, no auth.
    """
    base = vm_url.rstrip("/")
    cache: dict[str, int | None] = {}

    def probe(selector_text: str) -> int | None:
        start = series_lookback_start(now())
        url = (
            f"{base}/api/v1/series"
            f"?{urllib.parse.urlencode({'match[]': selector_text, 'start': start})}"
        )
        request = urllib.request.Request(url, method="GET")
        request.add_header("Accept", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                payload = response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, OSError):
            return None
        try:
            decoded = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(decoded, dict) or decoded.get("status") != "success":
            return None
        data = decoded.get("data")
        return len(data) if isinstance(data, list) else None

    def series_count(selector_text: str) -> int | None:
        if selector_text not in cache:
            cache[selector_text] = probe(selector_text)
        return cache[selector_text]

    return series_count


#: Generic name for :func:`victoriametrics_series_count`: the same probe works
#: against Prometheus, so new code should use this one.
http_series_count = victoriametrics_series_count
