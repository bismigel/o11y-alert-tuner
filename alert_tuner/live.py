"""Ingest live alerting rules and firing history into model input records.

The live cluster is read-only: the rules evaluator (vmalert or plain Prometheus,
``/api/v1/rules``), the metric store (VictoriaMetrics or Prometheus,
``/api/v1/query_range`` over ``ALERTS``) and Alertmanager (``/api/v2/silences``)
are only ever queried with HTTP GET.  The result is a list of records in the same
shape as ``data/train_inputs.jsonl``; no label (``expected_classification`` /
``expected_action``) is produced, a human labels those later.

Prometheus and VictoriaMetrics answer the same ``/api/v1/rules`` and
``/api/v1/query_range`` shapes, so one URL serves both roles on Prometheus
(``--prometheus-url`` on the CLIs).  Two differences are handled here: Prometheus
rule objects carry no ``lastSeriesFetched``, and its range queries are capped
(11,000 points per series), which the chunking below respects.

Every network call goes through an injectable ``fetch_json(url) -> dict`` callable
so the unit tests never touch the network.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from alert_tuner import deadcheck
from alert_tuner.io import slugify

FetchJson = Callable[[str], Any]
SeriesCount = Callable[[str], "int | None"]

ALERTS_METRIC = "ALERTS"
ALERTS_QUERY_TEMPLATE = '{metric}{{alertname="{name}",alertstate="firing"}}'
DEFAULT_WINDOW_DAYS = 14
DEFAULT_STEP = 60
#: Prometheus refuses a range query above 11,000 points per series
#: (``--query.max-samples`` / the 11k guard in its ``query_range`` handler).
PROMETHEUS_MAX_POINTS_PER_REQUEST = 11_000
MAX_POINTS_PER_REQUEST = 10_000
GAP_TOLERANCE_STEPS = 2
FLAP_WINDOW_SECONDS = 30 * 60
SECONDS_PER_DAY = 86400

#: ``--series-source`` values: where ``stats_30d.distinct_series`` comes from.
SERIES_SOURCE_AUTO = "auto"
SERIES_SOURCE_RULE = "rule"
SERIES_SOURCE_SELECTORS = "selectors"
SERIES_SOURCES = (SERIES_SOURCE_AUTO, SERIES_SOURCE_RULE, SERIES_SOURCE_SELECTORS)

_ISO_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_DURATION_UNITS: tuple[tuple[str, int], ...] = (
    ("d", SECONDS_PER_DAY),
    ("h", 3600),
    ("m", 60),
    ("s", 1),
)
_TRIM_CHARS = " \t\r\n"
# Gap boundaries compare exactly (2 x step continues an episode); the epsilon
# only absorbs float smearing of unix timestamps.
_GAP_EPSILON_SECONDS = 1e-3

STATS_KEYS = (
    "window_days",
    "fires",
    "resolved",
    "flaps",
    "paged_incidents",
    "true_positive_incidents",
    "false_positive_rate",
    "mean_fire_duration_minutes",
    "silences",
    "distinct_series",
    "last_fired",
)
CSV_COLUMNS = (
    "id",
    "alert",
    "state",
    "fires",
    "flaps",
    "distinct_series",
    "expected_classification",
    "notes",
)


class LiveIngestError(RuntimeError):
    """Raised when the live cluster cannot be read."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def fetch_json(url: str, *, timeout: float = 30.0) -> Any:
    """GET ``url`` and decode the JSON body (GET only, no retries, no auth)."""
    request = urllib.request.Request(url, method="GET")
    request.add_header("Accept", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            payload = response.read()
    except urllib.error.HTTPError as exc:
        raise LiveIngestError(f"GET {url} failed: HTTP {exc.code} {exc.reason}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise LiveIngestError(f"GET {url} failed: {exc}") from exc
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise LiveIngestError(f"GET {url} returned invalid JSON: {exc}") from exc


def _query(url: str, **params: Any) -> str:
    base = url.rstrip("/")
    encoded = urllib.parse.urlencode({key: value for key, value in params.items()})
    return f"{base}?{encoded}"


def _escape_label_value(value: str) -> str:
    """Escape a Prometheus label value (backslash, quote, newline)."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def alerts_query(alert_name: str) -> str:
    """The ``ALERTS`` selector used for one alerting rule."""
    return ALERTS_QUERY_TEMPLATE.format(metric=ALERTS_METRIC, name=_escape_label_value(alert_name))


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def render_duration(seconds: Any) -> str:
    """Render seconds as the largest exact combination of ``d``, ``h``, ``m``, ``s``."""
    try:
        total = int(seconds)
    except (TypeError, ValueError):
        total = 0
    if total <= 0:
        return "0m"
    parts: list[str] = []
    remaining = total
    for unit, size in _DURATION_UNITS:
        if remaining >= size:
            count, remaining = divmod(remaining, size)
            parts.append(f"{count}{unit}")
    return "".join(parts)


def format_timestamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime(_ISO_FORMAT)


def _parse_sample_timestamp(value: Any) -> datetime | None:
    try:
        return datetime.fromtimestamp(float(value), tz=UTC)
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _is_firing(value: Any) -> bool:
    try:
        return float(value) == 1.0
    except (TypeError, ValueError):
        return False


def _slug(value: str) -> str:
    """Lower-case ``a-z0-9`` slug with dashes, matching the synthetic ids."""
    return slugify(value)


def _is_present(value: Any) -> bool:
    return value is not None and value != ""


# ---------------------------------------------------------------------------
# Rules (vmalert and Prometheus share the shape)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveAlertRule:
    name: str
    group: str
    file: str | None
    query: str
    duration_seconds: int
    labels: dict[str, str] = field(default_factory=dict)
    annotations: dict[str, str] = field(default_factory=dict)
    state: str | None = None
    health: str | None = None
    last_series_fetched: Any = None

    @property
    def rule_id(self) -> str:
        return _slug(f"{self.group}-{self.name}") if self.group else _slug(self.name)

    def alert_rule(self) -> dict[str, Any]:
        return {
            "alert": self.name,
            "expr": (self.query or "").strip(_TRIM_CHARS),
            "for": render_duration(self.duration_seconds),
            "labels": dict(self.labels),
            "annotations": dict(self.annotations),
        }


def _as_str_mapping(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): str(item) for key, item in value.items()}


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def parse_rules_payload(payload: Any) -> list[LiveAlertRule]:
    """Keep the ``alerting`` rules of a ``/api/v1/rules`` payload.

    Works for vmalert and plain Prometheus: the vmalert-only
    ``lastSeriesFetched`` is optional (``None`` on Prometheus) and Prometheus'
    ``duration`` is seconds, possibly a float (``120.5``) or a string.
    """
    data = payload.get("data") if isinstance(payload, Mapping) else None
    groups = data.get("groups") if isinstance(data, Mapping) else None
    if not isinstance(groups, list):
        return []

    rules: list[LiveAlertRule] = []
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        group_name = str(group.get("name") or "")
        group_file = group.get("file")
        for rule in group.get("rules") or []:
            if not isinstance(rule, Mapping):
                continue
            if rule.get("type") != "alerting":
                continue
            name = str(rule.get("name") or "").strip()
            if not name:
                continue
            rules.append(
                LiveAlertRule(
                    name=name,
                    group=group_name,
                    file=str(group_file) if group_file is not None else None,
                    query=str(rule.get("query") or ""),
                    duration_seconds=_as_int(rule.get("duration")),
                    labels=_as_str_mapping(rule.get("labels")),
                    annotations=_as_str_mapping(rule.get("annotations")),
                    state=rule.get("state"),
                    health=rule.get("health"),
                    last_series_fetched=rule.get("lastSeriesFetched"),
                )
            )
    return rules


def fetch_alerting_rules(
    vmalert_url: str,
    fetch_json: FetchJson = fetch_json,
) -> list[LiveAlertRule]:
    return parse_rules_payload(fetch_json(f"{vmalert_url.rstrip('/')}/api/v1/rules"))


# ---------------------------------------------------------------------------
# ALERTS history (VictoriaMetrics or Prometheus)
# ---------------------------------------------------------------------------


def plan_chunks(
    start: datetime,
    end: datetime,
    step_seconds: int,
    *,
    max_points: int = MAX_POINTS_PER_REQUEST,
) -> list[tuple[datetime, datetime]]:
    """Split ``[start, end]`` into inclusive ranges of at most ``max_points``."""
    if step_seconds <= 0:
        raise ValueError("step must be positive")
    total_points = int((end - start).total_seconds()) // step_seconds + 1
    if total_points <= max_points:
        return [(start, end)]

    # ``max_points`` points span ``(max_points - 1) * step`` seconds inclusively.
    span_seconds = (max_points - 1) * step_seconds
    chunks: list[tuple[datetime, datetime]] = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = chunk_start + timedelta(seconds=span_seconds)
        if chunk_end > end:
            chunk_end = end
        chunks.append((chunk_start, chunk_end))
        # Ranges are inclusive, so advance by one point past the chunk end to
        # avoid re-querying the boundary sample.
        chunk_start = chunk_end + timedelta(seconds=step_seconds)
    return chunks


def fetch_alert_series(
    vm_url: str,
    alert_name: str,
    *,
    start: datetime,
    end: datetime,
    step_seconds: int = DEFAULT_STEP,
    fetch_json: FetchJson = fetch_json,
    max_points: int = MAX_POINTS_PER_REQUEST,
) -> list[dict[str, Any]]:
    """Query ``ALERTS{alertname=<name>,alertstate="firing"}`` chunked over ``[start, end]``."""
    series: dict[str, dict[str, Any]] = {}
    query = alerts_query(alert_name)
    for chunk_start, chunk_end in plan_chunks(start, end, step_seconds, max_points=max_points):
        url = _query(
            f"{vm_url.rstrip('/')}/api/v1/query_range",
            query=query,
            start=format_timestamp(chunk_start),
            end=format_timestamp(chunk_end),
            step=step_seconds,
        )
        payload = fetch_json(url)
        data = payload.get("data") if isinstance(payload, Mapping) else None
        result = data.get("result") if isinstance(data, Mapping) else None
        if not isinstance(result, list):
            continue
        for item in result:
            if not isinstance(item, Mapping):
                continue
            metric = item.get("metric")
            metric = dict(metric) if isinstance(metric, Mapping) else {}
            key = json.dumps(metric, sort_keys=True)
            bucket = series.setdefault(key, {"metric": metric, "values": []})
            values = item.get("values")
            if isinstance(values, list):
                bucket["values"].extend(values)
    for bucket in series.values():
        bucket["values"].sort(key=lambda sample: _sample_key(sample))
    return list(series.values())


def _sample_key(sample: Any) -> float:
    try:
        return float(sample[0])
    except (TypeError, ValueError, IndexError):
        return float("inf")


# ---------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Episode:
    start: datetime
    end: datetime

    @property
    def duration_minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0


def series_episodes(
    values: Iterable[Sequence[Any]],
    step_seconds: int,
    *,
    gap_tolerance_steps: int = GAP_TOLERANCE_STEPS,
) -> list[Episode]:
    """Maximal runs of firing samples; gaps of up to ``tolerance * step`` continue a run.

    A gap is the number of missing samples between two firing samples:
    ``gap = (t_next - t_prev) / step - 1``. A gap of exactly ``step`` (one missing
    sample, e.g. a scrape hiccup) still continues the episode.
    """
    samples: list[tuple[datetime, float]] = []
    for sample in values:
        try:
            timestamp, value = sample[0], sample[1]
        except (TypeError, IndexError, KeyError):
            continue
        moment = _parse_sample_timestamp(timestamp)
        if moment is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        samples.append((moment, numeric))
    samples.sort(key=lambda item: item[0])

    episodes: list[Episode] = []
    current_start: datetime | None = None
    previous: datetime | None = None
    tolerance = gap_tolerance_steps * step_seconds
    for moment, numeric in samples:
        # An explicit non-firing sample (``0``) ends the episode immediately.
        if numeric != 1.0:
            if current_start is not None and previous is not None:
                episodes.append(Episode(current_start, previous))
            current_start = None
            previous = None
            continue
        if previous is None or current_start is None:
            current_start = moment
        elif (moment - previous).total_seconds() > tolerance + _GAP_EPSILON_SECONDS:
            episodes.append(Episode(current_start, previous))
            current_start = moment
        previous = moment
    if current_start is not None and previous is not None:
        episodes.append(Episode(current_start, previous))
    return episodes


def summarize_episodes(
    per_series: Sequence[Sequence[Episode]],
    *,
    end: datetime,
    step_seconds: int,
    window_days: float,
    silences: int,
    distinct_series: int | None,
) -> dict[str, Any]:
    """Aggregate per-series episodes into the ``stats_30d`` payload."""
    episodes = [episode for series in per_series for episode in series]
    fires = len(episodes)
    # An episode "ended before end" when its last sample is not the final step.
    last_step = end.timestamp() - step_seconds
    resolved = sum(1 for episode in episodes if episode.end.timestamp() <= last_step)

    flaps = 0
    for series in per_series:
        previous_end: datetime | None = None
        for episode in series:
            if (
                previous_end is not None
                and (episode.start - previous_end).total_seconds() < FLAP_WINDOW_SECONDS
            ):
                flaps += 1
            previous_end = episode.end

    if episodes:
        mean_minutes = round(
            sum(episode.duration_minutes for episode in episodes) / len(episodes), 1
        )
        last_fired: str | None = format_timestamp(max(episode.end for episode in episodes))
    else:
        mean_minutes = 0.0
        last_fired = None

    return {
        "window_days": window_days,
        "fires": fires,
        "resolved": resolved,
        "flaps": flaps,
        "paged_incidents": None,
        "true_positive_incidents": None,
        "false_positive_rate": None,
        "mean_fire_duration_minutes": mean_minutes,
        "silences": silences,
        "distinct_series": distinct_series,
        "last_fired": last_fired,
    }


def compute_window_days(
    alert_series: Sequence[Mapping[str, Any]],
    *,
    requested_days: int,
    now: datetime,
) -> float:
    """``min(--days, observed span)``; observed span is at least one day."""
    earliest: datetime | None = None
    for series in alert_series:
        for sample in series.get("values") or []:
            try:
                value = sample[1]
            except (TypeError, IndexError):
                continue
            if not _is_firing(value):
                continue
            moment = _parse_sample_timestamp(sample[0])
            if moment is not None and (earliest is None or moment < earliest):
                earliest = moment
    observed_days = 1.0
    if earliest is not None:
        observed_days = max(1.0, (now - earliest).total_seconds() / SECONDS_PER_DAY)
    return round(min(float(requested_days), observed_days), 2)


# ---------------------------------------------------------------------------
# Alertmanager silences
# ---------------------------------------------------------------------------


def count_silences(silences: Any, alert_name: str) -> int:
    """Silences with an ``alertname`` matcher equal to ``alert_name`` (any state)."""
    if isinstance(silences, Mapping):
        silences = silences.get("silences", [])
    if not isinstance(silences, list):
        return 0
    count = 0
    for silence in silences:
        matchers = silence.get("matchers") if isinstance(silence, Mapping) else None
        if not isinstance(matchers, list):
            continue
        for matcher in matchers:
            if not isinstance(matcher, Mapping):
                continue
            if matcher.get("name") == "alertname" and matcher.get("value") == alert_name:
                count += 1
                break
    return count


def fetch_silences(alertmanager_url: str, fetch_json: FetchJson = fetch_json) -> list[Any]:
    payload = fetch_json(f"{alertmanager_url.rstrip('/')}/api/v2/silences")
    if isinstance(payload, Mapping):
        silences = payload.get("silences")
        if isinstance(silences, list):
            return silences
    return payload if isinstance(payload, list) else []


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def build_record(
    rule: LiveAlertRule,
    *,
    stats: Mapping[str, Any],
) -> dict[str, Any]:
    record_id = rule.rule_id
    return {
        "id": record_id,
        "input": {
            "alert_rule": rule.alert_rule(),
            "stats_30d": {key: stats.get(key) for key in STATS_KEYS},
            "ack_notes": [],
        },
        "metadata": {
            "scenario_id": record_id,
            "source": "live-cluster",
            "alert": rule.name,
            "group": rule.group,
            "file": rule.file,
            "state": rule.state,
            "health": rule.health,
            "expected_classification": None,
            "expected_action": None,
        },
    }


def _distinct_series(rule: LiveAlertRule) -> int | None:
    """``lastSeriesFetched`` as an int; ``None`` when the engine does not report it."""
    if not _is_present(rule.last_series_fetched):
        return None
    try:
        return int(rule.last_series_fetched)
    except (TypeError, ValueError):
        return None


def default_series_count(series_url: str) -> SeriesCount:
    """The series-count callable used when the ingest is not given one.

    It is :func:`alert_tuner.deadcheck.http_series_count` on the query URL, so
    the same absolute-``start`` probe serves Prometheus and VictoriaMetrics.
    """
    return deadcheck.http_series_count(series_url)


def selector_series_count(
    expr: str,
    series_count: SeriesCount,
) -> int | None:
    """Series matched by the widest counted selector of ``expr``.

    Each non-``absent`` selector is counted as written (metric name plus label
    matchers): ``up{job="gone"}`` that matches nothing counts ``0`` even though
    ``up`` has series, which is what the model's "zero matched series" means.
    ``None`` when the expression has no selector or every lookup came back
    unknown.
    """
    counts: list[int] = []
    for selector in deadcheck.extract_selectors(expr):
        if selector.in_absent:
            continue
        count = series_count(selector.text)
        if count is not None:
            counts.append(count)
    return max(counts) if counts else None


def resolve_distinct_series(
    rule: LiveAlertRule,
    series_count: SeriesCount,
    *,
    source: str = SERIES_SOURCE_AUTO,
) -> int | None:
    """``stats_30d.distinct_series`` for ``rule`` under ``source``.

    ``auto`` uses ``lastSeriesFetched`` when the engine reports one and computes
    it from the expression otherwise; ``rule`` keeps the old behaviour (``None``
    when the field is absent); ``selectors`` always computes it.
    """
    if source == SERIES_SOURCE_RULE:
        return _distinct_series(rule)
    if source == SERIES_SOURCE_SELECTORS:
        return selector_series_count(rule.query, series_count)
    if source != SERIES_SOURCE_AUTO:
        raise ValueError(f"unknown series source {source!r}; expected one of {SERIES_SOURCES}")
    from_rule = _distinct_series(rule)
    if from_rule is not None:
        return from_rule
    return selector_series_count(rule.query, series_count)


@dataclass
class IngestResult:
    records: list[dict[str, Any]]
    window_days: float
    requested_days: int
    rules_read: int
    start: datetime
    end: datetime
    step_seconds: int
    requests: int = 0


def ingest(
    *,
    vmalert_url: str,
    vm_url: str,
    alertmanager_url: str,
    days: int = DEFAULT_WINDOW_DAYS,
    step: int = DEFAULT_STEP,
    fetch_json: FetchJson = fetch_json,
    now: datetime | None = None,
    collect_silences: bool = True,
    series_source: str = SERIES_SOURCE_AUTO,
    series_count: SeriesCount | None = None,
) -> IngestResult:
    """Read rules, firing history and silences and build model input records.

    ``collect_silences=False`` (``--no-alertmanager``) never calls Alertmanager
    and records ``silences = 0`` -- the value the model saw in training, since
    it cannot distinguish "no silence" from "silences unknown".  ``series_count``
    is the series-count callable used by ``series_source``; it defaults to
    :func:`default_series_count` on ``vm_url``.
    """
    if step <= 0:
        raise LiveIngestError("step must be positive")
    if days <= 0:
        raise LiveIngestError("days must be positive")
    if series_source not in SERIES_SOURCES:
        raise LiveIngestError(
            f"unknown series source {series_source!r}; expected one of {SERIES_SOURCES}"
        )

    moment = (now or datetime.now(UTC)).astimezone(UTC)
    end = moment.replace(microsecond=0)
    unclamped_start = datetime.fromtimestamp(end.timestamp() - days * SECONDS_PER_DAY, tz=UTC)

    counter = {"requests": 0}

    def counting_fetch(url: str) -> Any:
        counter["requests"] += 1
        return fetch_json(url)

    rules = parse_rules_payload(counting_fetch(f"{vmalert_url.rstrip('/')}/api/v1/rules"))
    series_by_rule: list[list[dict[str, Any]]] = []
    all_series: list[dict[str, Any]] = []
    for rule in rules:
        series = fetch_alert_series(
            vm_url,
            rule.name,
            start=unclamped_start,
            end=end,
            step_seconds=step,
            fetch_json=counting_fetch,
        )
        series_by_rule.append(series)
        all_series.extend(series)
    silences: list[Any] | None = None
    if collect_silences:
        silences = fetch_silences(alertmanager_url, counting_fetch)

    lookup = series_count if series_count is not None else default_series_count(vm_url)

    window_days = compute_window_days(all_series, requested_days=days, now=end)
    start = datetime.fromtimestamp(end.timestamp() - window_days * SECONDS_PER_DAY, tz=UTC)

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rule, rule_series in zip(rules, series_by_rule, strict=True):
        episodes = [series_episodes(series.get("values") or [], step) for series in rule_series]
        stats = summarize_episodes(
            episodes,
            end=end,
            step_seconds=step,
            window_days=window_days,
            silences=0 if silences is None else count_silences(silences, rule.name),
            distinct_series=resolve_distinct_series(rule, lookup, source=series_source),
        )
        record = build_record(rule, stats=stats)
        if record["id"] in seen_ids:
            # Two rules can share a name across files; keep ids unique.
            suffix = 2
            while f"{record['id']}-{suffix}" in seen_ids:
                suffix += 1
            record["id"] = f"{record['id']}-{suffix}"
            record["metadata"]["scenario_id"] = record["id"]
        seen_ids.add(record["id"])
        records.append(record)

    return IngestResult(
        records=records,
        window_days=window_days,
        requested_days=days,
        rules_read=len(rules),
        start=start,
        end=end,
        step_seconds=step,
        requests=counter["requests"],
    )


def summary_lines(result: IngestResult) -> list[str]:
    """Human-readable summary printed by the CLI."""
    records = result.records
    states: dict[str, int] = {}
    for record in records:
        state = str(record["metadata"].get("state") or "unknown")
        states[state] = states.get(state, 0) + 1
    ever_fired = sum(1 for record in records if record["input"]["stats_30d"]["fires"] > 0)
    state_text = ", ".join(f"{state}={count}" for state, count in sorted(states.items()))
    return [
        f"rules read: {result.rules_read} alerting",
        f"states: {state_text or 'none'}",
        f"ever fired: {ever_fired}/{len(records)}",
        (
            f"window_days used: {result.window_days} "
            f"(requested {result.requested_days}, "
            f"{format_timestamp(result.start)} .. {format_timestamp(result.end)})"
        ),
        f"http requests: {result.requests}",
    ]


def _cell(value: Any) -> str:
    return "" if value is None else str(value)


def csv_rows(records: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """Rows for the human labeller CSV (header first, label columns blank)."""
    rows = [list(CSV_COLUMNS)]
    for record in records:
        meta = record["metadata"]
        stats = record["input"]["stats_30d"]
        rows.append(
            [
                _cell(record["id"]),
                _cell(meta.get("alert")),
                _cell(meta.get("state")),
                _cell(stats.get("fires")),
                _cell(stats.get("flaps")),
                _cell(stats.get("distinct_series")),
                "",
                "",
            ]
        )
    return rows


__all__ = [
    "ALERTS_METRIC",
    "ALERTS_QUERY_TEMPLATE",
    "CSV_COLUMNS",
    "DEFAULT_STEP",
    "DEFAULT_WINDOW_DAYS",
    "MAX_POINTS_PER_REQUEST",
    "PROMETHEUS_MAX_POINTS_PER_REQUEST",
    "SERIES_SOURCES",
    "SERIES_SOURCE_AUTO",
    "SERIES_SOURCE_RULE",
    "SERIES_SOURCE_SELECTORS",
    "STATS_KEYS",
    "Episode",
    "FetchJson",
    "alerts_query",
    "IngestResult",
    "LiveAlertRule",
    "LiveIngestError",
    "build_record",
    "compute_window_days",
    "count_silences",
    "csv_rows",
    "default_series_count",
    "fetch_alert_series",
    "fetch_alerting_rules",
    "fetch_json",
    "fetch_silences",
    "format_timestamp",
    "ingest",
    "parse_rules_payload",
    "plan_chunks",
    "render_duration",
    "resolve_distinct_series",
    "selector_series_count",
    "series_episodes",
    "summarize_episodes",
    "summary_lines",
]
