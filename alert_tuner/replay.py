"""Replay an original and a patched alert expression over metric history.

The model proposes a tuning patch; this module answers the operational
question behind it: *if this patch had been deployed over the last N days, how
often would the alert have fired, and would it still have fired during every
real incident?*

Both expressions are evaluated over the same range with
``GET <vm-url>/api/v1/query_range`` on VictoriaMetrics (Prometheus response
format). An alert expression only returns a series at the steps where the
condition holds, so the returned samples are exactly the times the alert would
have been ``pending``. Runs of samples are then turned into firing episodes
using the rule's ``for`` duration, and the original expression's long episodes
become the incident windows that the patch must keep covering.

Example:
    from alert_tuner.replay import http_fetch, replay

    result = replay(
        http_fetch("http://localhost:18428"),
        {"expr": 'rate(http_requests_total{code=~"5.."}[5m]) > 2', "for": "5m"},
        {"expr": 'rate(http_requests_total{code=~"5.."}[5m]) > 10', "for": "10m"},
        start="2026-11-01T00:00:00Z",
        end="2026-11-15T00:00:00Z",
    )
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple

from alert_tuner.promql import DURATION_PATTERN

__all__ = [
    "FULL_CONFIDENCE_MAX_STEP_S",
    "MAX_POINTS_PER_REQUEST",
    "MAX_STEP_BACKOFF_RETRIES",
    "MAX_STEP_S",
    "STEP_BACKOFF_FACTOR",
    "FLAP_GAP",
    "FiringEpisode",
    "Interval",
    "QueryFetch",
    "ReplayError",
    "StepTooFine",
    "chunk_ranges",
    "http_fetch",
    "parse_duration",
    "replay",
    "replay_with_backoff",
]

#: VictoriaMetrics / Prometheus cap a single query_range response at 10000
#: points; a larger range is split into several requests.
MAX_POINTS_PER_REQUEST = 10_000

#: A step no coarser than this keeps full confidence; a coarser step can only
#: produce ``thin`` evidence because the samples are too far apart.
FULL_CONFIDENCE_MAX_STEP_S = 60

#: VictoriaMetrics refuses a heavy range query with HTTP 422 ("not enough
#: memory for processing <metric> ... increasing `step`"); the whole replay is
#: then rerun with the step multiplied by this factor, at most
#: ``MAX_STEP_BACKOFF_RETRIES`` times and never above ``MAX_STEP_S`` seconds.
STEP_BACKOFF_FACTOR = 5
MAX_STEP_BACKOFF_RETRIES = 2
MAX_STEP_S = 1800

#: Two firing episodes of the same series are a flap when the second starts less
#: than this long after the first one ended.
FLAP_GAP = timedelta(minutes=30)

#: A gap between samples larger than ``1.5 x step`` resolves the pending alert.
_RUN_GAP_FACTOR = 1.5

_DURATION_TOKEN = re.compile(r"(\d+)(ms|s|m|h|d|w|y)")
_UNIT_SECONDS = {
    "ms": 0.001,
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
    "y": 31536000,
}

#: ``fetch(expr, start, end, step_s)`` returns the ``data.result`` list.
QueryFetch = Callable[[str, datetime, datetime, int], Sequence[Mapping[str, Any]]]


class ReplayError(RuntimeError):
    """Raised when a query cannot be evaluated (network failure, HTTP error)."""


class StepTooFine(ReplayError):
    """VictoriaMetrics refused the query: the ``step`` is too fine to afford.

    Raised by :func:`http_fetch` for the HTTP 422 VictoriaMetrics returns when a
    range query needs too much memory.  :func:`replay_with_backoff` catches it
    and replays the whole window with a coarser step.
    """


def _minutes(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds() / 60.0


class Interval(NamedTuple):
    """Half-open ``[start, end)`` span of aware UTC datetimes."""

    start: datetime
    end: datetime

    def minutes(self) -> float:
        return _minutes(self.start, self.end)


class FiringEpisode(NamedTuple):
    """Firing episode ``[first + for, last_sample + step]`` of one series."""

    start: datetime
    end: datetime

    def minutes(self) -> float:
        return _minutes(self.start, self.end)


# --------------------------------------------------------------------------- #
# durations
# --------------------------------------------------------------------------- #


def parse_duration(value: str) -> timedelta:
    """Parse a Prometheus duration such as ``0m``, ``1h30m`` or ``2d``.

    Raises ``ValueError`` for anything that is not a concatenation of integer
    amount + unit tokens matching :data:`alert_tuner.promql.DURATION_PATTERN`.
    """
    if not isinstance(value, str) or not DURATION_PATTERN.fullmatch(value):
        raise ValueError(f"invalid Prometheus duration: {value!r}")
    tokens = _DURATION_TOKEN.findall(value)
    if "".join(amount + unit for amount, unit in tokens) != value:
        raise ValueError(f"invalid Prometheus duration: {value!r}")
    seconds = sum(int(amount) * _UNIT_SECONDS[unit] for amount, unit in tokens)
    return timedelta(seconds=seconds)


# --------------------------------------------------------------------------- #
# timestamps and formatting
# --------------------------------------------------------------------------- #


def _to_datetime(value: str | int | float | datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=UTC)
    text = str(value).strip()
    try:
        epoch = float(text)
    except ValueError:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return datetime.fromtimestamp(epoch, tz=UTC)


def _iso(moment: datetime) -> str:
    """ISO-8601 UTC timestamp with second precision and a ``Z`` suffix."""
    moment = moment.astimezone(UTC).replace(microsecond=0)
    return moment.isoformat().replace("+00:00", "Z")


def _epoch_seconds(moment: datetime) -> int:
    return int(round(moment.timestamp()))


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #


def chunk_ranges(
    start: datetime,
    end: datetime,
    step_s: int,
    *,
    max_points: int = MAX_POINTS_PER_REQUEST,
) -> list[tuple[datetime, datetime]]:
    """Split ``[start, end]`` so each request has at most ``max_points`` points.

    Adjacent chunks share one boundary sample so no step is evaluated twice and
    none is skipped.
    """
    if step_s <= 0:
        raise ValueError(f"step must be a positive number of seconds, got {step_s}")
    if max_points < 2:
        raise ValueError("max_points must be at least 2 so adjacent chunks overlap")
    if end < start:
        raise ValueError("end must not be before start")

    step = timedelta(seconds=step_s)
    total_points = int((end - start).total_seconds() // step_s) + 1
    if total_points <= max_points:
        return [(start, end)]

    span = step * (max_points - 1)
    chunks: list[tuple[datetime, datetime]] = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + span, end)
        chunks.append((chunk_start, chunk_end))
        if chunk_end >= end:
            break
        chunk_start = chunk_end
    return chunks


# --------------------------------------------------------------------------- #
# HTTP fetch
# --------------------------------------------------------------------------- #


def _metric_key(metric: Mapping[str, Any] | None) -> str:
    return json.dumps(dict(metric or {}), sort_keys=True, separators=(",", ":"))


def _step_too_fine(detail: str) -> bool:
    """Does a VictoriaMetrics 422 body ask for a coarser ``step``?"""
    lowered = detail.lower()
    return "step" in lowered or "not enough memory" in lowered


def http_fetch(
    vm_url: str,
    *,
    timeout: float = 60.0,
    max_points: int = MAX_POINTS_PER_REQUEST,
) -> QueryFetch:
    """Return a ``fetch`` that queries ``<vm_url>/api/v1/query_range``.

    The range is chunked so every request returns at most ``max_points``
    samples; duplicate boundary samples are merged per label set.
    """
    base = vm_url.rstrip("/") + "/api/v1/query_range"

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        merged: dict[str, tuple[dict[str, Any], dict[str, float]]] = {}
        for chunk_start, chunk_end in chunk_ranges(start, end, step_s, max_points=max_points):
            params = urllib.parse.urlencode(
                {
                    "query": expr,
                    "start": _epoch_seconds(chunk_start),
                    "end": _epoch_seconds(chunk_end),
                    "step": int(step_s),
                }
            )
            url = f"{base}?{params}"
            request = urllib.request.Request(url, headers={"Accept": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    status = getattr(response, "status", 200)
                    body = response.read()
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace").strip()
                except Exception:  # noqa: BLE001 - best-effort error detail
                    detail = ""
                suffix = f": {detail[:500]}" if detail else ""
                message = (
                    f"query_range failed with HTTP {exc.code} for expression {expr!r}{suffix}"
                )
                if exc.code == 422 and _step_too_fine(detail):
                    raise StepTooFine(message) from exc
                raise ReplayError(message) from exc
            except urllib.error.URLError as exc:
                raise ReplayError(
                    f"could not reach {base} for expression {expr!r}: {exc.reason}"
                ) from exc
            except OSError as exc:  # timeouts and socket errors
                raise ReplayError(
                    f"query_range request for expression {expr!r} failed: {exc}"
                ) from exc

            if status != 200:
                raise ReplayError(f"query_range returned HTTP {status} for expression {expr!r}")
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ReplayError(
                    f"query_range returned a non-JSON body for expression {expr!r}"
                ) from exc
            if not isinstance(payload, Mapping):
                raise ReplayError("query_range response is not a JSON object")
            if payload.get("status") != "success":
                message = payload.get("error") or payload.get("errorType") or "unknown error"
                raise ReplayError(f"query_range failed for expression {expr!r}: {message}")
            data = payload.get("data") or {}
            if not isinstance(data, Mapping):
                raise ReplayError("query_range response has no 'data' object")
            result = data.get("result") or []

            for series in result:
                if not isinstance(series, Mapping):
                    continue
                metric = dict(series.get("metric") or {})
                key = _metric_key(metric)
                entry = merged.setdefault(key, (metric, {}))
                values = series.get("values")
                if not isinstance(values, list):
                    continue
                for sample in values:
                    if not isinstance(sample, Sequence) or len(sample) < 2:
                        continue
                    entry[1][float(sample[0])] = sample[1]

        output: list[dict[str, Any]] = []
        for metric, samples in merged.values():
            if not samples:
                continue
            output.append(
                {
                    "metric": metric,
                    "values": [[ts, samples[ts]] for ts in sorted(samples)],
                }
            )
        return output

    return fetch


# --------------------------------------------------------------------------- #
# series and episodes
# --------------------------------------------------------------------------- #


def _collect_series(
    result: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, list[datetime]], list[datetime]]:
    """Group returned samples per distinct label set, sorted by timestamp."""
    series: dict[str, list[datetime]] = {}
    all_samples: list[datetime] = []
    for entry in result or []:
        if not isinstance(entry, Mapping):
            continue
        values = entry.get("values")
        if not isinstance(values, list):
            continue
        key = _metric_key(entry.get("metric") if isinstance(entry.get("metric"), Mapping) else {})
        buckets = series.setdefault(key, [])
        for sample in values:
            if not isinstance(sample, Sequence) or len(sample) < 1:
                continue
            moment = _to_datetime(sample[0])
            buckets.append(moment)
            all_samples.append(moment)
    for key, timestamps in series.items():
        series[key] = sorted(set(timestamps))
    return series, all_samples


def _runs(timestamps: Sequence[datetime], step_s: int) -> list[tuple[datetime, datetime]]:
    """Maximal runs of samples at most ``1.5 x step`` apart."""
    if not timestamps:
        return []
    step = timedelta(seconds=step_s)
    tolerance = step * _RUN_GAP_FACTOR
    runs: list[tuple[datetime, datetime]] = []
    run_start = timestamps[0]
    previous = timestamps[0]
    for moment in timestamps[1:]:
        if moment - previous > tolerance:
            runs.append((run_start, previous))
            run_start = moment
        previous = moment
    runs.append((run_start, previous))
    return runs


def _episodes(
    timestamps: Sequence[datetime], for_duration: timedelta, step_s: int
) -> list[FiringEpisode]:
    """Firing episodes ``[first + for, last_sample + step]`` per run that fires."""
    step = timedelta(seconds=step_s)
    episodes: list[FiringEpisode] = []
    for first, last in _runs(timestamps, step_s):
        if last - first < for_duration:
            continue
        start = first + for_duration
        end = max(last + step, start)
        episodes.append(FiringEpisode(start, end))
    return episodes


def _union_length(intervals: Sequence[Interval]) -> float:
    """Length in seconds of the union of intervals."""
    if not intervals:
        return 0.0
    ordered = sorted((interval.start, interval.end) for interval in intervals)
    total = 0.0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += (current_end - current_start).total_seconds()
            current_start, current_end = start, end
    total += (current_end - current_start).total_seconds()
    return total


def _merge(episodes: Sequence[FiringEpisode]) -> list[Interval]:
    """Merge overlapping (or touching) episodes across series."""
    if not episodes:
        return []
    ordered = sorted((episode.start, episode.end) for episode in episodes)
    merged: list[Interval] = [Interval(*ordered[0])]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last.end:
            if end > last.end:
                merged[-1] = Interval(last.start, end)
        else:
            merged.append(Interval(start, end))
    return merged


def _overlaps(interval: Interval, episodes: Sequence[FiringEpisode]) -> bool:
    return any(
        episode.start < interval.end and interval.start < episode.end for episode in episodes
    )


def _summary(
    series: Mapping[str, list[datetime]],
    for_duration: timedelta,
    step_s: int,
) -> tuple[dict[str, Any], list[FiringEpisode]]:
    episodes: list[FiringEpisode] = []
    flaps = 0
    for timestamps in series.values():
        series_episodes = _episodes(timestamps, for_duration, step_s)
        series_episodes.sort(key=lambda episode: episode.start)
        for previous, current in zip(series_episodes, series_episodes[1:], strict=False):
            if current.start - previous.end < FLAP_GAP:
                flaps += 1
        episodes.extend(series_episodes)

    union = _union_length([Interval(e.start, e.end) for e in episodes])
    episode_minutes = [episode.minutes() for episode in episodes]
    summary = {
        "episodes": len(episodes),
        "firing_minutes": round(union / 60.0, 1),
        "flaps": flaps,
        "mean_episode_minutes": (
            round(sum(episode_minutes) / len(episode_minutes), 1) if episode_minutes else 0.0
        ),
        "series": len(series),
        "samples": sum(len(values) for values in series.values()),
    }
    return summary, episodes


# --------------------------------------------------------------------------- #
# replay
# --------------------------------------------------------------------------- #


def _rule(spec: Mapping[str, Any]) -> tuple[str, timedelta]:
    expr = spec.get("expr") if isinstance(spec, Mapping) else None
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("alert rule 'expr' must be a non-empty string")
    for_duration = parse_duration(spec.get("for"))  # type: ignore[arg-type]
    return expr, for_duration


def replay(
    fetch: QueryFetch,
    original: Mapping[str, Any],
    patched: Mapping[str, Any],
    *,
    start: str | datetime,
    end: str | datetime,
    step_s: int = 60,
    incident_min: float = 30,
) -> dict[str, Any]:
    """Replay both alert expressions over ``[start, end]`` and compare them.

    ``fetch(expr, start, end, step_s)`` must return the ``data.result`` list of
    a ``query_range`` response, so tests can inject synthetic series and the CLI
    can use :func:`http_fetch`. Raises ``ValueError`` for bad durations or a bad
    window; network problems surface as :class:`ReplayError` from ``fetch``.
    """
    start_dt = _to_datetime(start)
    end_dt = _to_datetime(end)
    if end_dt < start_dt:
        raise ValueError("end must not be before start")
    if not isinstance(step_s, int) or step_s <= 0:
        raise ValueError(f"step must be a positive number of seconds, got {step_s!r}")

    original_expr, original_for = _rule(original)
    patched_expr, patched_for = _rule(patched)

    original_series, original_samples = _collect_series(
        fetch(original_expr, start_dt, end_dt, step_s)
    )
    patched_series, patched_samples = _collect_series(fetch(patched_expr, start_dt, end_dt, step_s))

    original_summary, original_episodes = _summary(original_series, original_for, step_s)
    patched_summary, patched_episodes = _summary(patched_series, patched_for, step_s)
    original_summary["for"] = original.get("for")
    patched_summary["for"] = patched.get("for")

    seen = [*original_samples, *patched_samples]
    span_hours = (max(seen) - min(seen)).total_seconds() / 3600.0 if seen else 0.0
    data_span_hours = round(span_hours, 1)

    incident_windows = [
        interval for interval in _merge(original_episodes) if interval.minutes() >= incident_min
    ]
    lost = [window for window in incident_windows if not _overlaps(window, patched_episodes)]

    original_episode_count = original_summary["episodes"]
    reduction_pct = (
        round(
            100.0 * (original_episode_count - patched_summary["episodes"]) / original_episode_count,
            1,
        )
        if original_episode_count
        else 0.0
    )

    if not original_samples:
        note = "original never true in window"
        confidence = "thin"
    else:
        note = None
        confidence = "thin" if span_hours < 72 or original_episode_count < 3 else "ok"
    if step_s > FULL_CONFIDENCE_MAX_STEP_S:
        # A coarse step (backed off after a VictoriaMetrics 422) samples too
        # sparsely to trust the episode boundaries.
        confidence = "thin"

    return {
        "window": {
            "start": _iso(start_dt),
            "end": _iso(end_dt),
            "step_s": step_s,
            "data_span_hours": data_span_hours,
        },
        "original": original_summary,
        "patched": patched_summary,
        "reduction_pct": reduction_pct,
        "incident_windows": [
            {
                "start": _iso(window.start),
                "end": _iso(window.end),
                "minutes": round(window.minutes(), 1),
            }
            for window in incident_windows
        ],
        "incident_windows_lost": len(lost),
        "confidence": confidence,
        "note": note,
    }


def replay_with_backoff(
    fetch: QueryFetch,
    original: Mapping[str, Any],
    patched: Mapping[str, Any],
    *,
    start: str | datetime,
    end: str | datetime,
    step_s: int = 60,
    incident_min: float = 30,
    max_retries: int = MAX_STEP_BACKOFF_RETRIES,
    max_step_s: int = MAX_STEP_S,
) -> dict[str, Any]:
    """Like :func:`replay`, retrying the whole window with a coarser step.

    A ``fetch`` built by :func:`http_fetch` raises :class:`StepTooFine` when
    VictoriaMetrics answers HTTP 422 because the query is too heavy.  The same
    replay is then rerun with ``step_s * STEP_BACKOFF_FACTOR`` (capped at
    ``max_step_s``) so both expressions and the episode math always share one
    step; at most ``max_retries`` retries (60 -> 300 -> 1500 seconds by
    default).  ``window.step_s`` reports the step actually used and
    ``step_backoff`` lists every step tried when there was more than one.

    Raises :class:`ReplayError` when every step up to ``max_step_s`` is refused.
    """
    steps = [step_s]
    while True:
        try:
            result = replay(
                fetch,
                original,
                patched,
                start=start,
                end=end,
                step_s=steps[-1],
                incident_min=incident_min,
            )
            break
        except StepTooFine as exc:
            coarser = min(steps[-1] * STEP_BACKOFF_FACTOR, max_step_s)
            if len(steps) > max_retries or coarser <= steps[-1]:
                tried = ", ".join(f"{step}s" for step in steps)
                raise ReplayError(
                    "VictoriaMetrics refused the replay as too heavy at every step "
                    f"tried ({tried}): {exc}"
                ) from exc
            steps.append(coarser)
    if len(steps) > 1:
        result["step_backoff"] = list(steps)
    return result
