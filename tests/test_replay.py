"""Tests for replaying an original and a patched alert expression.

Every test injects a synthetic ``fetch`` so no VictoriaMetrics instance (and no
network) is required. Timestamps are fictional.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from alert_tuner.replay import (
    FLAP_GAP,
    MAX_POINTS_PER_REQUEST,
    ReplayError,
    StepTooFine,
    chunk_ranges,
    http_fetch,
    parse_duration,
    replay,
    replay_with_backoff,
)

START = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
STEP = 60
SERIES_A = {"job": "checkout", "instance": "a:9100"}
SERIES_B = {"job": "checkout", "instance": "b:9100"}


def at(minutes: float) -> datetime:
    return START + timedelta(minutes=minutes)


Runs = list[tuple[dict[str, str], list[tuple[float, float]]]]


def result_for(runs: Runs) -> list[dict[str, Any]]:
    """Build a ``data.result`` list from ``[(metric, [(start_min, end_min), ...])]``.

    Each run becomes consecutive samples one step apart, inclusive on both ends.
    """
    series = []
    for metric, windows in runs:
        timestamps: list[int] = []
        for start_min, end_min in windows:
            moment = int(at(start_min).timestamp())
            last = int(at(end_min).timestamp())
            while moment <= last:
                timestamps.append(moment)
                moment += STEP
        series.append(
            {
                "metric": dict(metric),
                "values": [[ts, "1"] for ts in sorted(set(timestamps))],
            }
        )
    return series


def fetch_from(
    original: Runs,
    patched: Runs,
    *,
    original_expr: str = "orig",
    patched_expr: str = "patched",
    calls: list[tuple[str, datetime, datetime, int]] | None = None,
):
    mapping = {original_expr: original, patched_expr: patched}

    def fetch(expr: str, start: datetime, end: datetime, step_s: int):
        if calls is not None:
            calls.append((expr, start, end, step_s))
        return result_for(mapping.get(expr, []))

    return fetch


def run(
    original: Runs,
    patched: Runs,
    *,
    original_for: str = "0m",
    patched_for: str = "0m",
    days: float = 7,
    incident_min: float = 30,
    step_s: int = STEP,
) -> dict[str, Any]:
    return replay(
        fetch_from(original, patched),
        {"expr": "orig", "for": original_for},
        {"expr": "patched", "for": patched_for},
        start=at(0),
        end=at(days * 24 * 60),
        step_s=step_s,
        incident_min=incident_min,
    )


# --------------------------------------------------------------------------- #
# duration parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("0m", 0),
        ("10m", 600),
        ("1h30m", 5400),
        ("2d", 172800),
        ("90s", 90),
        ("500ms", 0.5),
        ("1w", 604800),
    ],
)
def test_parse_duration_accepts_prometheus_syntax(text: str, seconds: float) -> None:
    assert parse_duration(text).total_seconds() == seconds


@pytest.mark.parametrize("text", ["", "10", "m", "10 minutes", "1h30", "-5m", None, 10])
def test_parse_duration_rejects_invalid_values(text: Any) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)


def test_bad_for_duration_raises_from_replay() -> None:
    with pytest.raises(ValueError):
        replay(
            fetch_from([], []),
            {"expr": "orig", "for": "ten minutes"},
            {"expr": "patched", "for": "0m"},
            start=at(0),
            end=at(60),
        )


# --------------------------------------------------------------------------- #
# flapping, `for` and episodes
# --------------------------------------------------------------------------- #


def test_for_duration_suppresses_short_flapping_runs() -> None:
    # Twenty-four 2-minute runs, one every 30 minutes, on a single series.
    flapping = [(SERIES_A, [(minute, minute + 1) for minute in range(0, 12 * 60, 30)])]
    outcome = run(flapping, flapping, original_for="0m", patched_for="10m")

    assert outcome["original"]["episodes"] == 24
    assert outcome["patched"]["episodes"] == 0
    assert outcome["original"]["mean_episode_minutes"] == 2.0
    assert outcome["reduction_pct"] == 100.0


def test_for_duration_flags_flapping_within_thirty_minutes() -> None:
    # Runs every 10 minutes: each one starts 8 minutes after the previous
    # episode ended, so every episode after the first is a flap.
    series = [(SERIES_A, [(minute, minute + 1) for minute in range(0, 60, 10)])]
    outcome = run(series, series, original_for="0m")

    assert outcome["original"]["episodes"] == 6
    assert outcome["original"]["flaps"] == 5


def test_for_duration_keeps_only_long_runs() -> None:
    original = [(SERIES_A, [(0, 1), (30, 31), (60, 74), (120, 121)])]
    outcome = run(original, original, original_for="0m", patched_for="10m")

    assert outcome["original"]["episodes"] == 4
    # Only the 15-minute run survives a 10-minute `for`.
    assert outcome["patched"]["episodes"] == 1
    assert outcome["reduction_pct"] == 75.0


def test_for_equal_to_run_length_fires() -> None:
    run_length = 10  # ten minutes between first and last sample
    outcome = run([(SERIES_A, [(0, run_length)])], [], original_for="10m")

    assert outcome["original"]["episodes"] == 1
    # Episode is [first + for, last_sample + step] = [10m, 11m].
    assert outcome["original"]["mean_episode_minutes"] == 1.0


def test_for_one_step_longer_does_not_fire() -> None:
    outcome = run([(SERIES_A, [(0, 10)])], [], original_for="11m")

    assert outcome["original"]["episodes"] == 0
    # Samples exist, so this is not the "never true" case, but zero episodes
    # is still too little evidence for an "ok" confidence.
    assert outcome["note"] is None
    assert outcome["confidence"] == "thin"


def test_original_samples_but_no_episodes_does_not_set_never_true_note() -> None:
    outcome = run([(SERIES_A, [(0, 1)])], [], original_for="1h", days=7)

    assert outcome["original"]["episodes"] == 0
    assert outcome["note"] is None
    assert outcome["confidence"] == "thin"


def test_gap_of_exactly_one_and_a_half_steps_stays_one_run() -> None:
    # Samples every step, then a 90 s gap (1.5 x 60 s step), then more samples.
    values = [int(at(m).timestamp()) for m in (0, 1, 2)] + [
        int(at(m).timestamp()) for m in (3.5, 4.5, 5.5)
    ]
    series = [{"metric": SERIES_A, "values": [[ts, "1"] for ts in values]}]
    outcome = replay(
        lambda expr, start, end, step_s: series if expr == "orig" else [],
        {"expr": "orig", "for": "0m"},
        {"expr": "patched", "for": "0m"},
        start=at(0),
        end=at(10),
    )
    assert outcome["original"]["episodes"] == 1


def test_gap_larger_than_one_and_a_half_steps_splits_the_run() -> None:
    # 121 s gap > 1.5 x 60 s -> the running alert resolves.
    values = [int(at(m).timestamp()) for m in (0, 1, 2)] + [
        int(at(m).timestamp()) for m in (4.2, 5.2)
    ]
    series = [{"metric": SERIES_A, "values": [[ts, "1"] for ts in values]}]
    outcome = replay(
        lambda expr, start, end, step_s: series if expr == "orig" else [],
        {"expr": "orig", "for": "0m"},
        {"expr": "patched", "for": "0m"},
        start=at(0),
        end=at(10),
    )
    assert outcome["original"]["episodes"] == 2


def test_flaps_count_close_episodes_only() -> None:
    # Each run is 2 minutes long ([first, last + step]); the second run starts
    # 25 minutes after the first ended (< 30 min), the third 60 minutes later.
    series = [(SERIES_A, [(0, 1), (26, 27), (88, 89)])]
    outcome = run(series, series, original_for="0m")

    assert outcome["original"]["episodes"] == 3
    assert outcome["original"]["flaps"] == 1
    assert FLAP_GAP == timedelta(minutes=30)


def test_episode_end_is_last_sample_plus_one_step() -> None:
    # Samples from 0m to 40m inclusive; episode [first + 5m, last + 1m].
    outcome = run([(SERIES_A, [(0, 40)])], [(SERIES_A, [(0, 40)])], original_for="5m")

    window = outcome["incident_windows"]
    assert len(window) == 1
    assert window[0]["start"] == "2026-11-01T00:05:00Z"
    assert window[0]["end"] == "2026-11-01T00:41:00Z"
    assert window[0]["minutes"] == 36.0
    assert outcome["original"]["mean_episode_minutes"] == 36.0


# --------------------------------------------------------------------------- #
# union minutes and incident windows
# --------------------------------------------------------------------------- #


def test_firing_minutes_are_a_union_across_series() -> None:
    # Two series: A runs 0..10 (episode [0m, 11m]), B runs 5..20 (episode
    # [5m, 21m]); the two overlap.
    original = [(SERIES_A, [(0, 10)]), (SERIES_B, [(5, 20)])]
    outcome = run(original, original, original_for="0m")

    assert outcome["original"]["episodes"] == 2
    # Union of [0m, 11m) and [5m, 21m) is [0m, 21m) = 21 minutes.
    assert outcome["original"]["firing_minutes"] == 21.0


def test_firing_minutes_deduplicate_identical_series() -> None:
    original = [(SERIES_A, [(0, 10)]), (SERIES_B, [(0, 10)])]
    outcome = run(original, original, original_for="0m")

    assert outcome["original"]["episodes"] == 2
    assert outcome["original"]["firing_minutes"] == 11.0


def test_incident_window_lost_when_patch_never_fires() -> None:
    original = [(SERIES_A, [(0, 40)])]
    patched = [(SERIES_A, [(0, 2), (60, 61)])]
    outcome = run(original, patched, original_for="0m", patched_for="10m")

    assert len(outcome["incident_windows"]) == 1
    assert outcome["incident_windows"][0]["minutes"] == 41.0
    assert outcome["incident_windows_lost"] == 1


def test_incident_window_kept_when_patch_fires_inside_it() -> None:
    original = [(SERIES_A, [(0, 40)])]
    patched = [(SERIES_A, [(10, 20)])]
    outcome = run(original, patched, original_for="0m", patched_for="10m")

    assert len(outcome["incident_windows"]) == 1
    assert outcome["patched"]["episodes"] == 1
    assert outcome["incident_windows_lost"] == 0


def test_short_original_episodes_are_not_incident_windows() -> None:
    original = [(SERIES_A, [(0, 1), (60, 61)])]
    outcome = run(original, [], original_for="0m", incident_min=30)

    # Only the 21-minute episode of B is below the 30-minute threshold too.
    assert outcome["incident_windows"] == []
    assert outcome["incident_windows_lost"] == 0


def test_overlapping_original_episodes_merge_into_one_incident_window() -> None:
    original = [(SERIES_A, [(0, 20)]), (SERIES_B, [(10, 40)])]
    outcome = run(original, [], original_for="0m")

    assert len(outcome["incident_windows"]) == 1
    assert outcome["incident_windows"][0]["start"] == "2026-11-01T00:00:00Z"
    # [10m + 0, 40m + 1m] extended by A's [0m, 21m] -> ends at 41m.
    assert outcome["incident_windows"][0]["end"] == "2026-11-01T00:41:00Z"


# --------------------------------------------------------------------------- #
# confidence, reduction, empty original
# --------------------------------------------------------------------------- #


def test_original_with_no_samples_sets_note_and_thin_confidence() -> None:
    outcome = run([], [(SERIES_A, [(0, 100)])], days=14)

    assert outcome["note"] == "original never true in window"
    assert outcome["confidence"] == "thin"
    assert outcome["original"]["episodes"] == 0
    assert outcome["patched"]["episodes"] == 1


def test_reduction_pct_is_zero_when_original_never_fired() -> None:
    outcome = run([], [(SERIES_A, [(0, 100)])])

    assert outcome["reduction_pct"] == 0


def test_reduction_pct_with_zero_patched_episodes() -> None:
    outcome = run([(SERIES_A, [(0, 1), (60, 61)])], [(SERIES_A, [(0, 1)])], patched_for="10m")

    assert outcome["original"]["episodes"] == 2
    assert outcome["patched"]["episodes"] == 0
    assert outcome["reduction_pct"] == 100.0


def test_confidence_ok_with_long_span_and_enough_episodes() -> None:
    # 7 days of data (168h >= 72h) and 3 episodes.
    original = [(SERIES_A, [(60, 70), (2880, 2890), (6000, 6010)])]
    outcome = run(original, original, original_for="0m", days=7)

    assert outcome["window"]["data_span_hours"] >= 72
    assert outcome["original"]["episodes"] == 3
    assert outcome["confidence"] == "ok"


def test_confidence_thin_when_span_below_72_hours() -> None:
    original = [(SERIES_A, [(0, 10), (600, 610), (1200, 1210)])]
    outcome = run(original, original, original_for="0m", days=2)  # 48h span

    assert outcome["window"]["data_span_hours"] < 72
    assert outcome["confidence"] == "thin"


def test_confidence_thin_when_fewer_than_three_episodes() -> None:
    original = [(SERIES_A, [(60, 70), (6000, 6010)])]
    outcome = run(original, original, original_for="0m", days=7)

    assert outcome["window"]["data_span_hours"] >= 72
    assert outcome["original"]["episodes"] == 2
    assert outcome["confidence"] == "thin"


def test_data_span_covers_samples_of_both_expressions() -> None:
    # The patched expression extends past the original's last sample.
    original = [(SERIES_A, [(60, 70)])]
    patched = [(SERIES_A, [(600, 610)])]
    outcome = run(original, patched, original_for="0m", days=2)

    # 60m .. 610m inclusive of the last sample = 550 minutes.
    assert outcome["window"]["data_span_hours"] == round(550 / 60, 1)


def test_data_span_is_zero_without_samples() -> None:
    outcome = run([], [], days=7)

    assert outcome["window"]["data_span_hours"] == 0.0


# --------------------------------------------------------------------------- #
# result shape
# --------------------------------------------------------------------------- #


def test_result_is_json_serialisable() -> None:
    original = [(SERIES_A, [(0, 40)])]
    patched = [(SERIES_A, [(0, 20)])]
    outcome = run(original, patched, original_for="0m", patched_for="5m")

    decoded = json.loads(json.dumps(outcome))
    assert set(decoded) == {
        "window",
        "original",
        "patched",
        "reduction_pct",
        "incident_windows",
        "incident_windows_lost",
        "confidence",
        "note",
    }
    assert set(decoded["window"]) == {"start", "end", "step_s", "data_span_hours"}
    assert decoded["window"]["start"] == "2026-11-01T00:00:00Z"
    assert decoded["window"]["step_s"] == STEP
    assert decoded["confidence"] in {"ok", "thin"}
    assert isinstance(decoded["incident_windows_lost"], int)
    for key in ("episodes", "firing_minutes", "flaps", "mean_episode_minutes"):
        assert key in decoded["original"]
        assert key in decoded["patched"]


def test_replay_passes_window_and_step_to_fetch() -> None:
    calls: list[tuple[str, datetime, datetime, int]] = []
    replay(
        fetch_from([], [], calls=calls),
        {"expr": "orig", "for": "0m"},
        {"expr": "patched", "for": "0m"},
        start=at(0),
        end=at(120),
        step_s=30,
    )

    assert [call[0] for call in calls] == ["orig", "patched"]
    assert calls[0][1] == at(0)
    assert calls[0][2] == at(120)
    assert calls[0][3] == 30


def test_inverted_window_raises() -> None:
    with pytest.raises(ValueError):
        replay(
            fetch_from([], []),
            {"expr": "orig", "for": "0m"},
            {"expr": "patched", "for": "0m"},
            start=at(120),
            end=at(0),
        )


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #


def test_chunking_splits_fourteen_days_at_sixty_seconds() -> None:
    end = START + timedelta(days=14)
    chunks = chunk_ranges(START, end, 60)

    assert len(chunks) > 1
    for start, stop in chunks:
        points = int((stop - start).total_seconds() // 60) + 1
        assert points <= MAX_POINTS_PER_REQUEST
    # Covers the full range without leaving a gap; adjacent chunks share one
    # boundary sample so no step is queried twice.
    assert chunks[0][0] == START
    assert chunks[-1][1] == end
    for (_, first_end), (second_start, _) in zip(chunks, chunks[1:], strict=False):
        assert first_end == second_start


def test_chunking_single_chunk_for_small_range() -> None:
    chunks = chunk_ranges(START, START + timedelta(hours=1), 60)

    assert chunks == [(START, START + timedelta(hours=1))]


def test_http_fetch_chunks_requests_and_merges_series(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[tuple[int, int, int]] = []

    class FakeResponse:
        status = 200

        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float | None = None) -> FakeResponse:
        query = dict(part.split("=", 1) for part in request.full_url.split("?", 1)[1].split("&"))
        requested.append((int(query["start"]), int(query["end"]), int(query["step"])))
        start = int(query["start"])
        return FakeResponse(
            json.dumps(
                {
                    "status": "success",
                    "data": {
                        "result": [
                            {
                                "metric": {"job": "checkout"},
                                "values": [[start, "1"]],
                            }
                        ]
                    },
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    fetch = http_fetch("http://vm.local:18428/")
    end = START + timedelta(days=14)
    result = fetch("up > 0", START, end, 60)

    assert len(requested) == len(chunk_ranges(START, end, 60))
    assert all(step == 60 for _, _, step in requested)
    assert len(result) == 1
    assert len(result[0]["values"]) == len(requested)


def test_http_fetch_raises_clear_error_on_non_200(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import urllib.error

    def fake_urlopen(request: Any, timeout: float | None = None) -> Any:
        raise urllib.error.HTTPError(
            request.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"overloaded")
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    fetch = http_fetch("http://vm.local:18428")

    with pytest.raises(ReplayError, match="HTTP 503"):
        fetch("up > 0", START, START + timedelta(hours=1), 60)


def test_http_fetch_raises_when_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    def fake_urlopen(request: Any, timeout: float | None = None) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    fetch = http_fetch("http://vm.local:18428")

    with pytest.raises(ReplayError, match="could not reach"):
        fetch("up > 0", START, START + timedelta(hours=1), 60)


# --------------------------------------------------------------------------- #
# step backoff on VictoriaMetrics "not enough memory"
# --------------------------------------------------------------------------- #

#: The body VictoriaMetrics returns when a range query is too heavy.
VM_TOO_HEAVY = (
    "not enough memory for processing kube_pod_created with 14.0M data points; "
    "either reduce the query range or increase `step` query arg (step=60s)"
)


def _http_422(monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    import io
    import urllib.error

    def fake_urlopen(request: Any, timeout: float | None = None) -> Any:
        raise urllib.error.HTTPError(
            request.full_url, 422, "Unprocessable Entity", {}, io.BytesIO(body.encode("utf-8"))
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)


def test_http_fetch_raises_step_too_fine_for_vm_memory_422(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _http_422(monkeypatch, VM_TOO_HEAVY)
    fetch = http_fetch("http://vm.local:18428")

    with pytest.raises(StepTooFine, match="HTTP 422") as excinfo:
        fetch("up > 0", START, START + timedelta(hours=1), 60)
    # The caller still sees a ReplayError, so existing handlers keep working.
    assert isinstance(excinfo.value, ReplayError)
    assert "`step`" in str(excinfo.value)


@pytest.mark.parametrize(
    "body",
    [
        "not enough memory for processing kube_pod_created",
        "STEP IS TOO SMALL",  # case-insensitive test for "step"
    ],
)
def test_http_fetch_step_too_fine_matches_either_phrase(
    monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    _http_422(monkeypatch, body)
    fetch = http_fetch("http://vm.local:18428")

    with pytest.raises(StepTooFine):
        fetch("up > 0", START, START + timedelta(hours=1), 60)


def test_http_fetch_unrelated_422_is_a_plain_replay_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _http_422(monkeypatch, "invalid parameter 'query': parse error: unexpected end of input")
    fetch = http_fetch("http://vm.local:18428")

    with pytest.raises(ReplayError) as excinfo:
        fetch("up > 0", START, START + timedelta(hours=1), 60)
    assert not isinstance(excinfo.value, StepTooFine)
    assert "HTTP 422" in str(excinfo.value)


def _step_sensitive_fetch(
    too_fine_at: set[int] | None = None,
    *,
    calls: list[int] | None = None,
    original: Runs | None = None,
):
    """A fetch that raises :class:`StepTooFine` below a given step."""
    default_original = [(SERIES_A, [(60, 70), (2880, 2890), (6000, 6010)])]
    original_runs = default_original if original is None else original

    def fetch(expr: str, start: datetime, end: datetime, step_s: int):
        if calls is not None:
            calls.append(step_s)
        if too_fine_at is not None and step_s in too_fine_at:
            raise StepTooFine(f"query_range failed with HTTP 422 ... (step={step_s}s)")
        runs = original_runs if expr == "orig" else original_runs
        return result_for(runs)

    return fetch


def test_replay_with_backoff_widens_the_step_and_reports_it() -> None:
    calls: list[int] = []
    outcome = replay_with_backoff(
        _step_sensitive_fetch({60}, calls=calls),
        {"expr": "orig", "for": "0m"},
        {"expr": "patched", "for": "0m"},
        start=at(0),
        end=at(7 * 24 * 60),
    )

    # The whole replay reruns at the coarser step: the original expression
    # failed at 60s, then both expressions were retried at 300s.
    assert calls == [60, 300, 300]
    assert outcome["window"]["step_s"] == 300
    assert outcome["step_backoff"] == [60, 300]
    assert outcome["confidence"] == "thin"  # 300s step cannot be "ok"
    assert outcome["original"]["episodes"] == 3


def test_replay_with_backoff_does_not_mark_a_single_step() -> None:
    outcome = replay_with_backoff(
        _step_sensitive_fetch(None),
        {"expr": "orig", "for": "0m"},
        {"expr": "patched", "for": "0m"},
        start=at(0),
        end=at(7 * 24 * 60),
    )

    assert outcome["window"]["step_s"] == 60
    assert "step_backoff" not in outcome
    assert outcome["confidence"] == "ok"  # a 60s step may still be "ok"


def test_replay_with_backoff_gives_up_after_two_retries() -> None:
    calls: list[int] = []
    with pytest.raises(ReplayError, match="every step") as excinfo:
        replay_with_backoff(
            _step_sensitive_fetch({60, 300, 1500}, calls=calls),
            {"expr": "orig", "for": "0m"},
            {"expr": "patched", "for": "0m"},
            start=at(0),
            end=at(7 * 24 * 60),
        )

    assert calls == [60, 300, 1500]  # three attempts, then stop
    assert not isinstance(excinfo.value, StepTooFine)
    assert "60s, 300s, 1500s" in str(excinfo.value)
    assert "HTTP 422" in str(excinfo.value)  # the VictoriaMetrics reason survives


def test_replay_with_backoff_never_exceeds_the_cap() -> None:
    calls: list[int] = []
    with pytest.raises(ReplayError, match="every step"):
        replay_with_backoff(
            _step_sensitive_fetch({1000, 1800}, calls=calls),
            {"expr": "orig", "for": "0m"},
            {"expr": "patched", "for": "0m"},
            start=at(0),
            end=at(7 * 24 * 60),
            step_s=1000,
            max_retries=1,
        )

    # 1000 * 5 = 5000 is capped at 1800s, tried once (max_retries=1), then stop.
    assert calls == [1000, 1800]


def test_replay_with_backoff_capped_step_that_works_is_used() -> None:
    calls: list[int] = []
    outcome = replay_with_backoff(
        _step_sensitive_fetch({400, 5000}, calls=calls),
        {"expr": "orig", "for": "0m"},
        {"expr": "patched", "for": "0m"},
        start=at(0),
        end=at(7 * 24 * 60),
        step_s=400,
        max_step_s=1000,
    )

    # 400 * 5 = 2000 would exceed the cap, so the next step is 1000s (which works).
    assert calls == [400, 1000, 1000]
    assert outcome["window"]["step_s"] == 1000
    assert outcome["step_backoff"] == [400, 1000]
    assert outcome["confidence"] == "thin"


def test_replay_with_backoff_capped_step_that_fails_stops() -> None:
    calls: list[int] = []
    with pytest.raises(ReplayError, match="every step"):
        replay_with_backoff(
            _step_sensitive_fetch({400, 1000}, calls=calls),
            {"expr": "orig", "for": "0m"},
            {"expr": "patched", "for": "0m"},
            start=at(0),
            end=at(7 * 24 * 60),
            step_s=400,
            max_step_s=1000,
        )

    # The cap was already reached, so there is nothing coarser left to try.
    assert calls == [400, 1000]


def test_replay_with_backoff_does_not_retry_other_errors() -> None:
    calls: list[int] = []

    def fetch(expr: str, start: datetime, end: datetime, step_s: int):
        calls.append(step_s)
        raise ReplayError("could not reach http://vm.local:18428: connection refused")

    with pytest.raises(ReplayError, match="connection refused"):
        replay_with_backoff(
            fetch,
            {"expr": "orig", "for": "0m"},
            {"expr": "patched", "for": "0m"},
            start=at(0),
            end=at(7 * 24 * 60),
        )

    assert calls == [60]


def test_confidence_is_thin_for_a_coarse_step() -> None:
    # Seven days and three episodes would be "ok" at a 60s step ...
    original = [(SERIES_A, [(60, 70), (2880, 2890), (6000, 6010)])]
    assert run(original, original, original_for="0m", days=7)["confidence"] == "ok"
    # ... but a coarser step samples too sparsely to keep that confidence.
    outcome = replay(
        fetch_from(original, original),
        {"expr": "orig", "for": "0m"},
        {"expr": "patched", "for": "0m"},
        start=at(0),
        end=at(7 * 24 * 60),
        step_s=300,
    )
    assert outcome["window"]["step_s"] == 300
    assert outcome["confidence"] == "thin"
