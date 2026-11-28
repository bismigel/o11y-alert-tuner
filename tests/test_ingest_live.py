"""Offline tests for the live vmalert / VictoriaMetrics ingest.

Every test injects a fake ``fetch_json`` so nothing touches the network.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
import urllib.parse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from alert_tuner.live import (
    CSV_COLUMNS,
    LiveIngestError,
    alerts_query,
    count_silences,
    csv_rows,
    fetch_alert_series,
    fetch_json,
    ingest,
    parse_rules_payload,
    plan_chunks,
    render_duration,
    series_episodes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ingest_live.py"
NOW = datetime(2026, 11, 27, 0, 0, 0, tzinfo=UTC)
STEP = 60


def _ts(moment: datetime) -> float:
    return moment.timestamp()


def _rules_payload() -> dict:
    return {
        "status": "success",
        "data": {
            "groups": [
                {
                    "name": "workloads",
                    "file": "/etc/rules/workloads.yml",
                    "rules": [
                        {
                            "type": "recording",
                            "name": "job:http_requests:rate5m",
                            "query": "sum by (job) (rate(http_requests_total[5m]))",
                        },
                        {
                            "type": "alerting",
                            "name": "HighHTTP5xxRate",
                            "query": "  sum(rate(http_requests_total[5m])) > 2  ",
                            "duration": 5400,
                            "labels": {"severity": "critical", "team": "edge"},
                            "annotations": {"summary": "5xx spike"},
                            "state": "firing",
                            "health": "ok",
                            "lastSamples": 12,
                            "lastSeriesFetched": 7,
                        },
                        {
                            "type": "alerting",
                            "name": "NeverFiredAlert",
                            "query": "up == 0",
                            "duration": 0,
                            "labels": {"severity": "warning"},
                            "annotations": {},
                            "state": "inactive",
                            "health": "ok",
                        },
                    ],
                },
                {
                    "name": "platform",
                    "file": "/etc/rules/platform.yml",
                    "rules": [
                        {
                            "type": "alerting",
                            "name": "FlappyDiskAlert",
                            "query": "node_filesystem_avail_bytes < 1",
                            "duration": 600,
                            "labels": {"severity": "info"},
                            "annotations": {"summary": "disk"},
                            "state": "pending",
                            "health": "err",
                            "lastSeriesFetched": 3,
                        }
                    ],
                },
            ]
        },
    }


def _values(*runs: tuple[datetime, datetime], step: int = STEP) -> list[list[float]]:
    """Expand (earlier, later) inclusive runs into ``[ts, "1"]`` samples."""
    samples: list[list[float]] = []
    for earlier, later in runs:
        if earlier > later:
            earlier, later = later, earlier
        moment = earlier
        while moment <= later:
            samples.append([_ts(moment), "1"])
            moment += timedelta(seconds=step)
    return samples


def _at(days_ago: float, minutes_ago: float = 0.0) -> datetime:
    """``NOW`` shifted back by ``days_ago`` days and ``minutes_ago`` minutes."""
    return NOW - timedelta(days=days_ago, minutes=minutes_ago)


# HighHTTP5xxRate: 3 episodes on one series; the second starts less than 30
# minutes after the first ended, the third does not -> flaps = 1.


HTTP_SERIES = _values(
    (_at(1, 200), _at(1, 202)),  # episode 1: 3 samples, 2 min long
    (_at(1, 175), _at(1, 178)),  # starts 20 min after episode 1 ended -> flap
    (_at(1, 72), _at(1, 85)),  # starts 90 min after -> no flap; 13 min long
)

# FlappyDiskAlert: one episode with a gap of exactly 2 x step inside it
# (the sample 2 minutes in is missing: 1 min -> 3 min == 2 x step).
DISK_SERIES = [
    [_ts(_at(5, 0)), "1"],
    [_ts(_at(5, 1)), "1"],
    [_ts(_at(5, 3)), "1"],
    [_ts(_at(5, 4)), "1"],
    [_ts(_at(5, 5)), "0"],  # explicitly not firing: ignored
]


def _vm_payloads() -> dict[str, dict]:
    return {
        "HighHTTP5xxRate": {
            "status": "success",
            "data": {
                "resultType": "matrix",
                "result": [
                    {
                        "metric": {
                            "__name__": "ALERTS",
                            "alertname": "HighHTTP5xxRate",
                            "alertstate": "firing",
                            "severity": "critical",
                        },
                        "values": HTTP_SERIES,
                    }
                ],
            },
        },
        "FlappyDiskAlert": {
            "status": "success",
            "data": {
                "resultType": "matrix",
                "result": [
                    {
                        "metric": {
                            "__name__": "ALERTS",
                            "alertname": "FlappyDiskAlert",
                            "alertstate": "firing",
                        },
                        "values": DISK_SERIES,
                    }
                ],
            },
        },
    }


def _silences() -> list[dict]:
    return [
        {
            "id": "s1",
            "matchers": [{"name": "alertname", "value": "HighHTTP5xxRate", "isRegex": False}],
            "status": {"state": "active"},
        },
        {
            "id": "s2",
            "matchers": [{"name": "alertname", "value": "HighHTTP5xxRate", "isRegex": False}],
            "status": {"state": "expired"},
        },
        {
            "id": "s3",
            "matchers": [{"name": "alertname", "value": "OtherAlert", "isRegex": False}],
            "status": {"state": "active"},
        },
        {
            "id": "s4",
            "matchers": [{"name": "severity", "value": "critical", "isRegex": False}],
            "status": {"state": "active"},
        },
    ]


class FakeCluster:
    """Fake HTTP layer that answers the three read-only endpoints."""

    def __init__(self) -> None:
        self.urls: list[str] = []
        self._alertname = ""

    def __call__(self, url: str) -> dict:
        self.urls.append(url)
        if url.endswith("/api/v1/rules"):
            return _rules_payload()
        if "/api/v1/query_range" in url:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["query"][0]
            match = re.search(r'alertname="([^"]+)"', query)
            alertname = match.group(1) if match else ""
            payload = _vm_payloads().get(alertname)
            return payload or {"status": "success", "data": {"resultType": "matrix", "result": []}}
        if url.endswith("/api/v2/silences"):
            return _silences()
        raise AssertionError(f"unexpected URL {url}")


def _ingest(fetch: FakeCluster, *, days: int = 14) -> object:
    return ingest(
        vmalert_url="http://vmalert:18880",
        vm_url="http://vm:18428",
        alertmanager_url="http://am:19093",
        days=days,
        step=STEP,
        fetch_json=fetch,
        now=NOW,
    )


def _records_by_id(result: object) -> dict[str, dict]:
    return {record["id"]: record for record in result.records}  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Rules parsing and formatting
# ---------------------------------------------------------------------------


def test_rules_parsing_keeps_alerting_only() -> None:
    rules = parse_rules_payload(_rules_payload())

    # The recording rule ``job:http_requests:rate5m`` is dropped.
    assert [rule.name for rule in rules] == [
        "HighHTTP5xxRate",
        "NeverFiredAlert",
        "FlappyDiskAlert",
    ]


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(600, "10m"), (5400, "1h30m"), (0, "0m"), (45, "45s"), (90061, "1d1h1m1s")],
)
def test_render_duration(seconds: int, expected: str) -> None:
    assert render_duration(seconds) == expected


# ---------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------


def test_episode_gap_of_two_steps_stays_one_episode() -> None:
    episodes = series_episodes(DISK_SERIES, STEP)

    assert len(episodes) == 1
    # Samples at t+0, t+1 and t+3/T+4 minutes: one 4 minute episode.
    assert episodes[0].duration_minutes == 4.0


def test_episode_gap_above_two_steps_starts_a_new_episode() -> None:
    values = [
        [_ts(_at(1, 0)), "1"],
        [_ts(_at(1, 1)), "1"],
        [_ts(_at(1, 5)), "1"],
    ]  # samples 4 min apart: a gap of 3 x step, above the tolerance

    assert len(series_episodes(values, STEP)) == 2


def test_episodes_ignore_non_firing_samples() -> None:
    values = [
        [_ts(_at(1, 1)), "0"],
        [_ts(_at(1, 0)), "1"],
    ]

    episodes = series_episodes(values, STEP)
    assert len(episodes) == 1
    assert episodes[0].start == _at(1, 0)


# ---------------------------------------------------------------------------
# Silences
# ---------------------------------------------------------------------------


def test_count_silences_matches_alertname_in_any_state() -> None:
    assert count_silences(_silences(), "HighHTTP5xxRate") == 2
    assert count_silences(_silences(), "OtherAlert") == 1
    assert count_silences(_silences(), "MissingAlert") == 0


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def test_fourteen_days_at_step_60_is_chunked_below_10000_points() -> None:
    end = NOW
    start = NOW - timedelta(days=14)
    chunks = plan_chunks(start, end, STEP)

    assert len(chunks) == 3
    points = [int((stop - begin).total_seconds()) // STEP + 1 for begin, stop in chunks]
    assert all(count <= 10000 for count in points)
    assert chunks[0][0] == start
    assert chunks[-1][1] == end
    assert chunks[0][1] < chunks[1][0]
    assert chunks[1][1] < chunks[2][0]


def test_fetch_alert_series_issues_one_request_per_chunk() -> None:
    urls: list[str] = []

    def fake(url: str) -> dict:
        urls.append(url)
        return {"data": {"result": []}}

    fetch_alert_series(
        "http://vm:18428",
        "HighHTTP5xxRate",
        start=NOW - timedelta(days=14),
        end=NOW,
        step_seconds=STEP,
        fetch_json=fake,
    )

    assert len(urls) == 3
    for url in urls:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["query"][0]
        assert query == 'ALERTS{alertname="HighHTTP5xxRate",alertstate="firing"}'
    assert all("/api/v1/query_range" in url for url in urls)


def test_alerts_query_escapes_label_value() -> None:
    assert alerts_query('Odd"Name') == 'ALERTS{alertname="Odd\\"Name",alertstate="firing"}'


# ---------------------------------------------------------------------------
# End-to-end record building
# ---------------------------------------------------------------------------


def test_ingest_builds_expected_stats() -> None:
    result = _ingest(FakeCluster())
    records = _records_by_id(result)

    assert set(records) == {
        "platform-flappydiskalert",
        "workloads-highhttp5xxrate",
        "workloads-neverfiredalert",
    }

    http = records["workloads-highhttp5xxrate"]
    stats = http["input"]["stats_30d"]
    assert stats["fires"] == 3
    assert stats["flaps"] == 1
    assert stats["resolved"] == 3
    assert stats["mean_fire_duration_minutes"] == pytest.approx(6.0, abs=0.1)
    assert stats["silences"] == 2
    assert stats["distinct_series"] == 7
    assert stats["last_fired"] == "2026-11-25T22:48:00Z"
    assert stats["paged_incidents"] is None
    assert stats["true_positive_incidents"] is None
    assert stats["false_positive_rate"] is None
    # Observed span is 5 days (disk alert), so 14 clamps down to 5.
    assert stats["window_days"] == pytest.approx(5.0, abs=0.01)

    never = records["workloads-neverfiredalert"]
    assert never["input"]["stats_30d"]["fires"] == 0
    assert never["input"]["stats_30d"]["flaps"] == 0
    assert never["input"]["stats_30d"]["last_fired"] is None
    assert never["input"]["stats_30d"]["mean_fire_duration_minutes"] == 0.0
    # lastSeriesFetched absent -> null
    assert never["input"]["stats_30d"]["distinct_series"] is None

    disk = records["platform-flappydiskalert"]
    assert disk["input"]["stats_30d"]["fires"] == 1
    assert disk["input"]["stats_30d"]["flaps"] == 0


def test_alert_rule_mapping() -> None:
    records = _records_by_id(_ingest(FakeCluster()))

    rule = records["workloads-highhttp5xxrate"]["input"]["alert_rule"]
    assert rule["alert"] == "HighHTTP5xxRate"
    assert rule["expr"] == "sum(rate(http_requests_total[5m])) > 2"
    assert rule["for"] == "1h30m"
    assert rule["labels"] == {"severity": "critical", "team": "edge"}
    assert rule["annotations"] == {"summary": "5xx spike"}

    never = records["workloads-neverfiredalert"]["input"]["alert_rule"]
    assert never["for"] == "0m"


def test_records_have_input_keys_and_no_labels() -> None:
    result = _ingest(FakeCluster())

    for record in result.records:  # type: ignore[attr-defined]
        assert set(record["input"]) == {"alert_rule", "stats_30d", "ack_notes"}
        assert record["input"]["ack_notes"] == []
        assert record["metadata"]["expected_classification"] is None
        assert record["metadata"]["expected_action"] is None
        assert record["metadata"]["scenario_id"] == record["id"]
        assert record["metadata"]["source"] == "live-cluster"
        assert record["metadata"]["group"]
        json.dumps(record)


def test_duplicate_rule_names_get_unique_ids() -> None:
    payload = _rules_payload()
    duplicate = copy.deepcopy(payload["data"]["groups"][0]["rules"][1])
    payload["data"]["groups"][1]["rules"].append(duplicate)

    def fake(url: str) -> dict:
        if url.endswith("/api/v1/rules"):
            return payload
        return FakeCluster()(url)

    result = _ingest(fake)
    ids = [record["id"] for record in result.records]  # type: ignore[attr-defined]
    assert len(ids) == len(set(ids))
    assert "workloads-highhttp5xxrate" in ids
    assert "platform-highhttp5xxrate" in ids


def test_metadata_carries_rule_context() -> None:
    records = _records_by_id(_ingest(FakeCluster()))

    meta = records["platform-flappydiskalert"]["metadata"]
    assert meta["alert"] == "FlappyDiskAlert"
    assert meta["group"] == "platform"
    assert meta["file"] == "/etc/rules/platform.yml"
    assert meta["state"] == "pending"
    assert meta["health"] == "err"


def test_window_days_clamps_to_observed_span() -> None:
    result = _ingest(FakeCluster(), days=30)

    # Earliest ALERTS sample (the disk alert) is 5 days before NOW, so the
    # requested 30 days clamp down to the observed span.
    assert result.window_days == pytest.approx(5.0, abs=0.01)  # type: ignore[attr-defined]
    for record in result.records:  # type: ignore[attr-defined]
        assert record["input"]["stats_30d"]["window_days"] == result.window_days  # type: ignore


def test_window_days_uses_requested_days_when_span_is_longer() -> None:
    result = _ingest(FakeCluster(), days=2)
    assert result.window_days == pytest.approx(2.0)  # type: ignore[attr-defined]


def test_window_days_is_at_least_one_day() -> None:
    result = _ingest(FakeCluster())
    assert result.window_days >= 1.0  # type: ignore[attr-defined]


def test_summary_lines_mention_counts() -> None:
    from alert_tuner.live import summary_lines

    lines = summary_lines(_ingest(FakeCluster()))
    text = "\n".join(lines)
    assert "rules read: 3" in text
    assert "ever fired: 2/3" in text
    assert "window_days used" in text
    assert "firing=1" in text and "inactive=1" in text and "pending=1" in text


# ---------------------------------------------------------------------------
# CSV for the labeller
# ---------------------------------------------------------------------------


def test_csv_header_and_rows() -> None:
    result = _ingest(FakeCluster())
    rows = csv_rows(result.records)  # type: ignore[attr-defined]

    assert rows[0] == list(CSV_COLUMNS)
    assert rows[0] == [
        "id",
        "alert",
        "state",
        "fires",
        "flaps",
        "distinct_series",
        "expected_classification",
        "notes",
    ]
    assert len(rows) == len(result.records) + 1  # type: ignore[attr-defined]
    for row in rows[1:]:
        assert len(row) == len(CSV_COLUMNS)
        assert row[-2] == "" and row[-1] == ""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_script():
    spec = importlib.util.spec_from_file_location("ingest_live_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_cli_writes_jsonl_and_csv(tmp_path: Path) -> None:
    script = _load_script()
    out = tmp_path / "live_inputs.jsonl"
    labels = tmp_path / "live_labels.csv"

    # Patch the module-level ingest with one bound to the fake HTTP layer.
    fake = FakeCluster()

    def fake_ingest(**kwargs):
        kwargs["fetch_json"] = fake
        kwargs["now"] = NOW
        return ingest(**kwargs)

    script.ingest = fake_ingest
    code = script.main(
        [
            "--out",
            str(out),
            "--labels-out",
            str(labels),
            "--days",
            "14",
            "--step",
            "60",
        ]
    )

    assert code == 0
    records = [json.loads(line) for line in out.read_text().splitlines() if line]
    assert len(records) == 3
    assert set(records[0]["input"]) == {"alert_rule", "stats_30d", "ack_notes"}

    header = labels.read_text().splitlines()[0]
    assert header == ",".join(CSV_COLUMNS)


def test_cli_dry_run_writes_nothing(tmp_path: Path) -> None:
    script = _load_script()
    out = tmp_path / "live_inputs.jsonl"

    def fake_ingest(**kwargs):
        kwargs["fetch_json"] = FakeCluster()
        kwargs["now"] = NOW
        return ingest(**kwargs)

    script.ingest = fake_ingest
    code = script.main(["--out", str(out), "--dry-run"])

    assert code == 0
    assert not out.exists()


def test_cli_network_error_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load_script()
    out = tmp_path / "live_inputs.jsonl"

    def failing_fetch(url: str) -> dict:
        raise LiveIngestError(f"GET {url} failed: connection refused")

    def fake_ingest(**kwargs):
        kwargs["fetch_json"] = failing_fetch
        kwargs["now"] = NOW
        return ingest(**kwargs)

    script.ingest = fake_ingest
    code = script.main(["--out", str(out)])

    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err
    assert not out.exists()


def test_fetch_json_reports_network_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    with pytest.raises(LiveIngestError, match="connection refused"):
        fetch_json("http://localhost:1/api/v1/rules")
