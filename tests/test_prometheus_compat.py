"""Offline tests for running against plain Prometheus + Alertmanager.

Prometheus and VictoriaMetrics share the ``/api/v1/rules``, ``/api/v1/series``
and ``/api/v1/query_range`` shapes, but not every feature: Prometheus rejects
VictoriaMetrics' relative ``start=-3d``, has no ``lastSeriesFetched`` on a rule
and caps a range query at 11,000 points per series.  Nothing here touches the
network: HTTP calls are injected or stubbed.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import urllib.parse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from alert_tuner import deadcheck, live
from alert_tuner.live import (
    LiveAlertRule,
    ingest,
    parse_rules_payload,
    resolve_distinct_series,
    selector_series_count,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
INGEST_SCRIPT = REPO_ROOT / "scripts" / "ingest_live.py"
TUNE_SCRIPT = REPO_ROOT / "scripts" / "tune_alert.py"
DEAD_SCRIPT = REPO_ROOT / "scripts" / "find_dead_alerts.py"

NOW = datetime(2026, 11, 27, 0, 0, 0, tzinfo=UTC)
STEP = 60


# ---------------------------------------------------------------------------
# Payloads
# ---------------------------------------------------------------------------


def prometheus_rules_payload() -> dict:
    """A realistic Prometheus 3.x ``/api/v1/rules`` payload (no lastSeriesFetched)."""
    return {
        "status": "success",
        "data": {
            "groups": [
                {
                    "name": "workloads",
                    "file": "/etc/prometheus/rules/workloads.yml",
                    "interval": 30,
                    "limit": 0,
                    "evaluationTime": 0.000418899,
                    "lastEvaluation": "2026-11-26T23:59:30.000418899Z",
                    "rules": [
                        {
                            "state": "inactive",
                            "name": "job:http_requests:rate5m",
                            "query": "sum by (job) (rate(http_requests_total[5m]))",
                            "duration": 0,
                            "labels": {},
                            "annotations": {},
                            "alerts": [],
                            "health": "ok",
                            "type": "recording",
                            "lastEvaluation": "2026-11-26T23:59:30.000418899Z",
                            "evaluationTime": 0.00021383,
                        },
                        {
                            "state": "firing",
                            "name": "HighHTTP5xxRate",
                            "query": 'sum(rate(http_requests_total{code=~"5.."}[5m])) > 2',
                            "duration": 5400,
                            "keepFiringFor": 120,
                            "labels": {"severity": "critical", "team": "edge"},
                            "annotations": {"summary": "5xx spike"},
                            "alerts": [
                                {
                                    "labels": {
                                        "alertname": "HighHTTP5xxRate",
                                        "severity": "critical",
                                    },
                                    "annotations": {"summary": "5xx spike"},
                                    "state": "firing",
                                    "activeAt": "2026-11-26T22:48:00Z",
                                    "value": "2.5e+00",
                                }
                            ],
                            "health": "ok",
                            "type": "alerting",
                            "lastEvaluation": "2026-11-26T23:59:30.000418899Z",
                            "evaluationTime": 0.000190418,
                        },
                        {
                            # Prometheus reports `duration` as seconds and it may be a float.
                            "state": "pending",
                            "name": "NodeSlowDisk",
                            "query": "node_disk_io_time_seconds_total > 0.9",
                            "duration": 120.5,
                            "keepFiringFor": 0,
                            "labels": {"severity": "warning"},
                            "annotations": {},
                            "alerts": [],
                            "health": "err",
                            "type": "alerting",
                            "lastEvaluation": "2026-11-26T23:59:30.000418899Z",
                            "evaluationTime": 0.001,
                        },
                    ],
                }
            ]
        },
    }


def _rule(name: str, query: str, **kwargs) -> LiveAlertRule:
    return LiveAlertRule(
        name=name,
        group="workloads",
        file=None,
        query=query,
        duration_seconds=kwargs.pop("duration_seconds", 300),
        **kwargs,
    )


def _counts(mapping: dict[str, int | None] | None = None):
    """Fake ``series_count``; unknown selectors count as one series."""
    mapping = mapping or {}
    calls: list[str] = []

    def series_count(selector: str) -> int | None:
        calls.append(selector)
        return mapping.get(selector, 1)

    series_count.calls = calls  # type: ignore[attr-defined]
    return series_count


# ---------------------------------------------------------------------------
# Real incompatibility 2: no lastSeriesFetched on a Prometheus rule
# ---------------------------------------------------------------------------


def test_parse_rules_payload_accepts_a_prometheus_3x_payload() -> None:
    rules = parse_rules_payload(prometheus_rules_payload())

    # The recording rule is dropped, both alerting rules are kept.
    assert [rule.name for rule in rules] == ["HighHTTP5xxRate", "NodeSlowDisk"]
    http, disk = rules
    assert http.last_series_fetched is None
    assert http.duration_seconds == 5400
    assert http.state == "firing"
    assert http.health == "ok"
    assert http.labels == {"severity": "critical", "team": "edge"}
    assert http.alert_rule()["for"] == "1h30m"
    # A float duration is truncated to whole seconds ("2m").
    assert disk.last_series_fetched is None
    assert disk.duration_seconds == 120
    assert disk.alert_rule()["for"] == "2m"
    assert disk.health == "err"


def test_prometheus_payload_round_trips_through_build_record() -> None:
    rule = parse_rules_payload(prometheus_rules_payload())[0]
    record = live.build_record(
        rule, stats=live.summarize_episodes([], end=NOW, step_seconds=STEP,
                                            window_days=1.0, silences=0,
                                            distinct_series=None)
    )
    # The record shape is engine-independent.
    assert set(record["input"]) == {"alert_rule", "stats_30d", "ack_notes"}
    assert record["input"]["stats_30d"]["distinct_series"] is None


# ---------------------------------------------------------------------------
# distinct_series: rule field or selectors
# ---------------------------------------------------------------------------


def test_auto_uses_the_rule_value_when_present() -> None:
    rule = _rule("A", 'up{job="api"} == 0', last_series_fetched=7)
    counter = _counts()

    assert resolve_distinct_series(rule, counter, source="auto") == 7
    assert counter.calls == []  # type: ignore[attr-defined]


def test_auto_falls_back_to_the_widest_selector() -> None:
    rule = _rule("A", 'sum(rate(a_total[5m])) / sum(rate(b_total[5m])) > 0.01')
    counter = _counts({"a_total": 4, "b_total": 40})

    assert resolve_distinct_series(rule, counter, source="auto") == 40
    # One count per distinct selector.
    assert counter.calls == ["a_total", "b_total"]  # type: ignore[attr-defined]


def test_absent_operands_are_ignored() -> None:
    expr = 'absent(up{job="api"}) or rate(errors_total[5m]) > 0'
    counter = _counts({"errors_total": 3, "up": 999})

    assert selector_series_count(expr, counter) == 3
    assert "up" not in counter.calls  # type: ignore[attr-defined]


def test_all_unknown_gives_none() -> None:
    counter = _counts({"a_total": None})
    assert selector_series_count("a_total", counter) is None


def test_expression_without_selectors_gives_none() -> None:
    counter = _counts()
    assert selector_series_count("vector(1)", counter) is None
    assert selector_series_count("", counter) is None
    assert counter.calls == []  # type: ignore[attr-defined]


def test_known_metric_with_no_match_counts_as_zero() -> None:
    counter = _counts(
        {
            "kube_endpoint_address_available": 12,
            'kube_endpoint_address_available{endpoint="gone"}': 0,
        }
    )
    # The metric exists (12 series) but the selector as written matches nothing: 0 matched series.
    assert selector_series_count('kube_endpoint_address_available{endpoint="gone"}', counter) == 0

    # A metric that does not exist at all counts as 0, not as unknown.
    missing = _counts({"gone_total": 0})
    assert selector_series_count("gone_total", missing) == 0


def test_rule_mode_gives_none_when_the_field_is_absent() -> None:
    rule = _rule("A", 'up{job="api"} == 0')
    counter = _counts({'up{job="api"}': 5})

    assert resolve_distinct_series(rule, counter, source="rule") is None
    assert counter.calls == []  # type: ignore[attr-defined]


def test_rule_mode_keeps_a_present_value() -> None:
    rule = _rule("A", 'up{job="api"} == 0', last_series_fetched="3")
    assert resolve_distinct_series(rule, _counts(), source="rule") == 3


def test_selectors_mode_overrides_a_present_rule_value() -> None:
    rule = _rule("A", 'up{job="api"} == 0', last_series_fetched=7)
    counter = _counts({'up{job="api"}': 2})

    assert resolve_distinct_series(rule, counter, source="selectors") == 2


def test_unknown_series_source_is_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_distinct_series(_rule("A", "up"), _counts(), source="magic")


# ---------------------------------------------------------------------------
# Real incompatibility 1: absolute `start` on /api/v1/series
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def _probe_urls(monkeypatch, selectors: list[str]) -> list[str]:
    urls: list[str] = []

    def fake_urlopen(request, timeout=30.0):
        urls.append(request.full_url)
        return _FakeResponse(b'{"status":"success","data":[]}')

    monkeypatch.setattr(deadcheck.urllib.request, "urlopen", fake_urlopen)
    series_count = deadcheck.victoriametrics_series_count("http://prom:9090")
    for selector in selectors:
        series_count(selector)
    return urls


def test_series_probe_sends_an_absolute_start(monkeypatch) -> None:
    urls = _probe_urls(monkeypatch, ["up"])

    start = urllib.parse.parse_qs(urllib.parse.urlparse(urls[0]).query)["start"][0]
    assert start.isdigit()
    assert "-3d" not in urls[0]


def test_series_probe_start_is_now_minus_three_days(monkeypatch) -> None:
    moment = 1_800_000_000.5
    captured: list[str] = []

    def fake_urlopen(request, timeout=30.0):
        captured.append(request.full_url)
        return _FakeResponse(b'{"status":"success","data":[{"__name__":"up"}]}')

    monkeypatch.setattr(deadcheck.urllib.request, "urlopen", fake_urlopen)
    series_count = deadcheck.victoriametrics_series_count(
        "http://prom.example:9090/", now=lambda: moment
    )

    assert series_count("up") == 1
    query = urllib.parse.parse_qs(urllib.parse.urlparse(captured[0]).query)
    assert query["match[]"] == ["up"]
    assert query["start"] == [str(int(moment) - 3 * 86400)]
    assert int(query["start"][0]) == 1_800_000_000 - 259_200
    assert query["start"] != ["-3d"]


def test_series_probe_honours_an_injected_clock(monkeypatch) -> None:
    starts: list[str] = []

    def fake_urlopen(request, timeout=30.0):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(request.full_url).query)
        starts.append(query["start"][0])
        return _FakeResponse(b'{"status":"success","data":[]}')

    monkeypatch.setattr(deadcheck.urllib.request, "urlopen", fake_urlopen)
    clock = iter([1_000_000_000.0, 1_000_086_400.0])
    series_count = deadcheck.victoriametrics_series_count(
        "http://prom:9090", now=lambda: next(clock)
    )

    series_count("up")
    series_count("node_load1")
    assert starts == ["999740800", "999827200"]


def test_http_series_count_is_the_same_function() -> None:
    assert deadcheck.http_series_count is deadcheck.victoriametrics_series_count


def test_series_probe_still_returns_none_on_errors(monkeypatch) -> None:
    def boom(request, timeout=30.0):
        import urllib.error

        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", None, None)

    monkeypatch.setattr(deadcheck.urllib.request, "urlopen", boom)
    assert deadcheck.http_series_count("http://prom:9090")("up") is None


# ---------------------------------------------------------------------------
# Prometheus' 11,000 points per series ceiling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("days", [14, 30])
def test_chunking_stays_under_prometheus_point_ceiling(days: int) -> None:
    start = NOW - timedelta(days=days)
    chunks = live.plan_chunks(start, NOW, STEP)

    for begin, stop in chunks:
        points = int((stop - begin).total_seconds()) // STEP + 1
        assert points <= live.PROMETHEUS_MAX_POINTS_PER_REQUEST
        assert points <= 11_000
    # The chunking is contiguous and covers the whole window.
    assert chunks[0][0] == start
    assert chunks[-1][1] == NOW


def _max_points_per_request(urls: list[str]) -> int:
    most = 0
    for url in urls:
        params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        begin = datetime.fromisoformat(params["start"][0].replace("Z", "+00:00"))
        stop = datetime.fromisoformat(params["end"][0].replace("Z", "+00:00"))
        step = int(params["step"][0])
        most = max(most, int((stop - begin).total_seconds()) // step + 1)
    return most


@pytest.mark.parametrize("days", [14, 30])
def test_fetch_alert_series_never_requests_more_than_11000_points(days: int) -> None:
    urls: list[str] = []

    def fake(url: str) -> dict:
        urls.append(url)
        return {"data": {"result": []}}

    live.fetch_alert_series(
        "http://prom:9090",
        "HighHTTP5xxRate",
        start=NOW - timedelta(days=days),
        end=NOW,
        step_seconds=STEP,
        fetch_json=fake,
    )

    assert urls
    assert _max_points_per_request(urls) <= 11_000


# ---------------------------------------------------------------------------
# ingest(): selectors fallback, no Alertmanager, one URL
# ---------------------------------------------------------------------------


def _prometheus_fetch(urls: list[str], *, silences_calls: list[str] | None = None):
    def fetch(url: str) -> dict:
        urls.append(url)
        if url.endswith("/api/v1/rules"):
            return prometheus_rules_payload()
        if "/api/v1/query_range" in url:
            return {"status": "success", "data": {"resultType": "matrix", "result": []}}
        if url.endswith("/api/v2/silences"):
            if silences_calls is not None:
                silences_calls.append(url)
            return [{"id": "s1", "matchers": [{"name": "alertname", "value": "HighHTTP5xxRate"}]}]
        raise AssertionError(f"unexpected URL {url}")

    return fetch


def _ingest_prometheus(fetch, **kwargs) -> live.IngestResult:
    return ingest(
        vmalert_url="http://prom:9090",
        vm_url="http://prom:9090",
        alertmanager_url="http://am:9093",
        days=14,
        step=STEP,
        fetch_json=fetch,
        now=NOW,
        **kwargs,
    )


def test_ingest_fills_distinct_series_from_selectors_on_prometheus() -> None:
    urls: list[str] = []
    counter = _counts(
        {
            "http_requests_total": 21,
            'http_requests_total{code=~"5.."}': 21,
            "node_disk_io_time_seconds_total": 4,
        }
    )

    result = _ingest_prometheus(_prometheus_fetch(urls), series_count=counter)

    stats = {record["metadata"]["alert"]: record["input"]["stats_30d"] for record in result.records}
    assert stats["HighHTTP5xxRate"]["distinct_series"] == 21
    assert stats["NodeSlowDisk"]["distinct_series"] == 4


def test_ingest_rule_mode_keeps_null_on_prometheus() -> None:
    result = _ingest_prometheus(
        _prometheus_fetch([]), series_source="rule", series_count=_counts()
    )

    values = [record["input"]["stats_30d"]["distinct_series"] for record in result.records]
    assert values == [None, None]


def test_ingest_selectors_mode_overrides_a_rule_value() -> None:
    payload = prometheus_rules_payload()
    payload["data"]["groups"][0]["rules"][1]["lastSeriesFetched"] = 7

    def fetch(url: str) -> dict:
        if url.endswith("/api/v1/rules"):
            return payload
        if "/api/v1/query_range" in url:
            return {"status": "success", "data": {"result": []}}
        return []

    counter = _counts({"http_requests_total": 21, 'http_requests_total{code=~"5.."}': 21})
    auto = _ingest_prometheus(fetch, series_count=counter)
    selectors = _ingest_prometheus(fetch, series_source="selectors", series_count=counter)

    assert auto.records[0]["input"]["stats_30d"]["distinct_series"] == 7
    assert selectors.records[0]["input"]["stats_30d"]["distinct_series"] == 21


def test_no_alertmanager_makes_no_call_and_records_zero() -> None:
    silences_calls: list[str] = []

    def fetch(url: str) -> dict:
        if url.endswith("/api/v2/silences"):
            silences_calls.append(url)
            raise AssertionError("Alertmanager must not be called with collect_silences=False")
        return _prometheus_fetch([])(url)

    result = _ingest_prometheus(
        fetch, collect_silences=False, series_count=_counts({})
    )

    assert silences_calls == []
    assert [record["input"]["stats_30d"]["silences"] for record in result.records] == [0, 0]


def test_alertmanager_is_queried_by_default() -> None:
    silences_calls: list[str] = []
    result = _ingest_prometheus(
        _prometheus_fetch([], silences_calls=silences_calls), series_count=_counts({})
    )

    assert len(silences_calls) == 1
    assert result.records[0]["input"]["stats_30d"]["silences"] == 1


def test_unknown_series_source_is_rejected_by_ingest() -> None:
    with pytest.raises(live.LiveIngestError):
        _ingest_prometheus(_prometheus_fetch([]), series_source="magic")


def test_records_stay_json_serialisable_with_prometheus_rules() -> None:
    result = _ingest_prometheus(_prometheus_fetch([]), series_count=_counts({}))
    for record in result.records:
        json.dumps(record)


# ---------------------------------------------------------------------------
# CLI flag resolution
# ---------------------------------------------------------------------------


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def ingest_script():
    return _load(INGEST_SCRIPT, "ingest_live_promcompat")


def test_cli_prometheus_url_sets_both_urls(ingest_script) -> None:
    args = ingest_script.parse_args(["--prometheus-url", "http://prom:9090"])
    assert ingest_script.resolve_urls(args) == ("http://prom:9090", "http://prom:9090")


def test_cli_defaults_are_unchanged(ingest_script) -> None:
    args = ingest_script.parse_args([])
    assert ingest_script.resolve_urls(args) == (
        "http://localhost:18880",
        "http://localhost:18428",
    )
    assert args.no_alertmanager is False
    assert args.series_source == "auto"


def test_cli_explicit_flags_still_win(ingest_script) -> None:
    args = ingest_script.parse_args(
        ["--vmalert-url", "http://vmalert:8880", "--vm-url", "http://vm:8428"]
    )
    assert ingest_script.resolve_urls(args) == ("http://vmalert:8880", "http://vm:8428")

    mixed = ingest_script.parse_args(["--vmalert-url", "http://vmalert:8880"])
    assert ingest_script.resolve_urls(mixed) == ("http://vmalert:8880", "http://localhost:18428")


@pytest.mark.parametrize(
    "flags",
    [
        ["--prometheus-url", "http://prom:9090", "--vmalert-url", "http://vmalert:8880"],
        ["--prometheus-url", "http://prom:9090", "--vm-url", "http://vm:8428"],
        [
            "--prometheus-url",
            "http://prom:9090",
            "--vmalert-url",
            "http://vmalert:8880",
            "--vm-url",
            "http://vm:8428",
        ],
    ],
)
def test_cli_prometheus_url_with_another_url_exits_2(ingest_script, capsys, flags) -> None:
    with pytest.raises(SystemExit) as excinfo:
        ingest_script.parse_args(flags)
    assert excinfo.value.code == 2
    assert "--prometheus-url cannot be combined" in capsys.readouterr().err


def test_cli_help_still_shows_the_old_defaults(ingest_script, capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        ingest_script.parse_args(["--help"])
    assert excinfo.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "http://localhost:18880" in out
    assert "http://localhost:18428" in out
    assert "--prometheus-url" in out
    assert "--no-alertmanager" in out
    assert "--series-source {auto,rule,selectors}" in out
    assert "silences unknown, recorded as 0" in out


def test_cli_no_alertmanager_flag_reaches_ingest(ingest_script, tmp_path: Path, capsys) -> None:
    out = tmp_path / "live_inputs.jsonl"
    captured: dict = {}

    def fake_ingest(**kwargs):
        captured.update(kwargs)
        if kwargs["collect_silences"]:
            raise AssertionError("--no-alertmanager must not query Alertmanager")
        return ingest(
            vmalert_url=kwargs["vmalert_url"],
            vm_url=kwargs["vm_url"],
            alertmanager_url="http://unused:1",
            days=kwargs["days"],
            step=kwargs["step"],
            fetch_json=_prometheus_fetch([]),
            now=NOW,
            collect_silences=False,
            series_source=kwargs["series_source"],
            series_count=_counts({}),
        )

    ingest_script.ingest = fake_ingest
    code = ingest_script.main(
        ["--prometheus-url", "http://prom:9090", "--no-alertmanager", "--out", str(out),
         "--labels-out", str(tmp_path / "labels.csv")]
    )

    assert code == 0
    assert captured["vmalert_url"] == "http://prom:9090"
    assert captured["vm_url"] == "http://prom:9090"
    records = [json.loads(line) for line in out.read_text().splitlines() if line]
    assert [record["input"]["stats_30d"]["silences"] for record in records] == [0, 0]


def test_cli_no_alertmanager_without_flag_still_calls_alertmanager(
    ingest_script, tmp_path: Path
) -> None:
    silences_calls: list[str] = []

    def fake_ingest(**kwargs):
        assert kwargs["collect_silences"] is True
        return ingest(
            vmalert_url=kwargs["vmalert_url"],
            vm_url=kwargs["vm_url"],
            alertmanager_url="http://am:9093",
            days=kwargs["days"],
            step=kwargs["step"],
            fetch_json=_prometheus_fetch([], silences_calls=silences_calls),
            now=NOW,
            series_count=_counts({}),
        )

    ingest_script.ingest = fake_ingest
    code = ingest_script.main(
        ["--out", str(tmp_path / "a.jsonl"), "--labels-out", str(tmp_path / "a.csv")]
    )

    assert code == 0
    assert len(silences_calls) == 1


# ---------------------------------------------------------------------------
# find_dead_alerts.py: --prometheus-url is an alias of --vm-url
# ---------------------------------------------------------------------------


def test_find_dead_alerts_prometheus_url_is_an_alias() -> None:
    module = _load(DEAD_SCRIPT, "find_dead_promcompat")
    args = module.parse_args(["--prometheus-url", "http://prom:9090"])
    assert module.resolve_url(args) == "http://prom:9090"

    args = module.parse_args(["--vm-url", "http://vm:8428"])
    assert module.resolve_url(args) == "http://vm:8428"

    args = module.parse_args([])
    assert module.resolve_url(args) == "http://localhost:18428"


def test_find_dead_alerts_rejects_both_urls(capsys) -> None:
    module = _load(DEAD_SCRIPT, "find_dead_promcompat_both")
    with pytest.raises(SystemExit) as excinfo:
        module.parse_args(["--prometheus-url", "http://prom:9090", "--vm-url", "http://vm:8428"])
    assert excinfo.value.code == 2
    assert "--prometheus-url cannot be combined" in capsys.readouterr().err


def test_find_dead_alerts_uses_the_prometheus_url(tmp_path: Path, capsys) -> None:
    module = _load(DEAD_SCRIPT, "find_dead_promcompat_main")
    inputs = tmp_path / "live_inputs.jsonl"
    record = {
        "id": "a1",
        "input": {
            "alert_rule": {"alert": "A1", "expr": 'up{job="api"} == 0', "for": "5m"},
            "stats_30d": {"fires": 0},
            "ack_notes": [],
        },
        "metadata": {"source": "live-cluster"},
    }
    inputs.write_text(json.dumps(record) + "\n", encoding="utf-8")
    calls: list[str] = []

    def factory(url: str):
        calls.append(url)
        return _counts({"up": 4, 'up{job="api"}': 1})

    original = module.SERIES_COUNT_FACTORY
    module.SERIES_COUNT_FACTORY = factory
    try:
        code = module.main(["--inputs", str(inputs), "--prometheus-url", "http://prom:9090"])
    finally:
        module.SERIES_COUNT_FACTORY = original

    assert code == 0
    assert calls == ["http://prom:9090"]
    assert "A1" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# tune_alert.py flags
# ---------------------------------------------------------------------------


@pytest.fixture()
def tune_script():
    return _load(TUNE_SCRIPT, "tune_alert_promcompat")


def test_tune_alert_prometheus_url_sets_both_urls(tune_script) -> None:
    parser = tune_script.build_parser()
    args = tune_script.finalize(parser, parser.parse_args(["--all", "--prometheus-url", "http://prom:9090"]))

    assert (args.rules_url, args.query_url) == ("http://prom:9090", "http://prom:9090")
    assert args.prometheus_url is not None


def test_tune_alert_defaults_are_unchanged(tune_script) -> None:
    parser = tune_script.build_parser()
    args = tune_script.finalize(parser, parser.parse_args(["--all"]))

    assert args.rules_url == tune_script.DEFAULT_VMALERT_URL
    assert args.query_url == tune_script.DEFAULT_VM_URL
    assert args.no_alertmanager is False
    assert args.series_source == "auto"


def test_tune_alert_rejects_prometheus_with_another_url(tune_script, capsys) -> None:
    parser = tune_script.build_parser()
    with pytest.raises(SystemExit) as excinfo:
        tune_script.finalize(
            parser,
            parser.parse_args(["--all", "--prometheus-url", "http://prom:9090", "--vm-url", "http://vm:8428"]),
        )
    assert excinfo.value.code == 2
    assert "--prometheus-url cannot be combined" in capsys.readouterr().err


def test_tune_alert_runner_uses_the_prometheus_url(tune_script) -> None:
    parser = tune_script.build_parser()
    args = tune_script.finalize(parser, parser.parse_args(["--all", "--prometheus-url", "http://prom:9090"]))
    runner = tune_script.build_runner(args)

    assert runner.vm_url == "http://prom:9090"
    assert runner.vmalert_url == "http://prom:9090"
    assert runner.prometheus is True


def _record(alert: str, expr: str, *, distinct: int | None, silences: int = 3) -> dict:
    return {
        "id": alert.lower(),
        "input": {
            "alert_rule": {"alert": alert, "expr": expr, "for": "5m"},
            "stats_30d": {"fires": 0, "distinct_series": distinct, "silences": silences},
            "ack_notes": [],
        },
        "metadata": {"source": "live-cluster"},
    }


def test_tune_alert_series_source_auto_only_fills_nulls(tune_script) -> None:
    records = [
        _record("A", 'up{job="api"} == 0', distinct=7),
        _record("B", 'node_load1 > 8', distinct=None),
    ]
    counter = _counts({"up": 5, "node_load1": 3})

    recount = tune_script.apply_series_source(
        records, source="auto", query_url="http://unused:1", series_count=counter
    )

    assert recount == 1
    assert records[0]["input"]["stats_30d"]["distinct_series"] == 7
    assert records[1]["input"]["stats_30d"]["distinct_series"] == 3


def test_tune_alert_series_source_selectors_overrides(tune_script) -> None:
    records = [_record("A", 'up{job="api"} == 0', distinct=7)]
    counter = _counts({'up{job="api"}': 5})

    tune_script.apply_series_source(
        records, source="selectors", query_url="http://unused:1", series_count=counter
    )

    assert records[0]["input"]["stats_30d"]["distinct_series"] == 5


def test_tune_alert_series_source_rule_keeps_the_value(tune_script) -> None:
    records = [_record("A", 'up{job="api"} == 0', distinct=None)]
    counter = _counts({'up{job="api"}': 5})

    recount = tune_script.apply_series_source(
        records, source="rule", query_url="http://unused:1", series_count=counter
    )

    assert recount == 0
    assert records[0]["input"]["stats_30d"]["distinct_series"] is None
    assert counter.calls == []  # type: ignore[attr-defined]


def test_tune_alert_no_alertmanager_records_zero_silences(tune_script) -> None:
    records = [_record("A", 'up{job="api"} == 0', distinct=1, silences=4)]

    changed = tune_script.apply_no_alertmanager(records)

    assert changed == 1
    assert records[0]["input"]["stats_30d"]["silences"] == 0


def test_tune_alert_main_applies_the_flags(tune_script, tmp_path: Path, monkeypatch) -> None:
    inputs = tmp_path / "live_inputs.jsonl"
    inputs.write_text(
        json.dumps(_record("A", 'up{job="api"} == 0', distinct=None, silences=5)) + "\n",
        encoding="utf-8",
    )
    seen: dict = {}

    class FakeRunner:
        pass

    def fake_build_runner(args):
        seen["rules_url"] = args.rules_url
        return FakeRunner()

    def fake_run(selected, *, runner, echo=print):
        seen["records"] = selected
        return []

    monkeypatch.setattr(tune_script, "build_runner", fake_build_runner)
    monkeypatch.setattr(tune_script, "run", fake_run)
    monkeypatch.setattr(
        tune_script, "build_runner_series_count", lambda args: _counts({'up{job="api"}': 9})
    )

    code = tune_script.main(
        [
            "--inputs",
            str(inputs),
            "--all",
            "--include-quiet",
            "--prometheus-url",
            "http://prom:9090",
            "--no-alertmanager",
        ]
    )

    assert code == 0
    assert seen["rules_url"] == "http://prom:9090"
    stats = seen["records"][0].record_input["stats_30d"]
    assert stats["distinct_series"] == 9
    assert stats["silences"] == 0


# ---------------------------------------------------------------------------
# PR wording
# ---------------------------------------------------------------------------


def test_pr_verify_step_names_prometheus_when_asked() -> None:
    from alert_tuner.prs import pr_body
    from tests.test_prs import as_bundle

    bundle = copy.deepcopy(as_bundle())
    prometheus_body = pr_body(bundle, vmalert_url="http://prom:9090", prometheus=True)
    generic_body = pr_body(bundle, vmalert_url="http://vmalert:8880")

    assert "confirm Prometheus loaded the new rule" in prometheus_body
    assert "the rules evaluator (vmalert or Prometheus)" not in prometheus_body
    assert "confirm the rules evaluator (vmalert or Prometheus) loaded the new rule" in generic_body
    assert "confirm Prometheus loaded" not in generic_body
    # The verify command itself is unchanged.
    assert "curl -s http://prom:9090/api/v1/rules | jq" in prometheus_body


def test_existing_labels_file_is_never_overwritten_by_default(tmp_path: Path) -> None:
    """Hand-verified labels were once destroyed by a plain re-ingest."""
    import importlib.util
    from datetime import UTC, datetime

    from alert_tuner.live import IngestResult

    spec = importlib.util.spec_from_file_location(
        "ingest_live_cli", Path(__file__).resolve().parents[1] / "scripts" / "ingest_live.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    now = datetime(2026, 11, 27, tzinfo=UTC)
    module.ingest = lambda **kwargs: IngestResult(  # type: ignore[attr-defined]
        records=[], window_days=1.0, requested_days=1, rules_read=0, start=now, end=now,
        step_seconds=60,
    )
    labels = tmp_path / "labels.csv"
    labels.write_text("alert,expected_classification\nKeepMe,dead\n", encoding="utf-8")
    argv = ["--prometheus-url", "http://x", "--out", str(tmp_path / "o.jsonl"),
            "--labels-out", str(labels)]

    assert module.main(argv) == 0

    assert "KeepMe" in labels.read_text(encoding="utf-8")
    assert (tmp_path / "labels.new.csv").exists()
    assert module.main([*argv, "--overwrite-labels"]) == 0
    assert "KeepMe" not in labels.read_text(encoding="utf-8")
