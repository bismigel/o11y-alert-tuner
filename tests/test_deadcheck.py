"""Offline tests for the deterministic dead-alert detector (``alert_tuner.deadcheck``).

Every series count is injected, so nothing here touches the network.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

from alert_tuner.deadcheck import (
    CAN_FIRE,
    DEAD_METRIC_ABSENT,
    DEAD_SELECTOR_NO_MATCH,
    UNKNOWN,
    check_expression,
    explain_finding,
    extract_selectors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "find_dead_alerts.py"

# --- the three real defects, plus the healthy shapes -------------------------

SELECTOR_NO_MATCH = 'kube_endpoint_address_available{endpoint=~"argocd-redis-ha(-haproxy)?"} > 0'
ABSENT_OPERAND = "increase(a_rx_errors[15m]) + increase(a_tx_errors[15m]) > 0"
COUNTER_RATIO = (
    "sum(rate(x_failures_total[5m])) / sum(rate(x_jobs_total[5m])) > 0.01"
)
SINGLE_PROBE = 'up{job="api"} == 0'
ABSENT_ALERT = 'absent(up{job="api"}) or vector(0)'
ERROR_STATE = 'sum(rate(errors_total{status=~"5.."}[5m])) > 0'


def deadish(finding) -> bool:
    return finding.verdict in {DEAD_METRIC_ABSENT, DEAD_SELECTOR_NO_MATCH}


def _counts(mapping: dict[str, int | None] | None = None):
    """Fake series_count; unknown selectors count as one series."""
    mapping = mapping or {}
    calls: list[str] = []

    def series_count(selector: str) -> int | None:
        calls.append(selector)
        if selector in mapping:
            return mapping[selector]
        return 1

    series_count.calls = calls  # type: ignore[attr-defined]
    return series_count


# ---------------------------------------------------------------------------
# Real defect 1: selector matches nothing although the metric exists
# ---------------------------------------------------------------------------


def test_selector_matches_nothing_is_dead_selector_no_match():
    counter = _counts(
        {
            '{__name__="kube_endpoint_address_available"}': 12,
            'kube_endpoint_address_available{endpoint=~"argocd-redis-ha(-haproxy)?"}': 0,
        }
    )
    finding = check_expression(SELECTOR_NO_MATCH, counter)

    assert finding.verdict == DEAD_SELECTOR_NO_MATCH
    statuses = {item.selector.text: item.status for item in finding.selectors}
    assert statuses == {
        'kube_endpoint_address_available{endpoint=~"argocd-redis-ha(-haproxy)?"}':
        "selector_matches_nothing"
    }
    explain = finding.explain
    assert "argocd-redis-ha(-haproxy)" in explain
    assert "matches nothing" in explain
    assert "error-state metric that only exists while the failure occurs" in explain
    # the metric itself exists, so it is not reported as absent
    assert DEAD_METRIC_ABSENT != finding.verdict
    assert "does not exist" not in explain


# ---------------------------------------------------------------------------
# Real defect 2: one operand's metric does not exist at all
# ---------------------------------------------------------------------------


def test_absent_operand_in_vector_sum_silences_expression():
    counter = _counts(
        {
            '{__name__="a_rx_errors"}': 4,
            '{__name__="a_tx_errors"}': 0,
            "a_rx_errors": 4,
            "a_tx_errors": 0,
        }
    )
    finding = check_expression(ABSENT_OPERAND, counter)

    assert finding.verdict == DEAD_METRIC_ABSENT
    assert "a_tx_errors" in finding.explain
    assert "does not exist" in finding.explain
    assert "one empty operand silences the whole expression" in finding.explain
    # a plain (non-counter) metric gets no `or vector(0)` counter hint
    assert "or vector(0)" not in finding.explain


def test_absent_operand_without_combination_does_not_claim_silencing():
    expr = "increase(a_tx_errors[15m]) > 0"
    counter = _counts({'{__name__="a_tx_errors"}': 0})
    finding = check_expression(expr, counter)

    assert finding.verdict == DEAD_METRIC_ABSENT
    assert "one empty operand silences" not in finding.explain


def test_comparison_alone_is_not_a_silencing_combination():
    # `> 0` is a scalar comparison; only arithmetic/`and` combinations are
    # reported as silencing the whole expression.
    counter = _counts({'{__name__="a_tx_errors"}': 0})
    finding = check_expression("increase(a_tx_errors[15m]) > 0", counter)
    assert "one empty operand silences" not in finding.explain


# ---------------------------------------------------------------------------
# Real defect 3: counter with no series until the first failure, in a ratio
# ---------------------------------------------------------------------------


def test_absent_total_counter_in_ratio_gets_vector_zero_hint():
    counter = _counts(
        {
            '{__name__="x_failures_total"}': 0,
            '{__name__="x_jobs_total"}': 9,
            "x_jobs_total": 9,
        }
    )
    finding = check_expression(COUNTER_RATIO, counter)

    assert finding.verdict == DEAD_METRIC_ABSENT
    assert "x_failures_total" in finding.explain
    assert "counters that have no series until their first event" in finding.explain
    assert "(... or vector(0))" in finding.explain
    assert "one empty operand silences the whole expression" in finding.explain


def test_total_metric_outside_rate_like_function_gets_no_counter_hint():
    expr = "x_failures_total / x_jobs_total > 0.01"
    counter = _counts(
        {'{__name__="x_failures_total"}': 0, '{__name__="x_jobs_total"}': 9}
    )
    finding = check_expression(expr, counter)
    assert finding.verdict == DEAD_METRIC_ABSENT
    assert "or vector(0)" not in finding.explain


# ---------------------------------------------------------------------------
# Healthy expressions
# ---------------------------------------------------------------------------


def test_single_series_probe_can_fire():
    counter = _counts({'up{job="api"}': 3, '{__name__="up"}': 40})
    finding = check_expression(SINGLE_PROBE, counter)

    assert finding.verdict == CAN_FIRE
    assert "3 series" in finding.explain
    assert finding.selectors[0].series_count == 3


def test_absent_alert_argument_is_skipped():
    # `up{job="api"}` is the argument of absent(): expected to be empty, so the
    # selector produces no finding; `vector(0)` reads no series either.
    counter = _counts()
    finding = check_expression(ABSENT_ALERT, counter)

    # Nothing is read, so there is no deadness to establish: unknown, never dead.
    assert finding.verdict == UNKNOWN
    assert finding.selectors == ()
    assert deadish(finding) is False
    # nothing is probed for the absent() operand
    assert counter.calls == []  # type: ignore[attr-defined]


def test_absent_over_time_argument_is_skipped():
    counter = _counts()
    check_expression("absent_over_time(node_time_skew_seconds[10m])", counter)
    assert "node_time_skew_seconds" not in counter.calls  # type: ignore[attr-defined]


def test_error_state_selector_reported_only_when_metric_exists():
    counter = _counts(
        {
            '{__name__="errors_total"}': 5,
            'errors_total{status=~"5.."}': 0,
        }
    )
    finding = check_expression(ERROR_STATE, counter)
    assert finding.verdict == DEAD_SELECTOR_NO_MATCH
    assert finding.selectors[0].status == "selector_matches_nothing"
    assert "error-state series" in finding.explain

    # the metric is missing altogether -> metric_absent, not selector_matches_nothing
    missing = _counts({'{__name__="errors_total"}': 0})
    finding = check_expression(ERROR_STATE, missing)
    assert finding.verdict == DEAD_METRIC_ABSENT
    assert finding.selectors[0].status == "metric_absent"


def test_explain_finding_is_a_one_liner():
    counter = _counts({'up{job="api"}': 1, '{__name__="up"}': 1})
    text = explain_finding(check_expression(SINGLE_PROBE, counter))
    assert text.startswith(CAN_FIRE)
    assert "\n" not in text


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def test_extraction_ignores_grouping_label_names():
    selectors = extract_selectors(
        "sum by (job, instance) (rate(http_requests_total{job=\"api\"}[5m]))"
    )
    assert [selector.text for selector in selectors] == ['http_requests_total{job="api"}']
    assert selectors[0].metric == "http_requests_total"


def test_extraction_ignores_on_and_without_label_lists():
    selectors = extract_selectors(
        'up{job="a"} * on(instance, pod) group_left(team) up{job="b"}'
    )
    assert [selector.text for selector in selectors] == ['up{job="a"}', 'up{job="b"}']


def test_extraction_strips_range_subquery_and_offset():
    selectors = extract_selectors(
        'max_over_time(rate(cpu_seconds_total{job="x"}[5m] offset 1h)[30m:1m])'
    )
    assert len(selectors) == 1
    selector = selectors[0]
    assert selector.text == 'cpu_seconds_total{job="x"}'
    assert selector.metric == "cpu_seconds_total"
    assert selector.matchers == 'job="x"'
    assert selector.in_absent is False


def test_extraction_keeps_regex_matcher_text_verbatim():
    expr = (
        'kube_endpoint_address_available'
        '{endpoint=~"argocd-redis-ha(-haproxy)?", ns!="kube-system"}'
    )
    selectors = extract_selectors(expr)
    assert len(selectors) == 1
    assert selectors[0].matchers == 'endpoint=~"argocd-redis-ha(-haproxy)?", ns!="kube-system"'
    assert selectors[0].text == expr


def test_extraction_finds_two_selectors_in_order():
    selectors = extract_selectors("a_metric{x=\"1\"} + b_metric[5m]")
    assert [(item.metric, item.matchers) for item in selectors] == [
        ("a_metric", 'x="1"'),
        ("b_metric", ""),
    ]


def test_extraction_of_bare_name_regex_selector():
    selectors = extract_selectors('rate({__name__=~"node_.*"}[5m]) > 0')
    assert len(selectors) == 1
    assert selectors[0].metric is None
    assert selectors[0].matchers == '__name__=~"node_.*"'
    assert selectors[0].text == '{__name__=~"node_.*"}'
    assert selectors[0].in_absent is False


def test_extraction_marks_absent_argument_only():
    selectors = extract_selectors('absent(up{job="api"}) or up{job="web"}')
    assert [(item.text, item.in_absent) for item in selectors] == [
        ('up{job="api"}', True),
        ('up{job="web"}', False),
    ]


def test_extraction_of_empty_expression():
    assert extract_selectors("") == []
    assert extract_selectors("   ") == []


# ---------------------------------------------------------------------------
# Unknown + caching
# ---------------------------------------------------------------------------


def test_unknown_when_series_count_returns_none():
    counter = _counts({'up{job="api"}': None, '{__name__="up"}': None, "up": None})
    finding = check_expression(SINGLE_PROBE, counter)

    assert finding.verdict == UNKNOWN
    assert "unknown" in finding.explain


def test_unknown_when_one_of_two_selectors_is_unknown():
    counter = _counts(
        {'{__name__="a_metric"}': 1, '{__name__="b_metric"}': None, 'a_metric{x="1"}': 1}
    )
    finding = check_expression('a_metric{x="1"} + b_metric', counter)
    assert finding.verdict == UNKNOWN


def test_metric_absent_wins_over_unknown():
    counter = _counts(
        {
            '{__name__="a_metric"}': None,
            '{__name__="b_metric"}': 0,
            'a_metric{x="1"}': None,
        }
    )
    finding = check_expression('a_metric{x="1"} + b_metric', counter)
    assert finding.verdict == DEAD_METRIC_ABSENT


def test_series_counts_are_cached_per_selector():
    calls: list[str] = []

    def series_count(selector: str) -> int:
        calls.append(selector)
        return 2

    expr = (
        "sum(rate(same_total[5m])) / sum(rate(same_total[1h])) "
        "+ sum(rate(same_total[15m]))"
    )
    check_expression(expr, series_count)

    assert calls.count('{__name__="same_total"}') == 1
    assert calls.count("same_total") == 1
    assert len(calls) == 2


def test_two_arm_comparison_of_same_counter_counts_each_selector_once():
    calls: list[str] = []

    def series_count(selector: str) -> int:
        calls.append(selector)
        return 5

    expr = "sum(rate(a_total[5m] offset 1d)) / sum(rate(a_total[5m])) > 2"
    check_expression(expr, series_count)
    assert calls == ['{__name__="a_total"}', "a_total"]


# ---------------------------------------------------------------------------
# VictoriaMetrics backend (HTTP stubbed: no network)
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


def test_victoriametrics_series_count_counts_and_caches(monkeypatch):
    from alert_tuner import deadcheck

    urls: list[str] = []
    bodies = {
        "up": b'{"status":"success","data":[{"__name__":"up","job":"a"},{"__name__":"up"}]}',
        'up{job="a"}': b'{"status":"success","data":[{"__name__":"up","job":"a"}]}',
    }

    def fake_urlopen(request, timeout=30.0):
        urls.append(request.full_url)
        selector = urllib.parse.parse_qs(urllib.parse.urlparse(request.full_url).query)[
            "match[]"
        ][0]
        return _FakeResponse(bodies[selector])

    monkeypatch.setattr(deadcheck.urllib.request, "urlopen", fake_urlopen)
    series_count = deadcheck.victoriametrics_series_count("http://vm.example:8428/")

    assert series_count("up") == 2
    assert series_count("up") == 2  # cached
    assert series_count('up{job="a"}') == 1
    assert len(urls) == 2

    parsed = urllib.parse.urlparse(urls[0])
    assert parsed.path == "/api/v1/series"
    # Prometheus rejects the VictoriaMetrics-only relative ``-3d``: the probe
    # sends an absolute unix start instead (see test_prometheus_compat.py).
    start = urllib.parse.parse_qs(parsed.query)["start"][0]
    assert start.lstrip("-").isdigit()
    assert "-3d" not in urls[0]


def test_victoriametrics_series_count_returns_none_on_errors(monkeypatch):
    from alert_tuner import deadcheck

    series_count = deadcheck.victoriametrics_series_count("http://vm.example:8428")

    def boom(request, timeout=30.0):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(deadcheck.urllib.request, "urlopen", boom)
    assert series_count("up") is None

    monkeypatch.setattr(
        deadcheck.urllib.request, "urlopen", lambda request, timeout=30.0: _FakeResponse(b"[]")
    )
    assert series_count("up") is None  # malformed payload -> unknown

    monkeypatch.setattr(
        deadcheck.urllib.request,
        "urlopen",
        lambda request, timeout=30.0: _FakeResponse(b'{"status":"error"}'),
    )
    assert series_count("up") is None


def test_victoriametrics_probe_uses_get_only(monkeypatch):
    from alert_tuner import deadcheck

    methods: list[str] = []

    def fake_urlopen(request, timeout=30.0):
        methods.append(request.get_method())
        return _FakeResponse(b'{"status":"success","data":[]}')

    monkeypatch.setattr(deadcheck.urllib.request, "urlopen", fake_urlopen)
    series_count = deadcheck.victoriametrics_series_count("http://vm.example:8428")
    assert series_count('missing_total{job="x"}') == 0
    assert methods == ["GET"]


# ---------------------------------------------------------------------------
# CLI end to end (fake series count injected)
# ---------------------------------------------------------------------------


def _load_script():
    spec = importlib.util.spec_from_file_location("find_dead_alerts", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["find_dead_alerts"] = module
    spec.loader.exec_module(module)
    return module


def _record(*, alert: str, expr: str, fires: int, record_id: str) -> dict:
    return {
        "id": record_id,
        "input": {
            "alert_rule": {"alert": alert, "expr": expr, "for": "5m"},
            "stats_30d": {"fires": fires},
            "ack_notes": [],
        },
        "metadata": {"source": "live-cluster"},
    }


@pytest.fixture()
def cli_inputs(tmp_path: Path) -> Path:
    path = tmp_path / "live_inputs.jsonl"
    records = [
        _record(
            alert="ArgoRedisEndpointsUnavailable",
            expr=SELECTOR_NO_MATCH,
            fires=0,
            record_id="argo-redis",
        ),
        _record(alert="AgentTxErrors", expr=ABSENT_OPERAND, fires=0, record_id="agent-tx"),
        _record(alert="JobFailures", expr=COUNTER_RATIO, fires=0, record_id="job-fail"),
        _record(alert="APIDown", expr=SINGLE_PROBE, fires=7, record_id="api-down"),
    ]
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    return path


def _fixture_series_count(selector: str) -> int | None:
    table = {
        '{__name__="kube_endpoint_address_available"}': 12,
        'kube_endpoint_address_available{endpoint=~"argocd-redis-ha(-haproxy)?"}': 0,
        '{__name__="a_rx_errors"}': 4,
        "a_rx_errors": 4,
        '{__name__="a_tx_errors"}': 0,
        '{__name__="x_failures_total"}': 0,
        '{__name__="x_jobs_total"}': 9,
        "x_jobs_total": 9,
        '{__name__="up"}': 40,
        'up{job="api"}': 3,
    }
    return table.get(selector, 1)


def test_cli_end_to_end(cli_inputs: Path, capsys, tmp_path: Path):
    module = _load_script()
    out = tmp_path / "report.json"

    code = module.main(
        ["--inputs", str(cli_inputs), "--json", str(out)],
        series_count=_fixture_series_count,
    )

    assert code == 0
    printed = capsys.readouterr().out
    for header in ("ALERT", "VERDICT", "SELECTOR", "WHY"):
        assert header in printed
    assert "ArgoRedisEndpointsUnavailable" in printed
    assert DEAD_SELECTOR_NO_MATCH in printed
    assert printed.count(DEAD_METRIC_ABSENT) >= 2
    assert CAN_FIRE in printed
    assert "alerts checked: 4" in printed

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["alerts_checked"] == 4
    assert report["summary"]["verdicts"] == {
        CAN_FIRE: 1,
        DEAD_METRIC_ABSENT: 2,
        DEAD_SELECTOR_NO_MATCH: 1,
        UNKNOWN: 0,
    }
    assert any(row["selector"] == 'up{job="api"}' for row in report["alerts"])


def test_cli_only_quiet_skips_firing_alerts(cli_inputs: Path, capsys):
    module = _load_script()

    code = module.main(
        ["--inputs", str(cli_inputs), "--only-quiet"], series_count=_fixture_series_count
    )

    assert code == 0
    printed = capsys.readouterr().out
    assert "APIDown" not in printed
    assert "alerts checked: 3" in printed
    assert "skipped: 1" in printed


def test_cli_main_is_wired_to_the_module_hook(cli_inputs: Path, capsys, monkeypatch):
    module = _load_script()
    calls: list[str] = []

    def factory(vm_url: str):
        calls.append(vm_url)
        return _fixture_series_count

    monkeypatch.setattr(module, "SERIES_COUNT_FACTORY", factory)
    code = module.main(["--inputs", str(cli_inputs), "--vm-url", "http://vm.example:8428"])

    assert code == 0
    assert calls == ["http://vm.example:8428"]
    assert "ArgoRedisEndpointsUnavailable" in capsys.readouterr().out


def test_cli_missing_input_returns_error(tmp_path: Path, capsys):
    module = _load_script()
    code = module.main(
        ["--inputs", str(tmp_path / "nope.jsonl")], series_count=_fixture_series_count
    )
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_cli_reads_live_input_shape_from_ingest_live():
    """The CLI consumes exactly the records ``alert_tuner.live.build_record`` writes."""
    from alert_tuner.live import LiveAlertRule, build_record

    rule = LiveAlertRule(
        name="ArgoRedis",
        group="g",
        file="/rules/x.yml",
        query=SELECTOR_NO_MATCH,
        duration_seconds=300,
        state="inactive",
        health="ok",
        last_series_fetched="0",
    )
    record = build_record(rule, stats={"fires": 0})
    module = _load_script()
    rows, skipped = module.collect_rows([record], _fixture_series_count, only_quiet=True)
    assert skipped == 0
    assert rows[0]["alert"] == "ArgoRedis"
    assert rows[0]["verdict"] == DEAD_SELECTOR_NO_MATCH
