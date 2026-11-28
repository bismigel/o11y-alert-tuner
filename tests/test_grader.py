"""Tests for schema, safety, and PromQL validation."""

from __future__ import annotations

import copy
import json

import pytest

from alert_tuner.promql import check_promql, render_alert_rule_yaml
from eval.grader import (
    grade_payload,
    grade_response,
    salvage_json_object,
    validate_schema,
)

VALID_EXPR = (
    'sum by (cluster, job) (rate(http_requests_total'
    '{job="checkout", code=~"5.."}[5m])) / '
    "clamp_min(sum by (cluster, job) (rate(http_requests_total"
    '{job="checkout"}[5m])), 1) > 0.02'
)

VALID_NOISY = {
    "classification": "noisy",
    "action": "tune_rule",
    "diagnosis": (
        "The rule alerts on raw 5xx counts without a traffic-relative ratio, so "
        "routine peak-hour traffic pages the team."
    ),
    "patch": {
        "expr": VALID_EXPR,
        "for": "10m",
        "severity": "warning",
    },
}

VALID_HEALTHY = {
    "classification": "healthy",
    "action": "noop",
    "diagnosis": (
        "Fires rarely and every page corresponded to a real SLO burn with "
        "actionable runbook steps."
    ),
    "patch": None,
}


def _broken(expr: str) -> dict:
    payload = copy.deepcopy(VALID_NOISY)
    payload["patch"]["expr"] = expr
    return payload


def test_valid_patch_passes_all_checks() -> None:
    result = grade_payload(VALID_NOISY, alert_name="HighHTTP5xxRate")

    assert result.ok
    assert result.json_valid
    assert result.schema_valid
    assert result.safety_ok
    assert result.rule_valid is True
    assert result.validation_mode in {"promtool", "fallback"}
    assert result.rendered_rule is not None
    assert "alert: HighHTTP5xxRate" in result.rendered_rule


def test_valid_healthy_is_vacuously_rule_valid() -> None:
    result = grade_payload(VALID_HEALTHY)

    assert result.ok
    assert result.safety_ok
    assert result.rule_valid is True
    assert result.validation_mode == "none"
    assert result.rendered_rule is None
    assert result.errors == ()


def test_raw_json_is_parsed_and_graded() -> None:
    result = grade_response(json.dumps(VALID_NOISY))

    assert result.ok
    assert result.json_valid
    assert not result.salvaged


def test_invalid_json_is_rejected() -> None:
    result = grade_response("this is not json")

    assert not result.ok
    assert not result.json_valid
    assert not result.schema_valid
    assert result.error_codes == ("invalid_json",)


def test_fenced_json_is_invalid_under_strict_grading_but_salvageable() -> None:
    fenced = "```json\n" + json.dumps(VALID_HEALTHY) + "\n```"

    strict = grade_response(fenced)
    assert not strict.ok
    assert not strict.json_valid

    salvaged = grade_response(fenced, allow_salvage=True)
    assert salvaged.ok
    assert salvaged.salvaged
    assert not salvaged.json_valid


def test_salvage_returns_none_for_non_json() -> None:
    assert salvage_json_object("definitely not json") is None


def test_healthy_alert_cannot_be_weakened() -> None:
    payload = copy.deepcopy(VALID_NOISY)
    payload["classification"] = "healthy"
    payload["action"] = "tune_rule"

    result = grade_payload(payload)

    assert not result.ok
    assert not result.safety_ok
    assert "unsafe_healthy_action" in result.error_codes
    assert "unsafe_healthy_patch" in result.error_codes


def test_healthy_alert_cannot_carry_a_patch() -> None:
    payload = copy.deepcopy(VALID_HEALTHY)
    payload["patch"] = copy.deepcopy(VALID_NOISY["patch"])

    result = grade_payload(payload)

    assert not result.ok
    assert result.error_codes == ("unsafe_healthy_patch",)


def test_healthy_alert_cannot_change_action_without_patch() -> None:
    payload = copy.deepcopy(VALID_HEALTHY)
    payload["action"] = "tune_rule"

    result = grade_payload(payload)

    assert not result.ok
    assert result.error_codes == ("unsafe_healthy_action",)


def test_unhealthy_alert_requires_a_patch() -> None:
    payload = copy.deepcopy(VALID_NOISY)
    payload["patch"] = None

    result = grade_payload(payload)

    assert not result.ok
    assert "missing_patch" in result.error_codes


def test_noop_is_rejected_for_unhealthy_alerts() -> None:
    payload = copy.deepcopy(VALID_HEALTHY)
    payload["classification"] = "dead"
    payload["action"] = "noop"

    result = grade_payload(payload)

    assert not result.ok
    assert "noop_for_unhealthy" in result.error_codes
    assert "missing_patch" in result.error_codes


@pytest.mark.parametrize(
    "expr",
    [
        "rate(http_requests_total[5m]",  # unclosed function call
        "sum(rate(http_requests_total[5m])) by (",  # unclosed grouping
        'http_requests_total{job!"api"}',  # malformed matcher operator
        "increase(kube_pod_container_status_restarts_total[5]) > 3",  # unitless range
        "http_requests_total >",  # dangling operator
        'rate(http_requests_total[5m])) > 0',  # extra closing paren
        "sum by () (http_requests_total)",  # empty grouping
        "http_requests_total{job=~}",  # missing matcher value
    ],
)
def test_broken_promql_is_rejected(expr: str) -> None:
    result = grade_payload(_broken(expr))

    assert not result.ok
    assert result.rule_valid is False
    assert "invalid_rule" in result.error_codes


def test_empty_promql_is_rejected() -> None:
    result = grade_payload(_broken("   "))

    assert not result.ok
    assert "invalid_expr" in result.error_codes


def test_invalid_for_duration_is_rejected() -> None:
    payload = copy.deepcopy(VALID_NOISY)
    payload["patch"]["for"] = "300"

    result = grade_payload(payload)

    assert not result.ok
    assert "invalid_for" in result.error_codes
    assert result.rule_valid is None


@pytest.mark.parametrize("severity", ["page", "WARNING", ""])
def test_invalid_severity_is_rejected(severity: str) -> None:
    payload = copy.deepcopy(VALID_NOISY)
    payload["patch"]["severity"] = severity

    result = grade_payload(payload)

    assert not result.ok
    assert "invalid_severity" in result.error_codes


def test_missing_and_extra_top_level_fields_are_rejected() -> None:
    payload = copy.deepcopy(VALID_HEALTHY)
    payload.pop("diagnosis")
    payload["confidence"] = 0.99

    issues = validate_schema(payload)

    assert {issue.code for issue in issues} == {
        "missing_fields",
        "unexpected_fields",
        "invalid_diagnosis",
    }


def test_extra_patch_field_is_rejected() -> None:
    payload = copy.deepcopy(VALID_NOISY)
    payload["patch"]["window"] = "5m"

    result = grade_payload(payload)

    assert not result.ok
    assert "unexpected_patch_fields" in result.error_codes


def test_non_object_json_is_rejected() -> None:
    result = grade_response("[1, 2, 3]")

    assert not result.ok
    assert not result.json_valid


def test_fallback_mode_when_promtool_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("alert_tuner.promql.shutil.which", lambda _: None)

    result = grade_payload(VALID_NOISY)

    assert result.ok
    assert result.validation_mode == "fallback"


def test_rendered_yaml_round_trips_patch() -> None:
    import yaml

    rendered = render_alert_rule_yaml(
        expr=VALID_EXPR,
        for_duration="10m",
        severity="warning",
        alert_name="HighHTTP5xxRate",
    )
    document = yaml.safe_load(rendered)
    rule = document["groups"][0]["rules"][0]

    assert rule["alert"] == "HighHTTP5xxRate"
    assert rule["expr"] == VALID_EXPR
    assert rule["for"] == "10m"
    assert rule["labels"]["severity"] == "warning"
    assert rule["annotations"]["summary"]


@pytest.mark.parametrize(
    "expr",
    [
        VALID_EXPR,
        "up == 0",
        (
            "histogram_quantile(0.99, sum by (le) "
            '(rate(http_request_duration_seconds_bucket{job="api"}[5m]))) > 1.5'
        ),
        "increase(kube_pod_container_status_restarts_total[30m]) > 3",
        "(1 - avg by (instance) (rate(node_cpu_seconds_total{mode=\"idle\"}[5m]))) * 100 > 90",
        "sum(rate(http_requests_total[5m])) offset 1h > 10",
        "max_over_time(kafka_consumergroup_lag{group=\"billing\"}[5m]) > 10000",
        "foo / on (instance) group_left (team) bar > 0",
    ],
)
def test_plausible_promql_passes_basic_checks(expr: str) -> None:
    assert check_promql(expr) == []


def test_canonicalize_payload_orders_keys() -> None:
    from alert_tuner.grader import canonicalize_payload

    payload = {
        "patch": {"severity": "warning", "for": "10m", "expr": VALID_EXPR},
        "diagnosis": "d",
        "action": "tune_rule",
        "classification": "noisy",
    }

    assert list(canonicalize_payload(payload)) == [
        "classification",
        "action",
        "diagnosis",
        "patch",
    ]
    assert list(canonicalize_payload(payload)["patch"]) == ["expr", "for", "severity"]
