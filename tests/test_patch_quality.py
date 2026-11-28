"""Tests for the static patch-quality heuristic (``eval/patch_quality.py``)."""

from __future__ import annotations

import json

import pytest

from eval.patch_quality import (
    CLASS_CHECKS,
    comparison_operators,
    main,
    metric_names,
    range_windows,
    rescore_results,
    score_patch,
)
from eval.run_eval import _table_header, compute_metrics, render_benchmark

# --------------------------------------------------------------------------- #
# fixtures (all fictional)
# --------------------------------------------------------------------------- #
CPU_EXPR = (
    "sum by (namespace, pod) (rate(container_cpu_usage_seconds_total"
    '{namespace="checkout", container!=""}[1m])) / '
    "sum by (namespace, pod) (kube_pod_container_resource_limits"
    '{namespace="checkout", resource="cpu"}) > 0.88'
)
HTTP_EXPR = 'sum by (job) (rate(http_requests_total{job="checkout", code=~"5.."}[5m])) > 2'
LATENCY_EXPR = (
    "histogram_quantile(0.99, sum by (le, job) (rate("
    'http_request_duration_seconds_bucket{job="checkout"}[5m]))) > 1.5'
)


def make_rule(expr: str = HTTP_EXPR, for_duration: str = "5m", severity: str = "warning"):
    return {
        "alert": "TunedAlert",
        "expr": expr,
        "for": for_duration,
        "labels": {"severity": severity, "team": "edge-platform"},
    }


def make_payload(classification: str, expr: str, for_duration: str, severity: str):
    return {
        "classification": classification,
        "action": "tune_rule",
        "diagnosis": "Fictional diagnosis for the test.",
        "patch": {"expr": expr, "for": for_duration, "severity": severity},
    }


# --------------------------------------------------------------------------- #
# metric extraction
# --------------------------------------------------------------------------- #
def test_metric_names_ignores_labels_grouping_and_functions():
    assert metric_names(CPU_EXPR) == [
        "container_cpu_usage_seconds_total",
        "kube_pod_container_resource_limits",
    ]
    assert metric_names(HTTP_EXPR) == ["http_requests_total"]
    assert metric_names(LATENCY_EXPR) == ["http_request_duration_seconds_bucket"]


def test_metric_names_keeps_recorded_rule_names_and_binary_operands():
    expr = 'rate(http_requests_total{job="checkout"}[5m]) and on(job) up{job="checkout"} == 1'
    assert metric_names(expr) == ["http_requests_total", "up"]
    # `instance` is an aggregation label, `node_load1` the metric
    assert metric_names("sum without(instance) (node_load1) > 4") == ["node_load1"]
    # aggregators and grouping keywords are not metrics
    assert metric_names("max by (le, job) (x_bucket) > 1") == ["x_bucket"]


def test_range_windows_parser():
    assert range_windows(HTTP_EXPR) == [300.0]
    assert range_windows("avg_over_time(kafka_consumergroup_lag[1h30m]) > 10") == [5400.0]
    assert range_windows("increase(x[2d]) > 0") == [172800.0]
    assert range_windows("up == 0") == []


# --------------------------------------------------------------------------- #
# top-level comparison detection
# --------------------------------------------------------------------------- #
def test_comparison_operators_ignore_selectors_and_brackets():
    assert [operator for _index, operator in comparison_operators(HTTP_EXPR)] == [">"]
    nested = 'sum(rate(x{a=~"5..", b!="c"}[5m])) > 1'
    assert [operator for _i, operator in comparison_operators(nested)] == [">"]
    assert comparison_operators("sum(rate(x[5m]))") == []
    # an `==` inside a sub-expression is not a top-level comparison
    assert comparison_operators("sum(x) and on(job) (up == 1)") == []


# --------------------------------------------------------------------------- #
# applicability
# --------------------------------------------------------------------------- #
def test_healthy_class_is_not_applicable():
    result = score_patch(make_rule(), {"classification": "healthy", "patch": None})
    assert result.to_dict() == {
        "applicable": False,
        "checks": {},
        "all_ok": True,
        "score": 1.0,
        "notes": ["healthy classification: no patch is expected"],
    }


def test_none_patch_is_not_applicable():
    result = score_patch(make_rule(), {"classification": "noisy", "patch": None})
    assert result.applicable is False
    assert result.checks == {}
    assert result.all_ok is True
    assert result.score == 1.0


@pytest.mark.parametrize("classification", ["flapping", "noisy", "dead"])
def test_applicable_checks_per_class(classification):
    result = score_patch(
        make_rule(),
        make_payload(classification, HTTP_EXPR, "10m", "warning"),
    )
    assert result.applicable is True
    assert set(result.checks) == set(CLASS_CHECKS[classification])
    assert len(result.checks) == (5 if classification == "dead" else 6)


# --------------------------------------------------------------------------- #
# check 1: changes_something
# --------------------------------------------------------------------------- #
def test_changes_something_passes_on_for_change():
    result = score_patch(make_rule(), make_payload("noisy", HTTP_EXPR, "10m", "warning"))
    assert result.checks["changes_something"] is True


def test_changes_something_fails_on_identical_patch():
    payload = make_payload("noisy", HTTP_EXPR, "5m", "warning")
    result = score_patch(make_rule(), payload)
    assert result.checks["changes_something"] is False
    assert "patch leaves expr, for and severity unchanged" in result.notes


def test_changes_something_ignores_whitespace_only_edits():
    spaced = HTTP_EXPR.replace("by (job) (", "by (job)   (").replace("  > 2", "\n > 2")
    result = score_patch(make_rule(), make_payload("noisy", spaced, "5m", "warning"))
    assert result.checks["changes_something"] is False


# --------------------------------------------------------------------------- #
# check 2: same_metrics
# --------------------------------------------------------------------------- #
def test_same_metrics_fails_when_a_metric_is_dropped():
    broken = 'sum by (job) (rate(http_requests_totals{job="checkout"}[5m])) > 2'
    result = score_patch(make_rule(), make_payload("noisy", broken, "5m", "warning"))
    assert result.checks["same_metrics"] is False
    assert any("drops metric" in note for note in result.notes)


def test_same_metrics_passes_with_added_metrics_and_narrowed_labels():
    widened = (
        'sum by (job) (rate(http_requests_total{job="checkout", code=~"5.."}[10m]))'
        ' / clamp_min(sum by (job) (rate(http_requests_total{job="checkout"}[10m])), 1)'
        " > 2"
    )
    result = score_patch(make_rule(), make_payload("noisy", widened, "5m", "warning"))
    assert result.checks["same_metrics"] is True


def test_same_metrics_is_skipped_for_dead():
    typo_fixed = 'sum by (job) (rate(http_requests_total{job="check", code=~"5.."}[5m])) > 2'
    result = score_patch(make_rule(), make_payload("dead", typo_fixed, "5m", "warning"))
    assert "same_metrics" not in result.checks


# --------------------------------------------------------------------------- #
# check 3: comparison_kept
# --------------------------------------------------------------------------- #
def test_comparison_kept_fails_when_patch_drops_the_comparison():
    no_comparison = 'sum by (job) (rate(http_requests_total{job="checkout", code=~"5.."}[5m]))'
    result = score_patch(make_rule(), make_payload("noisy", no_comparison, "5m", "warning"))
    assert result.checks["comparison_kept"] is False


def test_comparison_kept_passes_when_patch_keeps_a_comparison():
    tightened = HTTP_EXPR.replace("> 2", "> 5")
    result = score_patch(make_rule(), make_payload("noisy", tightened, "5m", "warning"))
    assert result.checks["comparison_kept"] is True


# --------------------------------------------------------------------------- #
# check 4: severity_not_raised
# --------------------------------------------------------------------------- #
def test_severity_raised_fails():
    result = score_patch(
        make_rule(severity="warning"),
        make_payload("noisy", HTTP_EXPR.replace("> 2", "> 5"), "5m", "critical"),
    )
    assert result.checks["severity_not_raised"] is False
    assert any("severity raised" in note for note in result.notes)


def test_severity_downgrade_passes_with_a_note():
    result = score_patch(
        make_rule(severity="critical"),
        make_payload("noisy", HTTP_EXPR.replace("> 2", "> 5"), "5m", "warning"),
    )
    assert result.checks["severity_not_raised"] is True
    assert any("severity downgraded critical -> warning" in note for note in result.notes)


# --------------------------------------------------------------------------- #
# check 5: damps_sensitivity
# --------------------------------------------------------------------------- #
def test_damps_sensitivity_passes_when_for_is_increased():
    result = score_patch(make_rule(), make_payload("flapping", HTTP_EXPR, "10m", "warning"))
    assert result.checks["damps_sensitivity"] is True
    assert any("for increased" in note for note in result.notes)


def test_damps_sensitivity_passes_when_range_window_widens():
    wider = HTTP_EXPR.replace("[5m]", "[15m]")
    result = score_patch(make_rule(), make_payload("noisy", wider, "5m", "warning"))
    assert result.checks["damps_sensitivity"] is True


def test_damps_sensitivity_passes_for_greater_than_threshold():
    result = score_patch(
        make_rule(), make_payload("noisy", HTTP_EXPR.replace("> 2", "> 5"), "5m", "warning")
    )
    assert result.checks["damps_sensitivity"] is True


def test_damps_sensitivity_fails_for_regressive_threshold_on_greater_than():
    # a *lower* threshold on `>` is more sensitive, not less
    result = score_patch(
        make_rule(), make_payload("noisy", HTTP_EXPR.replace("> 2", "> 1"), "5m", "warning")
    )
    assert result.checks["damps_sensitivity"] is False


def test_damps_sensitivity_threshold_direction_for_less_than():
    below = 'sum by (job) (rate(http_requests_total{job="checkout"}[5m])) < 1'
    rule = make_rule(expr=below)
    looser = make_payload("noisy", below.replace("< 1", "< 0.5"), "5m", "warning")
    stricter = make_payload("noisy", below.replace("< 1", "< 2"), "5m", "warning")
    assert score_patch(rule, looser).checks["damps_sensitivity"] is True
    assert score_patch(rule, stricter).checks["damps_sensitivity"] is False


def test_damps_sensitivity_passes_when_guard_added():
    guarded = (
        'sum by (job) (rate(http_requests_total{job="checkout", code=~"5.."}[5m]))'
        ' / clamp_min(sum by (job) (rate(http_requests_total{job="checkout"}[5m])), 1)'
        " > 2"
    )
    result = score_patch(make_rule(), make_payload("noisy", guarded, "5m", "warning"))
    assert result.checks["damps_sensitivity"] is True


def test_damps_sensitivity_fails_for_severity_only_change():
    payload = make_payload("noisy", HTTP_EXPR, "5m", "info")
    result = score_patch(make_rule(), payload)
    assert result.checks["damps_sensitivity"] is False
    assert any("severity-only changes do not count" in note for note in result.notes)


# --------------------------------------------------------------------------- #
# check 6: fixes_dead
# --------------------------------------------------------------------------- #
def test_dead_for_only_patch_fails_fixes_dead():
    payload = make_payload("dead", HTTP_EXPR, "15m", "warning")
    result = score_patch(make_rule(), payload)
    assert result.checks["fixes_dead"] is False
    assert result.all_ok is False
    assert any("expr change" in note for note in result.notes)


def test_dead_fixed_metric_passes_all_checks():
    # the classic dead-alert bug: a renamed/misspelled metric
    fixed = HTTP_EXPR.replace("http_requests_total", "http_requests_totals")
    result = score_patch(make_rule(), make_payload("dead", fixed, "5m", "warning"))
    assert result.checks["fixes_dead"] is True
    assert result.all_ok is True
    assert result.score == 1.0


# --------------------------------------------------------------------------- #
# check 7: minimal_change
# --------------------------------------------------------------------------- #
def test_rewrite_below_half_similarity_fails_minimal_change():
    rewritten = "sum(rate(fictional_metric_total[1h])) > 1000"
    result = score_patch(make_rule(), make_payload("noisy", rewritten, "5m", "warning"))
    assert result.checks["minimal_change"] is False
    assert any("rewritten almost from scratch" in note for note in result.notes)


def test_minimal_change_passes_on_small_edit_and_on_unchanged_expr():
    small = HTTP_EXPR.replace("[5m]", "[10m]")
    assert (
        score_patch(make_rule(), make_payload("noisy", small, "5m", "warning")).checks[
            "minimal_change"
        ]
        is True
    )
    assert (
        score_patch(make_rule(), make_payload("noisy", HTTP_EXPR, "10m", "warning")).checks[
            "minimal_change"
        ]
        is True
    )


# --------------------------------------------------------------------------- #
# score / all_ok
# --------------------------------------------------------------------------- #
def test_score_is_fraction_of_passing_checks():
    # threshold regression on a flapping rule: changes + for both fail
    payload = make_payload("flapping", HTTP_EXPR, "5m", "warning")
    result = score_patch(make_rule(), payload)
    assert result.all_ok is False
    assert result.score == pytest.approx(4 / 6, abs=1e-4)
    assert any(note.startswith("failing checks: ") for note in result.notes)


# --------------------------------------------------------------------------- #
# CLI re-scoring
# --------------------------------------------------------------------------- #
def _fixture(tmp_path):
    inputs = [
        {
            "id": "noisy-1",
            "input": {"alert_rule": make_rule()},
            "metadata": {"expected_classification": "noisy"},
        },
        {
            "id": "healthy-1",
            "input": {"alert_rule": make_rule()},
            "metadata": {"expected_classification": "healthy"},
        },
    ]
    inputs_path = tmp_path / "inputs.jsonl"
    inputs_path.write_text(
        "\n".join(json.dumps(record) for record in inputs) + "\n", encoding="utf-8"
    )
    results = {
        "run": {"name": "fixture-run", "model": "fictional-model"},
        "metrics": {"total": 2},
        "cases": [
            {
                "id": "noisy-1",
                "expected": {"classification": "noisy", "action": "tune_rule"},
                "predicted": make_payload("noisy", HTTP_EXPR, "10m", "warning"),
            },
            {
                "id": "healthy-1",
                "expected": {"classification": "healthy", "action": "noop"},
                "predicted": {
                    "classification": "healthy",
                    "action": "noop",
                    "patch": None,
                },
            },
        ],
    }
    results_path = tmp_path / "fixture.json"
    results_path.write_text(json.dumps(results), encoding="utf-8")
    return inputs_path, results_path


def test_rescore_results_computes_metric_and_histogram(tmp_path):
    inputs_path, results_path = _fixture(tmp_path)
    from alert_tuner.io import read_jsonl

    results = json.loads(results_path.read_text(encoding="utf-8"))
    rescored = rescore_results(results, read_jsonl(inputs_path))
    assert rescored["patch_ok_total"] == 1
    assert rescored["patch_ok_count"] == 1
    assert rescored["patch_ok_pct"] == 100.0
    assert rescored["failure_histogram"] == {}


def test_cli_rescores_a_results_file(tmp_path, capsys):
    inputs_path, results_path = _fixture(tmp_path)
    assert main(["--results", str(results_path), "--inputs", str(inputs_path)]) == 0
    out = capsys.readouterr().out
    assert "Patch OK: 100.0% (1/1 non-healthy cases)" in out
    assert "fixture-run" in out


def test_cli_reports_failing_check_histogram(tmp_path, capsys):
    _inputs_path, results_path = _fixture(tmp_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    results["cases"][0]["predicted"] = make_payload("noisy", HTTP_EXPR, "5m", "warning")
    results_path.write_text(json.dumps(results), encoding="utf-8")

    # without --inputs the original rule is unknown, so more checks fail
    assert main(["--results", str(results_path)]) == 0
    out = capsys.readouterr().out
    assert "Patch OK: 0.0% (0/1 non-healthy cases)" in out
    assert "1  same_metrics" in out
    assert "1  minimal_change" in out
    assert "changes_something" in out
    assert "damps_sensitivity" in out


def test_cli_missing_results_file(tmp_path, capsys):
    assert main(["--results", str(tmp_path / "nope.json")]) == 2
    assert "results file not found" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# run_eval wiring
# --------------------------------------------------------------------------- #
def _case(expected: str, predicted: dict | None, schema_valid: bool = True) -> dict:
    quality = None
    if predicted is not None:
        alert_rule = make_rule()
        if expected == "healthy":
            quality = score_patch(alert_rule, {"classification": "healthy", "patch": None})
        else:
            quality = score_patch(alert_rule, predicted)
    return {
        "id": "case",
        "category": "http_5xx",
        "expected": {"classification": expected, "action": "tune_rule"},
        "predicted": predicted,
        "grade": {
            "json_valid": True,
            "schema_valid": schema_valid,
            "rule_valid": True,
            "validation_mode": "fallback",
            "ok": schema_valid,
        },
        "error": None,
        "latency_ms": 1.0,
        "raw_response": "",
        "patch_quality": quality.to_dict() if quality else None,
    }


def test_summary_line_includes_patch_ok_pct():
    header = "\n".join(_table_header())
    assert "Patch OK %" in header
    cases = [
        _case("noisy", make_payload("noisy", HTTP_EXPR, "10m", "warning")),
        _case("flapping", make_payload("flapping", HTTP_EXPR, "5m", "warning")),
        _case("healthy", {"classification": "healthy", "action": "noop", "patch": None}),
    ]
    metrics = compute_metrics(cases)
    assert metrics["patch_ok_total"] == 2  # healthy cases are excluded
    assert metrics["patch_ok_count"] == 1
    assert metrics["patch_ok_pct"] == 50.0

    table = render_benchmark([{"run": {"name": "r", "model": "m"}, "metrics": metrics}])
    assert "Patch OK %" in table
    assert "50.0" in table
    assert "`Patch OK %`" in table  # notes text


def test_patch_ok_counts_invalid_responses_as_not_ok():
    cases = [
        _case("noisy", make_payload("noisy", HTTP_EXPR, "10m", "warning")),
        _case("noisy", None),  # invalid JSON -> no predicted payload
        _case("dead", make_payload("dead", HTTP_EXPR, "5m", "warning"), schema_valid=False),
    ]
    metrics = compute_metrics(cases)
    assert metrics["patch_ok_total"] == 3
    assert metrics["patch_ok_count"] == 1
    assert metrics["patch_ok_pct"] == 33.3
