"""Tests for line-preserving GitOps rule patching."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from alert_tuner.gitops import (
    AlertAmbiguous,
    AlertNotFound,
    apply_patch,
    find_alert,
    plain_scalar_is_safe,
    plan_patch,
    read_rule_values,
    unified_diff,
    verify_edit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "scripts" / "apply_patch.py"

# The ConfigMap style found in the wild: block expr with extra indentation,
# comments, blank lines, flow labels, missing `for`, unrelated data keys.
WORKLOADS = """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-rules
  namespace: monitoring
data:
  workloads.yml: |
    groups:
      - name: workloads
        rules:
          # a comment that must survive
          - alert: ContainerMemoryNearLimit
            expr: |
                max by (namespace, pod) (container_memory_working_set_bytes) > 0.9
            for: 10m
            labels:
              severity: warning

          # another comment
          - alert: PodStuckPending
            expr: kube_pod_status_phase{phase="Pending"} == 1
            for: 15m
            labels: { severity: warning }
          - alert: NoForClause
            expr: up == 0
            labels: { severity: critical, team: infra }
  alertmanager.yml: |
    route:
      receiver: default
      group_by: [alertname]
    receivers:
      - name: default
"""

NEW_EXPR = "max by (namespace, pod) (container_memory_working_set_bytes) > 0.95"


def _profile_file(tmp_path: Path, name: str, text: str) -> Path:
    repo = tmp_path / "gitops"
    path = repo / "manifests" / "base" / "monitoring" / "rules" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    return repo


def _changed_lines(before: str, after: str) -> list[int]:
    """1-based line numbers that differ (line-by-line, no alignment)."""
    old = before.replace("\r\n", "\n").split("\n")
    new = after.replace("\r\n", "\n").split("\n")
    assert len(old) == len(new), "a same-length comparison must not shift lines"
    return [index for index, (a, b) in enumerate(zip(old, new, strict=True), 1) if a != b]


# ---------------------------------------------------------------------------
# Locating rules
# ---------------------------------------------------------------------------


def test_find_alert_reports_file_and_line_range(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)

    location = find_alert(repo, "PodStuckPending")

    assert location.file == "manifests/base/monitoring/rules/workloads.yaml"
    start, end = location.line_range
    lines = WORKLOADS.split("\n")
    assert "alert: PodStuckPending" in lines[start - 1]
    assert lines[end - 1].strip() == "labels: { severity: warning }"
    assert location.has_for
    assert location.has_labels
    assert location.has_severity


def test_find_alert_flags_keys_that_are_missing(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)

    location = find_alert(repo, "NoForClause")

    assert not location.has_for
    assert location.has_labels
    assert location.has_severity
    assert "expr" in location.keys and "labels" in location.keys


def test_unknown_alert_raises(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)

    with pytest.raises(AlertNotFound):
        find_alert(repo, "DoesNotExist")


def test_alert_mentioned_only_in_a_comment_is_not_found(tmp_path: Path) -> None:
    text = WORKLOADS.replace(
        "          # another comment",
        "          # - alert: GhostAlert was removed in 2024",
    )
    repo = _profile_file(tmp_path, "workloads.yaml", text)

    with pytest.raises(AlertNotFound):
        find_alert(repo, "GhostAlert")


def test_ambiguous_alert_across_two_files_lists_both(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    _profile_file(tmp_path, "extra.yaml", WORKLOADS)

    with pytest.raises(AlertAmbiguous) as excinfo:
        find_alert(repo, "PodStuckPending")

    message = str(excinfo.value)
    assert "workloads.yaml" in message and "extra.yaml" in message
    assert len(excinfo.value.matches) == 2


def test_find_alert_respects_the_glob(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)

    with pytest.raises(AlertNotFound):
        find_alert(repo, "PodStuckPending", "elsewhere/*.yaml")


# ---------------------------------------------------------------------------
# Editing styles
# ---------------------------------------------------------------------------


def test_block_expr_keeps_indicator_and_indent() -> None:
    patch = {"expr": NEW_EXPR}

    after = apply_patch(WORKLOADS, "ContainerMemoryNearLimit", patch)

    assert verify_edit(WORKLOADS, after, "ContainerMemoryNearLimit", patch) == []
    lines = after.split("\n")
    index = lines.index("            expr: |")
    assert lines[index + 1] == "                " + NEW_EXPR
    # Every other line is byte-identical.
    assert _changed_lines(WORKLOADS, after) == [index + 2]


def test_block_expr_keeps_strip_indicator() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: Stripped
            expr: |-
              up == 0
            labels:
              severity: warning
"""
    patch = {"expr": "up == 1"}

    after = apply_patch(text, "Stripped", patch)

    assert verify_edit(text, after, "Stripped", patch) == []
    assert "            expr: |-\n              up == 1\n" in after


def test_multi_line_expr_becomes_a_block() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: Multi
            expr: up == 0
            labels: { severity: warning }
"""
    patch = {"expr": "sum by (job) (\n  up == 0\n)"}

    after = apply_patch(text, "Multi", patch)

    assert verify_edit(text, after, "Multi", patch) == []
    assert (
        "            expr: |\n"
        "              sum by (job) (\n"
        "                up == 0\n"
        "              )\n"
    ) in after


def test_plain_expr_is_updated_in_place() -> None:
    patch = {"expr": 'kube_pod_status_phase{phase="Pending"} == 2'}

    after = apply_patch(WORKLOADS, "PodStuckPending", patch)

    assert verify_edit(WORKLOADS, after, "PodStuckPending", patch) == []
    assert '            expr: kube_pod_status_phase{phase="Pending"} == 2\n' in after
    assert _changed_lines(WORKLOADS, after) == [21]


@pytest.mark.parametrize(
    "unsafe",
    [
        'sum(rate(x_total{job="a"}[5m])) > 0.1 # peak hours only',
        "label_replace(up, \"a: b\", \"x\", \"\", \"\")",
        "[1, 2]",
        "{job=\"a\"}",
        "| 5m",
        "!foo",
        "&anchor",
        "*alias",
        "@5",
        "`backtick`",
        "%percent",
        "'quoted'",
        '"quoted"',
        "> folded",
        "trailing colon:",
        "true",
        "null",
        " up == 0",
    ],
)
def test_unsafe_plain_expr_becomes_a_block(unsafe: str) -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: Unsafe
            expr: up == 0
            labels: { severity: warning }
"""
    patch = {"expr": unsafe}

    after = apply_patch(text, "Unsafe", patch)

    assert verify_edit(text, after, "Unsafe", patch) == []
    # A value that begins with a space needs an explicit indentation indicator.
    expected = "            expr: |1\n" if unsafe[0] == " " else "            expr: |\n"
    assert expected in after
    document = yaml.safe_load(after)
    rules = yaml.safe_load(document["data"]["rules.yml"])["groups"][0]["rules"]
    assert rules[0]["expr"].rstrip("\n") == unsafe


def test_plain_scalar_safety_helper() -> None:
    assert plain_scalar_is_safe("up == 0")
    assert plain_scalar_is_safe('kube_pod_status_phase{phase="Pending"} == 1')
    assert not plain_scalar_is_safe("a: b")
    assert not plain_scalar_is_safe("x # y")
    assert not plain_scalar_is_safe("[1]")
    assert not plain_scalar_is_safe("true")


def test_for_is_replaced() -> None:
    patch = {"for": "30m"}

    after = apply_patch(WORKLOADS, "ContainerMemoryNearLimit", patch)

    assert verify_edit(WORKLOADS, after, "ContainerMemoryNearLimit", patch) == []
    assert "            for: 30m\n" in after
    assert _changed_lines(WORKLOADS, after) == [15]


def test_for_keeps_trailing_comment() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: Commented
            expr: up == 0
            for: 5m  # TODO bump once stable
            labels: { severity: warning }
"""
    patch = {"for": "10m"}

    after = apply_patch(text, "Commented", patch)

    assert verify_edit(text, after, "Commented", patch) == []
    assert "            for: 10m  # TODO bump once stable\n" in after


def test_missing_for_is_inserted_after_expr() -> None:
    patch = {"for": "5m"}

    after = apply_patch(WORKLOADS, "NoForClause", patch)

    assert verify_edit(WORKLOADS, after, "NoForClause", patch) == []
    lines = after.split("\n")
    index = lines.index("            expr: up == 0")
    assert lines[index + 1] == "            for: 5m"
    assert lines[index + 2].strip() == "labels: { severity: critical, team: infra }"


def test_flow_severity_is_replaced_without_touching_other_keys() -> None:
    patch = {"severity": "critical"}

    after = apply_patch(WORKLOADS, "PodStuckPending", patch)

    assert verify_edit(WORKLOADS, after, "PodStuckPending", patch) == []
    assert "            labels: { severity: critical }\n" in after
    assert _changed_lines(WORKLOADS, after) == [23]


def test_block_severity_is_replaced() -> None:
    patch = {"severity": "info"}

    after = apply_patch(WORKLOADS, "ContainerMemoryNearLimit", patch)

    assert verify_edit(WORKLOADS, after, "ContainerMemoryNearLimit", patch) == []
    assert "              severity: info\n" in after
    assert _changed_lines(WORKLOADS, after) == [17]


def test_flow_labels_keep_other_entries_and_spacing() -> None:
    patch = {"severity": "warning"}

    after = apply_patch(WORKLOADS, "NoForClause", patch)

    assert verify_edit(WORKLOADS, after, "NoForClause", patch) == []
    assert "            labels: { severity: warning, team: infra }\n" in after
    assert _changed_lines(WORKLOADS, after) == [26]


def test_severity_added_to_block_labels() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: NoSeverity
            expr: up == 0
            for: 5m
            labels:
              team: infra
              service: checkout
"""
    patch = {"severity": "warning"}

    after = apply_patch(text, "NoSeverity", patch)

    assert verify_edit(text, after, "NoSeverity", patch) == []
    assert (
        "            labels:\n"
        "              team: infra\n"
        "              service: checkout\n"
        "              severity: warning\n"
    ) in after


def test_severity_creates_a_labels_block_when_missing() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: Bare
            expr: up == 0
            for: 5m
            annotations:
              summary: bare rule
"""
    patch = {"severity": "critical"}

    after = apply_patch(text, "Bare", patch)

    assert verify_edit(text, after, "Bare", patch) == []
    document = yaml.safe_load(after)
    rules = yaml.safe_load(document["data"]["rules.yml"])["groups"][0]["rules"]
    assert rules[0]["labels"] == {"severity": "critical"}
    assert rules[0]["annotations"] == {"summary": "bare rule"}


def test_full_patch_on_all_three_fields() -> None:
    patch = {"expr": NEW_EXPR, "for": "15m", "severity": "critical"}

    after = apply_patch(WORKLOADS, "ContainerMemoryNearLimit", patch)

    assert verify_edit(WORKLOADS, after, "ContainerMemoryNearLimit", patch) == []
    document = yaml.safe_load(after)
    rule = yaml.safe_load(document["data"]["workloads.yml"])["groups"][0]["rules"][0]
    assert rule["expr"].rstrip("\n") == NEW_EXPR
    assert rule["for"] == "15m"
    assert rule["labels"]["severity"] == "critical"


def test_recording_rules_and_other_data_keys_are_untouched() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - record: job:up:sum
            expr: sum by (job) (up)
          - alert: Target
            expr: up == 0
            labels: { severity: warning }
  alertmanager.yml: |
    route:
      receiver: default
    receivers:
      - name: default
"""
    patch = {"expr": "up == 1", "for": "3m", "severity": "info"}

    after = apply_patch(text, "Target", patch)

    assert verify_edit(text, after, "Target", patch) == []
    assert "          - record: job:up:sum\n            expr: sum by (job) (up)\n" in after
    assert "  alertmanager.yml: |\n    route:\n      receiver: default\n" in after


def test_folded_block_expr_keeps_the_folded_indicator() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: Folded
            expr: >
              up == 0
            labels: { severity: warning }
"""
    patch = {"expr": "up == 1"}

    after = apply_patch(text, "Folded", patch)

    assert verify_edit(text, after, "Folded", patch) == []
    assert "            expr: >\n              up == 1\n" in after


def test_severity_added_to_flow_labels_without_it() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: FlowNoSeverity
            expr: up == 0
            labels: { team: infra }
          - alert: EmptyLabels
            expr: up == 0
            labels: {}
"""
    patch = {"severity": "info"}

    after = apply_patch(text, "FlowNoSeverity", patch)
    empty = apply_patch(text, "EmptyLabels", patch)

    assert verify_edit(text, after, "FlowNoSeverity", patch) == []
    assert verify_edit(text, empty, "EmptyLabels", patch) == []
    assert "            labels: { team: infra, severity: info }\n" in after
    assert "            labels: { severity: info }\n" in empty


def test_trailing_comment_after_block_indicator_is_kept() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: IndicatorComment
            expr: |  # keep me
              up == 0
            labels: { severity: warning }
"""
    patch = {"expr": "up == 1"}

    after = apply_patch(text, "IndicatorComment", patch)

    assert verify_edit(text, after, "IndicatorComment", patch) == []
    assert "            expr: |  # keep me\n" in after


def test_indented_rule_item_keeps_its_own_indentation() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
            - alert: Deep
              expr: up == 0
              labels:
                  severity: warning
"""
    patch = {"expr": "up == 1", "for": "2m", "severity": "info"}

    after = apply_patch(text, "Deep", patch)

    assert verify_edit(text, after, "Deep", patch) == []
    assert "              expr: up == 1\n              for: 2m\n" in after
    assert "                  severity: info\n" in after


def test_crlf_file_keeps_crlf() -> None:
    crlf = WORKLOADS.replace("\n", "\r\n")
    patch = {"expr": NEW_EXPR, "for": "20m", "severity": "critical"}

    after = apply_patch(crlf, "ContainerMemoryNearLimit", patch)

    assert verify_edit(crlf, after, "ContainerMemoryNearLimit", patch) == []
    assert "\r\n" in after
    assert after.replace("\r\n", "").count("\n") == 0
    assert after.endswith("\r\n")


def test_missing_trailing_newline_is_preserved() -> None:
    text = WORKLOADS.rstrip("\n")
    patch = {"severity": "info"}

    after = apply_patch(text, "ContainerMemoryNearLimit", patch)

    assert not after.endswith("\n")
    assert verify_edit(text, after, "ContainerMemoryNearLimit", patch) == []


def test_comments_and_blank_lines_are_byte_identical_outside_the_edit() -> None:
    patch = {"expr": NEW_EXPR}

    after = apply_patch(WORKLOADS, "ContainerMemoryNearLimit", patch)

    before_lines = WORKLOADS.split("\n")
    after_lines = after.split("\n")
    assert len(before_lines) == len(after_lines)
    for index, (old, new) in enumerate(zip(before_lines, after_lines, strict=True), 1):
        if index == 14:  # the embedded expression line only
            assert old != new
            continue
        assert old == new, f"line {index} changed: {old!r} -> {new!r}"


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


# A real-world rule whose expr is a *multi-line plain scalar* (YAML folded
# continuation lines, no ``|``), with a comment above it.
FOLDED_EXPR = (
    "---\n"
    "apiVersion: v1\n"
    "kind: ConfigMap\n"
    "metadata:\n"
    "  name: alerting-rules\n"
    "data:\n"
    "  alerting.yml: |\n"
    "    groups:\n"
    "      - name: capacity\n"
    "        rules:\n"
    "          - alert: RootFilesystemDaysToFull\n"
    "            # only page when there is real headroom trouble ahead\n"
    "            expr: "
        "predict_linear(node_filesystem_avail_bytes{mountpoint=\"/\"}[24h], 7 * 86400) < 0\n"
    "              and (node_filesystem_avail_bytes{mountpoint=\"/\"} / "
        "node_filesystem_size_bytes{mountpoint=\"/\"}) < 0.20\n"
    "            for: 1h\n"
    "            labels:\n"
    "              severity: warning\n"
    "          - alert: NextRule\n"
    "            expr: up == 0\n"
    "            labels: { severity: critical }\n"
    "---\n"
    "apiVersion: v1\n"
    "kind: ConfigMap\n"
    "metadata:\n"
    "  name: alertmanager\n"
    "data:\n"
    "  alertmanager.yml: |\n"
    "    route:\n"
    "      receiver: default\n"
)

FOLDED_EXPR_FULL = (
    'predict_linear(node_filesystem_avail_bytes{mountpoint="/"}[24h], 7 * 86400) < 0'
    ' and (node_filesystem_avail_bytes{mountpoint="/"} / node_filesystem_size_bytes'
    '{mountpoint="/"}) < 0.20'
)
# A real-world multi-document rules file: several ConfigMaps separated by ``---``
# (one alerting ConfigMap, one SLO ConfigMap with recording rules, one
# Alertmanager ConfigMap).  Every byte outside the edited rule must survive.
MULTI_DOC = (
    "---\n"
    "apiVersion: v1\n"
    "kind: ConfigMap\n"
    "metadata:\n"
    "  name: alerting-rules\n"
    "  namespace: monitoring\n"
    "data:\n"
    "  alerts.yml: |\n"
    "    groups:\n"
    "      - name: availability\n"
    "        rules:\n"
    "          # paging rules\n"
    "          - alert: HighErrorRate\n"
    "            expr: rate(http_errors_total[5m]) > 1\n"
    "            for: 5m\n"
    "            labels: { severity: warning }\n"
    "          - alert: PodCrashLooping\n"
    "            expr: |\n"
    "              increase(kube_pod_container_status_restarts_total[15m]) > 3\n"
    "            for: 10m\n"
    "            labels:\n"
    "              severity: critical\n"
    "          # alert on the extrapolated time-to-full, not on current usage\n"
    "          - alert: RootFilesystemDaysToFull\n"
    "            expr: "
        "predict_linear(node_filesystem_avail_bytes{mountpoint=\"/\"}[24h], 7 * 86400) < 0\n"
    "              and (node_filesystem_avail_bytes{mountpoint=\"/\"} / "
        "node_filesystem_size_bytes{mountpoint=\"/\"}) < 0.20\n"
    "            for: 1h\n"
    "            labels:\n"
    "              severity: warning\n"
    "          - alert: MediaPoolDaysToFull\n"
    "            expr: predict_linear(storage_pool_free_bytes{pool=\"media\"}[24h], 7 * "
        "86400) < 0\n"
    "            for: 2h\n"
    "            labels: { severity: warning }\n"
    "\n"
    "---\n"
    "apiVersion: v1\n"
    "kind: ConfigMap\n"
    "metadata:\n"
    "  name: slo-rules\n"
    "  namespace: monitoring\n"
    "data:\n"
    "  slo.yml: |\n"
    "    groups:\n"
    "      - name: slo-recording\n"
    "        rules:\n"
    "          - record: job:slo_availability:ratio\n"
    "            expr: sum(rate(http_requests_ok_total[5m])) / sum(rate(http_requests_total[5m]))\n"
    "      - name: slo-alerting\n"
    "        rules:\n"
    "          - alert: SLOBudgetBurn\n"
    "            expr: job:slo_availability:ratio < 0.99\n"
    "            for: 30m\n"
    "            labels: { severity: critical, team: slo }\n"
    "\n"
    "---\n"
    "apiVersion: v1\n"
    "kind: ConfigMap\n"
    "metadata:\n"
    "  name: alertmanager\n"
    "  namespace: monitoring\n"
    "data:\n"
    "  alertmanager.yml: |\n"
    "    route:\n"
    "      receiver: default\n"
    "      group_by: [alertname]\n"
    "    receivers:\n"
    "      - name: default\n"
)

MULTI_DOC_ALERTS = (
    "HighErrorRate",
    "PodCrashLooping",
    "RootFilesystemDaysToFull",
    "MediaPoolDaysToFull",
    "SLOBudgetBurn",
)


def test_verify_edit_accepts_a_correct_edit() -> None:
    patch = {"expr": NEW_EXPR}
    after = apply_patch(WORKLOADS, "ContainerMemoryNearLimit", patch)

    assert verify_edit(WORKLOADS, after, "ContainerMemoryNearLimit", patch) == []


FOLDED_EXPR_NEW = (
    'predict_linear(node_filesystem_avail_bytes{mountpoint="/"}[24h], 7 * 86400) < 0'
    ' and (node_filesystem_avail_bytes{mountpoint="/"} / node_filesystem_size_bytes'
    '{mountpoint="/"}) < 0.15'
)

def test_multi_document_file_patches_an_alert_in_the_first_document(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "alerting.yaml", MULTI_DOC)
    patch = {"for": "15m"}

    location = find_alert(repo, "HighErrorRate")
    before = (repo / location.file).read_text(encoding="utf-8")
    after = apply_patch(before, "HighErrorRate", patch)

    assert verify_edit(before, after, "HighErrorRate", patch) == []
    assert _changed_lines(before, after) == [15]
    assert "            for: 15m\n" in after
    documents = list(yaml.safe_load_all(after))
    original = list(yaml.safe_load_all(before))
    assert len(documents) == len(original) == 3
    assert documents[1] == original[1]
    assert documents[2] == original[2]
    assert documents[0]["data"]["alerts.yml"] != original[0]["data"]["alerts.yml"]


def test_multi_document_file_patches_an_alert_in_the_second_document(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "alerting.yaml", MULTI_DOC)
    patch = {"expr": "job:slo_availability:ratio < 0.995", "for": "1h", "severity": "warning"}
    location = find_alert(repo, "SLOBudgetBurn")
    before = (repo / location.file).read_text(encoding="utf-8")

    after = apply_patch(before, "SLOBudgetBurn", patch)

    assert verify_edit(before, after, "SLOBudgetBurn", patch) == []
    documents = list(yaml.safe_load_all(after))
    assert len(documents) == 3
    slo = yaml.safe_load(documents[1]["data"]["slo.yml"])
    rules = slo["groups"][1]["rules"][0]
    assert rules["expr"].rstrip("\n") == "job:slo_availability:ratio < 0.995"
    assert rules["for"] == "1h"
    assert rules["labels"] == {"severity": "warning", "team": "slo"}
    # The recording rule next to it, and the other documents, are untouched.
    assert slo["groups"][0]["rules"][0] == {
        "record": "job:slo_availability:ratio",
        "expr": "sum(rate(http_requests_ok_total[5m])) / sum(rate(http_requests_total[5m]))",
    }
    original = list(yaml.safe_load_all(before))
    assert documents[0] == original[0]
    assert documents[2] == original[2]
    # Only the SLO rule's expr/for/labels lines change; nothing else does.
    assert _changed_lines(before, after) == [51, 52, 53]


def test_multi_document_every_alert_passes_find_patch_verify(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "alerting.yaml", MULTI_DOC)
    rules_file = repo / "manifests/base/monitoring/rules/alerting.yaml"
    before = rules_file.read_text(encoding="utf-8")

    problems: dict[str, list[str]] = {}
    for alert in MULTI_DOC_ALERTS:
        location = find_alert(repo, alert)
        after = apply_patch(before, alert, {"for": "45m"})
        problems[alert] = verify_edit(before, after, alert, {"for": "45m"})
        assert location.start_line < location.end_line

    assert problems == {alert: [] for alert in MULTI_DOC_ALERTS}


def test_read_rule_values_folds_a_multi_line_plain_scalar() -> None:
    values = read_rule_values(FOLDED_EXPR, "RootFilesystemDaysToFull")

    assert values["expr"] == FOLDED_EXPR_FULL
    assert values["for"] == "1h"
    assert values["severity"] == "warning"


def test_multi_line_plain_expr_is_replaced_as_one_scalar() -> None:
    patch = {"expr": FOLDED_EXPR_NEW}

    after = apply_patch(FOLDED_EXPR, "RootFilesystemDaysToFull", patch)

    assert verify_edit(FOLDED_EXPR, after, "RootFilesystemDaysToFull", patch) == []
    # The old continuation line is gone; the new expression is one plain line.
    assert (
        "            expr: " + FOLDED_EXPR_NEW + "\n            for: 1h\n"
    ) in after
    assert "< 0.20" not in after
    assert "< 0.15" in after
    lines_before = FOLDED_EXPR.split("\n")
    lines_after = after.split("\n")
    assert len(lines_after) == len(lines_before) - 1  # one continuation line removed
    # Only the two expr lines went away / became one; everything else is equal.
    assert lines_after[:12] == lines_before[:12]  # up to and including the comment
    assert lines_after[12].startswith("            expr: " + FOLDED_EXPR_NEW)
    assert lines_after[13:] == lines_before[14:]
    # `for` and the rest are untouched.
    assert read_rule_values(after, "RootFilesystemDaysToFull")["for"] == "1h"
    assert read_rule_values(after, "RootFilesystemDaysToFull")["expr"] == FOLDED_EXPR_NEW


def test_patching_only_for_leaves_the_multi_line_expr_byte_identical() -> None:
    patch = {"for": "2h"}

    after = apply_patch(FOLDED_EXPR, "RootFilesystemDaysToFull", patch)

    assert verify_edit(FOLDED_EXPR, after, "RootFilesystemDaysToFull", patch) == []
    before_lines = FOLDED_EXPR.split("\n")
    after_lines = after.split("\n")
    assert len(before_lines) == len(after_lines)
    for index, (old, new) in enumerate(zip(before_lines, after_lines, strict=True), 1):
        if index == 15:  # the `for:` line only
            assert old != new
            continue
        assert old == new, f"line {index} changed"
    assert read_rule_values(after, "RootFilesystemDaysToFull")["expr"] == FOLDED_EXPR_FULL


def test_multi_line_quoted_scalar_is_folded_and_replaced() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: QuotedMulti
            expr: "sum(rate(x_total[5m]))
              / sum(rate(y_total[5m]))"
            for: 5m
            labels: { severity: warning }
"""
    expected = "sum(rate(x_total[5m])) / sum(rate(y_total[5m]))"
    assert read_rule_values(text, "QuotedMulti")["expr"] == expected

    patch = {"expr": "sum(rate(x_total[10m])) / sum(rate(y_total[10m]))"}
    after = apply_patch(text, "QuotedMulti", patch)

    assert verify_edit(text, after, "QuotedMulti", patch) == []
    assert '            expr: sum(rate(x_total[10m])) / sum(rate(y_total[10m]))\n' in after
    assert "/ sum(rate(y_total[5m]))" not in after
    assert len(after.split("\n")) == len(text.split("\n")) - 1


def test_multi_line_plain_severity_is_folded_and_replaced() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: FoldedSeverity
            expr: up == 0
            labels:
              severity: war
                ning
            annotations:
              summary: keep
"""
    assert read_rule_values(text, "FoldedSeverity")["severity"] == "war ning"

    patch = {"severity": "critical"}
    after = apply_patch(text, "FoldedSeverity", patch)

    assert verify_edit(text, after, "FoldedSeverity", patch) == []
    assert "              severity: critical\n" in after
    assert "ning\n" not in after


def test_multi_line_plain_for_value_is_folded_and_replaced() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: FoldedFor
            expr: up == 0
            for: 1
              h
            labels: { severity: warning }
"""
    assert read_rule_values(text, "FoldedFor")["for"] == "1 h"

    patch = {"for": "3h"}
    after = apply_patch(text, "FoldedFor", patch)

    assert verify_edit(text, after, "FoldedFor", patch) == []
    assert "            for: 3h\n" in after


def test_continuation_lines_stop_at_the_next_key() -> None:
    text = """\
data:
  rules.yml: |
    groups:
      - name: g
        rules:
          - alert: Bounded
            expr: up == 0
              and up == 1
            for: 5m
            labels: { severity: warning }
"""
    field_values = read_rule_values(text, "Bounded")

    assert field_values["expr"] == "up == 0 and up == 1"
    assert field_values["for"] == "5m"


def test_multi_document_reordered_documents_are_rejected() -> None:
    patch = {"for": "15m"}
    after = apply_patch(MULTI_DOC, "HighErrorRate", patch)
    first, second, third = after.split("---\n")[1:]
    reordered = "---\n" + second + "---\n" + first + "---\n" + third

    problems = verify_edit(MULTI_DOC, reordered, "HighErrorRate", patch)

    assert problems


def test_multi_document_extra_document_is_rejected() -> None:
    patch = {"for": "15m"}
    after = apply_patch(MULTI_DOC, "HighErrorRate", patch) + "---\nkind: ConfigMap\n"

    problems = verify_edit(MULTI_DOC, after, "HighErrorRate", patch)

    assert problems
    assert any("document count" in problem for problem in problems)


def test_verify_edit_catches_an_extra_key_changed() -> None:
    patch = {"severity": "critical"}
    after = apply_patch(WORKLOADS, "PodStuckPending", patch)
    corrupt = after.replace("            for: 15m", "            for: 45m")

    problems = verify_edit(WORKLOADS, corrupt, "PodStuckPending", patch)

    assert problems
    assert any("line" in problem or "changed" in problem for problem in problems)


def test_verify_edit_catches_another_rule_changed() -> None:
    patch = {"expr": NEW_EXPR}
    after = apply_patch(WORKLOADS, "ContainerMemoryNearLimit", patch)
    corrupt = after.replace("            expr: up == 0", "            expr: up == 1")

    problems = verify_edit(WORKLOADS, corrupt, "ContainerMemoryNearLimit", patch)

    assert problems
    assert any("NoForClause" in problem for problem in problems)


def test_verify_edit_catches_a_comment_deleted() -> None:
    patch = {"expr": NEW_EXPR}
    after = apply_patch(WORKLOADS, "ContainerMemoryNearLimit", patch).replace(
        "          # a comment that must survive\n", ""
    )

    problems = verify_edit(WORKLOADS, after, "ContainerMemoryNearLimit", patch)

    assert problems


def test_verify_edit_catches_a_field_left_unchanged() -> None:
    after = apply_patch(WORKLOADS, "PodStuckPending", {"for": "20m"})

    problems = verify_edit(WORKLOADS, after, "PodStuckPending", {"for": "99m"})

    assert any("'for'" in problem for problem in problems)


def test_verify_edit_rejects_invalid_yaml() -> None:
    problems = verify_edit(WORKLOADS, "data: [unclosed", "PodStuckPending", {"for": "1m"})

    assert problems


# ---------------------------------------------------------------------------
# Diff and plans
# ---------------------------------------------------------------------------


def test_unified_diff_is_empty_when_nothing_changed() -> None:
    assert unified_diff(WORKLOADS, WORKLOADS, "rules.yaml") == ""


def test_unified_diff_has_a_and_b_paths() -> None:
    after = apply_patch(WORKLOADS, "PodStuckPending", {"for": "20m"})

    diff = unified_diff(WORKLOADS, after, "manifests/base/monitoring/rules/workloads.yaml")

    assert diff.startswith("--- a/manifests/base/monitoring/rules/workloads.yaml\n")
    assert "+++ b/manifests/base/monitoring/rules/workloads.yaml\n" in diff
    assert "-            for: 15m" in diff
    assert "+            for: 20m" in diff


def test_plan_patch_reads_before_and_after_values(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    patch = {"for": "5m", "severity": "warning"}

    plan = plan_patch(repo, "NoForClause", patch)

    assert plan.ok
    assert plan.changed
    assert plan.before_values == {"expr": "up == 0", "for": None, "severity": "critical"}
    assert plan.after_values == {"expr": "up == 0", "for": "5m", "severity": "warning"}
    assert plan.location.file == "manifests/base/monitoring/rules/workloads.yaml"


def test_plan_patch_reports_no_change(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)

    unchanged = {
        "expr": 'kube_pod_status_phase{phase="Pending"} == 1',
        "for": "15m",
    }

    plan = plan_patch(repo, "PodStuckPending", unchanged)

    assert plan.ok
    assert not plan.changed
    assert plan.diff == ""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _proposal(tmp_path: Path, alert: str, patch: dict[str, str]) -> Path:
    path = tmp_path / "proposal.json"
    path.write_text(
        json.dumps({"alert": alert, "patch": patch, "classification": "noisy"}),
        encoding="utf-8",
    )
    return path


def test_cli_dry_run_prints_diff_and_does_not_write(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    rules_file = repo / "manifests/base/monitoring/rules/workloads.yaml"
    proposal = _proposal(tmp_path, "PodStuckPending", {"for": "20m"})

    result = _run_cli("--repo", str(repo), "--proposal", str(proposal))

    assert result.returncode == 0, result.stderr
    assert "+            for: 20m" in result.stdout
    assert rules_file.read_text(encoding="utf-8") == WORKLOADS


def test_cli_write_modifies_only_that_file(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    other = repo / "manifests/base/monitoring/rules/readme.txt"
    other.write_text("not a rule file\n", encoding="utf-8")
    rules_file = repo / "manifests/base/monitoring/rules/workloads.yaml"
    proposal = _proposal(tmp_path, "PodStuckPending", {"for": "20m", "severity": "info"})

    result = _run_cli("--repo", str(repo), "--proposal", str(proposal), "--write")

    assert result.returncode == 0, result.stderr
    updated = rules_file.read_text(encoding="utf-8")
    assert "            for: 20m\n" in updated
    assert "            labels: { severity: info }\n" in updated
    assert other.read_text(encoding="utf-8") == "not a rule file\n"
    expected = {"for": "20m", "severity": "info"}
    assert verify_edit(WORKLOADS, updated, "PodStuckPending", expected) == []


def test_cli_json_reports_before_and_after(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    proposal = _proposal(tmp_path, "NoForClause", {"for": "5m"})

    result = _run_cli("--repo", str(repo), "--proposal", str(proposal), "--json")

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["file"] == "manifests/base/monitoring/rules/workloads.yaml"
    assert report["alert"] == "NoForClause"
    assert report["before"] == {"expr": "up == 0", "for": None, "severity": "critical"}
    assert report["after"] == {"expr": "up == 0", "for": "5m", "severity": "critical"}
    assert "+            for: 5m" in report["diff"]
    assert report["problems"] == []


def test_cli_unchanged_patch_says_no_change_and_does_not_write(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    rules_file = repo / "manifests/base/monitoring/rules/workloads.yaml"
    proposal = _proposal(tmp_path, "PodStuckPending", {"for": "15m", "severity": "warning"})

    result = _run_cli("--repo", str(repo), "--proposal", str(proposal), "--write")

    assert result.returncode == 0, result.stderr
    assert "no change" in result.stdout
    assert rules_file.read_text(encoding="utf-8") == WORKLOADS


def test_cli_write_preserves_crlf(tmp_path: Path) -> None:
    crlf = WORKLOADS.replace("\n", "\r\n")
    repo = _profile_file(tmp_path, "workloads.yaml", crlf)
    rules_file = repo / "manifests/base/monitoring/rules/workloads.yaml"
    proposal = _proposal(tmp_path, "PodStuckPending", {"for": "20m"})

    result = _run_cli("--repo", str(repo), "--proposal", str(proposal), "--write")

    assert result.returncode == 0, result.stderr
    data = rules_file.read_bytes()
    assert data.count(b"\r\n") == data.count(b"\n")
    assert data.endswith(b"\r\n")
    assert b"            for: 20m\r\n" in data


def test_cli_unknown_alert_exits_1_and_does_not_write(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    rules_file = repo / "manifests/base/monitoring/rules/workloads.yaml"
    proposal = _proposal(tmp_path, "Nope", {"for": "20m"})

    result = _run_cli("--repo", str(repo), "--proposal", str(proposal), "--write")

    assert result.returncode == 1
    assert "Nope" in result.stderr
    assert rules_file.read_text(encoding="utf-8") == WORKLOADS


def test_cli_ambiguous_alert_exits_1(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    _profile_file(tmp_path, "duplicate.yaml", WORKLOADS)
    proposal = _proposal(tmp_path, "PodStuckPending", {"for": "20m"})

    result = _run_cli("--repo", str(repo), "--proposal", str(proposal), "--write")

    assert result.returncode == 1
    assert "ambiguous" in result.stderr


def test_cli_invalid_proposal_exits_1(tmp_path: Path) -> None:
    repo = _profile_file(tmp_path, "workloads.yaml", WORKLOADS)
    proposal = tmp_path / "proposal.json"
    proposal.write_text("{not json", encoding="utf-8")

    result = _run_cli("--repo", str(repo), "--proposal", str(proposal))

    assert result.returncode == 1
    assert "error" in result.stderr


def test_cli_help_works() -> None:
    result = _run_cli("--help")

    assert result.returncode == 0
    assert "--rules-glob" in result.stdout
    assert "--write" in result.stdout
