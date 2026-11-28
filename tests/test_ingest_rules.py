"""Invariants for ``scripts/ingest_rules.py`` (awesome-prometheus-alerts ingestion).

Every test works on a tiny YAML fixture written to ``tmp_path``; no test reads
``data/`` or the network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alert_tuner.io import read_jsonl
from alert_tuner.scenarios import CLASSES, ENVIRONMENTS, EXPECTED_ACTIONS, REGIONS, SLO_TIERS
from scripts.generate_inputs import REQUIRED_INPUT_KEYS as GENERATOR_INPUT_KEYS
from scripts.ingest_rules import REQUIRED_INPUT_KEYS, _camel_case, main

FIXTURE = """
groups:
  - name: Databases
    services:
      - name: PostgreSQL
        exporters:
          - slug: postgres-exporter
            rules:
              - name: Postgresql down
                description: PostgreSQL instance is down
                query: pg_up == 0
                severity: critical
                for: 0m
              - name: Postgresql too many connections
                description: The number of connections is above 80% of max_connections.
                query: >-
                  sum by (instance) (pg_stat_activity_count)
                  > on(instance) (pg_settings_max_connections * 0.8)
                severity: warning
                comments: "no for, defaults to 0m"
              - name: Postgresql bad severity
                description: Should be skipped for an unknown severity.
                query: pg_up == 0 or pg_up == 1
                severity: page-me
              - name: Postgresql broken promql
                description: Unbalanced parenthesis, should be skipped.
                query: up == (
                severity: critical
                for: 5m
              - name: Postgresql bad duration
                description: Duration is not a Prometheus duration.
                query: pg_replication_lag_seconds > 30
                severity: warning
                for: five minutes
  - name: Observability
    services: null
    exporters: null
  - name: Holdout
    services:
      - name: Node
        exporters: null
      - name: Prometheus
        exporters:
          - slug: prometheus
            rules:
              - name: Postgresql down
                description: Same alert and expression as the Databases rule.
                query: pg_up == 0
                severity: critical
                for: 1m
              - just a string, not a rule
              - name: no query at all
                description: Missing the query key.
                severity: warning
              - name: Prometheus target missing with warmup time
                description: A target has been missing for a while.
                query: up == 0
                severity: critical
                for: 10m
              - name: Prometheus target down
                description: The scrape target is unreachable.
                query: >-
                  up{job="prometheus"} == 0
                severity: warning
"""


@pytest.fixture()
def rules_path(tmp_path: Path) -> Path:
    path = tmp_path / "rules.yml"
    path.write_text(FIXTURE, encoding="utf-8")
    return path


def _run(tmp_path: Path, rules: Path, *extra: str, train: Path | None = None) -> list[str]:
    return [
        "--rules",
        str(rules),
        "--train-out",
        str(train or (tmp_path / "train.jsonl")),
        "--holdout-out",
        str(tmp_path / "holdout.jsonl"),
        *extra,
    ]


def _ingest(
    tmp_path: Path,
    rules: Path,
    *extra: str,
    train: Path | None = None,
    capsys: pytest.CaptureFixture[str] | None = None,
) -> tuple[str, list[dict], list[dict], Path, Path]:
    """Run the CLI; return (stdout, train records, holdout records, train path, holdout path)."""
    train_path = train or (tmp_path / "train.jsonl")
    holdout_path = tmp_path / "holdout.jsonl"
    assert main(_run(tmp_path, rules, *extra, train=train_path)) == 0
    out = capsys.readouterr().out if capsys is not None else ""
    train_records = read_jsonl(train_path) if train_path.is_file() else []
    holdout_records = read_jsonl(holdout_path) if holdout_path.is_file() else []
    return out, train_records, holdout_records, train_path, holdout_path


def _by_rule(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record["id"].split("-", 1)[1], []).append(record)
    return grouped


def _skip_line(output: str, reason: str) -> int:
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"skipped {reason}"):
            return int(stripped.rsplit(":", 1)[1])
    return 0


def _group_line(output: str, group: str) -> str | None:
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"{group} "):
            return stripped
    return None


def test_skip_counts(tmp_path: Path, rules_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, _, _, _, _ = _ingest(tmp_path, rules_path, capsys=capsys)

    assert _skip_line(out, "malformed") == 2  # a bare string and a rule without `query`
    assert _skip_line(out, "promql") == 1
    assert _skip_line(out, "duration") == 1
    assert _skip_line(out, "severity") == 1
    assert _skip_line(out, "duplicate") == 1


def test_kept_rules_and_missing_for(tmp_path: Path, rules_path: Path) -> None:
    _, train, holdout, _, _ = _ingest(tmp_path, rules_path, "--holdout-groups", "Holdout")

    kept = _by_rule(train + holdout)
    assert set(kept) == {
        "databases-postgres-exporter-postgresql-down",
        "databases-postgres-exporter-postgresql-too-many-connections",
        "holdout-prometheus-prometheus-target-missing-with-warmup-time",
        "holdout-prometheus-prometheus-target-down",
    }
    # A rule without `for` defaults to "0m"; a rule with `for` keeps it.
    assert kept["databases-postgres-exporter-postgresql-too-many-connections"][0]["input"][
        "alert_rule"
    ]["for"] == "0m"
    assert kept["holdout-prometheus-prometheus-target-missing-with-warmup-time"][0]["input"][
        "alert_rule"
    ]["for"] == "10m"


def test_null_services_and_exporters_are_tolerated(
    tmp_path: Path, rules_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, train, _, _, _ = _ingest(tmp_path, rules_path, capsys=capsys)

    # A group with null services keeps no rules and does not break the run.
    assert "Observability" not in {record["metadata"]["group"] for record in train}
    assert "Databases" in {record["metadata"]["group"] for record in train}
    assert (_group_line(out, "Observability") or "").split() == ["Observability", "0"]
    assert _skip_line(out, "malformed") == 2


def test_camel_case_normalizes_separators() -> None:
    assert _camel_case("Prometheus target missing") == "PrometheusTargetMissing"
    assert _camel_case("Postgresql_down / too-many") == "PostgresqlDownTooMany"
    assert _camel_case("  ") == ""


def test_camel_case_alert_name(tmp_path: Path, rules_path: Path) -> None:
    _, train, _, _, _ = _ingest(tmp_path, rules_path)

    alerts = {record["input"]["alert_rule"]["alert"] for record in train}
    assert alerts == {
        "PostgresqlDown",
        "PostgresqlTooManyConnections",
        "PrometheusTargetMissingWithWarmupTime",
        "PrometheusTargetDown",
    }
    assert all(alert.isalnum() for alert in alerts)


def test_four_records_per_rule_with_ground_truth(tmp_path: Path, rules_path: Path) -> None:
    _, train, _, _, _ = _ingest(tmp_path, rules_path)

    by_rule = _by_rule(train)
    assert by_rule, "fixture should keep at least one train rule"
    for rule_id, records in by_rule.items():
        assert len(records) == len(CLASSES), rule_id
        assert {record["metadata"]["expected_classification"] for record in records} == set(CLASSES)
        for record in records:
            metadata = record["metadata"]
            classification = metadata["expected_classification"]
            assert record["id"] == f"{classification}-{rule_id}"
            assert metadata["scenario_id"] == record["id"]
            assert metadata["expected_action"] == EXPECTED_ACTIONS[classification]
            assert metadata["source"] == "awesome-prometheus-alerts"
            assert set(record["input"]) == REQUIRED_INPUT_KEYS == GENERATOR_INPUT_KEYS
            rule = record["input"]["alert_rule"]
            assert rule["expr"]
            assert rule["labels"]["team"] == metadata["category"]
            assert rule["annotations"]["runbook_url"].startswith(
                "https://runbooks.internal.example/"
            )


def test_labels_are_stable_across_classes(tmp_path: Path, rules_path: Path) -> None:
    _, train, _, _, _ = _ingest(tmp_path, rules_path)

    by_rule = _by_rule(train)
    assert by_rule

    for records in by_rule.values():
        labels = [
            {
                key: record["input"]["alert_rule"]["labels"][key]
                for key in ("environment", "cluster", "slo_tier", "team", "service")
            }
            for record in records
        ]
        assert all(label == labels[0] for label in labels)
        assert labels[0]["environment"] in ENVIRONMENTS
        assert labels[0]["cluster"] in REGIONS
        assert labels[0]["slo_tier"] in SLO_TIERS


def test_runbook_url_and_severity(tmp_path: Path, rules_path: Path) -> None:
    _, train, _, _, _ = _ingest(tmp_path, rules_path)

    rules = {record["input"]["alert_rule"]["alert"]: record["input"]["alert_rule"]
             for record in train}
    postgres = rules["PostgresqlTooManyConnections"]
    assert postgres["labels"]["team"] == "databases"
    assert postgres["labels"]["service"] == "postgres-exporter"
    assert postgres["labels"]["severity"] == "warning"
    assert postgres["annotations"]["runbook_url"] == (
        "https://runbooks.internal.example/databases/postgresql-too-many-connections"
    )
    assert postgres["annotations"]["summary"] == "Postgresql too many connections"


def test_same_seed_is_byte_identical(tmp_path: Path, rules_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    _ingest(tmp_path, rules_path, "--seed", "7", train=first)
    _ingest(tmp_path, rules_path, "--seed", "7", train=second)
    assert first.read_bytes() == second.read_bytes()


def test_different_seed_differs(tmp_path: Path, rules_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    _ingest(tmp_path, rules_path, "--seed", "7", train=first)
    _ingest(tmp_path, rules_path, "--seed", "8", train=second)
    assert first.read_bytes() != second.read_bytes()


def test_holdout_groups_are_separated(
    tmp_path: Path, rules_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, train, holdout, _, holdout_path = _ingest(
        tmp_path, rules_path, "--holdout-groups", "HOLDOUT", capsys=capsys
    )

    assert holdout_path.is_file()
    assert train and holdout
    assert {record["metadata"]["group"] for record in holdout} == {"Holdout"}
    assert "Holdout" not in {record["metadata"]["group"] for record in train}
    train_ids = {record["id"] for record in train}
    holdout_ids = {record["id"] for record in holdout}
    assert train_ids.isdisjoint(holdout_ids)
    assert (_group_line(out, "Holdout") or "").endswith("[hold-out]")


def test_no_holdout_groups_writes_no_holdout_file(
    tmp_path: Path, rules_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, train, holdout, _, holdout_path = _ingest(tmp_path, rules_path, capsys=capsys)

    assert not holdout_path.is_file()
    assert not holdout
    groups = {record["metadata"]["group"] for record in train}
    assert groups == {"Databases", "Holdout"}
    assert "holdout records:    0 (flapping=0, noisy=0, dead=0, healthy=0)" in out
    assert "--holdout-out not written" in out


def test_classes_filter(tmp_path: Path, rules_path: Path) -> None:
    _, train, _, _, _ = _ingest(tmp_path, rules_path, "--classes", "noisy,healthy")

    assert {record["metadata"]["expected_classification"] for record in train} == {
        "noisy",
        "healthy",
    }


def test_max_per_class_caps_each_file(tmp_path: Path, rules_path: Path) -> None:
    _, train, holdout, _, _ = _ingest(
        tmp_path, rules_path, "--holdout-groups", "Holdout", "--max-per-class", "1"
    )

    for records in (train, holdout):
        counts = {name: 0 for name in CLASSES}
        for record in records:
            counts[record["metadata"]["expected_classification"]] += 1
        assert sum(counts.values()) == len(records)
        assert all(count == 1 for count in counts.values())


def test_max_per_class_is_deterministic(tmp_path: Path, rules_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    _ingest(tmp_path, rules_path, "--max-per-class", "1", "--seed", "3", train=first)
    _ingest(tmp_path, rules_path, "--max-per-class", "1", "--seed", "3", train=second)
    assert first.read_bytes() == second.read_bytes()
    records = read_jsonl(first)
    assert len(records) == len(CLASSES)  # one record per class
    assert len({record["id"] for record in records}) == len(CLASSES)


def test_unlimited_by_default(tmp_path: Path, rules_path: Path) -> None:
    _, train, _, _, _ = _ingest(tmp_path, rules_path)

    assert len(train) == 4 * len(CLASSES)  # 4 kept rules x 4 classes


def test_dry_run_writes_nothing(tmp_path: Path, rules_path: Path) -> None:
    assert main(_run(tmp_path, rules_path, "--holdout-groups", "Holdout", "--dry-run")) == 0
    assert not (tmp_path / "train.jsonl").exists()
    assert not (tmp_path / "holdout.jsonl").exists()


def test_missing_file_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = _run(tmp_path, tmp_path / "does-not-exist.yml")
    assert main(argv) == 2
    assert "error" in capsys.readouterr().err
    assert not (tmp_path / "train.jsonl").exists()


def test_missing_groups_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "empty.yml"
    path.write_text("not_groups: []\n", encoding="utf-8")
    argv = [
        "--rules",
        str(path),
        "--train-out",
        str(tmp_path / "train.jsonl"),
    ]
    assert main(argv) == 2
    assert "groups" in capsys.readouterr().err


def test_string_rule_is_skipped_not_crashing(tmp_path: Path, rules_path: Path) -> None:
    _, train, holdout, _, _ = _ingest(tmp_path, rules_path, "--holdout-groups", "Databases")

    assert {record["metadata"]["group"] for record in train} == {"Holdout"}
    assert {record["metadata"]["group"] for record in holdout} == {"Databases"}
    # The bare-string rule and the rule without a query never reach the output.
    assert all(record["metadata"]["rule_name"] for record in train + holdout)
    assert len(_by_rule(train)) == 2
    assert len(_by_rule(holdout)) == 2


def test_records_are_valid_jsonl(tmp_path: Path, rules_path: Path) -> None:
    _, train, _, train_path, _ = _ingest(tmp_path, rules_path)

    lines = [line for line in train_path.read_text(encoding="utf-8").splitlines() if line]
    assert lines
    for line, record in zip(lines, train, strict=True):
        assert json.loads(line) == record
