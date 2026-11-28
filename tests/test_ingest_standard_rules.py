"""Invariants for ``scripts/ingest_standard_rules.py`` (standard rule-file ingestion).

Every test builds a tiny ``data/external/standard-rules``-style tree in
``tmp_path``; no test reads the real ``data/external`` or the network.  The
PromQL checker is exercised through its own fallback parser, so the assertions
hold whether or not ``promtool`` is installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alert_tuner.io import read_jsonl, write_jsonl
from alert_tuner.promql import check_promql
from alert_tuner.scenarios import CLASSES, ENVIRONMENTS, EXPECTED_ACTIONS, REGIONS
from scripts.generate_inputs import REQUIRED_INPUT_KEYS as GENERATOR_INPUT_KEYS
from scripts.ingest_rules import REQUIRED_INPUT_KEYS
from scripts.ingest_standard_rules import main

# A plain rule file: both original labels are kept, no annotations on ArgoCD.
KUBE_PROMETHEUS = """
groups:
  - name: kubernetes-apps
    rules:
      - alert: KubePodCrashLooping
        expr: >-
          max_over_time(kube_pod_container_status_waiting_reason{reason="CrashLoopBackOff"}[5m])
          >= 1
        for: 15m
        labels:
          severity: warning
          namespace: shop
          pod: checkout-0
        annotations:
          summary: Pod {{ $labels.namespace }}/{{ $labels.pod }} is crash looping.
          description: Pod {{ $labels.namespace }}/{{ $labels.pod }} keeps restarting.
          runbook_url: https://runbooks.example/kubernetes/KubePodCrashLooping
      - record: job:http_requests:rate5m
        expr: sum by (job) (rate(http_requests_total[5m]))
      - alert: Watchdog
        expr: vector(1)
        labels:
          severity: none
        annotations:
          summary: Always firing by design.
      - alert: KubeBrokenExpr
        expr: up == (
        labels:
          severity: critical
"""

# A multi-document file: a PrometheusRule CRD and a plain rule file.  A document
# that is not a mapping is skipped with a warning, the others are still read.
VICTORIAMETRICS = """\
apiVersion: operator.victoriametrics.com/v1beta1
kind: VMRule
metadata:
  name: vm-alerts
spec:
  groups:
    - name: vmagent
      rules:
        - alert: VMAgentDown
          expr: up{job="vmagent"} == 0
          for: 5m
          labels:
            severity: critical
            team: observability
          annotations:
            summary: vmagent is down
            description: Job {{ $labels.job }} on {{ $labels.instance }} is down.
---
groups:
  - name: Disk
    rules:
      - alert: DiskFull
        expr: node_filesystem_avail_bytes / node_filesystem_size_bytes < 0.1
        labels:
          severity: warning
          team: storage
          environment: prod
        annotations:
          summary: Disk {{ $labels.mountpoint }} is almost full
      # Same alert name as the rule above with a different expr: kept as-is.
      - alert: DiskFull
        expr: node_filesystem_avail_bytes < 1024 * 1024
        for: 1h
        labels:
          severity: info
        annotations:
          summary: Less than 1MiB left
---
- this
- is not a rule document
"""

THANOS = """
groups:
  - name: thanos-sidecar
    rules:
      - alert: ThanosSidecarBucketOperationsFailed
        expr: rate(thanos_objstore_bucket_operation_failures_total[5m]) > 0
        for: 10m
        labels:
          severity: warning
        annotations:
          summary: Sidecar bucket operations are failing
"""

ROOK_LOCAL = """
spec:
  groups:
    - name: rook-ceph-local
      rules:
        - alert: CephMonDown
          expr: up{job="rook-ceph-mgr"} == 0
          for: 5m
          labels:
            severity: critical
          annotations:
            summary: Ceph monitor is down
"""

# Same expression as ROOK_LOCAL (whitespace differs) under another alert name, so
# the dedup key (alert, normalised expr) matches: this one is the duplicate, the
# first file read wins.  The same alert name with a different expr is kept.
ROOK_EXTERNAL = """
groups:
  - name: rook-ceph-external
    rules:
      - alert: CephMonDownExternal
        expr: "up{job=\\"rook-ceph-mgr\\"}   == 0"
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: Duplicate of the local rule
"""


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    base = tmp_path / "standard-rules"
    files = {
        "kube-prometheus/apps.yaml": KUBE_PROMETHEUS,
        "victoriametrics/vmrules.yml": VICTORIAMETRICS,
        "thanos/sidecar.yaml": THANOS,
        "rook/local-rules.yaml": ROOK_LOCAL,
        "rook/external-rules.yaml": ROOK_EXTERNAL,
    }
    for name, text in files.items():
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return base


def _record_input(alert: str, expr: str) -> dict:
    return {
        "id": f"noisy-{alert.lower()}",
        "input": {
            "alert_rule": {
                "alert": alert,
                "expr": expr,
                "for": "5m",
                "labels": {"severity": "warning", "team": "other"},
                "annotations": {"summary": alert},
            },
            "stats_30d": {"window_days": 30},
            "ack_notes": ["Fictional ack note."],
        },
        "metadata": {"expected_classification": "noisy"},
    }


def _avoid_file(tmp_path: Path) -> Path:
    """An avoid file matching one rule by normalised expr and another by name."""
    path = tmp_path / "avoid.jsonl"
    write_jsonl(
        path,
        [
            # Same expression as VMAgentDown, different whitespace.
            _record_input("SomethingElse", 'up{job="vmagent"}    ==    0'),
            # Same alert name as DiskFull, different expression.
            _record_input("DiskFull", "node_filesystem_avail_bytes < 1"),
        ],
    )
    return path


def _run(
    root: Path, tmp_path: Path, *extra: str, train_out: Path | None = None
) -> list[str]:
    return [
        "--root",
        str(root),
        "--train-out",
        str(train_out or (tmp_path / "train.jsonl")),
        "--holdout-out",
        str(tmp_path / "holdout.jsonl"),
        *extra,
    ]


def _ingest(
    root: Path,
    tmp_path: Path,
    *extra: str,
    train_out: Path | None = None,
    capsys: pytest.CaptureFixture[str] | None = None,
) -> tuple[str, str, list[dict], list[dict], Path, Path]:
    """Run the CLI; return (stdout, stderr, train records, holdout records, paths)."""
    assert main(_run(root, tmp_path, *extra, train_out=train_out)) == 0
    captured = capsys.readouterr() if capsys is not None else None
    out = captured.out if captured is not None else ""
    err = captured.err if captured is not None else ""
    train_path = train_out or (tmp_path / "train.jsonl")
    holdout_path = tmp_path / "holdout.jsonl"
    train = read_jsonl(train_path) if train_path.is_file() else []
    holdout = read_jsonl(holdout_path) if holdout_path.is_file() else []
    return out, err, train, holdout, train_path, holdout_path


def _by_rule(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record["id"].split("-", 1)[1], []).append(record)
    return grouped


def _rules_from_train(records: list[dict]) -> dict[str, dict]:
    """Map rule_id -> rule (one record per rule is enough; labels never vary)."""
    return {
        record["id"].split("-", 1)[1]: record["input"]["alert_rule"] for record in records
    }


def _alert_names(records: list[dict]) -> set[str]:
    return {record["input"]["alert_rule"]["alert"] for record in records}


def _rule(records: list[dict], rule_id: str) -> dict:
    return _by_rule(records)[rule_id][0]["input"]["alert_rule"]


def _rule_for_alert(records: list[dict], alert: str) -> dict:
    matches = [rule for rule in _rules_from_train(records).values() if rule["alert"] == alert]
    assert len(matches) == 1, f"expected one rule for {alert!r}, got {len(matches)}"
    return matches[0]


def _skip_line(output: str, reason: str) -> int:
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"skipped {reason}"):
            return int(stripped.rsplit(":", 1)[1])
    return 0


def _source_line(output: str, source: str) -> str:
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"{source} "):
            return stripped
    raise AssertionError(f"no summary line for source {source!r} in:\n{output}")


def test_kept_rules_across_both_formats(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path, "--holdout-sources", "thanos")

    kept = _by_rule(train)
    assert set(kept) == {
        "kube-prometheus-kubernetes-apps-kubepodcrashlooping",
        "victoriametrics-vmagent-vmagentdown",
        "victoriametrics-disk-diskfull",
        "victoriametrics-disk-diskfull-2",
        # Same expr as CephMonDown but a different alert name: kept.
        "rook-rook-ceph-external-cephmondownexternal",
        "rook-rook-ceph-local-cephmondown",
    }
    for rule_id, records in kept.items():
        assert len(records) == len(CLASSES), rule_id
        assert {record["metadata"]["expected_classification"] for record in records} == set(CLASSES)


def test_duplicate_is_dropped_and_renamed_rule_kept(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path)

    # The rook pair shares (alert, expr) only after whitespace normalisation.
    kept = set(_by_rule(train))
    assert "rook-rook-ceph-local-cephmondown" in kept
    assert "rook-rook-ceph-external-cephmondown" not in kept
    # Same alert name, different expr -> id collision resolved with a suffix.
    assert "victoriametrics-disk-diskfull" in kept
    assert "victoriametrics-disk-diskfull-2" in kept


def test_real_labels_are_preserved(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path)

    disk = _rule(train, "victoriametrics-disk-diskfull")
    crash = _rule_for_alert(train, "KubePodCrashLooping")["labels"]
    assert crash["severity"] == "warning"
    assert crash["namespace"] == "shop"
    assert crash["pod"] == "checkout-0"
    # `team` is the source only because the rule brings no team label.
    assert crash["team"] == "kube-prometheus"
    agent = _rule_for_alert(train, "VMAgentDown")["labels"]
    assert agent["team"] == "observability"  # the rule's own label wins
    assert disk["labels"] == {
        "severity": "warning",
        "team": "storage",
        "environment": "prod",
        "service": "disk",
        "cluster": disk["labels"]["cluster"],
    }


def test_real_annotations_are_preserved(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path)

    crash = _rule_for_alert(train, "KubePodCrashLooping")["annotations"]
    assert crash["summary"] == "Pod {{ $labels.namespace }}/{{ $labels.pod }} is crash looping."
    assert crash["runbook_url"] == "https://runbooks.example/kubernetes/KubePodCrashLooping"
    assert _rule_for_alert(train, "VMAgentDown")["annotations"]["description"] == (
        "Job {{ $labels.job }} on {{ $labels.instance }} is down."
    )


def test_missing_annotations_fall_back_to_summary(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path)

    rule = _rule(train, "victoriametrics-disk-diskfull")
    assert rule["annotations"] == {"summary": "Disk {{ $labels.mountpoint }} is almost full"}


def test_extra_labels_added_only_when_absent(root: Path, tmp_path: Path) -> None:
    _, _, train, holdout, _, _ = _ingest(root, tmp_path)

    thanos_rule = _rule(holdout, "thanos-thanos-sidecar-thanossidecarbucketoperationsfailed")[
        "labels"
    ]
    ceph = _rule_for_alert(train, "CephMonDown")["labels"]
    for labels, source, service in (
        (thanos_rule, "thanos", "thanos-sidecar"),
        (ceph, "rook", "rook-ceph-local"),
    ):
        assert labels["team"] == source
        assert labels["service"] == service
        assert labels["environment"] in ENVIRONMENTS
        assert labels["cluster"] in REGIONS
        assert set(labels) == {"severity", "team", "service", "environment", "cluster"}
    # The rule's own environment is not overwritten.
    assert _rule(train, "victoriametrics-disk-diskfull")["labels"]["environment"] == "prod"


def test_skip_reasons_are_counted(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    avoid = _avoid_file(tmp_path)
    out, _, _, _, _, _ = _ingest(root, tmp_path, "--avoid", str(avoid), capsys=capsys)

    assert _skip_line(out, "promql") == 1  # KubeBrokenExpr
    assert _skip_line(out, "severity") == 1  # Watchdog (severity: none)
    assert _skip_line(out, "overlap") == 3  # VMAgentDown by expr, both DiskFull by name
    assert _skip_line(out, "duplicate") == 0  # rook's two files only share the expr
    assert _skip_line(out, "duration") == 0
    assert _skip_line(out, "malformed") == 0
    # The recording rule is counted separately, not as a failure.
    assert "recording  :    1" in out
    # Per source and reason: two DiskFull rules dropped by name, VMAgentDown by expr.
    assert _source_line(out, "victoriametrics") == (
        "victoriametrics      kept=   0 (overlap=3)"
    )
    # Per source: kube-prometheus loses its recording rule, Watchdog and broken expr.
    assert _source_line(out, "kube-prometheus") == (
        "kube-prometheus      kept=   1 (promql=1, severity=1)"
    )
    assert _source_line(out, "rook") == "rook                 kept=   2"


def test_unparsable_file_is_skipped_not_fatal(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unparsable = root / "thanos" / "broken.yaml"
    unparsable.write_text("groups:\n  - name: [\n", encoding="utf-8")

    out, err, train, holdout, _, _ = _ingest(
        root, tmp_path, "--holdout-sources", "thanos", capsys=capsys
    )

    assert "cannot parse" in err
    assert "unparsable files: 1" in out
    # The other sources and the valid thanos document are unaffected.
    assert "VMAgentDown" in _alert_names(train)
    assert "ThanosSidecarBucketOperationsFailed" in _alert_names(holdout)


def test_multi_document_prometheusrule_crd(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path)

    names = _alert_names(train)
    assert "VMAgentDown" in names  # from the VMRule CRD (spec.groups)
    assert "DiskFull" in names  # from the second document (plain groups)
    assert names - {"VMAgentDown", "DiskFull"} == {
        "KubePodCrashLooping",
        "CephMonDown",
        "CephMonDownExternal",
    }


def test_four_records_per_rule_with_ids_and_classes(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path)

    by_rule = _by_rule(train)
    assert by_rule
    for rule_id, records in by_rule.items():
        assert len(records) == len(CLASSES), rule_id
        for record in records:
            metadata = record["metadata"]
            classification = metadata["expected_classification"]
            assert record["id"] == f"{classification}-{rule_id}"
            assert metadata["scenario_id"] == record["id"]
            assert metadata["expected_action"] == EXPECTED_ACTIONS[classification]
            assert metadata["source"].startswith("std-rules:")
            assert metadata["license"] == "Apache-2.0"
            assert metadata["rule_name"]
            assert set(record["input"]) == REQUIRED_INPUT_KEYS == GENERATOR_INPUT_KEYS


def test_metadata_names_the_source_group_and_category(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path)

    # The hold-out source also contributes records; index them separately.
    _, _, _, holdout, _, _ = _ingest(root, tmp_path)
    by_alert = {record["input"]["alert_rule"]["alert"]: record["metadata"] for record in train}
    by_alert.update(
        {record["input"]["alert_rule"]["alert"]: record["metadata"] for record in holdout}
    )
    assert by_alert["VMAgentDown"]["source"] == "std-rules:victoriametrics"
    assert by_alert["VMAgentDown"]["group"] == "vmagent"
    assert by_alert["VMAgentDown"]["category"] == "vmagent"
    assert by_alert["CephMonDown"]["source"] == "std-rules:rook"
    assert by_alert["CephMonDown"]["group"] == "rook-ceph-local"
    assert by_alert["CephMonDown"]["category"] == "rook-ceph-local"
    assert by_alert["CephMonDownExternal"]["group"] == "rook-ceph-external"
    assert by_alert["ThanosSidecarBucketOperationsFailed"]["source"] == "std-rules:thanos"


def test_holdout_split_uses_sources(root: Path, tmp_path: Path) -> None:
    _, _, train, holdout, _, holdout_path = _ingest(
        root, tmp_path, "--holdout-sources", "thanos"
    )

    assert holdout_path.is_file()
    assert {record["metadata"]["source"] for record in holdout} == {"std-rules:thanos"}
    assert "std-rules:thanos" not in {record["metadata"]["source"] for record in train}
    assert {record["id"] for record in train}.isdisjoint({r["id"] for r in holdout})


def test_holdout_sources_is_a_comma_list(root: Path, tmp_path: Path) -> None:
    _, _, train, holdout, _, _ = _ingest(root, tmp_path, "--holdout-sources", "Thanos,rook")

    assert {record["metadata"]["source"] for record in holdout} == {
        "std-rules:thanos",
        "std-rules:rook",
    }
    assert {record["metadata"]["source"] for record in train} == {
        "std-rules:kube-prometheus",
        "std-rules:victoriametrics",
    }


def test_no_holdout_source_writes_no_holdout_file(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    out, _, train, holdout, _, holdout_path = _ingest(
        root, fresh, "--holdout-sources", "nonexistent", capsys=capsys
    )

    assert not holdout_path.is_file()
    assert not holdout
    assert train
    assert "--holdout-out not written" in out


def test_avoid_matches_normalised_expr_and_alert_name(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    avoid = _avoid_file(tmp_path)
    out, _, train, _, _, _ = _ingest(root, tmp_path, "--avoid", str(avoid), capsys=capsys)

    alerts = _alert_names(train)
    assert "VMAgentDown" not in alerts  # matched on expr despite different whitespace
    assert "DiskFull" not in alerts  # matched on alert name despite a different expr
    assert "KubePodCrashLooping" in alerts
    assert "CephMonDown" in alerts
    assert _skip_line(out, "overlap") == 3  # VMAgentDown by expr, both DiskFull by name


def test_avoid_is_repeatable(root: Path, tmp_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    write_jsonl(first, [_record_input("NothingReal", "absent_metric == 1")])
    write_jsonl(
        second,
        [_record_input("CephMonDown", 'up{job="unrelated"} == 0')],
    )

    _, _, train, _, _, _ = _ingest(root, tmp_path, "--avoid", str(first), "--avoid", str(second))

    alerts = _alert_names(train)
    assert "CephMonDown" not in alerts
    assert "KubePodCrashLooping" in alerts


def test_missing_avoid_file_warns_and_continues(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fresh = tmp_path / "fresh"
    fresh.mkdir()

    assert main(_run(root, fresh, "--avoid", str(tmp_path / "absent.jsonl"))) == 0
    assert "not found" in capsys.readouterr().err
    assert read_jsonl(fresh / "train.jsonl")


def test_determinism_for_a_seed(root: Path, tmp_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    third = tmp_path / "third.jsonl"
    _ingest(root, tmp_path, "--seed", "7", train_out=first)
    _ingest(root, tmp_path, "--seed", "7", train_out=second)
    _ingest(root, tmp_path, "--seed", "8", train_out=third)

    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() != third.read_bytes()


def test_choose_classes(root: Path, tmp_path: Path) -> None:
    _, _, train, _, _, _ = _ingest(root, tmp_path, "--classes", "noisy,healthy")

    assert {record["metadata"]["expected_classification"] for record in train} == {
        "noisy",
        "healthy",
    }


def test_dry_run_writes_nothing(root: Path, tmp_path: Path) -> None:
    empty = tmp_path / "out"
    empty.mkdir()

    assert main(_run(root, empty, "--dry-run")) == 0
    assert main(_run(root, empty, "--dry-run", "--avoid", str(_avoid_file(empty)))) == 0

    # Only the avoid fixture the test itself wrote; no train/holdout output.
    assert [path.name for path in empty.iterdir()] == ["avoid.jsonl"]


def test_dry_run_prints_summary(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_run(root, tmp_path, "--dry-run")) == 0

    out = capsys.readouterr().out
    assert "rules kept :" in out
    assert "classes=flapping,noisy,dead,healthy" in out
    assert "train records" in out
    assert "holdout records" in out
    assert "Dry run: no files written." in out


def test_output_records_are_valid_and_promql_clean(root: Path, tmp_path: Path) -> None:
    _, _, train, holdout, train_path, _ = _ingest(root, tmp_path)

    records = train + holdout
    assert records
    for record in records:
        assert set(record["input"]) == REQUIRED_INPUT_KEYS
        rule = record["input"]["alert_rule"]
        assert set(rule) == {"alert", "expr", "for", "labels", "annotations"}
        assert str(rule["expr"]) == rule["expr"]
        assert check_promql(rule["expr"]) == []
        assert all(isinstance(key, str) and isinstance(value, str)
                   for key, value in rule["labels"].items())
        assert all(isinstance(key, str) and isinstance(value, str)
                   for key, value in rule["annotations"].items())

    lines = [line for line in train_path.read_text(encoding="utf-8").splitlines() if line]
    for line, record in zip(lines, train, strict=True):
        assert json.loads(line) == record


def test_missing_root_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = _run(tmp_path / "absent", tmp_path)

    assert main(argv) == 2
    assert "not found" in capsys.readouterr().err
    assert not (tmp_path / "train.jsonl").exists()


def test_empty_root_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    assert main(_run(empty, tmp_path)) == 2
    assert "no <source>" in capsys.readouterr().err


def test_bad_classes_exits_2(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_run(root, tmp_path, "--classes", "noisy,unstable")) == 2
    assert "--classes" in capsys.readouterr().err
