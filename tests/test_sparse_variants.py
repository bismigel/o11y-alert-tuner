"""Tests for ``scripts/make_sparse_variants.py`` on tiny offline fixtures."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from alert_tuner.io import read_jsonl, write_jsonl
from alert_tuner.scenarios import CLASSES, EXPECTED_ACTIONS
from scripts.make_sparse_variants import main

REFERENCE_DATE = "2026-11-20"
VALID_EXPR = 'sum(rate(http_requests_total{job="checkout"}[5m])) > 5'


def _record(
    record_id: str,
    classification: str,
    *,
    group: str = "Node",
    fires: int = 100,
    flaps: int = 2,
    paged: int | None = 40,
    true_positives: int | None = 10,
    false_positive_rate: float | None = 0.75,
    silences: int = 3,
    ack_notes: list[str] | None = None,
    distinct_series: int = 12,
) -> dict:
    """One distill-shaped input record mimicking the real training data."""
    return {
        "id": record_id,
        "input": {
            "alert_rule": {
                "alert": "HighHTTP5xxRate",
                "expr": VALID_EXPR,
                "for": "5m",
                "labels": {"severity": "critical", "team": "edge-platform", "service": "checkout"},
                "annotations": {"summary": "synthetic", "description": "synthetic"},
            },
            "stats_30d": {
                "window_days": 30,
                "fires": fires,
                "resolved": max(0, fires - 1),
                "flaps": flaps,
                "paged_incidents": paged,
                "true_positive_incidents": true_positives,
                "false_positive_rate": false_positive_rate,
                "mean_fire_duration_minutes": 8.4,
                "silences": silences,
                "distinct_series": distinct_series,
                "last_fired": "2026-11-19T09:12:00Z",
            },
            "ack_notes": ["Acked without action: nightly batch job."]
            if ack_notes is None
            else ack_notes,
        },
        "metadata": {
            "scenario_id": record_id,
            "category": "http_5xx",
            "expected_classification": classification,
            "expected_action": EXPECTED_ACTIONS[classification],
            "difficulty": "medium",
            "source": "synthetic",
            "group": group,
        },
    }


def _shape(classification: str, index: int, *, group: str = "Node") -> dict:
    """Old statistics picked to exercise the floors when scaled down."""
    fires = {"flapping": 4, "noisy": 5, "healthy": 500, "dead": 0}[classification]
    flaps = {"flapping": 4, "noisy": 6, "healthy": 8, "dead": 0}[classification]
    return _record(
        f"{classification}-fixture-{index}",
        classification,
        group=group,
        fires=fires,
        flaps=flaps,
    )


@pytest.fixture()
def fixture_path(tmp_path: Path) -> Path:
    records = [_shape(classification, index) for classification in CLASSES for index in range(4)]
    path = tmp_path / "inputs.jsonl"
    write_jsonl(path, records)
    return path


def _run(
    tmp_path: Path,
    fixture_path: Path,
    *,
    out_name: str = "out.jsonl",
    seed: int = 7,
    per_class: int = 100,
    exclude_groups: list[str] | None = None,
) -> tuple[int, Path]:
    out = tmp_path / out_name
    argv = [
        "--input",
        str(fixture_path),
        "--out",
        str(out),
        "--per-class",
        str(per_class),
        "--seed",
        str(seed),
        "--reference-date",
        REFERENCE_DATE,
    ]
    for group in exclude_groups or []:
        argv.extend(["--exclude-group", group])
    return main(argv), out


def _by_class(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {cls: [] for cls in CLASSES}
    for record in records:
        grouped[record["metadata"]["expected_classification"]].append(record)
    return grouped


def test_same_seed_is_deterministic_and_different_seed_differs(
    tmp_path: Path, fixture_path: Path
) -> None:
    first_exit, first_path = _run(tmp_path, fixture_path, out_name="first.jsonl")
    second_exit, second_path = _run(tmp_path, fixture_path, out_name="second.jsonl")
    other_exit, other_path = _run(tmp_path, fixture_path, out_name="other.jsonl", seed=8)

    assert (first_exit, second_exit, other_exit) == (0, 0, 0)
    assert first_path.read_text() == second_path.read_text()
    assert first_path.read_text() != other_path.read_text()


def test_labels_and_rules_are_preserved(tmp_path: Path, fixture_path: Path) -> None:
    exit_code, out = _run(tmp_path, fixture_path)

    assert exit_code == 0
    original = {record["id"]: record for record in read_jsonl(fixture_path)}
    for record in read_jsonl(out):
        source = original[record["metadata"]["scenario_id"]]
        assert record["id"] == f"{source['id']}-sparse"
        assert record["id"].endswith("-sparse")
        assert record["input"]["alert_rule"] == source["input"]["alert_rule"]
        assert (
            record["metadata"]["expected_classification"]
            == source["metadata"]["expected_classification"]
        )
        assert record["metadata"]["expected_action"] == source["metadata"]["expected_action"]
        assert record["metadata"]["sparse"] is True
        assert record["metadata"]["source"] == f"{source['metadata']['source']}+sparse"
        assert record["metadata"]["scenario_id"] == source["id"]


def test_class_floors_and_window_ranges(tmp_path: Path, fixture_path: Path) -> None:
    exit_code, out = _run(tmp_path, fixture_path)

    assert exit_code == 0
    grouped = _by_class(read_jsonl(out))
    for record in read_jsonl(out):
        stats = record["input"]["stats_30d"]
        assert stats["flaps"] <= stats["fires"]
        assert stats["fires"] >= 0
        assert 1.0 <= stats["window_days"] <= 14.0
        assert (stats["last_fired"] is None) == (stats["fires"] == 0)

    for record in grouped["flapping"]:
        stats = record["input"]["stats_30d"]
        assert stats["fires"] >= 8
        assert stats["flaps"] >= 3
    for record in grouped["noisy"]:
        stats = record["input"]["stats_30d"]
        assert stats["fires"] >= 12
        assert stats["flaps"] <= 1
    for record in grouped["healthy"]:
        stats = record["input"]["stats_30d"]
        assert 0 <= stats["fires"] <= 3
        assert stats["flaps"] == 0
        assert stats["distinct_series"] <= 300
        if stats["fires"] == 0:
            assert stats["mean_fire_duration_minutes"] == 0.0
    for record in grouped["dead"]:
        stats = record["input"]["stats_30d"]
        assert stats["fires"] == 0
        assert stats["flaps"] == 0
        assert stats["window_days"] >= 7.0


def test_sparse_null_and_ack_proportions_are_roughly_85_percent(tmp_path: Path) -> None:
    records = [
        _shape(classification, index)
        for classification in CLASSES
        for index in range(100)
    ]
    path = tmp_path / "big.jsonl"
    write_jsonl(path, records)

    exit_code, out = _run(tmp_path, path)
    assert exit_code == 0
    variants = read_jsonl(out)
    assert len(variants) == 400

    paged = [v["input"]["stats_30d"]["paged_incidents"] for v in variants]
    true_positives = [v["input"]["stats_30d"]["true_positive_incidents"] for v in variants]
    fpr = [v["input"]["stats_30d"]["false_positive_rate"] for v in variants]
    ack_empty = [not v["input"]["ack_notes"] for v in variants]
    silences_zero = [v["input"]["stats_30d"]["silences"] == 0 for v in variants]

    def share(values: list) -> float:
        return sum(1 for value in values if value) / len(values)

    for values in (paged, true_positives, fpr):
        assert 0.75 <= share([value is None for value in values]) <= 0.95
    assert 0.75 <= share(ack_empty) <= 0.95
    assert 0.75 <= share(silences_zero) <= 0.95

    for p, t in zip(paged, true_positives, strict=True):
        if p is not None and t is not None:
            assert t <= p


def test_exclude_group_removes_records(tmp_path: Path, fixture_path: Path) -> None:
    held_out = [_shape(classification, 10, group="Databases") for classification in CLASSES]
    mixed = tmp_path / "mixed.jsonl"
    write_jsonl(mixed, [*read_jsonl(fixture_path), *held_out])

    exit_code, out = _run(tmp_path, mixed, exclude_groups=["Databases"])
    assert exit_code == 0
    variants = read_jsonl(out)
    assert len(variants) == 16
    assert all(v["metadata"]["group"] != "Databases" for v in variants)


def test_record_with_all_null_paging_fields_round_trips_json(tmp_path: Path) -> None:
    sparse_input = [
        _record(
            f"{classification}-null-paging",
            classification,
            paged=None,
            true_positives=None,
            false_positive_rate=None,
            silences=0,
            ack_notes=[],
        )
        for classification in CLASSES
    ]
    path = tmp_path / "nulls.jsonl"
    write_jsonl(path, sparse_input)

    exit_code, out = _run(tmp_path, path, per_class=4)
    assert exit_code == 0

    variants = read_jsonl(out)
    assert len(variants) == 4
    for variant in variants:
        stats = variant["input"]["stats_30d"]
        assert {"paged_incidents", "true_positive_incidents", "false_positive_rate"} <= set(stats)
        assert all(
            stats[key] is None or isinstance(stats[key], (int, float))
            for key in ("paged_incidents", "true_positive_incidents", "false_positive_rate")
        )
    # A written line parses back to the same object.
    for record, line in zip(variants, out.read_text().splitlines(), strict=True):
        assert json.loads(line) == record


def test_dry_run_writes_nothing(tmp_path: Path, fixture_path: Path) -> None:
    out = tmp_path / "dry.jsonl"
    exit_code = main(
        [
            "--input",
            str(fixture_path),
            "--out",
            str(out),
            "--per-class",
            "16",
            "--seed",
            "7",
            "--reference-date",
            REFERENCE_DATE,
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert not out.exists()


def test_dry_run_needs_no_out_path(
    tmp_path: Path, fixture_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(
        ["--input", str(fixture_path), "--per-class", "4", "--dry-run"]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Dry run" in captured.out
    assert sorted(path.name for path in tmp_path.iterdir()) == ["inputs.jsonl"]


def test_shortage_is_reported_not_an_error(
    tmp_path: Path, fixture_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code, out = _run(tmp_path, fixture_path, per_class=10)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "warning:" in captured.err
    assert "flapping" in captured.err
    assert len(read_jsonl(out)) == 16


def test_validation_rejects_an_inconsistent_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _shape("flapping", 0)
    path = tmp_path / "invalid.jsonl"
    write_jsonl(path, [record])

    def broken_make_sparse(*args, **kwargs):
        source = args[0] if args else kwargs["record"]
        variant = json.loads(json.dumps(source))
        variant["input"]["stats_30d"]["flaps"] = (
            variant["input"]["stats_30d"]["fires"] + 1
        )
        variant["id"] = f"{source['id']}-sparse"
        variant["metadata"]["scenario_id"] = source["id"]
        return variant

    monkeypatch.setattr("scripts.make_sparse_variants._make_sparse", broken_make_sparse)
    exit_code = main(
        ["--input", str(path), "--out", str(tmp_path / "x.jsonl"), "--per-class", "4"]
    )

    assert exit_code == 2
    assert "flapping-fixture-0" in capsys.readouterr().err
    assert not (tmp_path / "x.jsonl").exists()


def test_selection_is_seeded_and_uses_each_record_once(tmp_path: Path) -> None:
    records = []
    for index in range(50):
        records.append(_shape("healthy", index))
    # Duplicate ids must not be counted twice.
    records.append(_shape("healthy", 0))
    path = tmp_path / "dupes.jsonl"
    write_jsonl(path, records)

    first_exit, first_path = _run(tmp_path, path, out_name="first.jsonl", per_class=10, seed=3)
    second_exit, second_path = _run(
        tmp_path, path, out_name="second.jsonl", per_class=10, seed=3
    )

    assert (first_exit, second_exit) == (0, 0)
    assert first_path.read_text() == second_path.read_text()
    selected = read_jsonl(first_path)
    assert len(selected) == 10
    assert len({record["id"] for record in selected}) == 10


def test_rng_is_per_record_not_global(tmp_path: Path) -> None:
    """Shuffling the input order must not change a record's variant."""
    records = [_shape(classification, index) for classification in CLASSES for index in range(4)]
    shuffled = list(records)
    random.Random("fixture").shuffle(shuffled)
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    write_jsonl(first_path, records)
    write_jsonl(second_path, shuffled)

    exit_code, out_one = _run(tmp_path, first_path, out_name="one.jsonl", per_class=16)
    assert exit_code == 0
    out_one_text = out_one.read_text()
    assert _run(tmp_path, second_path, out_name="two.jsonl", per_class=16)[0] == 0
    out_two_text = (tmp_path / "two.jsonl").read_text()

    def by_id(text: str) -> dict[str, dict]:
        return {record["id"]: record for record in (json.loads(line) for line in text.splitlines())}

    assert by_id(out_one_text) == by_id(out_two_text)
