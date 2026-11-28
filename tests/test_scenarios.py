"""Invariants for the synthetic scenario generator."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from alert_tuner.promql import check_promql
from alert_tuner.scenarios import CLASSES, build_splits

REFERENCE = datetime(2026, 11, 20, tzinfo=UTC)


def _fingerprints(records: list[dict]) -> set[str]:
    return {json.dumps(record["input"], sort_keys=True) for record in records}


def test_counts_and_class_balance() -> None:
    train, eval_ = build_splits(20, 10, seed=7, reference_date=REFERENCE)

    assert len(train) == 20
    assert len(eval_) == 10
    assert sorted(record["metadata"]["expected_classification"] for record in train) == sorted(
        ["flapping"] * 5 + ["noisy"] * 5 + ["dead"] * 5 + ["healthy"] * 5
    )
    assert {record["metadata"]["expected_classification"] for record in eval_} == set(CLASSES)


def test_splits_are_disjoint() -> None:
    train, eval_ = build_splits(40, 20, seed=11, reference_date=REFERENCE)

    train_ids = {record["id"] for record in train}
    eval_ids = {record["id"] for record in eval_}
    assert train_ids.isdisjoint(eval_ids)
    assert _fingerprints(train).isdisjoint(_fingerprints(eval_))


def test_generation_is_deterministic() -> None:
    first = build_splits(12, 8, seed=3, reference_date=REFERENCE)
    second = build_splits(12, 8, seed=3, reference_date=REFERENCE)

    assert first == second


def test_ground_truth_is_separate_from_prompt_input() -> None:
    train, eval_ = build_splits(8, 8, seed=5, reference_date=REFERENCE)

    for record in [*train, *eval_]:
        assert set(record["input"]) == {"alert_rule", "stats_30d", "ack_notes"}
        serialized = json.dumps(record["input"])
        assert "expected_classification" not in serialized
        assert "expected_action" not in serialized
        assert record["metadata"]["expected_classification"] in CLASSES
        assert record["metadata"]["expected_action"] in {"tune_rule", "noop"}


def test_all_generated_rules_have_plausible_promql() -> None:
    train, eval_ = build_splits(48, 24, seed=9, reference_date=REFERENCE)

    for record in [*train, *eval_]:
        rule = record["input"]["alert_rule"]
        assert check_promql(rule["expr"]) == [], record["id"]
        assert rule["for"]
        assert rule["labels"]["severity"] in {"critical", "warning", "info"}


def test_stats_are_coherent() -> None:
    train, eval_ = build_splits(40, 20, seed=13, reference_date=REFERENCE)

    for record in [*train, *eval_]:
        stats = record["input"]["stats_30d"]
        assert 0 <= stats["paged_incidents"] <= stats["fires"]
        assert 0 <= stats["true_positive_incidents"] <= stats["paged_incidents"]
        assert 0.0 <= stats["false_positive_rate"] <= 1.0
        assert stats["window_days"] == 30
        if record["metadata"]["expected_classification"] == "dead":
            assert stats["fires"] == 0


def test_capacity_error_is_clear() -> None:
    with pytest.raises(ValueError, match="Not enough unique"):
        build_splits(5000, 100, seed=1, reference_date=REFERENCE)


def test_negative_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        build_splits(-1, 10, seed=1, reference_date=REFERENCE)
