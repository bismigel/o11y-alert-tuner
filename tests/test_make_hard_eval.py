"""Tests for ``scripts/make_hard_eval.py`` on tiny offline rule fixtures.

Every test writes its own rule files to ``tmp_path``; no test reads ``data/``
and nothing touches the network.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from alert_tuner.io import read_jsonl, write_jsonl
from alert_tuner.live import STATS_KEYS
from alert_tuner.scenarios import CLASSES, EXPECTED_ACTIONS
from scripts.make_hard_eval import GENERIC_ACK_NOTES, REGIMES, main

REFERENCE_DATE = "2026-11-20"
REGIMES_ORDER = tuple(REGIMES)

EXPRS = (
    'sum(rate(http_requests_total{job="checkout"}[5m])) > 5',
    'sum(rate(http_request_duration_seconds_count{job="search"}[5m])) > 2',
    'max(kafka_consumergroup_lag{topic="orders"}) > 1000',
    'increase(kube_pod_container_status_restarts_total{namespace="api"}[30m]) > 3',
    'node_filesystem_avail_bytes{mountpoint="/"} < 1e9',
    "pg_stat_activity_count > 80",
)


def _rule(index: int, *, alert: str | None = None, expr: str | None = None) -> dict:
    """One rule-only input record (the live/hold-out shape)."""
    alert_name = alert or f"FixtureAlert{index}"
    expression = expr or EXPRS[index % len(EXPRS)]
    return {
        "id": f"rule-{index}",
        "input": {
            "alert_rule": {
                "alert": alert_name,
                "expr": expression,
                "for": "5m",
                "labels": {"severity": "warning", "team": "fixture-team"},
                "annotations": {"summary": "fixture", "description": "fixture rule"},
            }
        },
        "metadata": {"scenario_id": f"rule-{index}", "source": "fixture"},
    }


def _rules_file(tmp_path: Path, records: list[dict], name: str = "rules.jsonl") -> Path:
    path = tmp_path / name
    write_jsonl(path, records)
    return path


@pytest.fixture()
def fixture_paths(tmp_path: Path) -> list[Path]:
    first = _rules_file(tmp_path, [_rule(index) for index in range(4)], "first.jsonl")
    second = _rules_file(tmp_path, [_rule(index) for index in range(4, 6)], "second.jsonl")
    return [first, second]


def _run(
    tmp_path: Path,
    rule_files: list[Path],
    *,
    out_name: str = "hard.jsonl",
    per_regime: int = 2,
    seed: int = 99,
) -> tuple[int, Path]:
    out = tmp_path / out_name
    argv: list[str] = []
    for path in rule_files:
        argv.extend(["--rules", str(path)])
    argv.extend(
        [
            "--out",
            str(out),
            "--per-regime",
            str(per_regime),
            "--seed",
            str(seed),
            "--reference-date",
            REFERENCE_DATE,
        ]
    )
    return main(argv), out


def _by_regime(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {regime: [] for regime in REGIMES_ORDER}
    for record in records:
        grouped[record["metadata"]["regime"]].append(record)
    return grouped


def test_same_seed_is_deterministic_and_different_seed_differs(
    tmp_path: Path, fixture_paths: list[Path]
) -> None:
    first_exit, first_path = _run(tmp_path, fixture_paths, out_name="first.jsonl")
    second_exit, second_path = _run(tmp_path, fixture_paths, out_name="second.jsonl")
    other_exit, other_path = _run(tmp_path, fixture_paths, out_name="other.jsonl", seed=100)

    assert (first_exit, second_exit, other_exit) == (0, 0, 0)
    assert first_path.read_text() == second_path.read_text()
    assert first_path.read_text() != other_path.read_text()


def test_counts_per_regime_and_class(tmp_path: Path, fixture_paths: list[Path]) -> None:
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=3)

    assert exit_code == 0
    records = read_jsonl(out)
    assert len(records) == 3 * len(REGIMES_ORDER)

    grouped = _by_regime(records)
    for regime, selected in grouped.items():
        assert len(selected) == 3, regime
        classes = {record["metadata"]["expected_classification"] for record in selected}
        assert classes == {REGIMES[regime][0]}

    per_class = {cls: 0 for cls in CLASSES}
    for record in records:
        per_class[record["metadata"]["expected_classification"]] += 1
    assert per_class == {"healthy": 9, "flapping": 3, "noisy": 3, "dead": 3}


def test_output_record_shape(tmp_path: Path, fixture_paths: list[Path]) -> None:
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=2)

    assert exit_code == 0
    source_rules = {
        (rule["input"]["alert_rule"]["alert"], rule["input"]["alert_rule"]["expr"])
        for path in fixture_paths
        for rule in read_jsonl(path)
    }
    for record in read_jsonl(out):
        record_input = record["input"]
        metadata = record["metadata"]
        assert set(record_input) == {"alert_rule", "stats_30d", "ack_notes"}
        assert tuple(record_input["stats_30d"]) == STATS_KEYS
        alert_rule = record_input["alert_rule"]
        assert (alert_rule["alert"], alert_rule["expr"]) in source_rules
        assert metadata["scenario_id"] == record["id"]
        assert metadata["source"] == "hard-eval"
        assert metadata["regime"] in REGIMES
        classification = metadata["expected_classification"]
        assert classification in CLASSES
        assert metadata["expected_action"] == EXPECTED_ACTIONS[classification]
        assert metadata["difficulty"] in {"easy", "medium", "hard"}
        assert isinstance(record_input["ack_notes"], list)
        assert len(record_input["ack_notes"]) <= 1


def test_every_record_satisfies_the_shared_invariants(
    tmp_path: Path, fixture_paths: list[Path]
) -> None:
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=6)

    assert exit_code == 0
    reference = datetime.fromisoformat(REFERENCE_DATE)
    for record in read_jsonl(out):
        stats = record["input"]["stats_30d"]
        assert isinstance(stats["fires"], int) and stats["fires"] >= 0
        assert isinstance(stats["flaps"], int) and stats["flaps"] >= 0
        assert stats["flaps"] <= stats["fires"]
        assert (stats["last_fired"] is None) == (stats["fires"] == 0)
        if stats["last_fired"] is not None:
            assert stats["last_fired"].endswith("Z")
            fired = datetime.strptime(stats["last_fired"], "%Y-%m-%dT%H:%M:%SZ")
            assert fired < reference
            assert (reference - fired).days < stats["window_days"]
        assert 1.5 <= stats["window_days"] <= 30
        assert stats["resolved"] in (stats["fires"], max(0, stats["fires"] - 1))
        assert 0 <= stats["silences"] <= 2
        paging = (
            stats["paged_incidents"],
            stats["true_positive_incidents"],
            stats["false_positive_rate"],
        )
        assert paging in {(None, None, None)} or all(
            isinstance(value, (int, float)) for value in paging
        )
        if paging[0] is not None:
            assert paging[1] <= paging[0] <= stats["fires"]
        for note in record["input"]["ack_notes"]:
            assert note in GENERIC_ACK_NOTES


def test_regime_constraints_per_record(tmp_path: Path, fixture_paths: list[Path]) -> None:
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=10)

    assert exit_code == 0
    grouped = _by_regime(read_jsonl(out))
    for regime, records in grouped.items():
        window_range, rate_range = REGIMES[regime][1], REGIMES[regime][2]
        for record in records:
            stats = record["input"]["stats_30d"]
            window = stats["window_days"]
            rate = record["metadata"]["rate_per_day"]
            assert window_range[0] <= window <= window_range[1], (regime, window)
            assert rate_range[0] <= rate <= rate_range[1], (regime, rate)
            assert record["metadata"]["expected_classification"] == REGIMES[regime][0]

        if regime == "healthy_long":
            for record in records:
                stats = record["input"]["stats_30d"]
                assert stats["fires"] >= 1
                assert stats["flaps"] in (0, 1)
                assert 30.0 <= stats["mean_fire_duration_minutes"] <= 480.0
                assert 1 <= stats["distinct_series"] <= 300
        elif regime == "healthy_quiet":
            for record in records:
                stats = record["input"]["stats_30d"]
                assert 0 <= stats["fires"] <= 2
                assert stats["flaps"] == 0
                assert 1 <= stats["distinct_series"] <= 60
                if stats["fires"] == 0:
                    assert stats["mean_fire_duration_minutes"] == 0.0
                else:
                    assert 5.0 <= stats["mean_fire_duration_minutes"] <= 60.0
        elif regime == "healthy_busy_ok":
            for record in records:
                stats = record["input"]["stats_30d"]
                assert stats["flaps"] in (0, 1)
                assert 8.0 <= stats["mean_fire_duration_minutes"] <= 45.0
                assert 20 <= stats["distinct_series"] <= 300
        elif regime == "flapping_clear":
            for record in records:
                stats = record["input"]["stats_30d"]
                assert stats["fires"] >= 1
                assert stats["flaps"] >= 3
                assert stats["flaps"] <= stats["fires"]
                assert 0.5 <= stats["mean_fire_duration_minutes"] <= 6.0
                assert 1 <= stats["distinct_series"] <= 30
                ratio = stats["flaps"] / stats["fires"]
                assert 0.35 - 0.05 <= ratio <= 0.8 + 0.05
        elif regime == "noisy_clear":
            for record in records:
                stats = record["input"]["stats_30d"]
                assert stats["flaps"] <= max(1, round(stats["fires"] * 0.06) + 1)
                assert stats["flaps"] <= stats["fires"]
                assert 3.0 <= stats["mean_fire_duration_minutes"] <= 30.0
                assert 5 <= stats["distinct_series"] <= 80
        elif regime == "dead_clear":
            for record in records:
                stats = record["input"]["stats_30d"]
                assert stats["fires"] == 0
                assert stats["resolved"] == 0
                assert stats["flaps"] == 0
                assert stats["mean_fire_duration_minutes"] == 0.0
                assert stats["last_fired"] is None
                assert 0 <= stats["distinct_series"] <= 1


def test_dead_regime_always_has_zero_fires(tmp_path: Path, fixture_paths: list[Path]) -> None:
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=20)

    assert exit_code == 0
    dead = _by_regime(read_jsonl(out))["dead_clear"]
    assert len(dead) == 20
    assert all(record["input"]["stats_30d"]["fires"] == 0 for record in dead)
    assert all(record["metadata"]["expected_classification"] == "dead" for record in dead)


def test_no_record_has_null_classification_or_action(
    tmp_path: Path, fixture_paths: list[Path]
) -> None:
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=4)

    assert exit_code == 0
    for record in read_jsonl(out):
        metadata = record["metadata"]
        assert metadata["expected_classification"] is not None
        assert metadata["expected_action"] is not None
        assert metadata["regime"] is not None


def test_rule_dedupe_on_alert_and_normalised_expr(tmp_path: Path) -> None:
    records = [
        _rule(0, alert="DupAlert", expr="up == 0"),
        # Same alert, whitespace-only differences: a duplicate.
        _rule(1, alert="DupAlert", expr="  up   ==   0  "),
        # Same alert, different expression: kept.
        _rule(2, alert="DupAlert", expr="up == 1"),
        # Same expression, different alert: kept.
        _rule(3, alert="OtherAlert", expr="up == 0"),
    ]
    path = _rules_file(tmp_path, records)

    exit_code, out = _run(tmp_path, [path], per_regime=3)

    assert exit_code == 0
    selected = read_jsonl(out)
    assert len(selected) == 3 * len(REGIMES_ORDER)

    def keys(rows: list[dict]) -> set[tuple[str, str]]:
        return {
            (
                row["input"]["alert_rule"]["alert"],
                " ".join(row["input"]["alert_rule"]["expr"].split()),
            )
            for row in rows
        }

    assert keys(selected) == {
        ("DupAlert", "up == 0"),
        ("DupAlert", "up == 1"),
        ("OtherAlert", "up == 0"),
    }
    # A rule appears at most once per regime, and rules are drawn round-robin.
    for rows in _by_regime(selected).values():
        rule_ids = [row["metadata"]["rule_id"] for row in rows]
        assert len(set(rule_ids)) == len(rule_ids)


def test_dry_run_writes_nothing(
    tmp_path: Path, fixture_paths: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "dry.jsonl"
    argv: list[str] = []
    for path in fixture_paths:
        argv.extend(["--rules", str(path)])
    argv.extend(["--out", str(out), "--per-regime", "2", "--seed", "99", "--dry-run"])

    exit_code = main(argv)

    assert exit_code == 0
    assert not out.exists()
    captured = capsys.readouterr()
    assert "Dry run" in captured.out
    for regime in REGIMES_ORDER:
        assert f"{regime} samples:" in captured.out
        assert captured.out.count(f'"{regime}"') >= 2


def test_dry_run_needs_no_out_path(
    tmp_path: Path, fixture_paths: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv: list[str] = []
    for path in fixture_paths:
        argv.extend(["--rules", str(path)])
    argv.extend(["--per-regime", "2", "--dry-run"])

    exit_code = main(argv)

    assert exit_code == 0
    assert "Dry run" in capsys.readouterr().out
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "first.jsonl",
        "second.jsonl",
    ]


def test_records_round_trip_through_json(tmp_path: Path, fixture_paths: list[Path]) -> None:
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=3)

    assert exit_code == 0
    records = read_jsonl(out)
    lines = out.read_text().splitlines()
    assert len(lines) == len(records)
    for record, line in zip(records, lines, strict=True):
        assert json.loads(line) == record
        assert record["input"] == json.loads(json.dumps(record["input"]))
        assert record["metadata"] == json.loads(json.dumps(record["metadata"]))
    # STATS_KEYS order is preserved on disk, so prompts stay byte-stable.
    for line in lines:
        assert list(json.loads(line)["input"]["stats_30d"]) == list(STATS_KEYS)


def test_validation_rejects_an_inconsistent_record(
    tmp_path: Path,
    fixture_paths: list[Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import make_hard_eval

    real_build_record = make_hard_eval.build_record

    def broken_build_record(rule, rule_id, regime, index, *, seed, reference):
        record = real_build_record(rule, rule_id, regime, index, seed=seed, reference=reference)
        record["input"]["stats_30d"]["flaps"] = record["input"]["stats_30d"]["fires"] + 1
        return record

    monkeypatch.setattr(make_hard_eval, "build_record", broken_build_record)
    out = tmp_path / "x.jsonl"

    exit_code = main(["--rules", str(fixture_paths[0]), "--out", str(out), "--per-regime", "1"])

    assert exit_code == 2
    assert "flaps" in capsys.readouterr().err
    assert not out.exists()


def test_empty_rule_pool_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _rules_file(tmp_path, [{"id": "no-rule", "input": {}, "metadata": {}}], "empty.jsonl")

    exit_code = main(["--rules", str(path), "--out", str(tmp_path / "x.jsonl")])

    assert exit_code == 2
    assert "no alert rules" in capsys.readouterr().err


def _share(records: list[dict], predicate) -> float:
    return sum(1 for record in records if predicate(record)) / len(records)


def test_shared_proportions_hold_with_a_realistic_rule_pool(tmp_path: Path) -> None:
    """With a pool of at least ``--per-regime`` rules, the 85%/80% mix holds."""
    pool = [_rule(index) for index in range(40)]
    path = _rules_file(tmp_path, pool, "pool.jsonl")

    exit_code, out = _run(tmp_path, [path], per_regime=40, out_name="pool-out.jsonl")

    assert exit_code == 0
    records = read_jsonl(out)
    assert len(records) == 40 * len(REGIMES_ORDER)
    assert (
        0.75
        <= _share(records, lambda r: r["input"]["stats_30d"]["paged_incidents"] is None)
        <= 0.88
    )
    assert 0.75 <= _share(records, lambda r: not r["input"]["ack_notes"]) <= 0.93
    assert 0.75 <= _share(records, lambda r: r["input"]["stats_30d"]["silences"] == 0) <= 0.93
    fired = [r for r in records if r["input"]["stats_30d"]["fires"]]
    gap = _share(
        fired, lambda r: r["input"]["stats_30d"]["resolved"] == r["input"]["stats_30d"]["fires"] - 1
    )
    assert 0.35 <= gap <= 0.65


def test_small_rule_pool_repeats_rules_across_regimes(
    tmp_path: Path, fixture_paths: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A rule may appear once per regime; a pool smaller than --per-regime repeats.

    Pins the documented behaviour: the per-record RNG is keyed on
    ``seed|regime|rule_id``, so a repeated rule id reuses its stream and the
    85%/80% mix is only guaranteed when the pool has ``--per-regime`` rules.
    """
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=40)

    assert exit_code == 0
    assert "--per-regime 40" in capsys.readouterr().err
    grouped = _by_regime(read_jsonl(out))
    for regime, regime_records in grouped.items():
        assert len(regime_records) == 40, regime
        rule_ids = [record["metadata"]["rule_id"] for record in regime_records]
        assert len(set(rule_ids)) == 6
        # Round-robin: the same rule ids in the same order in every regime.
        if regime != REGIMES_ORDER[0]:
            assert rule_ids == [
                record["metadata"]["rule_id"] for record in grouped[REGIMES_ORDER[0]]
            ]


def test_silent_windows_never_carry_conflicting_labels(
    tmp_path: Path, fixture_paths: list[Path]
) -> None:
    """Dead = zero fires over 0 series for 14+ days; a quiet healthy alert matches >= 1."""
    exit_code, out = _run(tmp_path, fixture_paths, per_regime=60)

    assert exit_code == 0
    by_regime = _by_regime(read_jsonl(out))
    for record in by_regime["dead_clear"]:
        stats = record["input"]["stats_30d"]
        assert stats["window_days"] >= 14.0 and stats["distinct_series"] == 0
    for record in by_regime["healthy_quiet"]:
        assert record["input"]["stats_30d"]["distinct_series"] >= 1


def test_regime_counts_override_the_default_per_regime(
    tmp_path: Path, fixture_paths: list[Path]
) -> None:
    out = tmp_path / "counts.jsonl"
    argv = ["--out", str(out), "--per-regime", "3", "--regime-counts", "noisy_clear=7,dead_clear=0"]
    for path in fixture_paths:
        argv += ["--rules", str(path)]

    assert main(argv) == 0
    by_regime = _by_regime(read_jsonl(out))
    assert len(by_regime["noisy_clear"]) == 7
    assert by_regime["dead_clear"] == []
    assert len(by_regime["healthy_long"]) == 3


def test_regime_counts_reject_unknown_regimes(
    tmp_path: Path, fixture_paths: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--out", str(tmp_path / "x.jsonl"), "--regime-counts", "nope=3"]
    for path in fixture_paths:
        argv += ["--rules", str(path)]

    assert main(argv) == 2
    assert "bad entry" in capsys.readouterr().err
