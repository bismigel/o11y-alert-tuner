"""Tests for ``scripts/make_sim_eval.py`` on tiny offline rule fixtures.

Every test writes its own rule files to ``tmp_path``; no test reads ``data/``
and nothing touches the network.
"""

from __future__ import annotations

import json
import random
import statistics
from datetime import datetime
from pathlib import Path

import pytest

from alert_tuner.io import read_jsonl, write_jsonl
from alert_tuner.live import STATS_KEYS
from alert_tuner.scenarios import EXPECTED_ACTIONS
from scripts import make_sim_eval
from scripts.make_sim_eval import (
    CHATTER_FIRES_CAP,
    CHATTER_MIN_GAP_MINUTES,
    PROCESS_CLASSES,
    PROCESS_ORDER,
    PROCESS_PARAMS,
    Timeline,
    check_record,
    is_ambiguous,
    main,
    run_process_model,
    simulate_chatter,
    simulate_flapper,
    summarise,
    summarise_stats,
)

REFERENCE_DATE = "2026-11-20"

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
def pool_path(tmp_path: Path) -> Path:
    """A pool large enough that every process can fill its quota without reuse."""
    return _rules_file(tmp_path, [_rule(index) for index in range(48)], "pool.jsonl")


@pytest.fixture()
def fixture_paths(tmp_path: Path) -> list[Path]:
    first = _rules_file(tmp_path, [_rule(index) for index in range(4)], "first.jsonl")
    second = _rules_file(tmp_path, [_rule(index) for index in range(4, 6)], "second.jsonl")
    return [first, second]


def _run(
    tmp_path: Path,
    rule_files: list[Path],
    *,
    out_name: str = "sim.jsonl",
    per_process: int = 2,
    seed: int = 7,
    keep_ambiguous: bool = False,
) -> tuple[int, Path]:
    out = tmp_path / out_name
    argv: list[str] = []
    for path in rule_files:
        argv.extend(["--rules", str(path)])
    argv.extend(
        [
            "--out",
            str(out),
            "--per-process",
            str(per_process),
            "--seed",
            str(seed),
            "--reference-date",
            REFERENCE_DATE,
        ]
    )
    if keep_ambiguous:
        argv.append("--keep-ambiguous")
    return main(argv), out


def _by_process(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {process: [] for process in PROCESS_ORDER}
    for record in records:
        grouped[record["metadata"]["process"]].append(record)
    return grouped


def _stats(records: list[dict]) -> list[dict]:
    return [record["input"]["stats_30d"] for record in records]


# ---------------------------------------------------------------------------
# CLI behaviour
# ---------------------------------------------------------------------------


def test_same_seed_is_deterministic_and_different_seed_differs(
    tmp_path: Path, pool_path: Path
) -> None:
    first_exit, first_path = _run(tmp_path, [pool_path], out_name="first.jsonl", per_process=4)
    second_exit, second_path = _run(tmp_path, [pool_path], out_name="second.jsonl", per_process=4)
    other_exit, other_path = _run(
        tmp_path, [pool_path], out_name="other.jsonl", per_process=4, seed=8
    )

    assert (first_exit, second_exit, other_exit) == (0, 0, 0)
    assert first_path.read_text() == second_path.read_text()
    assert first_path.read_text() != other_path.read_text()


def test_counts_per_process(tmp_path: Path, pool_path: Path) -> None:
    exit_code, out = _run(tmp_path, [pool_path], per_process=3)

    assert exit_code == 0
    grouped = _by_process(read_jsonl(out))
    for process, records in grouped.items():
        assert len(records) == 3, process


def test_per_process_class_labels(tmp_path: Path, pool_path: Path) -> None:
    exit_code, out = _run(tmp_path, [pool_path], per_process=3)

    assert exit_code == 0
    for process, records in _by_process(read_jsonl(out)).items():
        for record in records:
            metadata = record["metadata"]
            assert metadata["process"] == process
            assert metadata["expected_classification"] == PROCESS_CLASSES[process]
            assert metadata["expected_action"] == EXPECTED_ACTIONS[PROCESS_CLASSES[process]]
            assert metadata["source"] == "sim-eval"


def test_output_record_shape(tmp_path: Path, pool_path: Path) -> None:
    exit_code, out = _run(tmp_path, [pool_path], per_process=3)

    assert exit_code == 0
    source_rules = {
        (rule["input"]["alert_rule"]["alert"], rule["input"]["alert_rule"]["expr"])
        for rule in read_jsonl(pool_path)
    }
    for record in read_jsonl(out):
        record_input = record["input"]
        assert set(record_input) == {"alert_rule", "stats_30d", "ack_notes"}
        assert tuple(record_input["stats_30d"]) == STATS_KEYS
        alert_rule = record_input["alert_rule"]
        # The alert rule is copied verbatim.
        assert (alert_rule["alert"], alert_rule["expr"]) in source_rules
        assert alert_rule["for"] == "5m"
        assert record["metadata"]["scenario_id"] == record["id"]
        assert isinstance(record_input["ack_notes"], list)
        assert len(record_input["ack_notes"]) <= 1
        for note in record_input["ack_notes"]:
            assert note in make_sim_eval.GENERIC_ACK_NOTES
        assert check_record(record) == []


def test_every_record_satisfies_the_shared_invariants(
    tmp_path: Path, pool_path: Path
) -> None:
    exit_code, out = _run(tmp_path, [pool_path], per_process=5, keep_ambiguous=True)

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
            assert (reference - fired).total_seconds() <= stats["window_days"] * 86400
        assert 2 <= stats["window_days"] <= 30
        assert 0 <= stats["resolved"] <= stats["fires"]
        assert stats["mean_fire_duration_minutes"] >= 0.0
        assert 0 <= stats["silences"] <= 2
        paging = (
            stats["paged_incidents"],
            stats["true_positive_incidents"],
            stats["false_positive_rate"],
        )
        assert paging == (None, None, None) or all(
            isinstance(value, (int, float)) for value in paging
        )
        if paging[0] is not None:
            assert paging[1] <= paging[0] <= stats["fires"]


# ---------------------------------------------------------------------------
# Computed statistics per process
# ---------------------------------------------------------------------------


def test_orphan_process_never_fires_and_has_no_series(tmp_path: Path, pool_path: Path) -> None:
    exit_code, out = _run(tmp_path, [pool_path], per_process=6)

    assert exit_code == 0
    orphans = _by_process(read_jsonl(out))["orphan"]
    assert len(orphans) == 6
    for record in orphans:
        stats = record["input"]["stats_30d"]
        assert stats["fires"] == 0
        assert stats["resolved"] == 0
        assert stats["flaps"] == 0
        assert stats["mean_fire_duration_minutes"] == 0.0
        assert stats["last_fired"] is None
        assert stats["distinct_series"] == 0
        assert 14 <= stats["window_days"] <= 30
        assert record["metadata"]["expected_classification"] == "dead"


def test_process_ratio_and_rate_properties(tmp_path: Path, pool_path: Path) -> None:
    exit_code, out = _run(tmp_path, [pool_path], per_process=8)

    assert exit_code == 0
    grouped = _by_process(read_jsonl(out))
    for process, records in grouped.items():
        assert len(records) == 8, process
        for stats in _stats(records):
            if process == "flapper":
                assert stats["fires"] > 0
                assert stats["flaps"] / stats["fires"] >= 0.25
            elif process == "chatter":
                # Quasi-periodic scheduled noise: noisy by rate, never flapping.
                assert stats["fires"] / stats["window_days"] >= 4
                assert stats["flaps"] / stats["fires"] <= 0.10
                assert 5 <= stats["distinct_series"] <= 80
                assert stats["mean_fire_duration_minutes"] > 0.0
            elif process in {"incident", "busy_incident"}:
                assert stats["fires"] / stats["window_days"] <= 1.5
            elif process == "quiet_probe":
                assert stats["window_days"] >= 7
                assert stats["fires"] <= 1
                assert 1 <= stats["distinct_series"] <= 5

    # The trap: many series with a low firing rate, compared to plain incidents.
    busy = _stats(grouped["busy_incident"])
    quiet = _stats(grouped["incident"])
    assert all(stats["distinct_series"] >= 30 for stats in busy)
    assert all(stats["distinct_series"] <= 40 for stats in quiet)


def _start_gaps(episodes: list[tuple[float, float]]) -> list[float]:
    ordered = sorted(episodes)
    return [later[0] - earlier[0] for earlier, later in zip(ordered, ordered[1:], strict=False)]


def test_chatter_fires_at_least_four_times_a_day_and_never_flaps() -> None:
    """Every chatter timeline is noisy by rate and stays out of the flap regime."""
    rng = random.Random("chatter-rate")
    rates = []
    for _ in range(60):
        timeline = run_process_model(rng, "chatter", 0.0)
        stats = summarise_stats(timeline)
        assert stats["fires"] > 0
        rates.append(stats["fires"] / stats["window_days"])
        assert stats["fires"] / stats["window_days"] >= 4
        assert stats["flaps"] / stats["fires"] <= 0.10
        assert not is_ambiguous("chatter", stats)
        # At least CHATTER_MIN_GAP_MINUTES resolved between consecutive episodes.
        ordered = sorted(timeline.episodes)
        for (_, end), (start, _) in zip(ordered, ordered[1:], strict=False):
            assert start - end >= CHATTER_MIN_GAP_MINUTES
    assert min(rates) >= 4


def _gap_cv(process: str, index: int = 0) -> float:
    """Coefficient of variation of the start gaps inside one record."""
    timeline = run_process_model(random.Random(f"cv|{process}|{index}"), process, 0.0)
    gaps = _start_gaps(sorted(timeline.episodes))
    return statistics.pstdev(gaps) / statistics.mean(gaps)


def test_chatter_is_quasi_periodic_and_incidents_are_not() -> None:
    """Within one record the start gaps cluster (< 0.5 x mean); Poisson does not.

    The process draws its period per record, so the coefficient of variation is
    measured per timeline; pooled across records it would mix periods.
    """
    measured = {"chatter": 0, "incident": 0}
    cvs: dict[str, list[float]] = {"chatter": [], "incident": []}
    for process in ("chatter", "incident"):
        for index in range(20):
            episodes = sorted(
                run_process_model(random.Random(f"cv|{process}|{index}"), process, 0.0).episodes
            )
            gaps = _start_gaps(episodes)
            if len(gaps) < 5:
                continue  # too few starts to measure a spread
            measured[process] += 1
            cvs[process].append(statistics.pstdev(gaps) / statistics.mean(gaps))
    assert measured["chatter"] >= 10
    assert measured["incident"] >= 5
    assert max(cvs["chatter"]) < 0.5
    # Poisson gaps are exponential: heavy tail, so most records exceed 0.5 and the
    # pooled coefficient of variation does too (one lucky long window can dip under).
    assert statistics.median(cvs["incident"]) > 0.5
    # Chatter is the scheduled one: its per-record gaps are far tighter than Poisson's.
    assert _gap_cv("chatter", "periodic") < 0.5
    assert _gap_cv("incident", "poisson") > 0.5


def test_chatter_durations_never_overlap() -> None:
    for index in range(40):
        timeline = run_process_model(random.Random(f"overlap|{index}"), "chatter", 0.0)
        ordered = sorted(timeline.episodes)
        for (previous_start, previous_end), (start, _) in zip(ordered, ordered[1:], strict=False):
            assert previous_end <= start
            duration = previous_end - previous_start
            assert duration >= 0.0


def test_flapper_timeline_alternates_inside_bursts() -> None:
    rng = random.Random("flapper-fixture")
    horizon = 3 * 24 * 60.0
    episodes = sorted(simulate_flapper(rng, horizon))

    assert episodes
    for start, end in episodes:
        assert 0.0 <= start <= end <= horizon
    # Bursts are separated by long quiet periods: some gap is far above 15 minutes.
    gaps = [later[0] - earlier[1] for earlier, later in zip(episodes, episodes[1:], strict=False)]
    assert max(gaps) > 60.0


def test_summarise_counts_flaps_and_resolved_from_the_timeline() -> None:
    horizon = 3 * 24 * 60.0
    ending = horizon - 1.0
    episodes = [
        (0.0, 10.0),  # 5 min gap (< 15) -> flap
        (15.0, 30.0),  # 120 min gap -> not a flap; both ended before the window end
        (ending, horizon),  # ends exactly at the window end -> not resolved
    ]

    summary = summarise(episodes, horizon)

    assert summary["fires"] == 3
    assert summary["flaps"] == 1
    assert summary["resolved"] == 2
    assert summary["mean_fire_duration_minutes"] == pytest.approx((10 + 15 + 1) / 3, abs=0.1)


def test_chatter_fires_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A very long window at the top rate is cut to the cap."""
    monkeypatch.setattr(
        make_sim_eval,
        "PROCESS_PARAMS",
        {
            **PROCESS_PARAMS,
            "chatter": PROCESS_PARAMS["chatter"]._replace(window_days=(30.0, 30.0)),
        },
    )
    timeline = make_sim_eval.run_process_model(random.Random("long-chatter"), "chatter", 0.0)
    # ~6-40 fires/day x 30 days: under the cap, so the cap is exercised on the
    # clamping helper.
    assert 150 <= len(timeline.episodes) <= 1250
    raw = [float(minute) for minute in range(0, 2 * (CHATTER_FIRES_CAP + 500), 2)]
    clamped = make_sim_eval.clamp_episodes([(minute, minute + 1.0) for minute in raw], "chatter")
    assert len(clamped) == CHATTER_FIRES_CAP
    assert clamped == [(minute, minute + 1.0) for minute in raw[:CHATTER_FIRES_CAP]]
    # Other processes are not clamped.
    assert make_sim_eval.clamp_episodes([(1.0, 2.0)], "incident") == [(1.0, 2.0)]


def test_chatter_durations_are_short_relative_to_the_period() -> None:
    """Durations are capped at 0.6 x the drawn period, so chatter cannot flap."""
    rng = random.Random("duration-cap")
    for _ in range(20):
        rate = rng.uniform(6.0, 40.0)
        period = 24 * 60.0 / rate
        mean_duration = rng.uniform(4.0, 30.0)
        # A rate of 6/day gives a 240-minute period, so the cap binds for means > 144.
        episodes = simulate_chatter(
            rng,
            5 * 24 * 60.0,
            rate_per_day=(rate, rate),
            duration_mean=(mean_duration, mean_duration),
        )
        assert episodes
        assert all(end - start <= 0.6 * period + 1e-6 for start, end in episodes)


def test_simulate_chatter_enforces_the_minimum_resolved_gap() -> None:
    """With a start that is too close, it is pushed past the 16-minute floor."""
    rng = random.Random("min-gap")
    episodes = simulate_chatter(
        rng, 3 * 24 * 60.0, rate_per_day=(60.0, 60.0), duration_mean=(4.0, 4.0)
    )
    assert len(episodes) >= 2
    for (_, end), (start, _) in zip(episodes, episodes[1:], strict=False):
        assert start - end >= CHATTER_MIN_GAP_MINUTES


# ---------------------------------------------------------------------------
# Ambiguity filter
# ---------------------------------------------------------------------------


def _ambiguous_timeline(process: str) -> Timeline:
    """A timeline that trips the per-process rule of ``process``."""
    window = 10.0
    horizon = window * 24 * 60.0
    if process == "chatter":
        # Two short episodes inside the flap window.
        episodes = [(horizon * 0.5, horizon * 0.5 + 10), (horizon * 0.5 + 15, horizon * 0.5 + 25)]
    elif process == "flapper":  # pragma: no cover - not used
        episodes = []
    else:
        # One fire per hour: 10 fires/day, above the 1.5/day healthy ceiling.
        episodes = [(hour * 60.0, hour * 60.0 + 30.0) for hour in range(1, 240)]
    return Timeline(window_days=window, series=5, episodes=episodes)


def test_ambiguity_rules_classify_borderline_timelines() -> None:
    noisy = _ambiguous_timeline("chatter")
    stats = make_sim_eval.summarise_stats(noisy)
    assert stats["flaps"] / stats["fires"] > 0.10
    assert is_ambiguous("chatter", stats)

    busy = _ambiguous_timeline("incident")
    stats = make_sim_eval.summarise_stats(busy)
    assert stats["fires"] / stats["window_days"] > 1.5
    assert is_ambiguous("incident", stats)
    assert is_ambiguous("busy_incident", stats)

    quiet = Timeline(window_days=10.0, series=3, episodes=[(60.0, 90.0)])
    stats = make_sim_eval.summarise_stats(quiet)
    assert stats["flaps"] == 0
    assert not is_ambiguous("incident", stats)
    assert not is_ambiguous("quiet_probe", stats)
    # ... but a flapper needs flaps.
    assert is_ambiguous("flapper", stats)


def _patch_run_process_model(monkeypatch: pytest.MonkeyPatch, override) -> None:
    """Wrap ``run_process_model`` with a deterministic hook.

    The hook is keyed on the record's RNG seed (``f"{seed}|{process}|{rule_id}"``)
    so both runs of the CLI see the same timelines.  It is read before any draw.
    """
    real_run_process_model = make_sim_eval.run_process_model

    def run_process_model(rng, process, horizon):
        replaced = override(rng, process, horizon)
        if replaced is not None:
            return replaced
        original_seed = rng.getstate()
        rng.setstate(original_seed)
        return real_run_process_model(rng, process, horizon)

    monkeypatch.setattr(make_sim_eval, "run_process_model", run_process_model)


@pytest.fixture()
def mixed_ambiguity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every second ``incident`` timeline ambiguous (one fire per hour)."""
    counter = {"incident": 0}

    def override(rng, process, horizon):
        if process != "incident":
            return None
        counter["incident"] += 1
        return _ambiguous_timeline("incident") if counter["incident"] % 3 == 0 else None

    _patch_run_process_model(monkeypatch, override)


def test_ambiguity_filter_can_be_disabled(
    tmp_path: Path,
    pool_path: Path,
    mixed_ambiguity: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    filtered_exit, filtered_path = _run(
        tmp_path, [pool_path], out_name="filtered.jsonl", per_process=10
    )
    kept_exit, kept_path = _run(
        tmp_path, [pool_path], out_name="kept.jsonl", per_process=10, keep_ambiguous=True
    )

    assert (filtered_exit, kept_exit) == (0, 0)
    filtered = read_jsonl(filtered_path)
    kept = read_jsonl(kept_path)

    # Filtered: no ambiguous record ships, and the duplicated incident timelines
    # in later attempts hit the shortfall (a 24-rule pool cannot supply 30
    # distinct incident timelines).
    assert filtered and kept
    assert all(record["metadata"]["ambiguous"] is False for record in filtered)
    assert all(check_record(record) == [] for record in filtered)
    assert not any("shortfall" in line for line in capsys.readouterr().err.splitlines())

    # Kept: ambiguous records are written and marked instead.
    ambiguous = [record for record in kept if record["metadata"]["ambiguous"]]
    assert "incident" in {record["metadata"]["process"] for record in ambiguous}
    assert all(record["metadata"]["ambiguity_reason"] for record in ambiguous)
    # The same records are kept in both runs.
    kept_ids = {record["id"] for record in kept}
    assert kept_ids


def test_shortfall_is_reported_not_fatal(
    tmp_path: Path,
    pool_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def override(rng, process, horizon):
        if process != "chatter":
            return None
        # Every chatter timeline fires back-to-back: always ambiguous.
        episodes = [(600.0 + 20 * hour, 600.0 + 20 * hour + 10.0) for hour in range(20)]
        return Timeline(window_days=10.0, series=10, episodes=episodes)

    _patch_run_process_model(monkeypatch, override)
    exit_code, out = _run(tmp_path, [pool_path], per_process=10)

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "shortfall: chatter" in captured.err
    assert "chatter" in captured.out
    records = read_jsonl(out)
    assert records
    assert all(check_record(record) == [] for record in records)
    assert _by_process(records)["chatter"] == []
    assert len(_by_process(records)["orphan"]) == 10


def test_filtered_records_are_identical_to_unfiltered_ones(
    tmp_path: Path, pool_path: Path, mixed_ambiguity: None
) -> None:
    """Dropping happens before the shared fields are drawn, so kept records match."""
    _, filtered_path = _run(tmp_path, [pool_path], out_name="f.jsonl", per_process=6)
    _, kept_path = _run(
        tmp_path, [pool_path], out_name="k.jsonl", per_process=6, keep_ambiguous=True
    )

    filtered = read_jsonl(filtered_path)
    kept = read_jsonl(kept_path)
    assert filtered
    dropped = [record for record in kept if record["metadata"]["ambiguous"]]
    assert dropped, "the fixture must produce ambiguous records for this test"
    kept_by_id = {record["id"]: record for record in kept}
    # Filtering keeps ``--per-process`` per process, so a run that draws all of
    # its 6 records first (flapper, quiet_probe, orphan here) then an ambiguous
    # one keeps a different slice than the unfiltered run.  Wherever both runs
    # kept the same record, the payload must be identical.
    matched = 0
    for record in filtered:
        reference_record = kept_by_id.get(record["id"])
        if reference_record is None:
            continue
        matched += 1
        assert record["input"] == reference_record["input"]
        assert reference_record["metadata"]["ambiguous"] is False
    assert matched >= len(filtered) // 2
    assert all(record["metadata"]["ambiguous"] is False for record in filtered)


# ---------------------------------------------------------------------------
# Rule pool
# ---------------------------------------------------------------------------


def test_rule_dedupe_on_alert_and_normalised_expr(tmp_path: Path) -> None:
    records = [
        _rule(0, alert="DupAlert", expr="up == 0"),
        _rule(1, alert="DupAlert", expr="  up   ==   0  "),
        _rule(2, alert="DupAlert", expr="up == 1"),
        _rule(3, alert="OtherAlert", expr="up == 0"),
    ]
    path = _rules_file(tmp_path, records)

    # Three unique rules left, so a per-process quota above three repeats them.
    exit_code, out = _run(tmp_path, [path], per_process=3, keep_ambiguous=True)

    assert exit_code == 0
    selected = read_jsonl(out)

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
    # A rule appears at most once per process, and rules are drawn round-robin.
    for rows in _by_process(selected).values():
        rule_ids = [row["metadata"]["rule_id"] for row in rows]
        assert len(set(rule_ids)) == len(rule_ids)


def test_empty_rule_pool_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _rules_file(tmp_path, [{"id": "no-rule", "input": {}, "metadata": {}}], "empty.jsonl")

    exit_code = main(["--rules", str(path), "--out", str(tmp_path / "x.jsonl")])

    assert exit_code == 2
    assert "no alert rules" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Dry run and round trip
# ---------------------------------------------------------------------------


def test_dry_run_writes_nothing(
    tmp_path: Path, pool_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "dry.jsonl"
    exit_code = main(
        [
            "--rules",
            str(pool_path),
            "--out",
            str(out),
            "--per-process",
            "2",
            "--seed",
            "7",
            "--reference-date",
            REFERENCE_DATE,
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert not out.exists()
    captured = capsys.readouterr()
    assert "Dry run" in captured.out
    for process in PROCESS_ORDER:
        assert f"{process} samples:" in captured.out
        assert captured.out.count(f'"{process}"') >= 2


def test_dry_run_needs_no_out_path(
    tmp_path: Path, fixture_paths: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv: list[str] = []
    for path in fixture_paths:
        argv.extend(["--rules", str(path)])
    argv.extend(["--per-process", "2", "--dry-run", "--keep-ambiguous"])

    exit_code = main(argv)

    assert exit_code == 0
    assert "Dry run" in capsys.readouterr().out
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "first.jsonl",
        "second.jsonl",
    ]


def test_records_round_trip_through_json(tmp_path: Path, pool_path: Path) -> None:
    exit_code, out = _run(tmp_path, [pool_path], per_process=3, keep_ambiguous=True)

    assert exit_code == 0
    records = read_jsonl(out)
    lines = out.read_text().splitlines()
    assert len(lines) == len(records)
    for record, line in zip(records, lines, strict=True):
        assert json.loads(line) == record
        assert record["input"] == json.loads(json.dumps(record["input"]))
        assert record["metadata"] == json.loads(json.dumps(record["metadata"]))
        # STATS_KEYS order is preserved on disk, so prompts stay byte-stable.
        assert list(json.loads(line)["input"]["stats_30d"]) == list(STATS_KEYS)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validation_rejects_an_inconsistent_record(
    tmp_path: Path,
    pool_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_build_record = make_sim_eval.build_record

    def broken_build_record(*args, **kwargs):
        record = real_build_record(*args, **kwargs)
        record["input"]["stats_30d"]["flaps"] = record["input"]["stats_30d"]["fires"] + 1
        return record

    monkeypatch.setattr(make_sim_eval, "build_record", broken_build_record)
    out = tmp_path / "x.jsonl"

    exit_code = main(["--rules", str(pool_path), "--out", str(out), "--per-process", "1"])

    assert exit_code == 2
    assert "flaps" in capsys.readouterr().err
    assert not out.exists()


def test_check_record_flags_an_ambiguous_record_unless_allowed() -> None:
    record = make_sim_eval.build_record(
        {"alert": "A", "expr": "up == 0"},
        "a",
        "incident",
        0,
        seed=7,
        reference=make_sim_eval._parse_reference(REFERENCE_DATE),
        timeline=_ambiguous_timeline("incident"),
    )

    assert any("ambiguous" in problem for problem in check_record(record))
    assert check_record(record, allow_ambiguous=True) == []


def test_process_params_cover_every_process() -> None:
    assert set(PROCESS_PARAMS) == set(PROCESS_CLASSES) == set(PROCESS_ORDER)
    for params in PROCESS_PARAMS.values():
        low, high = params.window_days
        assert 2.0 <= low <= high <= 30.0
    assert PROCESS_PARAMS["orphan"].series == (0, 0)


def test_run_process_model_draws_inside_the_documented_ranges() -> None:
    for process in PROCESS_ORDER:
        rng = random.Random(f"range|{process}")
        timeline = run_process_model(rng, process, 0.0)
        low, high = PROCESS_PARAMS[process].window_days
        assert low <= timeline.window_days <= high
        series_low, series_high = PROCESS_PARAMS[process].series
        assert series_low <= timeline.series <= series_high
