from __future__ import annotations

import json
from typing import Any

from scripts.build_train_set import build, label_problem, patch_ok, trim_diagnosis


def _row(alert: str, expr: str, cls: str, patch: dict[str, str] | None) -> dict[str, Any]:
    rule = {"alert": alert, "expr": expr, "for": "1m", "labels": {"severity": "warning"}}
    stats = {"window_days": 30, "fires": 40, "flaps": 20 if cls == "flapping" else 0,
             "mean_fire_duration_minutes": 4.0}
    if cls == "dead":
        stats["fires"] = 0
    user = "Alert rule:\n\n" + json.dumps({"alert_rule": rule, "stats_30d": stats, "ack_notes": []})
    answer = {"classification": cls, "action": "noop" if cls == "healthy" else "tune_rule",
              "diagnosis": "d", "patch": patch}
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": user},
                         {"role": "assistant", "content": json.dumps(answer)}]}


GOOD = {"expr": "rate(a_total[5m]) > 5", "for": "10m", "severity": "warning"}
BAD = {"expr": "sum(up) == 0", "for": "10m", "severity": "warning"}


def test_patch_ok_flags_rewrites_and_ignores_healthy() -> None:
    assert patch_ok(_row("A", "rate(a_total[1m]) > 5", "flapping", GOOD))
    assert not patch_ok(_row("A", "rate(a_total[1m]) > 5", "flapping", BAD))
    assert patch_ok(_row("A", "up == 0", "healthy", None))


def test_new_rows_replace_base_and_bad_base_rows_are_dropped() -> None:
    base = [
        _row("A", "rate(a_total[1m]) > 5", "flapping", BAD),   # replaced by the added row
        _row("B", "rate(b_total[1m]) > 5", "flapping", BAD),   # dropped, poor patch
        _row("C", "rate(c_total[1m]) > 5", "flapping", {**GOOD, "expr": "rate(c_total[5m]) > 5"}),
        _row("D", "up == 0", "healthy", None),
    ]
    added = [
        _row("A", "rate(a_total[1m]) > 5", "flapping", GOOD),
        _row("E", "rate(e_total[1m]) > 5", "flapping", BAD),   # rejected
    ]
    rows, summary = build(base, added, per_class=None, seed=1)
    assert summary["base_replaced"] == 1
    assert summary["base_dropped_patch_quality"] == 1
    assert summary["added_rejected"] == 1
    assert summary["cap"] == 1  # healthy has a single row
    assert len(rows) == 2


def test_cap_keeps_new_rows_first_and_is_deterministic() -> None:
    base = [_row(f"B{i}", f"up{i} == 0", "healthy", None) for i in range(5)]
    added = [_row(f"N{i}", f"nup{i} == 0", "healthy", None) for i in range(2)]
    first, _ = build(base, added, per_class=3, seed=4)
    second, _ = build(base, added, per_class=3, seed=4)
    assert first == second
    users = {r["messages"][1]["content"] for r in first}
    assert sum("nup" in u for u in users) == 2 and len(first) == 3


def _inp(cls_stats: dict, expr: str = "up == 0") -> dict:
    return {"alert_rule": {"expr": expr}, "stats_30d": cls_stats}


def test_label_problems_follow_the_shared_definitions() -> None:
    quiet = {"window_days": 10, "fires": 0, "flaps": 0, "distinct_series": 0}
    silent = "healthy_but_watching_nothing_for_a_week_plus"
    assert label_problem(_inp(quiet), {"classification": "healthy"}) == silent
    watching = {**quiet, "distinct_series": 40}  # quiet but watching series: healthy is fine
    assert label_problem(_inp(watching), {"classification": "healthy"}) is None
    probe = {**quiet, "distinct_series": 1}  # single-target probe, metric exists: healthy
    assert label_problem(_inp(probe), {"classification": "healthy"}) is None
    assert label_problem(_inp({**probe, "window_days": 30}), {"classification": "dead"}) == (
        "dead_but_fires_or_watches_series"
    )
    assert label_problem(_inp({**quiet, "window_days": 3}), {"classification": "healthy"}) is None
    assert label_problem(_inp(quiet), {"classification": "dead"}) == "dead_window_too_short"
    assert label_problem(_inp({**quiet, "window_days": 30}), {"classification": "dead"}) is None
    assert label_problem(_inp({**watching, "window_days": 30}), {"classification": "dead"}) == (
        "dead_but_fires_or_watches_series"
    )
    busy = {"window_days": 5, "fires": 100, "flaps": 10}
    assert label_problem(_inp(busy), {"classification": "flapping"}) == "flapping_ratio_too_low"
    assert label_problem(_inp(busy), {"classification": "noisy"}) is None
    too_flappy = label_problem(_inp({**busy, "flaps": 30}), {"classification": "noisy"})
    assert too_flappy == "noisy_ratio_too_high"
    long_patch = {"classification": "noisy", "patch": {"expr": "x" * 600}}
    assert label_problem(_inp({**busy, "flaps": 0}), long_patch) == "patch_too_long"


def test_trim_diagnosis_removes_unsupported_sentences_and_drops_empty_ones() -> None:
    row = _row("A", "rate(a_total[1m]) > 5", "flapping", GOOD)
    answer = json.loads(row["messages"][2]["content"])
    answer["diagnosis"] = "It fires 40 times. It also fired 9999 times last year."
    row["messages"][2]["content"] = json.dumps(answer)
    trimmed = trim_diagnosis(row)
    assert trimmed is not None
    assert json.loads(trimmed["messages"][2]["content"])["diagnosis"] == "It fires 40 times."
    answer["diagnosis"] = "It fired 9999 times."
    row["messages"][2]["content"] = json.dumps(answer)
    assert trim_diagnosis(row) is None
