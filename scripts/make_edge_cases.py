#!/usr/bin/env python3
"""Build a small edge-case probe: 12 unambiguous situations applied to real rules.

Each case has an obvious class (see ``CASES``) but an unusual shape: young or silent windows,
one very long incident, huge series counts, all-null paging stats, critical severity, rules
without ``for``/labels/annotations.  It is a probe for failure modes, not a benchmark.

Example:
    python scripts/make_edge_cases.py --rules data/live_inputs.jsonl --out data/edge_cases.jsonl
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.io import read_jsonl, write_jsonl  # noqa: E402
from alert_tuner.scenarios import EXPECTED_ACTIONS  # noqa: E402

NULLS = {"paged_incidents": None, "true_positive_incidents": None, "false_positive_rate": None}


def _stats(window: float, fires: int, flaps: int, mean: float, series: int, **extra: Any):
    base = {
        "window_days": window, "fires": fires, "resolved": fires, "flaps": flaps,
        **NULLS, "mean_fire_duration_minutes": mean, "silences": 0, "distinct_series": series,
        "last_fired": None if fires == 0 else "2026-11-26T10:00:00Z",
    }
    base.update(extra)
    return base


def _drop_for(rule: dict[str, Any]) -> None:
    rule.pop("for", None)


def _bare(rule: dict[str, Any]) -> None:
    rule["labels"] = {"severity": rule["labels"].get("severity", "warning")}
    rule["annotations"] = {}


def _critical(rule: dict[str, Any]) -> None:
    rule["labels"]["severity"] = "critical"


# name -> (class, stats, rule mutator or None)
CASES: dict[str, tuple[str, dict[str, Any], Any]] = {
    "young_silent": ("healthy", _stats(1.5, 0, 0, 0.0, 12), None),
    "old_silent": ("dead", _stats(30, 0, 0, 0.0, 0), None),  # v0.4: 0 fires + 0 series
    "one_long_incident": ("healthy", _stats(2, 1, 0, 600.0, 1), None),
    "high_rate_low_flap": ("noisy", _stats(30, 2000, 3, 12.0, 40), None),
    "high_flap_ratio": ("flapping", _stats(30, 800, 500, 2.5, 20), None),
    "all_null_moderate": ("healthy", _stats(30, 8, 0, 20.0, 3), None),
    "critical_noisy": ("noisy", _stats(10, 400, 2, 9.0, 30), _critical),
    "no_for_flapping": ("flapping", _stats(7, 300, 150, 1.5, 15), _drop_for),
    "bare_rule_healthy": ("healthy", _stats(14, 5, 0, 25.0, 4), _bare),
    "many_series_few_fires": ("healthy", _stats(14, 3, 0, 40.0, 1000), None),
    "instant_resolve_flapping": ("flapping", _stats(5, 250, 140, 0.0, 10), None),
    "fp_heavy_noisy": (
        "noisy",
        _stats(30, 300, 5, 11.0, 25, paged_incidents=60, true_positive_incidents=3,
               false_positive_rate=0.95, silences=9),
        None,
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rules", type=Path, required=True, help="JSONL with input.alert_rule")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-rules", type=int, default=8)
    args = parser.parse_args(argv)
    rules, seen = [], set()
    for record in read_jsonl(args.rules):
        rule = record["input"]["alert_rule"]
        if rule["alert"] not in seen and rule.get("labels", {}).get("severity"):
            seen.add(rule["alert"])
            rules.append(rule)
    out = []
    for rule in rules[: args.max_rules]:
        for name, (cls, stats, mutate) in CASES.items():
            variant = copy.deepcopy(rule)
            if mutate:
                mutate(variant)
            case_id = f"edge-{name}-{rule['alert']}".lower()
            out.append({
                "id": case_id,
                "input": {"alert_rule": variant, "stats_30d": dict(stats), "ack_notes": []},
                "metadata": {
                    "scenario_id": case_id, "expected_classification": cls,
                    "expected_action": EXPECTED_ACTIONS[cls], "source": "edge-case", "case": name,
                },
            })
    write_jsonl(args.out, out)
    print(f"wrote {len(out)} edge cases ({len(CASES)} per rule) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
