#!/usr/bin/env python3
"""Build the real-world truth set: live alerts with labels verified by the platform engineer.

Joins `data/live_inputs.jsonl` (rule + measured stats) with `data/live_labels.csv`
(expected class + notes). Alerts labelled `dead` carry `metadata.detector_only = true`:
whether an alert can ever fire is decided by `scripts/find_dead_alerts.py`, not by the
model, so model scoring should skip them.

Example:
    python scripts/make_live_truth.py --out data/live_truth.jsonl
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.io import read_jsonl, write_jsonl  # noqa: E402
from alert_tuner.scenarios import EXPECTED_ACTIONS  # noqa: E402

CLASSES = set(EXPECTED_ACTIONS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", type=Path, default=Path("data/live_inputs.jsonl"))
    parser.add_argument("--labels", type=Path, default=Path("data/live_labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/live_truth.jsonl"))
    args = parser.parse_args(argv)
    labels = {}
    for row in csv.DictReader(args.labels.open(encoding="utf-8")):
        cls = (row.get("expected_classification") or "").strip()
        if cls in CLASSES:
            labels[row["alert"]] = (cls, row.get("notes", ""))
    out = []
    for record in read_jsonl(args.inputs):
        alert = record["input"]["alert_rule"]["alert"]
        if alert not in labels:
            continue
        cls, notes = labels[alert]
        stats = record["input"]["stats_30d"]
        out.append(
            {
                "id": f"live-{alert}".lower(),
                "input": record["input"],
                "metadata": {
                    "scenario_id": f"live-{alert}".lower(),
                    "expected_classification": cls,
                    "expected_action": EXPECTED_ACTIONS[cls],
                    "source": "live-truth",
                    "truth_source": "platform-engineer",
                    "detector_only": cls == "dead",
                    "fired": (stats.get("fires") or 0) > 0,
                    "notes": notes,
                },
            }
        )
    write_jsonl(args.out, out)
    fired = sum(1 for r in out if r["metadata"]["fired"])
    print(f"wrote {len(out)} truth records ({fired} fired, "
          f"{sum(1 for r in out if r['metadata']['detector_only'])} detector-only) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
