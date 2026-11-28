#!/usr/bin/env python3
"""Assemble a training file from an older one plus newly distilled rows.

Steps: drop base rows whose patch fails ``eval/patch_quality.py`` (non-healthy only), let newly
distilled rows replace base rows with the same user prompt, then balance the classes (new rows
are kept first, base rows fill up to the cap) and shuffle.  Read-only on the inputs.

Example:
    python scripts/build_train_set.py --base data/train_v2.jsonl --add data/v3_verified.jsonl \
        --out data/train_v3.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.io import read_jsonl, write_jsonl  # noqa: E402
from alert_tuner.prs import vet_diagnosis  # noqa: E402
from eval.patch_quality import score_patch  # noqa: E402


def _parts(row: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """Return (user prompt, parsed input, parsed answer) or None for malformed rows."""
    try:
        messages = row["messages"]
        user = messages[1]["content"]
        parsed_input = json.loads(user[user.index("{") :])
        answer = json.loads(messages[2]["content"])
    except (KeyError, IndexError, ValueError, TypeError):
        return None
    if not isinstance(parsed_input, dict) or not isinstance(answer, dict):
        return None
    return user, parsed_input, answer


# Label-consistency thresholds (ratio-based class definitions, see HANDOFF "v0.4 audit").
MIN_FLAP_RATIO_FLAPPING = 0.25   # flapping: a quarter or more of the fires are flaps
MAX_FLAP_RATIO_NOISY = 0.10      # noisy: few flaps relative to fires
MIN_DEAD_WINDOW_DAYS = 14.0      # dead = zero fires and 0 matched series, for two weeks or more
YOUNG_WINDOW_DAYS = 7.0          # below this, zero fires is just a young rule
MAX_PATCH_GROWTH = 2.5           # patched expr may be at most 2.5x (or +250 chars) longer


def label_problem(parsed_input: dict[str, Any], answer: dict[str, Any]) -> str | None:
    """Why the label contradicts the statistics under the shared class definitions, or None."""
    stats = parsed_input.get("stats_30d") or {}
    cls = answer.get("classification")
    fires = stats.get("fires") or 0
    flaps = stats.get("flaps") or 0
    window = stats.get("window_days") or 30
    series = stats.get("distinct_series")
    series = 0 if series is None else series
    # Dead = zero fires AND the selectors match no series at all, for two weeks or more.
    # One matched series is a normal single-target probe (a quiet healthy alert); many series
    # that never cross the threshold are healthy too.  (Real clusters showed series == 1 for
    # tunnel/WireGuard health probes that are fine.)
    if cls == "healthy" and fires == 0 and series == 0 and window >= YOUNG_WINDOW_DAYS:
        return "healthy_but_watching_nothing_for_a_week_plus"
    if cls == "dead" and window < MIN_DEAD_WINDOW_DAYS:
        return "dead_window_too_short"
    if cls == "dead" and (fires > 0 or series >= 1):
        return "dead_but_fires_or_watches_series"
    if cls == "flapping" and fires and flaps / fires < MIN_FLAP_RATIO_FLAPPING:
        return "flapping_ratio_too_low"
    if cls == "noisy" and fires and flaps / fires > MAX_FLAP_RATIO_NOISY:
        return "noisy_ratio_too_high"
    patch = answer.get("patch")
    rule = parsed_input.get("alert_rule") or {}
    if isinstance(patch, dict) and isinstance(rule.get("expr"), str):
        original, patched = len(rule["expr"]), len(str(patch.get("expr", "")))
        if patched > max(MAX_PATCH_GROWTH * original, original + 250):
            return "patch_too_long"
    return None


def trim_diagnosis(row: dict[str, Any]) -> dict[str, Any] | None:
    """Drop diagnosis sentences the statistics cannot support; None if nothing is left."""
    parts = _parts(row)
    if parts is None:
        return None
    _, parsed_input, answer = parts
    rule = parsed_input.get("alert_rule") or {}
    annotations = " ".join(str(v) for v in (rule.get("annotations") or {}).values())
    original = {
        "expr": f"{rule.get('expr', '')} {annotations}",
        "for": str(rule.get("for", "")),
        "patch": json.dumps(answer.get("patch")),
    }
    kept, dropped = vet_diagnosis(
        str(answer.get("diagnosis", "")), parsed_input.get("stats_30d") or {}, original
    )
    if not dropped:
        return row
    if not kept.strip():
        return None
    messages = [dict(m) for m in row["messages"]]
    messages[2]["content"] = json.dumps({**answer, "diagnosis": kept}, indent=2, ensure_ascii=False)
    return {**row, "messages": messages}


def clean_row(row: dict[str, Any], stats: Counter[str], tag: str) -> dict[str, Any] | None:
    parts = _parts(row)
    if parts is None:
        return None
    _, parsed_input, answer = parts
    problem = label_problem(parsed_input, answer)
    if problem is not None:
        stats[f"{tag}_dropped_{problem}"] += 1
        return None
    trimmed = trim_diagnosis(row)
    if trimmed is None:
        stats[f"{tag}_dropped_empty_diagnosis"] += 1
        return None
    if trimmed is not row:
        stats[f"{tag}_diagnosis_trimmed"] += 1
    return trimmed


def patch_ok(row: dict[str, Any]) -> bool:
    parts = _parts(row)
    if parts is None:
        return False
    _, parsed_input, answer = parts
    rule = parsed_input.get("alert_rule")
    quality = score_patch(rule if isinstance(rule, dict) else {}, answer)
    return (not quality.applicable) or quality.all_ok


def build(
    base: list[dict[str, Any]],
    added: list[dict[str, Any]],
    *,
    per_class: int | None,
    seed: int,
    max_new_per_class: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: Counter[str] = Counter()
    new_rows = []
    new_prompts: set[str] = set()
    for row in added:
        cleaned = clean_row(row, stats, "added")
        if cleaned is None:
            continue
        row = cleaned
        parts = _parts(row)
        if parts is None or not patch_ok(row):
            stats["added_rejected"] += 1
            continue
        if parts[0] in new_prompts:
            stats["added_duplicate"] += 1
            continue
        new_prompts.add(parts[0])
        new_rows.append((parts[2].get("classification"), row))

    base_rows = []
    for row in base:
        cleaned = clean_row(row, stats, "base")
        if cleaned is None:
            continue
        row = cleaned
        parts = _parts(row)
        if parts is None:
            stats["base_malformed"] += 1
        elif parts[0] in new_prompts:
            stats["base_replaced"] += 1
        elif not patch_ok(row):
            stats["base_dropped_patch_quality"] += 1
        else:
            base_rows.append((parts[2].get("classification"), row))

    rng = random.Random(seed)
    rng.shuffle(new_rows)
    rng.shuffle(base_rows)
    by_class_new: dict[str, list[dict[str, Any]]] = {}
    by_class_base: dict[str, list[dict[str, Any]]] = {}
    for cls, row in new_rows:
        by_class_new.setdefault(str(cls), []).append(row)
    for cls, row in base_rows:
        by_class_base.setdefault(str(cls), []).append(row)
    if max_new_per_class is not None:
        by_class_new = {c: rows[:max_new_per_class] for c, rows in by_class_new.items()}
    classes = sorted(set(by_class_new) | set(by_class_base))
    available = {c: len(by_class_new.get(c, [])) + len(by_class_base.get(c, [])) for c in classes}
    cap = per_class if per_class is not None else min(available.values())
    out: list[dict[str, Any]] = []
    for cls in classes:
        merged = by_class_new.get(cls, []) + by_class_base.get(cls, [])
        out.extend(merged[:cap])
        stats[f"kept_new_{cls}"] = min(len(by_class_new.get(cls, [])), cap)
        stats[f"kept_base_{cls}"] = max(0, min(len(merged), cap) - len(by_class_new.get(cls, [])))
    rng.shuffle(out)
    return out, {"cap": cap, "available": available, **dict(stats)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--add", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=None, help="Default: smallest class.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--max-new-per-class",
        type=int,
        default=None,
        help="Keep at most this many new rows per class so old and new data stay mixed.",
    )
    args = parser.parse_args(argv)
    base = list(read_jsonl(args.base))
    added = [row for path in args.add for row in read_jsonl(path)]
    rows, summary = build(
        base, added, per_class=args.per_class, seed=args.seed,
        max_new_per_class=args.max_new_per_class,
    )
    write_jsonl(args.out, rows)
    for key, value in summary.items():
        print(f"{key:28s} {value}")
    print(f"wrote {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
