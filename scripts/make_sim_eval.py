#!/usr/bin/env python3
"""Build an independent simulator-based evaluation set (T16).

``scripts/make_hard_eval.py`` draws its statistics from per-class ranges, i.e.
it shares a regime table with the synthetic generator v0.4 may train on.  This
script is independent: it **simulates an alert's firing timeline** over the
window from a small process model and then **computes** ``stats_30d`` from that
timeline, using the same field names and semantics as ``data/live_inputs.jsonl``
(fires, resolved, and flaps within ``FLAP_GAP_MINUTES`` of the previous end; see
``summarise``).  The label is the process that produced the timeline, so
borderline records arise naturally; a separate ambiguity filter drops the ones
that no shared definition can classify.

Processes (each yields ``--per-process`` records; ``window_days ~ U(2, 21)``
rounded to two decimals; all times in minutes):

==============  ========  ==========================================================
process         class     timeline
==============  ========  ==========================================================
flapper         flapping  1-4 bursts/day, each 1-6 h; inside a burst alternate
                          firing ~ Exp(mean U(1.5, 6)) and resolved gaps
                          ~ Exp(mean U(2, 12)); series U(1, 30)
chatter         noisy     quasi-periodic ("scheduled noise"): start period
                          24 h / rate with rate ~ U(6, 24)/day and each start gap
                          = period x U(0.75, 1.25); lognormal durations
                          (mean U(4, 30) min, sigma 0.5) capped at 0.6 x period;
                          at least 16 min resolved between episodes; series
                          U(5, 80); ``fires`` capped at 3000
incident        healthy   Poisson at U(0.1, 1.0)/day, lognormal durations
                          (mean U(20, 400) min, sigma 0.7); series U(1, 40)
busy_incident   healthy   as ``incident`` but U(0.3, 1.0)/day and series U(30, 300)
                          (many series, low rate: the trap)
quiet_probe     healthy   no episodes (one with probability 0.3); series U(1, 5);
                          window >= 7
orphan          dead      no episodes, 0 series, window U(14, 30)
==============  ========  ==========================================================

``chatter`` is deliberately **quasi-periodic**, not a Poisson process: real noisy
alerts mostly fire on a schedule (deploys, cron-like jobs, batch windows), and
the shared definition treats back-to-back fires as flapping.  A stationary
Poisson process cannot produce both the documented 6-40 fires/day and a low flap
ratio: with i.i.d. exponential gaps of the same mean as the durations, about half
of the episodes land within 30 minutes of the previous one.  The process below
therefore draws a period (24 h / rate), jitters each start by +/-25%, and enforces
at least 16 resolved minutes before the next start, so chatter is noisy by rate
while staying out of the flapping regime.  Incidents remain Poisson (randomly
timed, uncorrelated).

Episodes are firing intervals *after* the ``for`` delay.  Statistics computed
from the timeline: ``fires`` (number of episodes), ``resolved`` (episodes that
ended before the window end), ``flaps`` (episodes whose start is within 15
minutes of the previous episode's end), ``mean_fire_duration_minutes`` (0.0
without episodes), ``last_fired`` (ISO ``Z`` of the last episode start, null
when there is none), ``distinct_series`` as drawn.  As in the hard eval set,
``silences`` is 0 with probability 0.85 and 1-2 otherwise;
``paged_incidents`` / ``true_positive_incidents`` / ``false_positive_rate`` are
null with probability 0.8 (else small consistent numbers); ``ack_notes`` are
empty with probability 0.85, otherwise one generic neutral note.

A record is **ambiguous** when its computed flap ratio (``flaps / fires`` with
``fires > 0``) is between 0.10 and 0.25 (neither flapping nor noisy under the
shared definition), or when a ``flapper`` lands below 0.25, a ``chatter`` above
0.10, or an ``incident``/``busy_incident`` above 1.5 fires per day.  Ambiguous
records are dropped unless ``--keep-ambiguous`` is given (they are written with
``metadata.ambiguous = true``).  Up to three times the requested records are
drawn per process (three passes over the pool) so that dropping still fills the
quota; a shortfall is reported on stderr and in the summary table, never fatal.
With the default ``--per-process 40`` and a pool of at least 120 rules, the full
240-record set comes out balanced (120 healthy, 40 flapping, 40 noisy, 40 dead).

Rules are pooled exactly as in ``make_hard_eval.py`` (its helpers are imported,
not copied), deduplicated on alert name plus whitespace-normalised ``expr``, and
copied verbatim.  Rules are drawn round-robin, so a rule appears at most once per
process until the pool wraps, and every process sees the same pool.  The
per-record RNG is ``random.Random(f"{seed}|{process}|{rule_id}")`` with
``rule_id = slugify(alert-expr[:80])``: one rule draws a different timeline in
each process, and retries over a larger pool get fresh timelines because they use
different rules.  If the pool is smaller than ``3 * --per-process`` a rule repeats
within a process and therefore replays its timeline; a shortfall is then possible.

Examples:
    python scripts/make_sim_eval.py \\
        --rules data/real_rules_holdout_inputs.jsonl \\
        --rules data/std_rules_holdout_inputs.jsonl \\
        --rules data/live_inputs.jsonl \\
        --per-process 40 --seed 7 --out data/sim_eval.jsonl
    python scripts/make_sim_eval.py --rules data/live_inputs.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.io import slugify, write_jsonl  # noqa: E402
from alert_tuner.live import STATS_KEYS, format_timestamp  # noqa: E402
from alert_tuner.scenarios import EXPECTED_ACTIONS  # noqa: E402
from scripts.make_hard_eval import (  # noqa: E402
    DEFAULT_REFERENCE_DATE,
    GENERIC_ACK_NOTES,
    MAX_WINDOW_DAYS,
    MIN_WINDOW_DAYS,
    REQUIRED_INPUT_KEYS,
    load_rules,
)

SOURCE = "sim-eval"
DEFAULT_PER_PROCESS = 40
DEFAULT_SEED = 7
MINUTES_PER_DAY = 24 * 60
MAX_ATTEMPTS = 3
SAMPLES_PER_PROCESS = 2

# Shared shape of the generated statistics (same proportions as the hard eval set).
SILENCES_ZERO_PROB = 0.85
SILENCES_MAX = 2
PAGING_NULL_PROB = 0.8
ACK_NOTES_EMPTY_PROB = 0.85

# Shared class definitions (minutes / ratio).
FLAP_GAP_MINUTES = 30.0  # same as alert_tuner.live.FLAP_WINDOW_SECONDS (live ingest)
AMBIGUOUS_RATIO_LOW = 0.10
AMBIGUOUS_RATIO_HIGH = 0.25
AMBIGUOUS_RATE_PER_DAY = 1.5
CHATTER_FIRES_CAP = 3000
# Quasi-periodic chatter process (see ``simulate_chatter``).
CHATTER_PERIOD_JITTER = (0.75, 1.25)
CHATTER_MIN_GAP_MINUTES = 31.0
CHATTER_GAP_BUMP_MINUTES = (0.0, 10.0)
CHATTER_DURATION_CAP_FRACTION = 0.6
QUIET_PROBE_EPISODE_PROB = 0.3
MIN_EPISODE_MINUTES = 0.5

# process -> class
PROCESS_CLASSES: dict[str, str] = {
    "flapper": "flapping",
    "chatter": "noisy",
    "incident": "healthy",
    "busy_incident": "healthy",
    "quiet_probe": "healthy",
    "orphan": "dead",
}
PROCESS_ORDER: tuple[str, ...] = tuple(PROCESS_CLASSES)


class ProcessParams(NamedTuple):
    """Draw ranges for one process (all times in minutes)."""

    window_days: tuple[float, float]
    series: tuple[int, int]


PROCESS_PARAMS: dict[str, ProcessParams] = {
    "flapper": ProcessParams(window_days=(2.0, 21.0), series=(1, 30)),
    "chatter": ProcessParams(window_days=(2.0, 21.0), series=(5, 80)),
    "incident": ProcessParams(window_days=(2.0, 21.0), series=(1, 40)),
    "busy_incident": ProcessParams(window_days=(2.0, 21.0), series=(30, 300)),
    # ``quiet_probe``: the spec only requires window >= 7; the 21-day ceiling is
    # kept so every process shares one window range.
    "quiet_probe": ProcessParams(window_days=(7.0, 21.0), series=(1, 5)),
    "orphan": ProcessParams(window_days=(14.0, 30.0), series=(0, 0)),
}


class Timeline(NamedTuple):
    """One simulated alert timeline, before any filtering."""

    window_days: float
    series: int
    episodes: list[tuple[float, float]]


class Counts(NamedTuple):
    """Per-process bookkeeping for the summary table."""

    requested: int
    generated: int
    dropped: int
    kept: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build an independent simulator eval set: simulate alert firing "
            "timelines from process models, compute stats_30d from them, and "
            "label each record with the process that produced it."
        )
    )
    parser.add_argument(
        "--rules",
        action="append",
        type=Path,
        required=True,
        dest="rule_files",
        help="JSONL of rule-only inputs (repeatable); only input.alert_rule is used.",
    )
    parser.add_argument(
        "--per-process",
        type=int,
        default=DEFAULT_PER_PROCESS,
        help=f"Records per process after filtering (default: {DEFAULT_PER_PROCESS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"RNG seed; the same seed and rules give the same output (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSONL path (required unless --dry-run).",
    )
    parser.add_argument(
        "--reference-date",
        default=DEFAULT_REFERENCE_DATE,
        help=(
            f"Reference date for the simulated window in YYYY-MM-DD form "
            f"(default: {DEFAULT_REFERENCE_DATE})."
        ),
    )
    parser.add_argument(
        "--keep-ambiguous",
        action="store_true",
        help="Keep ambiguous records (marked metadata.ambiguous = true) instead of dropping them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate, print counts and two samples per process, write nothing.",
    )
    args = parser.parse_args(argv)

    if args.per_process < 0:
        parser.error("--per-process must be >= 0")
    for path in args.rule_files:
        if not path.is_file():
            parser.error(f"--rules {path} is not a file")
    if args.out is None and not args.dry_run:
        parser.error("--out is required unless --dry-run is set")
    return args


def _parse_reference(value: str) -> datetime:
    """Reuse the hard eval parser so both sets share the date format."""
    from scripts.make_hard_eval import _parse_reference as parse_reference

    return parse_reference(value)


# ---------------------------------------------------------------------------
# Timeline simulation (all times in minutes since the window start)
# ---------------------------------------------------------------------------


def _exponential(rng: random.Random, mean: float) -> float:
    return rng.expovariate(1.0 / mean) if mean > 0 else 0.0


def _lognormal(rng: random.Random, mean: float, sigma: float) -> float:
    """Lognormal with the requested arithmetic mean."""
    mu = math.log(mean) - 0.5 * sigma * sigma
    return rng.lognormvariate(mu, sigma)


def simulate_flapper(rng: random.Random, horizon: float) -> list[tuple[float, float]]:
    """Bursts of alternating firing/resolved episodes inside each active burst."""
    episode_mean = rng.uniform(1.5, 6.0)
    gap_mean = rng.uniform(2.0, 12.0)
    episodes: list[tuple[float, float]] = []
    day = 0
    while day * MINUTES_PER_DAY < horizon:
        day_start = day * MINUTES_PER_DAY
        day_end = min(horizon, day_start + MINUTES_PER_DAY)
        for _ in range(rng.randint(1, 4)):
            burst_start = rng.uniform(day_start, max(day_start, day_end))
            burst_end = min(horizon, burst_start + rng.uniform(60.0, 360.0))
            cursor = burst_start
            while cursor < burst_end:
                duration = min(_exponential(rng, episode_mean), burst_end - cursor)
                episodes.append((cursor, cursor + duration))
                cursor += duration + _exponential(rng, gap_mean)
        day += 1
    return episodes


def simulate_poisson(
    rng: random.Random,
    horizon: float,
    *,
    rate_per_day: tuple[float, float],
    duration_mean: tuple[float, float],
    sigma: float,
) -> list[tuple[float, float]]:
    """Homogeneous Poisson episode starts with lognormal durations (clipped to window).

    Everything is drawn from the documented ranges: the mean duration first, then
    the rate; a stationary Poisson process of episode starts has no notion of a
    resolved gap, so the rate is the plain documented one.
    """
    mean_duration = rng.uniform(*duration_mean)
    rate_per_minute = rng.uniform(*rate_per_day) / MINUTES_PER_DAY
    cursor = _exponential(rng, 1.0 / rate_per_minute) if rate_per_minute > 0 else horizon
    episodes: list[tuple[float, float]] = []
    while cursor < horizon:
        start = cursor
        duration = max(MIN_EPISODE_MINUTES, _lognormal(rng, mean_duration, sigma))
        episodes.append((start, min(horizon, start + duration)))
        cursor += _exponential(rng, 1.0 / rate_per_minute) if rate_per_minute > 0 else horizon
    return episodes


def simulate_chatter(
    rng: random.Random,
    horizon: float,
    *,
    rate_per_day: tuple[float, float],
    duration_mean: tuple[float, float],
    sigma: float = 0.5,
) -> list[tuple[float, float]]:
    """Quasi-periodic "scheduled noise": a jittered period plus a resolved gap.

    Real noisy alerts fire on a schedule (deploys, cron-like jobs, batch windows)
    rather than as a memoryless process.  A Poisson process with i.i.d.
    exponential gaps of the same mean as the durations puts about half of the
    episodes within 30 minutes of the previous one, i.e. it is flapping under the
    shared definition, so this process is deliberately quasi-periodic instead:

    * ``rate ~ U(6, 24)`` fires per day sets the period ``24 h / rate``;
    * each gap between consecutive episode *starts* is ``period x U(0.75, 1.25)``;
    * durations are lognormal (mean U(4, 30) min, sigma 0.5), capped at
      ``0.6 x period`` so episodes never overlap;
    * at least 16 resolved minutes are enforced between one episode's end and the
      next start (pushing the start to ``end + 16 + U(0, 10)`` min when needed),
      which keeps chatter out of the flap window while preserving its rate.
    """
    mean_duration = rng.uniform(*duration_mean)
    rate = rng.uniform(*rate_per_day)
    period = MINUTES_PER_DAY / rate
    start = rng.uniform(0.0, period)
    episodes: list[tuple[float, float]] = []
    while start < horizon:
        if episodes:
            earliest = episodes[-1][1] + CHATTER_MIN_GAP_MINUTES
            if start < earliest:
                start = earliest + rng.uniform(*CHATTER_GAP_BUMP_MINUTES)
                if start >= horizon:
                    break
        duration = max(MIN_EPISODE_MINUTES, _lognormal(rng, mean_duration, sigma))
        duration = min(duration, CHATTER_DURATION_CAP_FRACTION * period)
        episodes.append((start, min(horizon, start + duration)))
        start += period * rng.uniform(*CHATTER_PERIOD_JITTER)
    return episodes


# Fixed epoch for minute-resolution episodes; only differences matter.
EPISODE_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


def simulate_process(rng: random.Random, process: str, horizon: float) -> list[tuple[float, float]]:
    """Simulated firing episodes (start, end) in minutes for one process."""
    return run_process_model(rng, process, horizon).episodes


def run_process_model(rng: random.Random, process: str, horizon: float) -> Timeline:
    """Draw the process's own parameters and simulate its firing episodes."""
    params = PROCESS_PARAMS[process]
    window_days = round(rng.uniform(*params.window_days), 2)
    series = rng.randint(*params.series)
    horizon = window_days * MINUTES_PER_DAY
    if process == "flapper":
        episodes = simulate_flapper(rng, horizon)
    elif process == "chatter":
        episodes = simulate_chatter(
            rng,
            horizon,
            rate_per_day=(6.0, 24.0),
            duration_mean=(4.0, 30.0),
        )
    elif process == "incident":
        episodes = simulate_poisson(
            rng,
            horizon,
            rate_per_day=(0.1, 1.0),
            duration_mean=(20.0, 400.0),
            sigma=0.7,
        )
    elif process == "busy_incident":
        episodes = simulate_poisson(
            rng,
            horizon,
            rate_per_day=(0.3, 1.0),
            duration_mean=(20.0, 400.0),
            sigma=0.7,
        )
    elif process == "quiet_probe":
        episodes = []
        if rng.random() < QUIET_PROBE_EPISODE_PROB:
            duration = min(horizon, rng.uniform(5.0, 120.0))
            start = rng.uniform(0.0, max(0.0, horizon - duration))
            episodes = [(start, start + duration)]
    elif process == "orphan":
        episodes = []
    else:  # pragma: no cover - guarded by PROCESS_ORDER
        raise ValueError(f"unknown process {process!r}")

    ordered = sorted(
        (max(0.0, start), min(horizon, max(start, end))) for start, end in episodes
    )
    return Timeline(
        window_days=window_days,
        series=series,
        episodes=clamp_episodes(ordered, process),
    )


def clamp_episodes(
    episodes: list[tuple[float, float]], process: str
) -> list[tuple[float, float]]:
    """Truncate chatter to ``CHATTER_FIRES_CAP`` episodes (no-op for other processes).

    ``fires`` counts every episode; ``resolved`` (computed by ``summarise``) only
    counts those that ended before the window end.  A trailing open episode is
    kept on purpose.
    """
    return episodes[:CHATTER_FIRES_CAP] if process == "chatter" else episodes


def summarise(episodes: list[tuple[float, float]], horizon: float) -> dict[str, Any]:
    """Compute the shared timeline statistics directly from the episodes.

    ``fires`` counts every episode; ``resolved`` counts the episodes that ended
    *before* the window end (one still open at the end is not resolved);
    ``flaps`` counts episodes whose start is within ``FLAP_GAP_MINUTES`` of the
    previous episode's end.  Episodes arrive in start order.

    The computation is deliberately not delegated to
    ``alert_tuner.live.summarize_episodes``: that helper is built for step-sampled
    ``ALERTS`` series.  Both use the same 30-minute flap window
    (``alert_tuner.live.FLAP_WINDOW_SECONDS``); episode boundaries here are exact
    (not samples), so resolved/flaps need no step arithmetic.
    """
    ordered = sorted((start, end) for start, end in episodes if end >= start)
    fires = len(ordered)
    resolved = sum(1 for _, end in ordered if end < horizon)
    flaps = sum(
        1
        for (_, previous_end), (start, _) in zip(ordered, ordered[1:], strict=False)
        if start - previous_end < FLAP_GAP_MINUTES
    )
    mean_duration = (
        round(sum(end - start for start, end in ordered) / fires, 1) if fires else 0.0
    )
    last_start = EPISODE_EPOCH + timedelta(minutes=ordered[-1][0]) if ordered else None
    return {
        "fires": fires,
        "resolved": resolved,
        "flaps": flaps,
        "mean_fire_duration_minutes": mean_duration,
        "last_episode_start": last_start,
    }


def summarise_stats(timeline: Timeline) -> dict[str, Any]:
    """The computed statistics of a timeline, in ``stats_30d`` field names."""
    horizon = timeline.window_days * MINUTES_PER_DAY
    computed = summarise(timeline.episodes, horizon)
    return {
        "window_days": timeline.window_days,
        "fires": computed["fires"],
        "resolved": computed["resolved"],
        "flaps": computed["flaps"],
        "mean_fire_duration_minutes": computed["mean_fire_duration_minutes"],
        "distinct_series": timeline.series,
    }


def last_fired_iso(reference: datetime, horizon: float, last_start: datetime | None) -> str | None:
    """ISO ``Z`` of the last episode start, offset from the reference midnight."""
    if last_start is None:
        return None
    minutes_in = (last_start - EPISODE_EPOCH).total_seconds() / 60.0
    return format_timestamp(reference - timedelta(minutes=horizon - minutes_in))


# ---------------------------------------------------------------------------
# Ambiguity
# ---------------------------------------------------------------------------


def flap_ratio(stats: dict[str, Any]) -> float | None:
    fires = stats["fires"]
    return stats["flaps"] / fires if fires else None


def fires_per_day(stats: dict[str, Any]) -> float:
    window = stats["window_days"]
    return stats["fires"] / window if window else 0.0


def ambiguity_reason(process: str, stats: dict[str, Any]) -> str | None:
    """Why a record cannot be classified unambiguously, or ``None``."""
    classification = PROCESS_CLASSES[process]
    ratio = flap_ratio(stats)
    if ratio is not None and AMBIGUOUS_RATIO_LOW <= ratio <= AMBIGUOUS_RATIO_HIGH:
        return "flap-ratio-band"
    if classification == "flapping" and (ratio is None or ratio < AMBIGUOUS_RATIO_HIGH):
        return "flapping-low-flaps"
    if classification == "noisy" and ratio is not None and ratio > AMBIGUOUS_RATIO_LOW:
        return "noisy-high-flaps"
    if classification == "healthy" and fires_per_day(stats) > AMBIGUOUS_RATE_PER_DAY:
        return "healthy-high-rate"
    return None


def is_ambiguous(process: str, stats: dict[str, Any]) -> bool:
    return ambiguity_reason(process, stats) is not None


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _paging(record_rng: random.Random, fires: int) -> tuple[Any, Any, Any]:
    """Paging fields: mostly unknown (null), otherwise small consistent numbers."""
    if record_rng.random() < PAGING_NULL_PROB:
        return None, None, None
    paged = record_rng.randint(0, min(3, fires))
    true_positives = record_rng.randint(0, paged)
    false_positive_rate = round(1.0 - true_positives / paged, 2) if paged else 0.0
    return paged, true_positives, false_positive_rate


def build_record(
    rule: dict[str, Any],
    rule_id: str,
    process: str,
    index: int,
    *,
    seed: int,
    reference: datetime,
    timeline: Timeline | None = None,
) -> dict[str, Any]:
    """Simulate one alert timeline, compute its statistics and label it by process.

    When ``timeline`` is given (tests, replay) it is used instead of simulating.
    """
    record_rng = random.Random(f"{seed}|{process}|{rule_id}")
    classification = PROCESS_CLASSES[process]
    if timeline is None:
        timeline = run_process_model(record_rng, process, 0.0)

    window_days = timeline.window_days
    series = timeline.series
    horizon = window_days * MINUTES_PER_DAY
    computed = summarise(timeline.episodes, horizon)

    fires = computed["fires"]
    paged, true_positives, false_positive_rate = _paging(record_rng, fires)
    silences = (
        0 if record_rng.random() < SILENCES_ZERO_PROB else record_rng.randint(1, SILENCES_MAX)
    )
    ack_notes = (
        [] if record_rng.random() < ACK_NOTES_EMPTY_PROB else [record_rng.choice(GENERIC_ACK_NOTES)]
    )

    stats = {
        "window_days": window_days,
        "fires": fires,
        "resolved": computed["resolved"],
        "flaps": computed["flaps"],
        "paged_incidents": paged,
        "true_positive_incidents": true_positives,
        "false_positive_rate": false_positive_rate,
        "mean_fire_duration_minutes": computed["mean_fire_duration_minutes"],
        "silences": silences,
        "distinct_series": series,
        "last_fired": last_fired_iso(reference, horizon, computed["last_episode_start"]),
    }

    scenario_id = slugify(f"sim-{process}-{index:03d}-{rule_id}")
    metadata: dict[str, Any] = {
        "scenario_id": scenario_id,
        "expected_classification": classification,
        "expected_action": EXPECTED_ACTIONS[classification],
        "process": process,
        "source": SOURCE,
        "rule_id": rule_id,
        "flap_ratio": None if fires == 0 else round(stats["flaps"] / fires, 3),
        "fires_per_day": round(stats["fires"] / window_days, 3) if window_days else 0.0,
    }
    reason = ambiguity_reason(process, stats)
    if reason is not None:
        metadata["ambiguous"] = True
        metadata["ambiguity_reason"] = reason
    else:
        metadata["ambiguous"] = False

    return {
        "id": scenario_id,
        "input": {
            "alert_rule": copy.deepcopy(rule),
            "stats_30d": {key: stats[key] for key in STATS_KEYS},
            "ack_notes": ack_notes,
        },
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def check_record(record: dict[str, Any], *, allow_ambiguous: bool = False) -> list[str]:
    """Return validation problems for one output record (empty when clean).

    Every record must satisfy the shared invariants (three input keys, the exact
    ``STATS_KEYS`` order, ``flaps <= fires``, ``last_fired`` null iff
    ``fires == 0``, window inside ``[MIN_WINDOW_DAYS, MAX_WINDOW_DAYS]``), which
    catches an edit to the alert rule or the statistics.  Unless
    ``allow_ambiguous`` (``--keep-ambiguous``), an ambiguous label is a problem.
    """
    problems = shared_problems(record)
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    process = metadata.get("process")
    if process in PROCESS_CLASSES:
        classification = PROCESS_CLASSES[process]
        if metadata.get("expected_classification") != classification:
            problems.append(
                f"{record.get('id')}: expected_classification does not match "
                f"process {process!r}"
            )
        elif metadata.get("expected_action") != EXPECTED_ACTIONS[classification]:
            problems.append(f"{record.get('id')}: expected_action does not match the class")
    record_input = record.get("input")
    stats = record_input.get("stats_30d") if isinstance(record_input, dict) else None
    if (
        not allow_ambiguous
        and isinstance(stats, dict)
        and process in PROCESS_CLASSES
        and is_ambiguous(process, stats)
    ):
        problems.append(
            f"{record.get('id')}: ambiguous record in a set that dropped ambiguous ones"
        )
    return problems


def shared_problems(record: dict[str, Any]) -> list[str]:
    """The hard-eval record invariants plus the process metadata check."""
    record_id = record.get("id")
    problems: list[str] = []

    record_input = record.get("input")
    metadata = record.get("metadata")
    if not isinstance(record_input, dict) or not isinstance(metadata, dict):
        return [f"{record_id}: missing input or metadata object"]
    stats = record_input.get("stats_30d")
    if not isinstance(stats, dict):
        return [f"{record_id}: missing input.stats_30d object"]

    if set(record_input) != REQUIRED_INPUT_KEYS:
        problems.append(f"{record_id}: input keys must be {sorted(REQUIRED_INPUT_KEYS)}")

    fires = stats.get("fires")
    flaps = stats.get("flaps")
    window_days = stats.get("window_days")
    last_fired = stats.get("last_fired")

    fires_ok = isinstance(fires, int) and not isinstance(fires, bool) and fires >= 0
    flaps_ok = isinstance(flaps, int) and not isinstance(flaps, bool) and flaps >= 0
    if not fires_ok:
        problems.append(f"{record_id}: fires must be an int >= 0, got {fires!r}")
    if not flaps_ok:
        problems.append(f"{record_id}: flaps must be an int >= 0, got {flaps!r}")
    if fires_ok and flaps_ok and flaps > fires:
        problems.append(f"{record_id}: flaps {flaps} > fires {fires}")
    if fires_ok and (last_fired is None) != (fires == 0):
        problems.append(f"{record_id}: last_fired must be null iff fires == 0")
    if (
        isinstance(window_days, bool)
        or not isinstance(window_days, (int, float))
        or not MIN_WINDOW_DAYS <= float(window_days) <= MAX_WINDOW_DAYS
    ):
        problems.append(
            f"{record_id}: window_days must be a number in "
            f"[{MIN_WINDOW_DAYS}, {MAX_WINDOW_DAYS}], got {window_days!r}"
        )
    if metadata.get("process") not in PROCESS_CLASSES:
        problems.append(f"{record_id}: unknown process {metadata.get('process')!r}")
    return problems


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def rule_id(rule: dict[str, Any]) -> str:
    """Same rule id as ``make_hard_eval``: alert name plus the first 80 expr chars."""
    return slugify(f"{rule.get('alert', '')}-{str(rule.get('expr', ''))[:80]}")


def build_process_records(
    rules: list[dict[str, Any]],
    process: str,
    *,
    per_process: int,
    seed: int,
    reference: datetime,
    keep_ambiguous: bool,
) -> tuple[list[dict[str, Any]], Counts]:
    """Simulate up to ``MAX_ATTEMPTS * per_process`` records and keep the clean ones.

    Rules are drawn round-robin, so a rule appears at most once per process until
    the pool wraps; each attempt uses its own seed so a repeated rule gets a new
    timeline and a process can still refill after drops.  Ambiguity is decided on
    the *computed* statistics, before any field is redrawn, so dropping cannot
    change a kept record: attempt 1 is used whenever it fills the quota.
    """
    kept: list[dict[str, Any]] = []
    generated = 0
    for _attempt in range(MAX_ATTEMPTS):
        for _ in range(per_process):
            rule = rules[generated % len(rules)]
            rid = rule_id(rule)
            timeline = run_process_model(
                random.Random(f"{seed}|{process}|{rid}"), process, 0.0
            )
            generated += 1
            if not keep_ambiguous and is_ambiguous(process, summarise_stats(timeline)):
                continue
            if len(kept) < per_process:
                kept.append(
                    build_record(
                        rule,
                        rid,
                        process,
                        generated - 1,
                        seed=seed,
                        reference=reference,
                        timeline=timeline,
                    )
                )
        if len(kept) >= per_process:
            break

    counts = Counts(
        requested=per_process,
        generated=generated,
        dropped=generated - len(kept),
        kept=len(kept),
    )
    return kept, counts


def build_records(
    rules: list[dict[str, Any]],
    *,
    per_process: int,
    seed: int,
    reference: datetime,
    keep_ambiguous: bool,
) -> tuple[list[dict[str, Any]], dict[str, Counts]]:
    """Build every process's records; ids are made unique across processes."""
    records: list[dict[str, Any]] = []
    counts: dict[str, Counts] = {}
    seen_ids: set[str] = set()
    for process in PROCESS_ORDER:
        process_records, process_counts = build_process_records(
            rules,
            process,
            per_process=per_process,
            seed=seed,
            reference=reference,
            keep_ambiguous=keep_ambiguous,
        )
        for record in process_records:
            base_id = record["id"]
            unique_id = base_id
            suffix = 2
            while unique_id in seen_ids:
                unique_id = f"{base_id}-{suffix}"
                suffix += 1
            seen_ids.add(unique_id)
            record["id"] = unique_id
            record["metadata"]["scenario_id"] = unique_id
        records.extend(process_records)
        counts[process] = process_counts
    return records, counts


def format_counts(counts: dict[str, Counts]) -> list[str]:
    header = (
        f"{'process':<16}{'class':<10}"
        f"{'requested':>10}{'generated':>11}{'dropped':>9}{'kept':>7}"
    )
    lines = [header, "-" * len(header)]
    for process in PROCESS_ORDER:
        process_counts = counts[process]
        lines.append(
            f"{process:<16}{PROCESS_CLASSES[process]:<10}"
            f"{process_counts.requested:>10}{process_counts.generated:>11}"
            f"{process_counts.dropped:>9}{process_counts.kept:>7}"
        )
    lines.append("-" * len(header))
    totals = [
        sum(getattr(counts[process], field) for process in PROCESS_ORDER)
        for field in ("requested", "generated", "dropped", "kept")
    ]
    lines.append(f"{'total':<26}{totals[0]:>10}{totals[1]:>11}{totals[2]:>9}{totals[3]:>7}")
    per_class = Counter(
        PROCESS_CLASSES[process]
        for process in PROCESS_ORDER
        for _ in range(counts[process].kept)
    )
    for classification in ("healthy", "flapping", "noisy", "dead"):
        lines.append(f"{'':<26}{classification:<10}{per_class.get(classification, 0):>7}")
    return lines


def shortfalls(counts: dict[str, Counts]) -> list[str]:
    return [
        f"{process}: kept {counts[process].kept} of {counts[process].requested}"
        for process in PROCESS_ORDER
        if counts[process].kept < counts[process].requested
    ]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        reference = _parse_reference(args.reference_date)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        rules, per_file = load_rules(args.rule_files)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"seed={args.seed} reference_date={reference.date().isoformat()} "
        f"per_process={args.per_process} keep_ambiguous={args.keep_ambiguous}"
    )
    for path, count in per_file.items():
        print(f"  {path}: {count} unique rule(s)")
    print(f"rule pool: {len(rules)} unique rule(s)")

    if not rules:
        print("error: no alert rules found in --rules files", file=sys.stderr)
        return 2
    if args.per_process > len(rules):
        print(
            f"  note: --per-process {args.per_process} > {len(rules)} rule(s); "
            "rules repeat within a process",
            file=sys.stderr,
        )

    records, counts = build_records(
        rules,
        per_process=args.per_process,
        seed=args.seed,
        reference=reference,
        keep_ambiguous=args.keep_ambiguous,
    )

    issues: list[str] = []
    for record in records:
        issues.extend(check_record(record, allow_ambiguous=args.keep_ambiguous))
    if issues:
        print(f"Sim evalset failed validation ({len(issues)} issue(s)):", file=sys.stderr)
        for issue in issues[:20]:
            print(f"  - {issue}", file=sys.stderr)
        return 2

    print()
    print("\n".join(format_counts(counts)))
    for line in shortfalls(counts):
        print(f"  shortfall: {line}", file=sys.stderr)

    if args.dry_run:
        for process in PROCESS_ORDER:
            samples = [r for r in records if r["metadata"]["process"] == process]
            print(f"\n{process} samples:")
            for sample in samples[:SAMPLES_PER_PROCESS]:
                print(json.dumps(sample, ensure_ascii=False))
        print(f"\nDry run: {len(records)} record(s) built and validated, nothing written.")
        return 0

    if args.out is None:
        print("error: --out is required unless --dry-run is set", file=sys.stderr)
        return 2
    write_jsonl(args.out, records)
    print(f"\nwrote {len(records)} sim eval records -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
