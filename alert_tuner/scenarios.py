"""Synthetic, deterministic Prometheus alert scenarios.

Each scenario combines a realistic alerting rule, 30 days of firing statistics,
and on-call ack notes.  Ground truth lives in ``metadata`` and is never part of
the model input.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from alert_tuner.io import slugify

CLASSES = ("flapping", "noisy", "dead", "healthy")
SERVICES = (
    "api-gateway",
    "checkout",
    "search-indexer",
    "billing-worker",
    "notifications",
    "auth-service",
)
ENVIRONMENTS = ("prod", "staging", "canary")
REGIONS = ("us-east-1", "eu-west-1", "ap-southeast-2")
SLO_TIERS = ("gold", "silver", "bronze")

EXPECTED_ACTIONS = {
    "flapping": "tune_rule",
    "noisy": "tune_rule",
    "dead": "tune_rule",
    "healthy": "noop",
}
DIFFICULTY = {
    "flapping": "medium",
    "noisy": "medium",
    "dead": "hard",
    "healthy": "easy",
}


@dataclass(frozen=True)
class MetricTemplate:
    key: str
    alert: str
    team: str
    summary: str
    description: str
    exprs: Mapping[str, str]
    for_durations: Mapping[str, str]
    severities: Mapping[str, str]


METRICS: tuple[MetricTemplate, ...] = (
    MetricTemplate(
        key="cpu",
        alert="HighCPUUsage",
        team="compute-platform",
        summary="CPU saturation on $SERVICE",
        description="Container CPU usage for $SERVICE in $ENV is above 90% of its limit.",
        exprs={
            "healthy": (
                'sum by (namespace, pod) (rate(container_cpu_usage_seconds_total'
                '{namespace="$SERVICE", container!="", container!="POD"}[5m])) / '
                'sum by (namespace, pod) (kube_pod_container_resource_limits'
                '{namespace="$SERVICE", resource="cpu"}) > 0.9'
            ),
            "flapping": (
                'sum by (namespace, pod) (rate(container_cpu_usage_seconds_total'
                '{namespace="$SERVICE", container!=""}[1m])) / '
                'sum by (namespace, pod) (kube_pod_container_resource_limits'
                '{namespace="$SERVICE", resource="cpu"}) > 0.88'
            ),
            "noisy": (
                'sum by (pod) (rate(container_cpu_usage_seconds_total'
                '{namespace="$SERVICE"}[2m])) > 0.6'
            ),
            "dead": (
                'sum by (pod) (rate(container_cpu_usage_seconds_total'
                '{namespace="$SERVICE", cpu="total"}[5m])) > 0.9'
            ),
        },
        for_durations={
            "healthy": "15m",
            "flapping": "0m",
            "noisy": "2m",
            "dead": "5m",
        },
        severities={
            "healthy": "warning",
            "flapping": "warning",
            "noisy": "critical",
            "dead": "warning",
        },
    ),
    MetricTemplate(
        key="memory",
        alert="HighMemoryUsage",
        team="compute-platform",
        summary="Memory pressure on $SERVICE",
        description=(
            "Container memory working set for $SERVICE in $ENV is above 90% of its limit."
        ),
        exprs={
            "healthy": (
                'sum by (namespace, pod) (container_memory_working_set_bytes'
                '{namespace="$SERVICE", container!=""}) / '
                'sum by (namespace, pod) (kube_pod_container_resource_limits'
                '{namespace="$SERVICE", resource="memory"}) > 0.9'
            ),
            "flapping": (
                'sum by (namespace, pod) (container_memory_working_set_bytes'
                '{namespace="$SERVICE", container!=""}) / '
                'sum by (namespace, pod) (kube_pod_container_resource_limits'
                '{namespace="$SERVICE", resource="memory"}) > 0.88'
            ),
            "noisy": (
                'sum(container_memory_working_set_bytes{namespace="$SERVICE"}) > 2e9'
            ),
            "dead": (
                'sum by (pod) (container_memory_working_set_byte'
                '{namespace="$SERVICE"}) > 1e9'
            ),
        },
        for_durations={
            "healthy": "10m",
            "flapping": "0m",
            "noisy": "5m",
            "dead": "5m",
        },
        severities={
            "healthy": "warning",
            "flapping": "warning",
            "noisy": "warning",
            "dead": "warning",
        },
    ),
    MetricTemplate(
        key="http_5xx",
        alert="HighHTTP5xxRate",
        team="edge-platform",
        summary="Elevated 5xx rate on $SERVICE",
        description="The 5xx ratio for $SERVICE in $ENV exceeded the 2% error budget.",
        exprs={
            "healthy": (
                'sum by (cluster, job) (rate(http_requests_total'
                '{job="$SERVICE", cluster="$REGION", code=~"5.."}[5m])) / '
                "clamp_min(sum by (cluster, job) (rate(http_requests_total"
                '{job="$SERVICE", cluster="$REGION"}[5m])), 1) > 0.02'
            ),
            "flapping": (
                'sum by (cluster, job) (rate(http_requests_total'
                '{job="$SERVICE", cluster="$REGION", code=~"5.."}[1m])) / '
                "clamp_min(sum by (cluster, job) (rate(http_requests_total"
                '{job="$SERVICE", cluster="$REGION"}[1m])), 1) > 0.01'
            ),
            "noisy": (
                'sum by (job) (rate(http_requests_total'
                '{job="$SERVICE", code=~"5.."}[5m])) > 2'
            ),
            "dead": (
                'sum(rate(http_requests_total'
                '{job="$SERVICE", cluster="$REGION", code=~"5xx"}[5m])) > 5'
            ),
        },
        for_durations={
            "healthy": "10m",
            "flapping": "0m",
            "noisy": "5m",
            "dead": "5m",
        },
        severities={
            "healthy": "critical",
            "flapping": "warning",
            "noisy": "critical",
            "dead": "critical",
        },
    ),
    MetricTemplate(
        key="latency_p99",
        alert="HighP99Latency",
        team="app-platform",
        summary="High p99 latency on $SERVICE",
        description="p99 request latency for $SERVICE in $ENV is above 1.5s.",
        exprs={
            "healthy": (
                "histogram_quantile(0.99, sum by (le, job) (rate("
                'http_request_duration_seconds_bucket{job="$SERVICE", '
                'cluster="$REGION"}[5m]))) > 1.5'
            ),
            "flapping": (
                "histogram_quantile(0.99, sum by (le, job) (rate("
                'http_request_duration_seconds_bucket{job="$SERVICE", '
                'cluster="$REGION"}[1m]))) > 1.2'
            ),
            "noisy": (
                "histogram_quantile(0.99, sum by (le, job) (rate("
                'http_request_duration_seconds_bucket{job="$SERVICE", '
                'cluster="$REGION", route=~".*"}[30s]))) > 0.35'
            ),
            "dead": (
                "histogram_quantile(0.99, sum by (le, job) (rate("
                'http_request_duration_seconds_bucket{job="$SERVICE", '
                'cluster="$REGION", quantile="0.99"}[5m]))) > 1.5'
            ),
        },
        for_durations={
            "healthy": "15m",
            "flapping": "0m",
            "noisy": "5m",
            "dead": "5m",
        },
        severities={
            "healthy": "warning",
            "flapping": "warning",
            "noisy": "critical",
            "dead": "warning",
        },
    ),
    MetricTemplate(
        key="pod_restarts",
        alert="PodRestartLoop",
        team="reliability",
        summary="Pod restart loop on $SERVICE",
        description="Pods for $SERVICE in $ENV are restarting repeatedly.",
        exprs={
            "healthy": (
                'increase(kube_pod_container_status_restarts_total'
                '{namespace="$SERVICE"}[30m]) > 3'
            ),
            "flapping": (
                'rate(kube_pod_container_status_restarts_total'
                '{namespace="$SERVICE"}[2m]) > 0'
            ),
            "noisy": (
                'kube_pod_container_status_restarts_total{namespace="$SERVICE"} > 0'
            ),
            "dead": (
                'increase(kube_pod_container_status_restart_total'
                '{namespace="$SERVICE"}[30m]) > 5'
            ),
        },
        for_durations={
            "healthy": "5m",
            "flapping": "0m",
            "noisy": "5m",
            "dead": "5m",
        },
        severities={
            "healthy": "warning",
            "flapping": "warning",
            "noisy": "critical",
            "dead": "warning",
        },
    ),
    MetricTemplate(
        key="queue_lag",
        alert="QueueLagHigh",
        team="data-platform",
        summary="Consumer lag on $SERVICE",
        description="Consumer lag for $SERVICE in $ENV is above the safe backlog threshold.",
        exprs={
            "healthy": (
                "max by (consumergroup, topic) (kafka_consumergroup_lag"
                '{namespace="$SERVICE", cluster="$REGION"}) > 10000'
            ),
            "flapping": (
                "max_over_time(kafka_consumergroup_lag"
                '{namespace="$SERVICE", cluster="$REGION"}[1m]) > 1500'
            ),
            "noisy": (
                'sum(kafka_consumergroup_lag{namespace="$SERVICE", '
                'cluster="$REGION"}) > 100'
            ),
            "dead": (
                "max by (consumergroup) (kafka_consumer_group_lag"
                '{namespace="$SERVICE", cluster="$REGION"}) > 5000'
            ),
        },
        for_durations={
            "healthy": "15m",
            "flapping": "0m",
            "noisy": "5m",
            "dead": "5m",
        },
        severities={
            "healthy": "warning",
            "flapping": "warning",
            "noisy": "critical",
            "dead": "warning",
        },
    ),
)

_CLASS_STATS: dict[str, dict[str, tuple[float, float]]] = {
    "healthy": {
        "fires": (4, 18),
        "flaps": (0, 2),
        "paged_ratio": (0.5, 1.0),
        "tp_ratio": (0.8, 1.0),
        "duration": (6.0, 30.0),
        "silences": (0, 1),
        "series": (1, 4),
        "recency_hours": (1, 72),
    },
    "flapping": {
        "fires": (140, 750),
        "flaps": (40, 400),
        "paged_ratio": (0.05, 0.3),
        "tp_ratio": (0.3, 0.65),
        "duration": (1.0, 5.0),
        "silences": (1, 6),
        "series": (6, 30),
        "recency_hours": (1, 48),
    },
    "noisy": {
        "fires": (250, 1500),
        "flaps": (0, 6),
        "paged_ratio": (0.15, 0.6),
        "tp_ratio": (0.03, 0.3),
        "duration": (3.0, 20.0),
        "silences": (4, 22),
        "series": (8, 50),
        "recency_hours": (1, 96),
    },
    "dead": {
        "fires": (0, 0),
        "flaps": (0, 0),
        "paged_ratio": (0.0, 1.0),
        "tp_ratio": (0.0, 0.0),
        "duration": (0.0, 3.0),
        "silences": (0, 1),
        "series": (0, 1),
        "recency_hours": (0, 0),
    },
}

_ACK_NOTES: dict[str, tuple[str, ...]] = {
    "flapping": (
        "Paged four times overnight; each time the graph had already recovered "
        "before I opened the dashboard.",
        "Fires when $SERVICE has a short deploy spike in $ENV; it clears itself "
        "in under two minutes.",
        "Acked and closed as flapping after the third page. No customer impact observed.",
        "Same alert fired six times during the $ENV batch window and cleared each time.",
        "The rule has no `for` duration, so every one-minute blip becomes a page.",
    ),
    "noisy": (
        "Acked without action: this is the nightly $SERVICE batch job and is expected in $ENV.",
        "We silence this every morning; the threshold is far too tight for normal traffic.",
        "Paged three times in one shift for a single slow request. No SLO burn.",
        "This fires on every canary rollout and never corresponds to a real incident.",
        "Runbook says to ignore unless it stays firing for 30 minutes.",
        "Raw counts page us during peak traffic even when the error ratio is below 0.1%.",
    ),
    "dead": (
        "Can't remember the last time this alert fired; the dashboard metric "
        "was renamed last quarter.",
        "No pages in months. The expression references a label that no longer exists.",
        "Rule is enabled but the series is always empty; it has never paged this team.",
        "We only found out this was broken during the last game day.",
        "The exporter was migrated and the old metric name was never updated.",
    ),
    "healthy": (
        "Confirmed real customer impact; this paged the right on-call and matched the SLO burn.",
        "Caught a live incident in $ENV and the runbook link was accurate.",
        "Pages are rare but actionable; no changes requested.",
        "This alert corresponded to a real outage and was acked by the service owner.",
    ),
}

_NOTE_COUNTS: dict[str, tuple[int, int]] = {
    "flapping": (1, 3),
    "noisy": (1, 3),
    "dead": (0, 2),
    "healthy": (1, 2),
}


def _render(text: str, *, service: str, environment: str, region: str) -> str:
    return (
        text.replace("$SERVICE", service)
        .replace("$ENV", environment)
        .replace("$REGION", region)
    )


def _iso(timestamp: datetime) -> str:
    return timestamp.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stats_for(
    rng: random.Random,
    classification: str,
    reference: datetime,
) -> dict[str, Any]:
    params = _CLASS_STATS[classification]
    fires = rng.randint(*params["fires"])
    paged = min(fires, max(0, round(fires * rng.uniform(*params["paged_ratio"]))))
    true_positives = min(
        paged, max(0, round(paged * rng.uniform(*params["tp_ratio"])))
    )
    false_positive_rate = (
        round(1.0 - (true_positives / paged), 2) if paged else 0.0
    )

    if classification == "dead":
        if fires == 0 or rng.random() < 0.5:
            last_fired: str | None = None
        else:
            last_fired = _iso(
                reference - timedelta(days=rng.randint(60, 240), hours=rng.randint(0, 23))
            )
    else:
        last_fired = _iso(
            reference - timedelta(minutes=rng.randint(5, int(params["recency_hours"][1] * 60)))
        )

    resolved = max(0, fires - (1 if fires and rng.random() < 0.2 else 0))

    return {
        "window_days": 30,
        "fires": fires,
        "resolved": resolved,
        "flaps": min(fires, rng.randint(*params["flaps"])),
        "paged_incidents": paged,
        "true_positive_incidents": true_positives,
        "false_positive_rate": false_positive_rate,
        "mean_fire_duration_minutes": round(rng.uniform(*params["duration"]), 1),
        "silences": rng.randint(*params["silences"]),
        "distinct_series": rng.randint(*params["series"]),
        "last_fired": last_fired,
    }


def _ack_notes(
    rng: random.Random,
    classification: str,
    *,
    service: str,
    environment: str,
) -> list[str]:
    pool = _ACK_NOTES[classification]
    low, high = _NOTE_COUNTS[classification]
    count = rng.randint(low, high)
    if count == 0:
        return []
    chosen = rng.sample(pool, k=min(count, len(pool)))
    return [_render(note, service=service, environment=environment, region="") for note in chosen]


def _build_scenario(
    classification: str,
    metric: MetricTemplate,
    service: str,
    environment: str,
    region: str,
    tier: str,
    *,
    seed: int,
    reference: datetime,
) -> dict[str, Any]:
    scenario_key = (
        f"{seed}|{classification}|{metric.key}|{service}|{environment}|{region}|{tier}"
    )
    rng = random.Random(scenario_key)
    scenario_id = slugify(
        f"{classification}-{metric.key}-{service}-{environment}-{region}-{tier}"
    )

    alert_rule = {
        "alert": metric.alert,
        "expr": _render(
            metric.exprs[classification],
            service=service,
            environment=environment,
            region=region,
        ),
        "for": metric.for_durations[classification],
        "labels": {
            "severity": metric.severities[classification],
            "team": metric.team,
            "service": service,
            "environment": environment,
            "cluster": region,
            "slo_tier": tier,
        },
        "annotations": {
            "summary": _render(
                metric.summary, service=service, environment=environment, region=region
            ),
            "description": _render(
                metric.description, service=service, environment=environment, region=region
            ),
            "runbook_url": f"https://runbooks.internal.example/{metric.team}/{metric.key}",
        },
    }

    return {
        "id": scenario_id,
        "input": {
            "alert_rule": alert_rule,
            "stats_30d": _stats_for(rng, classification, reference),
            "ack_notes": _ack_notes(
                rng,
                classification,
                service=service,
                environment=environment,
            ),
        },
        "metadata": {
            "scenario_id": scenario_id,
            "category": metric.key,
            "expected_classification": classification,
            "expected_action": EXPECTED_ACTIONS[classification],
            "difficulty": DIFFICULTY[classification],
            "source": "synthetic",
        },
    }


def _distribute(total: int) -> dict[str, int]:
    base, remainder = divmod(total, len(CLASSES))
    return {
        classification: base + (1 if index < remainder else 0)
        for index, classification in enumerate(CLASSES)
    }


def _pool(classification: str, seed: int) -> list[tuple[MetricTemplate, str, str, str, str]]:
    candidates = [
        (metric, service, environment, region, tier)
        for metric in METRICS
        for service in SERVICES
        for environment in ENVIRONMENTS
        for region in REGIONS
        for tier in SLO_TIERS
    ]
    rng = random.Random(f"{seed}:{classification}")
    rng.shuffle(candidates)
    return candidates


def build_splits(
    train_count: int,
    eval_count: int,
    *,
    seed: int = 42,
    reference_date: datetime | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build disjoint train/eval splits with balanced defect classes.

    Candidate pools are shuffled per class; eval takes the tail of each pool and
    train takes the head, so the two sets can never overlap.
    """
    if train_count < 0 or eval_count < 0:
        raise ValueError("train_count and eval_count must be non-negative")

    reference = reference_date or datetime.now(UTC)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=UTC)

    train_targets = _distribute(train_count)
    eval_targets = _distribute(eval_count)
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []

    for classification in CLASSES:
        pool = _pool(classification, seed)
        n_train = train_targets[classification]
        n_eval = eval_targets[classification]
        if n_train + n_eval > len(pool):
            raise ValueError(
                f"Not enough unique {classification} scenarios: requested "
                f"{n_train + n_eval}, capacity is {len(pool)}. Lower the counts or raise the seed."
            )

        # Train uses the head, eval uses the tail: disjoint by construction.
        for candidate in pool[:n_train]:
            train.append(
                _build_scenario(
                    classification, *candidate, seed=seed, reference=reference
                )
            )
        if n_eval:
            for candidate in pool[len(pool) - n_eval :]:
                eval_.append(
                    _build_scenario(
                        classification, *candidate, seed=seed, reference=reference
                    )
                )

    return train, eval_


__all__ = [
    "CLASSES",
    "ENVIRONMENTS",
    "EXPECTED_ACTIONS",
    "METRICS",
    "REGIONS",
    "SERVICES",
    "SLO_TIERS",
    "build_splits",
]
