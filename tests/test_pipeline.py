"""Tests for the model -> patch -> checks -> replay -> bundle -> dry-run flow.

Every test is offline: a fake ``chat``, a fake replay ``fetch``, a throwaway
``tmp_path`` GitOps repository and a fake ``promtool`` (a script on a temporary
PATH, or a monkeypatched runner).  No test writes to a real repository.
"""

from __future__ import annotations

import json
import os
import stat
import urllib.parse
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from alert_tuner import gitops, pipeline, prs
from alert_tuner.pipeline import (
    AlertRecord,
    InputError,
    ModelUnreachable,
    Runner,
    SampleInvalid,
    UnstableClass,
    build_bundle,
    embedded_rules_documents,
    load_records,
    make_chat,
    promtool_check,
    propose,
    render_issue,
    sample_temperatures,
    select_records,
    to_alert_record,
    utc_timestamp,
)
from alert_tuner.replay import ReplayError, StepTooFine

RULES_GLOB = "manifests/base/monitoring/rules/*.yaml"
ALERT = "ContainerMemoryNearLimit"
SECOND_ALERT = "PodStuckPending"

NOW = datetime(2026, 11, 27, 12, 0, 0, tzinfo=UTC)

# A ConfigMap-style rules file: the shape the real GitOps repo uses.
RULES_FILE = f"""\
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-rules
  namespace: monitoring
data:
  workloads.yml: |
    groups:
      - name: workloads
        rules:
          - alert: {ALERT}
            expr: container_memory_working_set_bytes > 1e9
            for: 10m
            labels:
              severity: warning
          - alert: {SECOND_ALERT}
            expr: kube_pod_status_phase{{phase="Pending"}} == 1
            for: 15m
            labels:
              severity: warning
"""

# A second file that also declares the alert, which makes the name ambiguous.
AMBIGUOUS_FILE = f"""\
apiVersion: v1
kind: ConfigMap
metadata:
  name: duplicate-rules
data:
  duplicate.yml: |
    groups:
      - name: duplicate
        rules:
          - alert: {ALERT}
            expr: up == 0
            for: 5m
            labels:
              severity: critical
"""

OLD_EXPR = "container_memory_working_set_bytes > 1e9"
NEW_EXPR = "container_memory_working_set_bytes > 2e9"
PENDING_EXPR = 'kube_pod_status_phase{phase="Pending"} == 1'


# --------------------------------------------------------------------------- #
# Fixtures and fakes
# --------------------------------------------------------------------------- #


def make_repo(tmp_path: Path, *, extra_file: str | None = None) -> Path:
    """A throwaway GitOps repo with one rules ConfigMap."""
    repo = tmp_path / "gitops"
    path = repo / "manifests" / "base" / "monitoring" / "rules" / "workloads.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(RULES_FILE, encoding="utf-8", newline="")
    if extra_file is not None:
        extra = repo / "manifests" / "base" / "monitoring" / "rules" / "extra.yaml"
        extra.write_text(extra_file, encoding="utf-8", newline="")
    return repo


def rules_path(repo: Path) -> Path:
    return repo / "manifests" / "base" / "monitoring" / "rules" / "workloads.yaml"


def make_input(
    *,
    alert: str = ALERT,
    fires: int = 812,
    window_days: float | None = 30,
    expr: str = OLD_EXPR,
    for_duration: str = "10m",
    distinct_series: int | None = 24,
) -> dict[str, Any]:
    """One live-inputs record (fictional data)."""
    stats: dict[str, Any] = {
        "window_days": window_days,
        "fires": fires,
        "resolved": max(fires - 2, 0),
        "flaps": 4,
        "silences": 3,
        "mean_fire_duration_minutes": 8.4,
        "distinct_series": distinct_series,
        "last_fired": "2026-11-26T09:12:00Z",
    }
    if window_days is None:
        del stats["window_days"]
    return {
        "id": f"record-{alert}",
        "input": {
            "alert_rule": {
                "alert": alert,
                "expr": expr,
                "for": for_duration,
                "labels": {"severity": "warning", "team": "platform"},
                "annotations": {"summary": "a fictional alert"},
            },
            "stats_30d": stats,
            "ack_notes": ["Acked without action: nightly batch job."],
        },
        "metadata": {"scenario_id": f"scenario-{alert}"},
    }


def response(
    classification: str = "noisy",
    *,
    expr: str = NEW_EXPR,
    for_duration: str = "15m",
    severity: str = "warning",
    action: str = "tune_rule",
    diagnosis: str = "Raw working-set bytes page on every GC spike.",
    patch: dict[str, Any] | None = None,
) -> str:
    """A valid model response as JSON text."""
    if patch is None:
        patch = {"expr": expr, "for": for_duration, "severity": severity}
    return json.dumps(
        {
            "classification": classification,
            "action": action,
            "diagnosis": diagnosis,
            "patch": patch,
        }
    )


class FakeChat:
    """Records every call and returns queued texts (or one fixed text)."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[tuple[list[dict[str, str]], float]] = []

    def __call__(self, messages: Any, temperature: float) -> str:
        self.calls.append(([dict(message) for message in messages], temperature))
        if not self.texts:
            raise AssertionError("FakeChat ran out of responses")
        if len(self.texts) == 1:
            return self.texts[0]
        return self.texts.pop(0)


def _minutes(start: datetime, offsets: range) -> list[list[Any]]:
    return [[int((start + timedelta(minutes=index)).timestamp()), "1"] for index in offsets]


def make_fetch(series_label: str = "checkout", *, gap_minutes: int = 600):
    """A fake replay fetch over three incident windows, with a real improvement.

    The original expressions fire continuously for 60 minutes in three separate
    windows (three incident windows).  A patched expression keeps firing through
    all of them, but on a second, continuous series: the three windows merge
    into fewer episodes, no incident window is lost and the deterministic
    history keeps the replay confidence ``ok``.
    """

    original = {OLD_EXPR, PENDING_EXPR}

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        windows = (0, gap_minutes, 2 * gap_minutes)
        result: list[dict[str, Any]] = []
        if expr in original:  # three separate firing windows
            result = [
                {
                    "metric": {"job": f"{series_label}-{index}"},
                    "values": _minutes(start, range(offset, offset + 60)),
                }
                for index, offset in enumerate(windows)
            ]
        else:  # the patched expression: one continuous run plus a narrow series
            result = [
                {
                    "metric": {"job": f"{series_label}-sustain"},
                    "values": _minutes(start, range(0, 2 * gap_minutes + 60)),
                },
                {
                    "metric": {"job": f"{series_label}-narrow"},
                    "values": _minutes(start, range(0, 1)),
                },
            ]
        return result

    return fetch


def fake_tool_runner(returncode: int = 0, output: str = "SUCCESS"):
    calls: list[Path] = []

    def runner(name: str, path: Path) -> tuple[int, str]:
        assert name == "promtool"
        assert path.is_file()
        calls.append(path)
        return returncode, output

    runner.calls = calls  # type: ignore[attr-defined]
    return runner


def fake_which(promtool: str | None = "/usr/bin/promtool"):
    return lambda name: promtool if name == "promtool" else None


def fake_series_count(counts: dict[str, int | None] | None = None):
    """``series_count`` over a fixed mapping; unknown metrics have 3 series."""
    known = dict(counts or {})
    calls: list[str] = []

    def series_count(metric: str) -> int | None:
        calls.append(metric)
        return known.get(metric, 3)

    series_count.calls = calls  # type: ignore[attr-defined]
    return series_count


def make_runner(repo: Path, tmp_path: Path, chat: Any, **overrides: Any) -> Runner:
    defaults: dict[str, Any] = {
        "repo": repo,
        "rules_glob": RULES_GLOB,
        "chat": chat,
        "fetch": make_fetch(),
        "tool_runner": fake_tool_runner(),
        "which": fake_which(),
        "samples": 3,
        "days": 14,
        "model_name": "o11y-alert-tuner-4b",
        "model_version": "v0.1.0-test",
        "out_dir": tmp_path / "out",
        "now": lambda: NOW,
        # Every new test is offline: the metric store is always faked.
        "series_count": fake_series_count(),
    }
    defaults.update(overrides)
    return Runner(**defaults)


def record_of(alert: str = ALERT, **kwargs: Any) -> AlertRecord:
    return to_alert_record(make_input(alert=alert, **kwargs))


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


def test_happy_path_writes_a_gate_allowed_bundle(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    before_bytes = rules_path(repo).read_bytes()
    chat = FakeChat(response("flapping"))
    runner = make_runner(repo, tmp_path, chat)

    outcomes = pipeline.run([record_of()], runner=runner, echo=lambda _: None)

    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome.reason == "ready", outcome.detail
    assert outcome.classification == "flapping"
    assert outcome.votes == {"flapping": 3}
    assert outcome.gate_reasons == []

    out_dir = tmp_path / "out"
    bundle_path = out_dir / f"{ALERT}.bundle.json"
    pr_path = out_dir / f"{ALERT}.pr.md"
    assert bundle_path.is_file()
    assert pr_path.is_file()
    assert (out_dir / "summary.json").is_file()

    raw = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle = prs.bundle_from_dict(raw)  # the PR tool must accept it
    assert prs.gate(bundle) == []
    assert bundle.alert == ALERT
    assert bundle.classification == "flapping"
    assert bundle.patch["expr"] == NEW_EXPR
    assert bundle.patch["for"] == "15m"
    assert bundle.before == {"expr": OLD_EXPR, "for": "10m", "severity": "warning"}
    assert bundle.file == "manifests/base/monitoring/rules/workloads.yaml"
    assert "b/container" not in bundle.diff  # the diff names the rules file
    assert bundle.diff.startswith("--- a/manifests/base/monitoring/rules/workloads.yaml")
    assert bundle.stats_30d["fires"] == 812
    assert bundle.model == {"name": "o11y-alert-tuner-4b", "version": "v0.1.0-test"}
    assert raw["generated_at"] == "2026-11-27T12:00:00Z"
    assert len(bundle.checks) == 2
    assert {check["name"] for check in bundle.checks} == {"verify_edit", "promtool"}
    assert all(check["ok"] for check in bundle.checks)

    pr_text = pr_path.read_text(encoding="utf-8")
    assert pr_text.startswith("GATE: ALLOWED")
    assert "DRY RUN" in pr_text
    assert f"alert-tuner/{ALERT.lower()}" in pr_text
    assert "## What and why" in pr_text

    # The GitOps repository is never written.
    assert rules_path(repo).read_bytes() == before_bytes


def test_sample_zero_uses_temperature_zero_and_the_rest_do_not(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))

    pipeline.run([record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None)

    temperatures = [temperature for _messages, temperature in chat.calls]
    assert temperatures == [0.0, 0.7, 0.7]
    assert sample_temperatures(3) == [0.0, 0.7, 0.7]
    assert sample_temperatures(1) == [0.0]
    # Every sample is asked with the same, prompt-built messages.
    assert all(messages == chat.calls[0][0] for messages, _ in chat.calls)


def test_proposal_is_the_temperature_zero_sample(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    # Sample 0 carries one diagnosis; the temperature-0.7 samples another.
    chat = FakeChat(
        response("noisy", diagnosis="the deterministic diagnosis"),
        response("noisy", diagnosis="a sampled diagnosis"),
        response("noisy", diagnosis="another sampled diagnosis"),
    )

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    bundle = json.loads((tmp_path / "out" / f"{ALERT}.bundle.json").read_text(encoding="utf-8"))
    assert outcomes[0].reason == "ready"
    assert bundle["diagnosis"] == "the deterministic diagnosis"


def test_summary_json_lists_every_alert(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    records = [record_of(ALERT), record_of(SECOND_ALERT)]

    outcomes = pipeline.run(records, runner=make_runner(repo, tmp_path, chat), echo=lambda _: None)

    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert [entry["alert"] for entry in summary] == [ALERT, SECOND_ALERT]
    assert all(
        set(entry)
        == {"alert", "classification", "votes", "reason", "detail", "gate_reasons", "files"}
        for entry in summary
    )
    assert summary[0]["classification"] == "flapping"
    assert summary[0]["votes"] == {"flapping": 3}
    assert summary[0]["reason"] == "ready"
    assert summary[0]["detail"] is None  # a ready alert has nothing to explain
    assert summary[0]["gate_reasons"] == []
    assert summary[0]["files"] == [
        str(tmp_path / "out" / f"{ALERT}.bundle.json"),
        str(tmp_path / "out" / f"{ALERT}.pr.md"),
    ]
    assert [outcome.alert for outcome in outcomes] == [ALERT, SECOND_ALERT]


def summary_outcome(alert: str = ALERT, reason: str = "ready", detail: str = ""):
    return pipeline.AlertOutcome(alert=alert, reason=reason, detail=detail)


def test_summary_table_has_no_detail_column_without_details() -> None:
    table = pipeline.summary_table(
        [summary_outcome(ALERT), summary_outcome(SECOND_ALERT, reason="healthy_no_change")]
    )

    assert "DETAIL" not in table
    assert table.splitlines()[1].startswith("---")


def test_summary_table_shows_the_detail_clipped_to_sixty_chars() -> None:
    long_detail = (
        "VictoriaMetrics refused the replay as too heavy at every step tried "
        "(60s, 300s, 1500s): query_range failed with HTTP 422"
    )
    table = pipeline.summary_table(
        [summary_outcome(ALERT, reason="replay_error", detail=long_detail)]
    )

    lines = table.splitlines()
    assert lines[0].split() == ["ALERT", "CLASS", "VOTES", "REASON", "DETAIL"]
    detail_cell = lines[2].split("  ")[-1].strip()
    assert len(detail_cell) == pipeline.DETAIL_CLIP_CHARS == 60
    assert long_detail.startswith(detail_cell)


def test_summary_table_keeps_the_detail_column_when_only_one_alert_has_it() -> None:
    table = pipeline.summary_table(
        [
            summary_outcome(ALERT, reason="replay_error", detail="could not reach the VM"),
            summary_outcome(SECOND_ALERT),
        ]
    )

    lines = table.splitlines()
    assert "DETAIL" in lines[0]
    assert lines[2].endswith("could not reach the VM")
    assert len(lines) == 4  # header, separator, two rows


def test_summary_json_contains_the_stop_reason(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    # Two of three samples are garbled: the alert stops with an explanation.
    chat = FakeChat(response("flapping"), "not json at all", "still not json")

    pipeline.run([record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None)

    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary[0]["reason"] == "invalid_sample"
    assert isinstance(summary[0]["detail"], str)
    assert "1 of 3" in summary[0]["detail"]


def test_summary_table_shows_alert_class_votes_reason(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    echoed: list[str] = []

    pipeline.run(
        [record_of()],
        runner=make_runner(repo, tmp_path, FakeChat(response("flapping"))),
        echo=echoed.append,
    )

    table = "\n".join(echoed)
    assert "ALERT" in table and "CLASS" in table and "VOTES" in table and "REASON" in table
    assert ALERT in table
    assert "flapping=3" in table
    assert "ready" in table


# --------------------------------------------------------------------------- #
# Model failures
# --------------------------------------------------------------------------- #


def test_invalid_sample_stops_the_alert(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    # Two of three samples are garbled: only one valid sample is left.
    chat = FakeChat(response("flapping"), "not json at all", "still not json")

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason == "invalid_sample"
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()
    assert outcomes[0].classification is None
    assert "1 of 3" in outcomes[0].detail
    assert "invalid_json" in outcomes[0].detail


def test_unstable_class_records_the_votes(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"), response("noisy"), response("noisy"))

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    outcome = outcomes[0]
    assert outcome.reason == "unstable_class"
    assert outcome.votes == {"noisy": 2, "flapping": 1}
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()

    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary[0]["votes"] == {"noisy": 2, "flapping": 1}
    assert summary[0]["reason"] == "unstable_class"


def test_propose_raises_for_unstable_class() -> None:
    healthy = json.dumps(
        {"classification": "healthy", "action": "noop", "diagnosis": "steady.", "patch": None}
    )
    chat = FakeChat(response("flapping"), healthy)

    with pytest.raises(UnstableClass) as excinfo:
        propose(record_of(), chat=chat, samples=2)

    assert excinfo.value.votes == {"flapping": 1, "healthy": 1}


def test_failing_later_sample_is_invalid_not_unreachable() -> None:
    calls: list[float] = []

    def chat(messages: Any, temperature: float) -> str:
        calls.append(temperature)
        if temperature == 0.0:
            return response("flapping")
        raise ModelUnreachable("endpoint died")

    with pytest.raises(SampleInvalid):
        propose(record_of(), chat=chat, samples=3)
    assert calls == [0.0, 0.7]


def test_unreachable_endpoint_propagates(tmp_path: Path) -> None:
    def chat(messages: Any, temperature: float) -> str:
        raise ModelUnreachable("connection refused")

    with pytest.raises(ModelUnreachable):
        pipeline.run(
            [record_of()],
            runner=make_runner(make_repo(tmp_path), tmp_path, chat),
            echo=lambda _: None,
        )


# --------------------------------------------------------------------------- #
# Best-of-N selection
# --------------------------------------------------------------------------- #


def test_an_invalid_sample_zero_falls_back_to_the_next_valid_sample() -> None:
    chat = FakeChat("not json at all", response("flapping"), response("flapping"))

    proposal = propose(record_of(), chat=chat, samples=3)

    assert proposal.chosen_index == 1
    assert proposal.samples_valid == 2
    assert proposal.classification == "flapping"
    assert proposal.votes == {"flapping": 2, "invalid": 1}
    assert proposal.patch["expr"] == NEW_EXPR


def test_two_of_three_invalid_samples_are_rejected() -> None:
    chat = FakeChat("not json at all", "still not json", response("flapping"))

    with pytest.raises(SampleInvalid) as excinfo:
        propose(record_of(), chat=chat, samples=3)

    message = str(excinfo.value)
    assert "1 of 3" in message
    assert "invalid_json" in message


def test_valid_samples_must_agree_and_votes_show_the_invalid_count() -> None:
    chat = FakeChat("not json at all", response("flapping"), response("noisy"))

    with pytest.raises(UnstableClass) as excinfo:
        propose(record_of(), chat=chat, samples=3)

    assert excinfo.value.votes == {"flapping": 1, "noisy": 1, "invalid": 1}


def test_a_poor_patch_is_skipped_for_the_next_valid_sample() -> None:
    # Sample 0 is valid but rewrites the expression onto another metric, which
    # drops container_memory_working_set_bytes (same_metrics fails).
    rewritten = "node_memory_MemAvailable_bytes > 1e9"
    chat = FakeChat(
        response("noisy", expr=rewritten), response("noisy"), response("noisy")
    )

    proposal = propose(record_of(), chat=chat, samples=3)

    assert proposal.chosen_index == 1
    assert proposal.samples_valid == 3
    assert proposal.patch["expr"] == NEW_EXPR


def test_all_valid_samples_with_a_poor_patch_raise_poor_patch() -> None:
    rewritten = "node_memory_MemAvailable_bytes > 1e9"
    chat = FakeChat(response("noisy", expr=rewritten))

    with pytest.raises(pipeline.PoorPatch) as excinfo:
        propose(record_of(), chat=chat, samples=3)

    assert "same_metrics" in str(excinfo.value)


def test_single_sample_still_requires_it_to_be_valid() -> None:
    with pytest.raises(SampleInvalid):
        propose(record_of(), chat=FakeChat("not json at all"), samples=1)

    proposal = propose(record_of(), chat=FakeChat(response("flapping")), samples=1)
    assert proposal.chosen_index == 0
    assert proposal.samples_valid == 1


def test_runner_maps_poor_patch_to_its_own_reason(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    rewritten = "node_memory_MemAvailable_bytes > 1e9"
    chat = FakeChat(response("noisy", expr=rewritten))

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason == "poor_patch"
    assert "poor_patch" in pipeline.REASONS
    assert "same_metrics" in outcomes[0].detail
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary[0]["reason"] == "poor_patch"


# --------------------------------------------------------------------------- #
# Class routing
# --------------------------------------------------------------------------- #


def test_healthy_needs_no_change(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(
        json.dumps(
            {"classification": "healthy", "action": "noop", "diagnosis": "steady.", "patch": None}
        )
    )
    before_bytes = rules_path(repo).read_bytes()

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason == "healthy_no_change"
    assert outcomes[0].classification == "healthy"
    assert outcomes[0].files == []
    assert rules_path(repo).read_bytes() == before_bytes
    assert not list((tmp_path / "out").glob("*.bundle.json"))


def test_dead_writes_an_issue_file(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    diagnosis = "The exported metric was renamed; the rule can never fire."
    chat = FakeChat(
        response(
            "dead",
            diagnosis=diagnosis,
            patch={"expr": "new_metric_name > 1", "for": "10m", "severity": "warning"},
        )
    )

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    outcome = outcomes[0]
    assert outcome.reason == "dead_needs_human"
    issue_path = tmp_path / "out" / f"{ALERT}.issue.md"
    assert issue_path.is_file()
    assert outcome.files == [str(issue_path)]
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()

    text = issue_path.read_text(encoding="utf-8")
    assert ALERT in text
    assert diagnosis in text
    assert "| Fires | 812 |" in text
    assert "```yaml" in text
    assert "new_metric_name > 1" in text
    assert pipeline.DEAD_ISSUE_HINT in text


def test_dead_needs_no_patch_quality_check() -> None:
    """A dead proposal goes to a human, so its patch is not held to score_patch."""
    chat = FakeChat(
        response(
            "dead",
            patch={"expr": "new_metric_name > 1", "for": "10m", "severity": "warning"},
        )
    )

    proposal = propose(record_of(), chat=chat, samples=3)

    assert proposal.classification == "dead"
    assert proposal.chosen_index == 0
    assert proposal.samples_valid == 3


def test_render_issue_without_a_patch_does_not_crash() -> None:
    proposal = pipeline.Proposal(
        payload={
            "classification": "dead",
            "action": "tune_rule",
            "diagnosis": "gone",
            "patch": None,
        },
        votes={"dead": 1},
    )

    text = render_issue(record_of(), proposal, generated_at="2026-11-27T12:00:00Z")

    assert "gone" in text
    assert pipeline.DEAD_ISSUE_HINT in text


# --------------------------------------------------------------------------- #
# Patch failures
# --------------------------------------------------------------------------- #


def test_alert_missing_from_the_repo(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("noisy"))

    outcomes = pipeline.run(
        [record_of("GhostAlert")], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason == "not_in_repo"
    assert outcomes[0].classification == "noisy"
    assert "GhostAlert" in outcomes[0].detail


def test_ambiguous_alert_is_reported(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, extra_file=AMBIGUOUS_FILE)
    chat = FakeChat(response("noisy"))

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason == "ambiguous"
    assert "2 matches" in outcomes[0].detail


def test_an_unchanged_anchor_with_a_guard_is_not_no_change(tmp_path: Path) -> None:
    """``x > 1e9`` -> ``x > 1e9 and up == 1`` passes the heuristic, but is not a no-op.

    ``score_patch`` counts the added ``and`` guard as damping and the token
    stream really changes, so the best-of-N selection accepts it; the plan then
    sees a real diff.  (The heuristic reads tokens, not PromQL semantics.)
    """
    repo = make_repo(tmp_path)
    guarded = OLD_EXPR + " and up == 1"
    chat = FakeChat(response("noisy", expr=guarded, for_duration="10m", severity="warning"))

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason in {"ready", "gate_refused"}
    assert outcomes[0].reason != "no_change"


def test_a_no_op_patch_is_poor_patch(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("noisy", expr=OLD_EXPR, for_duration="10m", severity="warning"))

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason == "poor_patch"
    assert "changes_something" in outcomes[0].detail
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()


def test_patch_problems_stop_before_the_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path)
    real_plan = gitops.plan_patch

    def bad_plan(*args: Any, **kwargs: Any) -> gitops.PatchPlan:
        plan = real_plan(*args, **kwargs)
        plan.problems = ["line 3 outside the rule's line range changed"]
        return plan

    monkeypatch.setattr(pipeline.gitops, "plan_patch", bad_plan)
    chat = FakeChat(response("noisy"))

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason == "patch_problems"
    assert "line 3" in outcomes[0].detail
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #


def test_promtool_failure_makes_the_gate_refuse(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    runner = make_runner(
        repo,
        tmp_path,
        FakeChat(response("noisy")),
        tool_runner=fake_tool_runner(1, "1:3: parse error: unexpected identifier"),
    )

    outcomes = pipeline.run([record_of()], runner=runner, echo=lambda _: None)

    outcome = outcomes[0]
    assert outcome.reason == "gate_refused"
    assert any("promtool" in reason and "failed" in reason for reason in outcome.gate_reasons)

    bundle = json.loads((tmp_path / "out" / f"{ALERT}.bundle.json").read_text(encoding="utf-8"))
    promtool = next(check for check in bundle["checks"] if check["name"] == "promtool")
    assert promtool["ok"] is False
    assert "parse error" in promtool["detail"]

    pr_text = (tmp_path / "out" / f"{ALERT}.pr.md").read_text(encoding="utf-8")
    assert pr_text.startswith("GATE: REFUSED:")
    assert "verification check(s) failed: promtool" in pr_text


def test_missing_promtool_is_a_failed_check() -> None:
    document = "data:\n  rules.yml: |\n    groups:\n      - name: g\n        rules: []\n"

    check = promtool_check(document, which=fake_which(None))

    assert check == {"name": "promtool", "ok": False, "detail": "promtool not found"}


def test_promtool_runs_once_per_embedded_rules_document(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    runner = fake_tool_runner()
    plan = gitops.plan_patch(repo, ALERT, {"for": "20m"}, RULES_GLOB)

    check = promtool_check(plan.after, tool_runner=runner, which=fake_which())

    assert check["ok"] is True
    assert runner.calls  # type: ignore[attr-defined]
    assert len(runner.calls) == 1  # type: ignore[attr-defined]


def test_missing_promtool_skips_the_runner() -> None:
    def runner(name: str, path: Path) -> tuple[int, str]:  # pragma: no cover - must not run
        raise AssertionError("promtool must not run when it is not on PATH")

    text = "data:\n  rules.yml: |\n    groups:\n      - name: g\n        rules: []\n"

    check = promtool_check(text, tool_runner=runner, which=fake_which(None))

    assert check["ok"] is False


def test_embedded_rules_documents_ignores_non_rules_data() -> None:
    text = (
        "data:\n"
        "  rules.yml: |\n"
        "    groups:\n"
        "      - name: g\n"
        "        rules: []\n"
        "  alertmanager.yml: |\n"
        "    route:\n"
        "      receiver: default\n"
    )

    documents = embedded_rules_documents(text)

    assert len(documents) == 1
    assert "groups" in documents[0]


def test_promtool_check_uses_a_real_script_on_path(tmp_path: Path) -> None:
    """A fake ``promtool`` script on a temporary PATH, exercised end to end."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "promtool"
    script.write_text("#!/bin/sh\necho fake-promtool-ran\nexit 0\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    document = (
        "data:\n"
        "  rules.yml: |\n"
        "    groups:\n"
        "      - name: g\n"
        "        rules:\n"
        f"          - alert: {ALERT}\n"
        "            expr: up == 0\n"
    )

    with_path = lambda name: (  # noqa: E731 - a tiny lookup, not a function definition
        str(script) if name == "promtool" and os.access(script, os.X_OK) else None
    )

    def runner(name: str, path: Path) -> tuple[int, str]:
        return pipeline.default_tool_runner(with_path(name), path)

    check = promtool_check(document, tool_runner=runner, which=with_path)

    assert check["ok"] is True
    assert "fake-promtool-ran" in check["detail"]


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #


def test_lost_incident_window_makes_the_gate_refuse(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("noisy"))

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        # The original fires for 60 minutes (a real incident window); the patch
        # never fires at all, so that window is lost.
        if expr == OLD_EXPR:
            return [{"metric": {"job": "checkout"}, "values": _minutes(start, range(0, 60))}]
        return [{"metric": {"job": "checkout"}, "values": []}]

    outcomes = pipeline.run(
        [record_of()], runner=make_runner(repo, tmp_path, chat, fetch=fetch), echo=lambda _: None
    )

    outcome = outcomes[0]
    assert outcome.reason == "gate_refused"
    assert any("lost" in reason for reason in outcome.gate_reasons)
    bundle = json.loads((tmp_path / "out" / f"{ALERT}.bundle.json").read_text(encoding="utf-8"))
    assert bundle["replay"]["incident_windows_lost"] == 1


def test_replay_uses_the_rule_values_from_the_plan(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    seen: list[tuple[str, str]] = []

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        seen.append((expr, start.isoformat()))
        return [{"metric": {"job": "checkout"}, "values": []}]

    pipeline.run(
        [record_of()],
        runner=make_runner(repo, tmp_path, FakeChat(response("noisy")), fetch=fetch),
        echo=lambda _: None,
    )

    assert [expr for expr, _ in seen] == [OLD_EXPR, NEW_EXPR]
    assert seen[0][1] == (NOW - timedelta(days=14)).isoformat()


def test_replay_step_backs_off_when_vm_refuses_the_step(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    steps: list[int] = []

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        steps.append(step_s)
        if step_s < 300:
            raise StepTooFine(
                "query_range failed with HTTP 422: not enough memory for processing "
                "kube_pod_created; increasing `step` query arg (step=60s)"
            )
        windows = (0, 600, 1200)
        return [
            {
                "metric": {"job": "checkout"},
                "values": _minutes(start, range(offset, offset + 60)),
            }
            for offset in windows
        ]

    outcomes = pipeline.run(
        [record_of()],
        runner=make_runner(repo, tmp_path, FakeChat(response("noisy")), fetch=fetch),
        echo=lambda _: None,
    )

    assert outcomes[0].reason in {"ready", "gate_refused"}, outcomes[0].detail
    bundle = json.loads((tmp_path / "out" / f"{ALERT}.bundle.json").read_text(encoding="utf-8"))
    replay_result = bundle["replay"]
    assert replay_result["window"]["step_s"] == 300
    assert replay_result["step_backoff"] == [60, 300]
    assert replay_result["confidence"] == "thin"
    # Both expressions of the accepted replay used the coarser step.
    assert steps == [60, 300, 300]
    # The PR text already shows the capped confidence (prs.py is unchanged).
    pr_text = (tmp_path / "out" / f"{ALERT}.pr.md").read_text(encoding="utf-8")
    assert "| Confidence | thin |" in pr_text


def test_replay_step_reports_a_replay_error_when_every_step_is_refused(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    tried: list[int] = []

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        tried.append(step_s)
        raise StepTooFine(f"query_range failed with HTTP 422 (step={step_s}s)")

    outcomes = pipeline.run(
        [record_of()],
        runner=make_runner(repo, tmp_path, FakeChat(response("noisy")), fetch=fetch),
        echo=lambda _: None,
    )

    outcome = outcomes[0]
    assert outcome.reason == "replay_error"
    assert "every step" in outcome.detail
    assert tried == [60, 300, 1500]
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert "every step" in summary[0]["detail"]


def test_replay_network_error_is_recorded(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        raise ReplayError("could not reach http://localhost:18428: connection refused")

    outcomes = pipeline.run(
        [record_of()],
        runner=make_runner(repo, tmp_path, FakeChat(response("noisy")), fetch=fetch),
        echo=lambda _: None,
    )

    outcome = outcomes[0]
    assert outcome.reason == "replay_error"
    assert "connection refused" in outcome.detail
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()


def test_replay_value_error_is_recorded(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        raise ValueError("invalid Prometheus duration: '10 minutes'")

    outcomes = pipeline.run(
        [record_of()],
        runner=make_runner(repo, tmp_path, FakeChat(response("noisy")), fetch=fetch),
        echo=lambda _: None,
    )

    assert outcomes[0].reason == "replay_error"


def test_rule_without_for_replays_as_zero_minutes(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    replay_for: list[str] = []
    real_replay_step = pipeline.replay_step

    def fetch(expr: str, start: datetime, end: datetime, step_s: int) -> list[dict[str, Any]]:
        return [{"metric": {"job": "checkout"}, "values": []}]

    text = RULES_FILE.replace("            for: 10m\n", "")
    rules_path(repo).write_text(text, encoding="utf-8", newline="")

    def spy(original: Any, patched: Any, **kwargs: Any) -> dict[str, Any]:
        replay_for.append(original["for"])
        return real_replay_step(original, patched, **kwargs)

    runner = make_runner(repo, tmp_path, FakeChat(response("noisy")), fetch=fetch)
    pipeline.replay_step = spy  # type: ignore[assignment]
    try:
        outcomes = pipeline.run([record_of()], runner=runner, echo=lambda _: None)
    finally:
        pipeline.replay_step = real_replay_step

    # A rule without `for:` replays as `0m` (and an empty `before.for` in the bundle).
    assert replay_for == ["0m"]
    assert outcomes[0].reason in {"ready", "gate_refused"}  # no crash on a missing `for`
    bundle = json.loads((tmp_path / "out" / f"{ALERT}.bundle.json").read_text(encoding="utf-8"))
    assert bundle["before"]["for"] == ""
    assert bundle["replay"]["original"]["for"] == "0m"


def test_a_failing_alert_does_not_stop_the_next_one(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    # The first alert has only one valid sample out of three; the second is fine.
    chat = FakeChat(
        "not json",
        "still not json",
        response("flapping"),
        response("flapping"),
    )
    records = [record_of(ALERT), record_of(SECOND_ALERT)]

    outcomes = pipeline.run(records, runner=make_runner(repo, tmp_path, chat), echo=lambda _: None)

    assert [outcome.alert for outcome in outcomes] == [ALERT, SECOND_ALERT]
    assert [outcome.reason for outcome in outcomes] == ["invalid_sample", "ready"]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert [entry["reason"] for entry in summary] == ["invalid_sample", "ready"]
    assert (tmp_path / "out" / f"{SECOND_ALERT}.bundle.json").is_file()
    assert not (tmp_path / "out" / f"{ALERT}.bundle.json").exists()


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #


def test_quiet_alerts_are_skipped_by_default() -> None:
    records = [make_input(alert=ALERT, fires=812), make_input(alert=SECOND_ALERT, fires=0)]

    selected = select_records(records)

    assert [item.alert for item in selected] == [ALERT]


def test_include_quiet_keeps_them() -> None:
    records = [make_input(alert=ALERT, fires=812), make_input(alert=SECOND_ALERT, fires=0)]

    selected = select_records(records, include_quiet=True)

    assert [item.alert for item in selected] == [ALERT, SECOND_ALERT]


def test_limit_caps_the_count() -> None:
    records = [make_input(alert=ALERT), make_input(alert=SECOND_ALERT)]

    assert [item.alert for item in select_records(records, limit=1)] == [ALERT]
    assert len(select_records(records, limit=0)) == 2


def test_unknown_alert_is_an_input_error() -> None:
    with pytest.raises(InputError, match="not found"):
        select_records([make_input(alert=ALERT)], alerts=["GhostAlert"])


def test_records_without_an_alert_are_skipped() -> None:
    records = [{"id": "broken", "input": {}}, make_input(alert=ALERT)]

    assert [item.alert for item in select_records(records)] == [ALERT]


def test_missing_inputs_file_is_an_input_error(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="not found"):
        load_records(tmp_path / "nope.jsonl")


# --------------------------------------------------------------------------- #
# Bundle shape
# --------------------------------------------------------------------------- #


def test_bundle_is_accepted_by_the_pr_schema(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    plan = gitops.plan_patch(
        repo, ALERT, {"expr": NEW_EXPR, "for": "15m", "severity": "warning"}, RULES_GLOB
    )
    proposal = pipeline.Proposal(
        payload=json.loads(response("noisy")),
        votes={"noisy": 1},
    )
    replay_result = pipeline.replay_step(
        {"expr": OLD_EXPR, "for": "10m"},
        {"expr": NEW_EXPR, "for": "15m"},
        fetch=make_fetch(),
        days=14,
        now=NOW,
    )

    raw = build_bundle(
        record=record_of(),
        proposal=proposal,
        plan=plan,
        replay_result=replay_result,
        checks=pipeline.checks_for_plan(plan, tool_runner=fake_tool_runner(), which=fake_which()),
        model_name="o11y-alert-tuner-4b",
        generated_at="2026-11-27T12:00:00Z",
    )

    bundle = prs.bundle_from_dict(raw)
    assert bundle.before["severity"] == "warning"
    assert bundle.replay["incident_windows_lost"] == 0
    assert raw["generated_at"] == "2026-11-27T12:00:00Z"


def test_utc_timestamp_format() -> None:
    assert utc_timestamp(NOW) == "2026-11-27T12:00:00Z"
    assert utc_timestamp(datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)) == "2026-01-02T03:04:05Z"


# --------------------------------------------------------------------------- #
# The HTTP client
# --------------------------------------------------------------------------- #


def test_make_chat_posts_to_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeResponse:
        status = 200

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": response("noisy")}}]}
            ).encode("utf-8")

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float | None = None) -> FakeResponse:
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    chat = make_chat(
        base_url="http://model.local:11434/v1/", model="o11y-alert-tuner-4b", api_key="fictional"
    )

    text = chat([{"role": "user", "content": "hello"}], 0.0)

    assert text == response("noisy")
    assert captured["url"] == "http://model.local:11434/v1/chat/completions"
    assert captured["body"]["model"] == "o11y-alert-tuner-4b"
    assert captured["body"]["temperature"] == 0.0
    assert set(captured["body"]) == {"model", "messages", "temperature", "max_tokens"}
    assert captured["body"]["messages"] == [{"role": "user", "content": "hello"}]


def test_make_chat_reports_an_unreachable_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    def fake_urlopen(request: Any, timeout: float | None = None) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    chat = make_chat(base_url="http://model.local:11434/v1")

    with pytest.raises(ModelUnreachable, match="connection refused"):
        chat([{"role": "user", "content": "hello"}], 0.0)


# --------------------------------------------------------------------------- #
# The CLI
# --------------------------------------------------------------------------- #


def write_inputs(path: Path, *records: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    return path


def run_cli(argv: list[str], *, runner: Runner | None = None) -> int:
    """Run the CLI; ``runner`` replaces the network/replay-dependent default."""
    from scripts import tune_alert

    if runner is None:
        return tune_alert.main(argv)
    original = tune_alert.build_runner
    tune_alert.build_runner = lambda _args: runner  # type: ignore[assignment]
    try:
        return tune_alert.main(argv)
    finally:
        tune_alert.build_runner = original


def test_cli_limit_caps_the_alerts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    inputs = write_inputs(
        tmp_path / "inputs.jsonl",
        make_input(alert=ALERT),
        make_input(alert=SECOND_ALERT),
        make_input(alert="NeverFired", fires=0),
    )
    out_dir = tmp_path / "out"
    runner = make_runner(repo, tmp_path, FakeChat(response("flapping")))

    code = run_cli(["--inputs", str(inputs), "--all", "--limit", "1"], runner=runner)

    assert code == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert [entry["alert"] for entry in summary] == [ALERT]
    assert "NeverFired" not in capsys.readouterr().out


def test_cli_include_quiet_processes_quiet_alerts(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    # A quiet alert is short on evidence (T15), so the gate stops it before the
    # model and the CLI still exits 0.
    inputs = write_inputs(
        tmp_path / "inputs.jsonl", make_input(alert=ALERT, fires=0, distinct_series=3)
    )
    out_dir = tmp_path / "out"
    healthy = json.dumps(
        {"classification": "healthy", "action": "noop", "diagnosis": "steady.", "patch": None}
    )
    chat = FakeChat(healthy)
    runner = make_runner(repo, tmp_path, chat)

    code = run_cli(
        ["--inputs", str(inputs), "--alert", ALERT, "--include-quiet"], runner=runner
    )

    assert code == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary[0]["reason"] == "insufficient_evidence"
    assert len(chat.calls) == 0


def test_cli_rejects_a_quiet_alert_without_include_quiet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = write_inputs(tmp_path / "inputs.jsonl", make_input(alert=ALERT, fires=0))

    code = run_cli(["--inputs", str(inputs), "--alert", ALERT])

    assert code == 2
    assert "--include-quiet" in capsys.readouterr().err


def test_cli_missing_inputs_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = run_cli(["--all", "--inputs", str(tmp_path / "nope.jsonl")])

    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_cli_unknown_alert_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inputs = write_inputs(tmp_path / "inputs.jsonl", make_input(alert=ALERT))

    code = run_cli(["--inputs", str(inputs), "--alert", "GhostAlert"])

    assert code == 2
    assert "GhostAlert" in capsys.readouterr().err


def test_cli_unreachable_endpoint_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)
    inputs = write_inputs(tmp_path / "inputs.jsonl", make_input(alert=ALERT))

    def chat(messages: Any, temperature: float) -> str:
        raise ModelUnreachable("could not reach http://localhost:11434/v1: connection refused")

    runner = make_runner(repo, tmp_path, chat)

    code = run_cli(["--inputs", str(inputs), "--all"], runner=runner)

    assert code == 2
    assert "connection refused" in capsys.readouterr().err


def test_cli_requires_a_selection(capsys: pytest.CaptureFixture[str]) -> None:
    code = run_cli([])

    assert code == 2
    assert "--all" in capsys.readouterr().err


def test_cli_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        run_cli(["--help"])

    assert excinfo.value.code == 0
    assert "--include-quiet" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# The evidence gate (deterministic, before the model is called)
# --------------------------------------------------------------------------- #


def test_runner_default_thresholds_are_twenty_and_three() -> None:
    runner = Runner(chat=FakeChat(response("flapping")))

    assert runner.min_fires == 20 == pipeline.DEFAULT_MIN_FIRES
    assert runner.min_fires_per_day == 3.0 == pipeline.DEFAULT_MIN_FIRES_PER_DAY
    assert runner.evidence_gate_enabled is True
    # score_patch's metric extraction is what the dead check reads.
    assert callable(pipeline.make_series_count)


@pytest.mark.parametrize(
    ("fires", "window_days", "expected"),
    [
        (812, 30, None),  # plenty of evidence
        (20, 30, "insufficient_evidence"),  # exactly min_fires, but 0.67/day
        (90, 30, None),  # exactly min_fires_per_day (3.0) -> passes
        (89, 30, "insufficient_evidence"),  # just below 3/day
        (19, 30, "insufficient_evidence"),  # just below min_fires
        (0, 30, "insufficient_evidence"),  # quiet, not a dead candidate (has series)
        (100, 7, None),  # 14/day in a young cluster
        (20, 7, "insufficient_evidence"),  # 2.9/day
        (90, 30.0, None),
    ],
)
def test_evidence_gate_thresholds(fires: int, window_days: float, expected: str | None) -> None:
    record = record_of(fires=fires, window_days=window_days)

    assert pipeline.evidence_gate(record) == expected


def test_evidence_gate_treats_a_missing_window_as_thirty_days() -> None:
    record = record_of(fires=60, window_days=None)

    assert pipeline.window_days_of(record) == 30
    assert pipeline.fires_per_day_of(record) == 2.0
    assert pipeline.evidence_gate(record) == "insufficient_evidence"
    # 90 fires over an assumed 30 days is exactly 3/day: enough evidence.
    assert pipeline.evidence_gate(record_of(fires=90, window_days=None)) is None


def test_evidence_gate_honours_explicit_thresholds() -> None:
    record = record_of(fires=25, window_days=30)  # 0.83/day

    assert pipeline.evidence_gate(record) == "insufficient_evidence"
    assert pipeline.evidence_gate(record, min_fires=20, min_fires_per_day=0.5) is None
    assert pipeline.evidence_gate(record, min_fires=30, min_fires_per_day=0.1) == (
        "insufficient_evidence"
    )


def test_evidence_gate_is_in_the_reasons() -> None:
    assert "insufficient_evidence" in pipeline.REASONS
    assert "dead_candidate" in pipeline.REASONS


def test_gate_failure_makes_no_model_call(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    runner = make_runner(repo, tmp_path, chat)

    outcomes = pipeline.run(
        [record_of(fires=5)], runner=runner, echo=lambda _: None
    )

    outcome = outcomes[0]
    assert outcome.reason == "insufficient_evidence"
    assert chat.calls == []  # the model was never asked
    assert outcome.classification is None
    assert "fires 5 < 20" in outcome.detail
    assert not list((tmp_path / "out").glob("*.bundle.json"))
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary[0]["reason"] == "insufficient_evidence"
    assert "insufficient_evidence" in summary[0]["detail"] or "fires 5" in summary[0]["detail"]


def test_gate_failure_by_rate_also_skips_the_model(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))

    outcomes = pipeline.run(
        [record_of(fires=40, window_days=30)],  # 1.3/day
        runner=make_runner(repo, tmp_path, chat),
        echo=lambda _: None,
    )

    assert outcomes[0].reason == "insufficient_evidence"
    assert "1.3/day < 3/day" in outcomes[0].detail
    assert chat.calls == []


def test_gate_passing_alert_still_reaches_the_model(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))

    outcomes = pipeline.run(
        [record_of(fires=90)], runner=make_runner(repo, tmp_path, chat), echo=lambda _: None
    )

    assert outcomes[0].reason == "ready"
    assert len(chat.calls) == 3


def test_no_evidence_gate_asks_the_model_on_a_low_evidence_alert(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    runner = make_runner(repo, tmp_path, chat, evidence_gate_enabled=False)

    outcomes = pipeline.run([record_of(fires=3)], runner=runner, echo=lambda _: None)

    assert outcomes[0].reason == "ready"
    assert len(chat.calls) == 3


def test_runner_thresholds_are_fields(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    runner = make_runner(repo, tmp_path, chat, min_fires=1, min_fires_per_day=0.1)

    outcomes = pipeline.run([record_of(fires=5)], runner=runner, echo=lambda _: None)

    assert outcomes[0].reason == "ready"


def test_summary_table_shows_the_gate_reason(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    echoed: list[str] = []

    pipeline.run(
        [record_of(fires=5)], runner=make_runner(repo, tmp_path, chat), echo=echoed.append
    )

    table = "\n".join(echoed)
    assert "insufficient_evidence" in table
    assert "fires 5 < 20" in table


def test_summary_table_shows_the_dead_candidate_reason() -> None:
    table = pipeline.summary_table(
        [
            summary_outcome(ALERT, reason="dead_candidate", detail="metric absent: gone_metric"),
            summary_outcome(SECOND_ALERT, reason="insufficient_evidence"),
        ]
    )

    assert "dead_candidate" in table
    assert "metric absent: gone_metric" in table
    assert "insufficient_evidence" in table


# --------------------------------------------------------------------------- #
# The dead check (no model call)
# --------------------------------------------------------------------------- #


def dead_input(alert: str = ALERT, **kwargs: Any) -> dict[str, Any]:
    """A quiet, series-less alert over a long window: a dead candidate."""
    kwargs.setdefault("fires", 0)
    kwargs.setdefault("window_days", 30)
    kwargs.setdefault("distinct_series", 0)
    return make_input(alert=alert, **kwargs)


def test_dead_candidate_with_an_absent_metric_writes_an_issue(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    series = fake_series_count({"container_memory_working_set_bytes": 0})
    runner = make_runner(repo, tmp_path, chat, series_count=series)

    outcomes = pipeline.run(
        [to_alert_record(dead_input())], runner=runner, echo=lambda _: None
    )

    outcome = outcomes[0]
    assert outcome.reason == "dead_candidate"
    assert chat.calls == []  # the model is never asked about a dead candidate
    assert outcome.detail == "metric absent: container_memory_working_set_bytes"
    assert outcome.classification is None
    assert series.calls == ["container_memory_working_set_bytes"]  # type: ignore[attr-defined]

    issue_path = tmp_path / "out" / f"{ALERT}.issue.md"
    assert outcome.files == [str(issue_path)]
    text = issue_path.read_text(encoding="utf-8")
    assert f"# Dead alert: `{ALERT}`" in text
    assert (
        "The metric(s) container_memory_working_set_bytes have no series in the "
        "metric store, so this alert cannot fire." in text
    )
    assert "| Fires | 0 |" in text
    assert pipeline.DEAD_ISSUE_HINT in text
    assert pipeline.DEAD_CANDIDATE_PATCH_TEXT in text
    # Never a patch, never a bundle, never a PR.
    assert not list((tmp_path / "out").glob("*.bundle.json"))
    assert not list((tmp_path / "out").glob("*.pr.md"))


def test_dead_candidate_with_existing_metrics_blames_the_selector(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    series = fake_series_count({"container_memory_working_set_bytes": 12})
    runner = make_runner(repo, tmp_path, chat, series_count=series)

    outcomes = pipeline.run(
        [to_alert_record(dead_input())], runner=runner, echo=lambda _: None
    )

    outcome = outcomes[0]
    assert outcome.reason == "dead_candidate"
    assert outcome.detail == (
        "selector matches no series (metrics exist: container_memory_working_set_bytes)"
    )
    assert chat.calls == []
    issue_path = tmp_path / "out" / f"{ALERT}.issue.md"
    assert outcome.files == [str(issue_path)]
    text = issue_path.read_text(encoding="utf-8")
    assert (
        "The metrics exist but the label selectors match no series, "
        "so this alert cannot fire." in text
    )
    assert not list((tmp_path / "out").glob("*.bundle.json"))


def test_dead_candidate_with_an_unavailable_store_writes_no_issue(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    series = fake_series_count({"container_memory_working_set_bytes": None})
    runner = make_runner(repo, tmp_path, chat, series_count=series)

    outcomes = pipeline.run(
        [to_alert_record(dead_input())], runner=runner, echo=lambda _: None
    )

    outcome = outcomes[0]
    assert outcome.reason == "dead_candidate"
    assert outcome.detail == "could not verify metric existence"
    assert outcome.files == []
    assert chat.calls == []
    assert not list((tmp_path / "out").glob("*.issue.md"))


def test_dead_candidate_needs_a_long_enough_window() -> None:
    assert pipeline.is_dead_candidate(record_of(fires=0, distinct_series=0, window_days=30))
    assert pipeline.is_dead_candidate(record_of(fires=0, distinct_series=0, window_days=14))
    assert not pipeline.is_dead_candidate(record_of(fires=0, distinct_series=0, window_days=13.5))
    # A quiet alert that still has series is not a dead candidate.
    assert not pipeline.is_dead_candidate(record_of(fires=0, distinct_series=7, window_days=30))
    # An alert that fired is never a dead candidate.
    assert not pipeline.is_dead_candidate(record_of(fires=4, distinct_series=0, window_days=30))


def test_a_short_window_quiet_alert_goes_through_the_gate(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    series = fake_series_count({"container_memory_working_set_bytes": 0})

    outcomes = pipeline.run(
        [to_alert_record(dead_input(window_days=3))],
        runner=make_runner(repo, tmp_path, chat, series_count=series),
        echo=lambda _: None,
    )

    # Not provable as dead from three days; it is simply short on evidence.
    assert outcomes[0].reason == "insufficient_evidence"
    assert chat.calls == []
    assert series.calls == []  # type: ignore[attr-defined]


def test_a_quiet_alert_with_series_is_unchanged(tmp_path: Path) -> None:
    """A quiet alert that is not a dead candidate is handled as before."""
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    series = fake_series_count()
    runner = make_runner(repo, tmp_path, chat, series_count=series)

    outcomes = pipeline.run(
        [to_alert_record(make_input(alert=ALERT, fires=0, distinct_series=9))],
        runner=runner,
        echo=lambda _: None,
    )

    # It has series, so the dead check does not run; the evidence gate stops it
    # before the model, exactly like last time the model would have seen it.
    assert outcomes[0].reason == "insufficient_evidence"
    assert series.calls == []  # type: ignore[attr-defined]
    assert chat.calls == []


def test_dead_candidate_with_series_from_live_inputs_counts_as_zero(tmp_path: Path) -> None:
    """A live record that never fired carries distinct_series: None."""
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    series = fake_series_count({"container_memory_working_set_bytes": 0})
    runner = make_runner(repo, tmp_path, chat, series_count=series)

    record = to_alert_record(dead_input(distinct_series=None))
    record.stats_30d["last_fired"] = None

    outcomes = pipeline.run([record], runner=runner, echo=lambda _: None)

    assert outcomes[0].reason == "dead_candidate"
    assert outcomes[0].detail == "metric absent: container_memory_working_set_bytes"
    assert chat.calls == []


def test_dead_check_reads_every_metric_of_the_expression() -> None:
    record = to_alert_record(
        dead_input(expr="rate(http_requests_total[5m]) / sum(up) > 0.1")
    )
    series = fake_series_count({"up": 0})

    verdict = pipeline.dead_check(record, series_count=series)

    assert verdict.detail == "metric absent: up"
    assert verdict.diagnosis is not None
    assert "up" in verdict.diagnosis
    assert series.calls == ["http_requests_total", "up"]  # type: ignore[attr-defined]


def test_dead_check_stops_at_the_first_unanswerable_lookup() -> None:
    record = to_alert_record(dead_input(expr="foo_total + bar_total > 1"))
    series = fake_series_count({"bar_total": None})

    verdict = pipeline.dead_check(record, series_count=series)

    assert verdict == pipeline.DeadVerdict("could not verify metric existence", None)
    assert series.calls == ["foo_total", "bar_total"]  # type: ignore[attr-defined]


def test_dead_check_without_any_metric_proves_nothing() -> None:
    record = to_alert_record(dead_input(expr="vector(1) > 0"))

    verdict = pipeline.dead_check(record, series_count=fake_series_count())

    assert verdict.detail == "could not verify metric existence"
    assert verdict.diagnosis is None


def test_make_series_count_queries_the_vm_once_per_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    urls: list[str] = []

    class FakeResponse:
        status = 200

        def __init__(self, body: bytes) -> None:
            self.body = body

        def read(self) -> bytes:
            return self.body

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float | None = None) -> FakeResponse:
        urls.append(request.full_url)
        return FakeResponse(
            json.dumps({"status": "success", "data": [{"__name__": "up", "job": "a"}]}).encode(
                "utf-8"
            )
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(pipeline.time, "time", lambda: 1_700_000_000.0)
    series_count = pipeline.make_series_count("http://vm.local:8428/")

    assert series_count("up") == 1
    assert urls == [
        "http://vm.local:8428/api/v1/series?match%5B%5D=%7B__name__%3D%22up%22%7D"
        f"&start={1_700_000_000 - 3 * 86400}"
    ]
    assert "-3d" not in urls[0]
    assert "match%5B%5D=" in urls[0] and "__name__" in urllib.parse.unquote(urls[0])


def test_make_series_count_returns_none_on_any_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    def failing_urlopen(request: Any, timeout: float | None = None) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", failing_urlopen)
    assert pipeline.make_series_count("http://vm.local:8428")("up") is None

    class BadBody:
        def read(self) -> bytes:
            return b"not json"

        def __enter__(self) -> BadBody:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda request, timeout=None: BadBody()
    )
    assert pipeline.make_series_count("http://vm.local:8428")("up") is None

    class ErrorPayload:
        def read(self) -> bytes:
            return json.dumps({"status": "error", "error": "boom"}).encode("utf-8")

        def __enter__(self) -> ErrorPayload:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda request, timeout=None: ErrorPayload()
    )
    assert pipeline.make_series_count("http://vm.local:8428")("up") is None


def test_dead_candidate_runs_before_the_evidence_gate(tmp_path: Path) -> None:
    """Even with the gate off, a dead candidate is proven by the metric store."""
    repo = make_repo(tmp_path)
    chat = FakeChat(response("flapping"))
    series = fake_series_count({"container_memory_working_set_bytes": 5})
    runner = make_runner(
        repo, tmp_path, chat, series_count=series, evidence_gate_enabled=False
    )

    outcomes = pipeline.run(
        [to_alert_record(dead_input())], runner=runner, echo=lambda _: None
    )

    assert outcomes[0].reason == "dead_candidate"
    assert chat.calls == []


# --------------------------------------------------------------------------- #
# The CLI flags of the gate
# --------------------------------------------------------------------------- #


def test_cli_parses_the_gate_flags() -> None:
    from scripts import tune_alert

    parser = tune_alert.build_parser()
    args = parser.parse_args(["--all"])

    assert args.min_fires == 20
    assert args.min_fires_per_day == 3.0
    assert args.no_evidence_gate is False

    args = parser.parse_args(
        ["--all", "--min-fires", "5", "--min-fires-per-day", "1.5", "--no-evidence-gate"]
    )
    runner = tune_alert.build_runner(args)
    assert runner.min_fires == 5
    assert runner.min_fires_per_day == 1.5
    assert runner.evidence_gate_enabled is False


def test_cli_help_documents_the_no_evidence_gate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        run_cli(["--help"])

    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "--no-evidence-gate" in out
    assert "--min-fires" in out
    assert "--min-fires-per-day" in out
    # argparse wraps the help text, so compare without the line breaks.
    assert "for evaluation only" in " ".join(out.split())


def test_cli_rejects_negative_gate_thresholds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = write_inputs(tmp_path / "inputs.jsonl", make_input(alert=ALERT))

    code = run_cli(["--inputs", str(inputs), "--all", "--min-fires", "-1"])

    assert code == 2
    assert "--min-fires" in capsys.readouterr().err


def test_cli_min_fires_lets_a_low_evidence_alert_reach_the_model(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    inputs = write_inputs(tmp_path / "inputs.jsonl", make_input(alert=ALERT, fires=5))
    out_dir = tmp_path / "out"
    chat = FakeChat(response("flapping"))
    # The fake runner below must also run the CLI's thresholds (T15): the
    # default runner would read the flags itself.
    runner = make_runner(
        repo, tmp_path, chat, min_fires=1, min_fires_per_day=0.1
    )

    code = run_cli(
        ["--inputs", str(inputs), "--all", "--min-fires", "1", "--min-fires-per-day", "0.1"],
        runner=runner,
    )

    assert code == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary[0]["reason"] == "ready"
