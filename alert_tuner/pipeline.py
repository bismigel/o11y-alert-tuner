"""Orchestrate one alert through model -> patch -> checks -> replay -> bundle -> dry-run PR.

The pipeline answers one question per live alert: *is this rule worth tuning, and
if so what is the smallest validated change, and does the recorded history agree
that it helps?*  It is deliberately read-only:

* the model is asked for proposals over HTTP (OpenAI-compatible
  ``/chat/completions``);
* the GitOps repository is only ever **read** — :func:`alert_tuner.gitops.plan_patch`
  renders the patched text in memory and nothing is written back;
* replay only issues ``query_range`` GETs (:func:`alert_tuner.replay.replay`);
* the result of a run is a proposal bundle plus the dry-run PR text, written to
  an output directory.  Opening the PR is a separate, human-driven step
  (``scripts/open_pr.py --execute``).

Every step is a small pure-ish function and every I/O entry point is injectable
(``chat``, ``fetch``, ``tool_runner``), so the tests never touch the network, a
real cluster or a real rules repository.

The per-alert flow (stop at the first failing step, then continue with the next
alert) is:

1. **select** the records from a live-inputs JSONL (``fired`` alerts only unless
   ``--include-quiet``);
2. **evidence**: the deterministic :func:`evidence_gate` decides from the firing
   statistics alone whether the alert has enough evidence to be considered at
   all; a dead candidate (nothing fired, no series) goes to the dead check
   instead of the model;
3. **model**: ``samples`` graded responses; with three or more samples at least
   two must grade ``ok``, the valid ones must agree on ``classification``, and
   the first valid sample whose patch passes ``score_patch`` is the proposal;
4. **route**: ``healthy`` needs no change, ``dead`` needs a human (issue file),
   ``flapping``/``noisy`` continue;
5. **patch**: plan the edit in memory and check it changed something;
6. **checks**: the plan's verification plus ``promtool check rules`` on the
   patched ConfigMap payloads;
7. **replay**: compare the original and patched rule over recorded history;
8. **bundle**: one JSON document per alert, shaped like
   :class:`alert_tuner.prs.Bundle`;
9. **gate**: :func:`alert_tuner.prs.gate` decides whether the dry-run PR text is
   ``ALLOWED`` or ``REFUSED``.

The evidence gate exists because the class is largely a function of the
statistics: a 4B model having a bad day must never turn a healthy alert into a
pull request.  The model only classifies and patches alerts that pass it, and a
dead candidate is proven dead by a metric-existence query, not by the model.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from alert_tuner import gitops, prs
from alert_tuner.grader import grade_response
from alert_tuner.io import build_messages, read_jsonl
from alert_tuner.paths import DATA_DIR
from alert_tuner.replay import ReplayError, http_fetch, replay_with_backoff
from eval.patch_quality import metric_names, score_patch

DEFAULT_INPUTS = DATA_DIR / "live_inputs.jsonl"
DEFAULT_OUT_DIR = DATA_DIR / "tune_out"
DEFAULT_REPO = "<your-gitops-repo>"
DEFAULT_RULES_GLOB = gitops.DEFAULT_RULES_GLOB
DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "o11y-alert-tuner-4b"
DEFAULT_API_KEY = "ollama"
DEFAULT_VM_URL = "http://localhost:18428"
DEFAULT_SAMPLES = 3
DEFAULT_DAYS = 14
DEFAULT_MODEL_VERSION = "unknown"
DEFAULT_VMALERT_URL = "http://vmalert.monitoring.svc:8880"
#: The model is only asked about alerts with at least this much firing evidence.
DEFAULT_MIN_FIRES = 20
DEFAULT_MIN_FIRES_PER_DAY = 3.0
#: ``window_days`` assumed when the stats do not carry one.
DEFAULT_WINDOW_DAYS = 30.0
#: A dead candidate needs at least this much window to be worth a metric check.
DEAD_CANDIDATE_MIN_WINDOW_DAYS = 14.0
#: ``start`` of the VictoriaMetrics ``/api/v1/series`` metric-existence lookup.
SERIES_LOOKUP_DAYS = 3  # absolute start: relative "-3d" is VictoriaMetrics-only
#: Timeout for the metric-existence lookup.
SERIES_LOOKUP_TIMEOUT_S = 30.0

#: Sample 0 is the proposal; it must be deterministic.
PROPOSAL_TEMPERATURE = 0.0
#: The remaining samples exist only to measure class stability.
OTHER_TEMPERATURE = 0.7
#: Replay step and the minimum original firing episode that counts as an incident.
REPLAY_STEP_S = 60
REPLAY_INCIDENT_MIN = 30.0
#: Per-sample request timeout for the model endpoint.
REQUEST_TIMEOUT_S = 180.0
#: ``promtool check rules`` timeout.
PROMTOOL_TIMEOUT_S = 60
#: Characters of promtool output kept in the check detail.
DETAIL_TAIL_CHARS = 500
MAX_TOKENS = 900

#: Characters of an outcome's ``detail`` shown in the summary table.
DETAIL_CLIP_CHARS = 60

#: Per-alert outcomes, in flow order.
REASONS = (
    "insufficient_evidence",
    "dead_candidate",
    "invalid_sample",
    "unstable_class",
    "poor_patch",
    "healthy_no_change",
    "dead_needs_human",
    "not_in_repo",
    "ambiguous",
    "patch_problems",
    "no_change",
    "replay_error",
    "ready",
    "gate_refused",
)

#: Rendered strings used by the dead-alert issue file.
DEAD_ISSUE_HINT = "dead alerts need a human: check that the metric still exists"
#: The patch line of a dead-candidate issue: nothing is proposed.
DEAD_CANDIDATE_PATCH_TEXT = "(none: a dead alert gets no patch)"
ISSUE_COLUMNS = (
    ("fires", "Fires"),
    ("resolved", "Resolved"),
    ("flaps", "Flaps"),
    ("silences", "Silences"),
    ("last_fired", "Last fired"),
)

#: ``chat(messages, temperature) -> response text``, or :class:`ModelUnreachable`.
Chat = Callable[[Sequence[Mapping[str, str]], float], str]
#: ``replay_fetch(expr, start, end, step_s) -> data.result`` (see ``replay.py``).
ReplayFetch = Callable[[str, datetime, datetime, int], Sequence[Mapping[str, Any]]]
#: Runs ``promtool check rules <path>`` and returns ``(returncode, output)``.
ToolRunner = Callable[[str, Path], tuple[int, str]]
#: ``gate(bundle) -> refusal reasons``.
Gate = Callable[[prs.Bundle], list[str]]
#: ``series_count(metric) -> series count, or None when existence is unknowable``.
SeriesCount = Callable[[str], "int | None"]


class PipelineError(Exception):
    """Base class for expected, user-facing pipeline failures."""


class InputError(PipelineError):
    """The arguments or the input records cannot be used (CLI exit code 2)."""


class ModelUnreachable(PipelineError):
    """The model endpoint could not be called at all."""


class SampleInvalid(PipelineError):
    """Too few samples graded ``ok``."""


class PoorPatch(PipelineError):
    """No valid sample carries a patch that passes the quality heuristic."""


class UnstableClass(PipelineError):
    """The samples disagree on the classification."""

    def __init__(self, votes: Mapping[str, int]) -> None:
        self.votes = dict(votes)
        super().__init__(
            "samples disagree on classification: "
            + ", ".join(f"{name}={count}" for name, count in self.votes.items())
        )


# --------------------------------------------------------------------------- #
# Input records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AlertRecord:
    """One usable record from a live-inputs JSONL."""

    alert: str
    record_input: dict[str, Any]
    stats_30d: dict[str, Any]
    source_id: str | None = None

    @property
    def fires(self) -> int:
        value = self.stats_30d.get("fires")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0
        return int(value)

    @property
    def is_quiet(self) -> bool:
        """Nothing fired in the window, so there is nothing to tune."""
        return self.fires == 0


def _alert_name(record: Mapping[str, Any]) -> str | None:
    record_input = record.get("input")
    if not isinstance(record_input, Mapping):
        return None
    rule = record_input.get("alert_rule")
    if not isinstance(rule, Mapping):
        return None
    name = rule.get("alert")
    return name.strip() if isinstance(name, str) and name.strip() else None


def to_alert_record(record: Mapping[str, Any]) -> AlertRecord:
    """Convert one JSONL object; raises :class:`InputError` when unusable."""
    alert = _alert_name(record)
    if alert is None:
        raise InputError("record has no input.alert_rule.alert")
    record_input = record["input"]
    stats = record_input.get("stats_30d")
    source_id = record.get("id")
    return AlertRecord(
        alert=alert,
        record_input=dict(record_input),
        stats_30d=dict(stats) if isinstance(stats, Mapping) else {},
        source_id=source_id if isinstance(source_id, str) else None,
    )


def select_records(
    records: Iterable[Mapping[str, Any]],
    *,
    alerts: Sequence[str] = (),
    include_quiet: bool = False,
    limit: int | None = None,
) -> list[AlertRecord]:
    """Pick and order the alerts to process.

    By default rules that never fired are dropped (nothing to tune); pass
    ``include_quiet`` to keep them.  A record that cannot be turned into an
    alert is skipped.  Raises :class:`InputError` when a requested alert is not
    in ``records``.
    """
    parsed: list[AlertRecord] = []
    for record in records:
        try:
            parsed.append(to_alert_record(record))
        except InputError:
            continue

    if alerts:
        wanted = list(dict.fromkeys(alerts))
        by_name: dict[str, AlertRecord] = {}
        for item in parsed:
            by_name.setdefault(item.alert, item)
        unknown = [name for name in wanted if name not in by_name]
        if unknown:
            raise InputError(
                "alert(s) not found in the inputs: " + ", ".join(unknown)
            )
        selected = [by_name[name] for name in wanted]
        if not include_quiet:
            quiet = [item.alert for item in selected if item.is_quiet]
            if quiet:
                raise InputError(
                    "alert(s) never fired in the stats window: "
                    + ", ".join(quiet)
                    + " (pass --include-quiet to process them anyway)"
                )
    else:
        selected = parsed if include_quiet else [item for item in parsed if not item.is_quiet]

    if limit is not None:
        if limit < 0:
            raise InputError("--limit must not be negative")
        if limit:
            selected = selected[:limit]
    return selected


def load_records(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read a live-inputs JSONL; raises :class:`InputError` when unusable."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"inputs file not found: {path}")
    try:
        return read_jsonl(path)
    except ValueError as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc


# --------------------------------------------------------------------------- #
# Evidence gate: is the alert worth the model's time at all?
# --------------------------------------------------------------------------- #


def _stats_number(stats: Mapping[str, Any], key: str) -> float | None:
    """A numeric ``stats_30d`` value; ``None`` when missing or not a number."""
    value = stats.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def window_days_of(record: AlertRecord) -> float:
    """``stats_30d.window_days``, defaulting to 30 for missing or non-positive values."""
    value = _stats_number(record.stats_30d, "window_days")
    if value is None or value <= 0:
        return DEFAULT_WINDOW_DAYS
    return value


def fires_per_day_of(record: AlertRecord) -> float:
    """Firing rate over the stats window (per day)."""
    return record.fires / window_days_of(record)


def is_dead_candidate(
    record: AlertRecord,
    *,
    min_window_days: float = DEAD_CANDIDATE_MIN_WINDOW_DAYS,
) -> bool:
    """A quiet alert with no series over a long-enough window: maybe really dead.

    Only such alerts go to :func:`dead_check`; every other quiet alert is simply
    not selected, as before.  A missing ``distinct_series`` counts as zero, so an
    alert whose stats do not say otherwise can still be checked (a dead
    candidate never produces a patch or a PR either way).
    """
    series = _stats_number(record.stats_30d, "distinct_series")
    return (
        record.fires == 0
        and (series is None or series == 0)
        and window_days_of(record) >= min_window_days
    )


def dead_candidate_series(
    record: AlertRecord,
    *,
    min_window_days: float = DEAD_CANDIDATE_MIN_WINDOW_DAYS,
) -> int | None:
    """``stats_30d.distinct_series`` of a dead candidate, else ``None``.

    The dead check only proves the metric question, which is only asked for an
    alert that never fired while series data shows nothing.  A live-inputs record
    (``alert_tuner.live``) carries ``distinct_series: None`` for a rule that never
    fired because it never fetched any series, so a missing count *and* no
    firing history counts as zero series.
    """
    if not is_dead_candidate(record, min_window_days=min_window_days):
        return None
    series = _stats_number(record.stats_30d, "distinct_series")
    if series is not None:
        return int(series)
    last_fired = record.stats_30d.get("last_fired")
    return 0 if last_fired in (None, "") else None


def evidence_gate(
    record: AlertRecord,
    *,
    min_fires: int = DEFAULT_MIN_FIRES,
    min_fires_per_day: float = DEFAULT_MIN_FIRES_PER_DAY,
) -> str | None:
    """Decide deterministically whether an alert has enough evidence to be tuned.

    Class is largely a function of the statistics, so a healthy alert must never
    reach a PR because a 4B model had a bad day.  Returns the stop reason
    ``insufficient_evidence`` when the alert fired fewer than *min_fires* times
    or fewer than *min_fires_per_day* times per day over its window (a missing
    ``window_days`` means 30), and ``None`` when the model may look at it.
    """
    if record.fires < min_fires:
        return "insufficient_evidence"
    if fires_per_day_of(record) < min_fires_per_day:
        return "insufficient_evidence"
    return None


def evidence_detail(
    record: AlertRecord,
    *,
    min_fires: int = DEFAULT_MIN_FIRES,
    min_fires_per_day: float = DEFAULT_MIN_FIRES_PER_DAY,
) -> str:
    """One line explaining why :func:`evidence_gate` stopped an alert."""
    window = window_days_of(record)
    rate = fires_per_day_of(record)
    reason = (
        f"fires {record.fires} < {min_fires}"
        if record.fires < min_fires
        else f"{rate:.1f}/day < {min_fires_per_day:g}/day"
    )
    return f"{reason} over {window:g} days"


# --------------------------------------------------------------------------- #
# Dead check: does the expression's metric still exist?
# --------------------------------------------------------------------------- #


class DeadVerdict(NamedTuple):
    """Outcome of :func:`dead_check`: the detail line and the issue diagnosis.

    ``diagnosis`` is ``None`` when no issue file may be written (the metric store
    could not answer, so nothing is proven).
    """

    detail: str
    diagnosis: str | None = None


def expression_metrics(record: AlertRecord) -> list[str]:
    """Metric names of the record's expression, in order, without duplicates."""
    rule = record.record_input.get("alert_rule")
    expr = rule.get("expr") if isinstance(rule, Mapping) else None
    if not isinstance(expr, str) or not expr.strip():
        return []
    return list(dict.fromkeys(metric_names(expr)))


def make_series_count(
    vm_url: str = DEFAULT_VM_URL,
    *,
    timeout: float = SERIES_LOOKUP_TIMEOUT_S,
) -> SeriesCount:
    """The default :data:`SeriesCount`: count series with ``/api/v1/series``.

    One GET of ``{vm_url}/api/v1/series?match[]={__name__="<metric>"}&start=<unix now-3d>``
    per metric; ``None`` on any error (an unknown store proves nothing).
    """
    base = vm_url.rstrip("/") + "/api/v1/series"

    def series_count(metric: str) -> int | None:
        start = int(time.time()) - SERIES_LOOKUP_DAYS * 86400
        params = urllib.parse.urlencode(
            {"match[]": f'{{__name__="{metric}"}}', "start": str(start)}
        )
        url = f"{base}?{params}"
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
        except (urllib.error.URLError, OSError, ValueError):
            return None
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, Mapping) or payload.get("status") != "success":
            return None
        data = payload.get("data")
        if not isinstance(data, list):
            return None
        return len(data)

    return series_count


def dead_check(record: AlertRecord, *, series_count: SeriesCount) -> DeadVerdict:
    """Prove (or fail to prove) that a dead candidate's metrics exist.

    * a metric with no series -> ``metric absent: <names>`` (an issue is written);
    * every metric exists but the alert never fired -> its label selectors match
      nothing -> ``selector matches no series (metrics exist: <names>)``;
    * the store cannot answer (``None``) or the expression has no metric name ->
      ``could not verify metric existence`` and no issue.

    Never produces a patch: a dead alert needs a human.
    """
    names = expression_metrics(record)
    if not names:
        return DeadVerdict("could not verify metric existence")

    missing: list[str] = []
    found: list[str] = []
    for name in names:
        count = series_count(name)
        if count is None:
            return DeadVerdict("could not verify metric existence")
        if count == 0:
            missing.append(name)
        else:
            found.append(name)

    if missing:
        absent = ", ".join(missing)
        return DeadVerdict(
            f"metric absent: {absent}",
            f"The metric(s) {absent} have no series in the metric store, "
            "so this alert cannot fire.",
        )
    existing = ", ".join(found)
    return DeadVerdict(
        f"selector matches no series (metrics exist: {existing})",
        "The metrics exist but the label selectors match no series, "
        "so this alert cannot fire.",
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


def _http_chat(
    messages: Sequence[Mapping[str, str]],
    temperature: float,
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout: float = REQUEST_TIMEOUT_S,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [dict(message) for message in messages],
        "temperature": temperature,
        "max_tokens": MAX_TOKENS,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace").strip()[:500]
        except Exception:  # noqa: BLE001 - best-effort error detail
            detail = ""
        suffix = f": {detail}" if detail else ""
        raise ModelUnreachable(f"POST {url} failed with HTTP {exc.code}{suffix}") from exc
    except urllib.error.URLError as exc:
        raise ModelUnreachable(f"could not reach {url}: {exc.reason}") from exc
    except OSError as exc:
        raise ModelUnreachable(f"POST {url} failed: {exc}") from exc

    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelUnreachable(f"{url} returned a non-JSON body") from exc
    try:
        content = decoded["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelUnreachable(f"{url} returned no choices[0].message.content") from exc
    return content if isinstance(content, str) else ""


def make_chat(
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str = DEFAULT_API_KEY,
    timeout: float = REQUEST_TIMEOUT_S,
) -> Chat:
    """The default :data:`Chat`: ``POST {base_url}/chat/completions`` (urllib only)."""

    def chat(messages: Sequence[Mapping[str, str]], temperature: float) -> str:
        return _http_chat(
            messages,
            temperature,
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
        )

    return chat


@dataclass(frozen=True)
class Proposal:
    """The graded, class-agreed model output for one alert."""

    payload: dict[str, Any]
    votes: dict[str, int]
    samples_valid: int = 0
    chosen_index: int = 0

    @property
    def classification(self) -> str:
        return str(self.payload.get("classification", ""))

    @property
    def action(self) -> str:
        return str(self.payload.get("action", ""))

    @property
    def diagnosis(self) -> str:
        return str(self.payload.get("diagnosis", ""))

    @property
    def patch(self) -> dict[str, str]:
        patch = self.payload.get("patch")
        if not isinstance(patch, Mapping):
            raise ProposalNotTunable(
                f"classification {self.classification!r} has no patch; nothing to tune"
            )
        return {key: patch[key] for key in gitops.PATCH_KEYS}

    @property
    def patch_text(self) -> str:
        """The model's patch as YAML (empty string when there is none)."""
        patch = self.payload.get("patch")
        if not isinstance(patch, Mapping):
            return ""
        return yaml.safe_dump(
            {key: str(patch[key]) for key in gitops.PATCH_KEYS if key in patch},
            sort_keys=False,
            default_flow_style=False,
        ).rstrip("\n")

    @property
    def votes_text(self) -> str:
        """``flapping=3`` style summary, most votes first."""
        return ",".join(f"{name}={count}" for name, count in self.votes.items())


class ProposalNotTunable(PipelineError):
    """The agreed proposal carries no patch (class routed elsewhere)."""


def sample_temperatures(samples: int = DEFAULT_SAMPLES) -> list[float]:
    """Sample 0 is deterministic (the proposal); the rest measure stability."""
    if samples < 1:
        raise ValueError("samples must be at least 1")
    return [PROPOSAL_TEMPERATURE] + [OTHER_TEMPERATURE] * (samples - 1)


def votes_of(classifications: Iterable[str]) -> dict[str, int]:
    votes: dict[str, int] = {}
    for name in classifications:
        votes[name] = votes.get(name, 0) + 1
    return dict(sorted(votes.items(), key=lambda item: (-item[1], item[0])))


def propose(
    record: AlertRecord,
    *,
    chat: Chat,
    samples: int = DEFAULT_SAMPLES,
    alert_name: str | None = None,
) -> Proposal:
    """Ask the model ``samples`` times, grade each, and pick a good sample.

    Every sample is graded.  With three or more samples at least two must be
    valid (and agree on ``classification``); with fewer, all must be valid.
    Class stability is computed over the valid samples only.  The proposal is
    the first valid sample, in call order, whose patch passes
    :func:`eval.patch_quality.score_patch`; healthy or patchless payloads pass
    without further checks.  Only the class-routed alerts (``flapping``,
    ``noisy``) are quality-checked from here on: ``dead`` proposals go to an
    issue file and ``healthy`` ones to ``healthy_no_change``, so neither is held
    to a patch-quality bar.

    Raises :class:`SampleInvalid` when too few samples grade ``ok``,
    :class:`UnstableClass` when the valid samples disagree on ``classification``,
    :class:`PoorPatch` when no valid sample carries a usable patch and
    :class:`ModelUnreachable` when the endpoint cannot be called.  *After* the
    first successful call, a failing later call is reported as
    :class:`SampleInvalid` (the endpoint works; that sample did not).
    """
    name = alert_name or record.alert
    messages = build_messages(record.record_input)
    temperatures = sample_temperatures(samples)

    texts: list[str] = []
    for temperature in temperatures:
        try:
            texts.append(chat(messages, temperature))
        except ModelUnreachable:
            if not texts:
                raise
            raise SampleInvalid(
                f"sample {len(texts)} could not be requested (endpoint error)"
            ) from None

    valid: list[tuple[int, dict[str, Any]]] = []
    invalid_codes: list[str] = []
    for index, text in enumerate(texts):
        grade = grade_response(text, alert_name=name)
        if grade.ok and isinstance(grade.payload, dict):
            valid.append((index, grade.payload))
        else:
            invalid_codes.extend(grade.error_codes or ["unknown error"])

    # With >= 3 samples, one garbled expression must not drop the alert; with
    # fewer, the old rule stands: every sample has to be valid.
    required = 2 if len(texts) >= 3 else len(texts)
    if len(valid) < required:
        codes = ", ".join(sorted(set(invalid_codes))) or "unknown error"
        raise SampleInvalid(
            f"only {len(valid)} of {len(texts)} samples were valid (need {required}); "
            f"error codes: {codes}"
        )

    classes = [str(payload.get("classification", "")) for _index, payload in valid]
    votes = votes_of(classes)
    invalid = len(texts) - len(valid)
    if invalid:
        votes["invalid"] = invalid
        votes = dict(sorted(votes.items(), key=lambda item: (-item[1], item[0])))
    if len(set(classes)) != 1:
        raise UnstableClass(votes)

    rule = record.record_input.get("alert_rule")
    rule = rule if isinstance(rule, Mapping) else {}
    checks_quality = set(classes) - {"dead", "healthy"}
    scored = [
        (index, payload, score_patch(rule, payload) if checks_quality else None)
        for index, payload in valid
    ]
    for index, payload, quality in scored:
        if not checks_quality or (quality is not None and quality.all_ok):
            return Proposal(
                payload=payload,
                votes=votes,
                samples_valid=len(valid),
                chosen_index=index,
            )

    first_index, _first_payload, first_quality = scored[0]
    failing = [
        check for check, ok in (first_quality.checks if first_quality else {}).items() if not ok
    ]
    detail = ", ".join(failing) or "no checks reported"
    raise PoorPatch(
        f"no valid sample has a usable patch; sample {first_index} fails: {detail}"
    )


# --------------------------------------------------------------------------- #
# Patch plan and checks
# --------------------------------------------------------------------------- #


def plan_step(
    repo: Path,
    alert: str,
    patch: Mapping[str, Any],
    *,
    rules_glob: str = DEFAULT_RULES_GLOB,
) -> gitops.PatchPlan:
    """Plan the patch in memory; raises the :class:`gitops.GitOpsError` subclasses."""
    return gitops.plan_patch(Path(repo), alert, patch, rules_glob)


def embedded_rules_documents(text: str) -> list[str]:
    """Every ConfigMap ``data`` value that is itself a rules document.

    A value counts when it parses to a mapping carrying a ``groups`` key.  The
    multi-document text is loaded with ``yaml.safe_load_all``.
    """
    documents: list[str] = []
    try:
        loaded = list(yaml.safe_load_all(text))
    except yaml.YAMLError:
        return documents
    for document in loaded:
        if not isinstance(document, Mapping):
            continue
        data = document.get("data")
        if not isinstance(data, Mapping):
            continue
        for value in data.values():
            if not isinstance(value, str):
                continue
            try:
                parsed = yaml.safe_load(value)
            except yaml.YAMLError:
                continue
            if isinstance(parsed, Mapping) and "groups" in parsed:
                documents.append(value)
    return documents


def default_tool_runner(name: str, path: Path) -> tuple[int, str]:
    """Run ``<name> check rules <path>`` with an argument list and a timeout."""
    try:
        completed = subprocess.run(
            [name, "check", "rules", str(path)],
            capture_output=True,
            text=True,
            timeout=PROMTOOL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, f"{name} execution failed: {exc}"
    return completed.returncode, f"{completed.stdout or ''}{completed.stderr or ''}"


def _tail(text: str) -> str:
    cleaned = " ".join(text.split())
    return cleaned[-DETAIL_TAIL_CHARS:]


def promtool_check(
    text: str,
    *,
    tool_runner: ToolRunner | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[str, Any]:
    """Validate every embedded rules document of ``text`` with ``promtool``.

    A missing ``promtool`` is a failed check, not a silent pass: a rule that
    cannot be validated must not reach a pull request.
    """
    if which("promtool") is None:
        return {"name": "promtool", "ok": False, "detail": "promtool not found"}

    documents = embedded_rules_documents(text)
    if not documents:
        return {
            "name": "promtool",
            "ok": False,
            "detail": "no embedded rules document found in the patched file",
        }

    runner = tool_runner or default_tool_runner
    outputs: list[str] = []
    ok = True
    with tempfile.TemporaryDirectory(prefix="o11y-pipeline-promtool-") as tmp_dir:
        for index, document in enumerate(documents):
            path = Path(tmp_dir) / f"rules-{index}.yaml"
            path.write_text(document, encoding="utf-8")
            returncode, output = runner("promtool", path)
            outputs.append(output)
            if returncode != 0:
                ok = False
    detail = _tail("\n".join(part for part in outputs if part.strip())) or (
        "all embedded rules documents passed" if ok else "promtool failed"
    )
    return {"name": "promtool", "ok": ok, "detail": detail}


def checks_for_plan(
    plan: gitops.PatchPlan,
    *,
    tool_runner: ToolRunner | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[dict[str, Any]]:
    """The verification checks recorded in a bundle."""
    checks: list[dict[str, Any]] = [
        {"name": "verify_edit", "ok": True, "detail": "no problems"},
        promtool_check(plan.after, tool_runner=tool_runner, which=which),
    ]
    return checks


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #


def replay_step(
    original: Mapping[str, Any],
    patched: Mapping[str, Any],
    *,
    fetch: ReplayFetch,
    days: int = DEFAULT_DAYS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Replay the original and patched rule over ``[now - days, now]``."""
    end = now or datetime.now(UTC)
    start = end - timedelta(days=days)
    return replay_with_backoff(
        fetch,
        original,
        patched,
        start=start,
        end=end,
        step_s=REPLAY_STEP_S,
        incident_min=REPLAY_INCIDENT_MIN,
    )


def _replay_side(values: Mapping[str, Any]) -> dict[str, str]:
    """``{"expr", "for"}`` for replay; a rule without ``for`` is ``0m``."""
    expr = values.get("expr") or ""
    return {"expr": str(expr), "for": str(values.get("for") or "0m")}


# --------------------------------------------------------------------------- #
# Bundle and PR text
# --------------------------------------------------------------------------- #


def utc_timestamp(moment: datetime | None = None) -> str:
    """UTC ISO timestamp ``YYYY-MM-DDTHH:MM:SSZ``."""
    return (moment or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_bundle(
    *,
    record: AlertRecord,
    proposal: Proposal,
    plan: gitops.PatchPlan,
    replay_result: dict[str, Any],
    checks: Sequence[Mapping[str, Any]],
    model_name: str,
    model_version: str = DEFAULT_MODEL_VERSION,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Assemble the bundle dict accepted by :func:`alert_tuner.prs.bundle_from_dict`."""
    before_values = plan.before_values
    return {
        "alert": plan.alert,
        "classification": proposal.classification,
        "action": proposal.action,
        "diagnosis": proposal.diagnosis,
        "patch": {key: str(proposal.patch[key]) for key in gitops.PATCH_KEYS},
        "before": {key: str(before_values.get(key) or "") for key in gitops.PATCH_KEYS},
        "file": plan.location.file,
        "diff": plan.diff,
        "stats_30d": dict(record.stats_30d),
        "replay": replay_result,
        "checks": [
            {
                "name": str(check["name"]),
                "ok": bool(check["ok"]),
                "detail": str(check.get("detail") or ""),
            }
            for check in checks
        ],
        "model": {"name": model_name, "version": model_version},
        "generated_at": generated_at or utc_timestamp(),
    }


def render_pr_text(
    bundle: prs.Bundle,
    reasons: Sequence[str],
    *,
    vmalert_url: str = DEFAULT_VMALERT_URL,
    prometheus: bool = False,
) -> str:
    """The dry-run PR text: the gate verdict on top, then the PR it would open."""
    verdict = "ALLOWED" if not reasons else "REFUSED: " + "; ".join(reasons)
    planning = prs.plan(bundle, vmalert_url=vmalert_url, prometheus=prometheus)
    return "\n".join(
        [
            f"GATE: {verdict}",
            "",
            "DRY RUN — nothing was written to the GitOps repository and nothing was pushed.",
            f"  branch: {planning.branch}",
            f"  title:  {planning.title}",
            f"  file:   {bundle.file}",
            "",
            planning.body,
        ]
    )


def render_issue(
    record: AlertRecord,
    proposal: Proposal,
    *,
    generated_at: str,
    patch_text: str | None = None,
) -> str:
    """The issue body for a ``dead`` alert: a human must check the metric.

    *patch_text* overrides the rendered patch; a dead candidate from
    :func:`dead_check` has no patch at all and passes
    :data:`DEAD_CANDIDATE_PATCH_TEXT`.
    """
    patch = proposal.patch_text if patch_text is None else patch_text
    lines = [
        f"# Dead alert: `{record.alert}`",
        "",
        f"_Generated {generated_at} by the alert tuner from the last "
        f"{record.stats_30d.get('window_days', 'N')} days of firing history._",
        "",
        "## Diagnosis",
        "",
        proposal.diagnosis.strip(),
        "",
        "## Firing statistics",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key, label in ISSUE_COLUMNS:
        if key in record.stats_30d:
            lines.append(f"| {label} | {record.stats_30d[key]} |")
    lines += [
        "",
        "## Suggested patch (not applied)",
        "",
        "```yaml",
        patch.rstrip("\n"),
        "```",
        "",
        "## What to do",
        "",
        f"{DEAD_ISSUE_HINT} before changing anything. A dead alert is usually a "
        "renamed or removed metric, a wrong label selector, or a rule whose "
        "threshold can no longer be reached — none of which a patch can decide "
        "on its own.",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# The per-alert flow
# --------------------------------------------------------------------------- #


@dataclass
class AlertOutcome:
    """What happened to one alert."""

    alert: str
    reason: str
    classification: str | None = None
    votes: dict[str, int] = field(default_factory=dict)
    gate_reasons: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    detail: str = ""

    @property
    def votes_text(self) -> str:
        return ",".join(f"{name}={count}" for name, count in self.votes.items())

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "alert": self.alert,
            "classification": self.classification,
            "votes": dict(self.votes),
            "reason": self.reason,
            "detail": self.detail or None,
            "gate_reasons": list(self.gate_reasons),
            "files": list(self.files),
        }


@dataclass
class Runner:
    """Everything one pipeline run needs; every step is injectable."""

    repo: Path = Path(DEFAULT_REPO)
    rules_glob: str = DEFAULT_RULES_GLOB
    chat: Chat = field(default_factory=make_chat)
    fetch: ReplayFetch | None = None
    tool_runner: ToolRunner | None = None
    which: Callable[[str], str | None] = shutil.which
    gate: Gate = field(default=prs.gate)
    samples: int = DEFAULT_SAMPLES
    days: int = DEFAULT_DAYS
    model_name: str = DEFAULT_MODEL
    model_version: str = DEFAULT_MODEL_VERSION
    vm_url: str = DEFAULT_VM_URL
    vmalert_url: str = DEFAULT_VMALERT_URL
    #: The rules URL is a plain Prometheus, so the PR names Prometheus.
    prometheus: bool = False
    out_dir: Path = field(default_factory=lambda: Path(DEFAULT_OUT_DIR))
    now: Callable[[], datetime] = staticmethod(lambda: datetime.now(UTC))
    #: The deterministic evidence gate (``--no-evidence-gate`` turns it off, for
    #: evaluation only: a healthy alert could then reach the model).
    evidence_gate_enabled: bool = True
    min_fires: int = DEFAULT_MIN_FIRES
    min_fires_per_day: float = DEFAULT_MIN_FIRES_PER_DAY
    #: Metric-existence lookup for dead candidates; ``None`` uses the VM URL.
    series_count: SeriesCount | None = None

    def _fetch(self) -> ReplayFetch:
        return self.fetch if self.fetch is not None else http_fetch(self.vm_url)

    def _series_count(self) -> SeriesCount:
        if self.series_count is not None:
            return self.series_count
        return make_series_count(self.vm_url)

    def _write_dead_issue(
        self, record: AlertRecord, diagnosis: str, *, out_dir: Path
    ) -> Path:
        proposal = Proposal(
            payload={
                "classification": "dead",
                "action": "noop",
                "diagnosis": diagnosis,
                "patch": None,
            },
            votes={"dead": 1},
        )
        path = out_dir / f"{record.alert}.issue.md"
        path.write_text(
            render_issue(
                record,
                proposal,
                generated_at=utc_timestamp(self.now()),
                patch_text=DEAD_CANDIDATE_PATCH_TEXT,
            ),
            encoding="utf-8",
        )
        return path

    def run_alert(self, record: AlertRecord) -> AlertOutcome:
        """Run one alert through the flow, stopping at the first failing step."""
        outcome = AlertOutcome(alert=record.alert, reason="ready")
        out_dir = Path(self.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. A dead candidate is settled by the metric store, never by the model.
        if dead_candidate_series(record) is not None:
            verdict = dead_check(record, series_count=self._series_count())
            outcome.reason = "dead_candidate"
            outcome.detail = verdict.detail
            if verdict.diagnosis is not None:
                outcome.files.append(
                    str(self._write_dead_issue(record, verdict.diagnosis, out_dir=out_dir))
                )
            return outcome

        # 2. The evidence gate: no model request for an alert with too little noise.
        if self.evidence_gate_enabled:
            reason = evidence_gate(
                record,
                min_fires=self.min_fires,
                min_fires_per_day=self.min_fires_per_day,
            )
            if reason is not None:
                outcome.reason = reason
                outcome.detail = evidence_detail(
                    record,
                    min_fires=self.min_fires,
                    min_fires_per_day=self.min_fires_per_day,
                )
                return outcome

        try:
            proposal = propose(record, chat=self.chat, samples=self.samples)
        except SampleInvalid as exc:
            outcome.reason, outcome.detail = "invalid_sample", str(exc)
            return outcome
        except PoorPatch as exc:
            outcome.reason, outcome.detail = "poor_patch", str(exc)
            return outcome
        except UnstableClass as exc:
            outcome.reason, outcome.detail = "unstable_class", str(exc)
            outcome.votes = dict(exc.votes)
            return outcome

        outcome.classification = proposal.classification
        outcome.votes = dict(proposal.votes)

        if proposal.classification == "healthy":
            outcome.reason = "healthy_no_change"
            return outcome
        if proposal.classification == "dead":
            path = out_dir / f"{record.alert}.issue.md"
            path.write_text(
                render_issue(record, proposal, generated_at=utc_timestamp(self.now())),
                encoding="utf-8",
            )
            outcome.reason = "dead_needs_human"
            outcome.files.append(str(path))
            return outcome

        try:
            patch = proposal.patch
        except ProposalNotTunable as exc:
            outcome.reason, outcome.detail = "no_change", str(exc)
            return outcome

        try:
            plan = plan_step(self.repo, record.alert, patch, rules_glob=self.rules_glob)
        except gitops.AlertNotFound as exc:
            outcome.reason, outcome.detail = "not_in_repo", str(exc)
            return outcome
        except gitops.AlertAmbiguous as exc:
            outcome.reason, outcome.detail = "ambiguous", str(exc)
            return outcome
        except gitops.GitOpsError as exc:
            outcome.reason, outcome.detail = "patch_problems", str(exc)
            return outcome

        if plan.problems:
            outcome.reason = "patch_problems"
            outcome.detail = "; ".join(plan.problems)
            return outcome
        if not plan.changed:
            outcome.reason, outcome.detail = "no_change", "the patch is identical to the rule"
            return outcome

        checks = checks_for_plan(plan, tool_runner=self.tool_runner, which=self.which)

        try:
            replay_result = replay_step(
                _replay_side(plan.before_values),
                _replay_side(patch),
                fetch=self._fetch(),
                days=self.days,
                now=self.now(),
            )
        except (ReplayError, ValueError, OSError) as exc:
            outcome.reason, outcome.detail = "replay_error", str(exc)
            return outcome

        bundle_dict = build_bundle(
            record=record,
            proposal=proposal,
            plan=plan,
            replay_result=replay_result,
            checks=checks,
            model_name=self.model_name,
            model_version=self.model_version,
            generated_at=utc_timestamp(self.now()),
        )
        try:
            bundle = prs.bundle_from_dict(bundle_dict)
        except prs.BundleError as exc:
            outcome.reason, outcome.detail = "patch_problems", f"invalid bundle: {exc}"
            return outcome

        bundle_path = out_dir / f"{record.alert}.bundle.json"
        bundle_path.write_text(
            json.dumps(bundle_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        outcome.files.append(str(bundle_path))

        reasons = list(self.gate(bundle))
        outcome.gate_reasons = reasons
        pr_path = out_dir / f"{record.alert}.pr.md"
        pr_path.write_text(
            render_pr_text(
                bundle, reasons, vmalert_url=self.vmalert_url, prometheus=self.prometheus
            ),
            encoding="utf-8",
        )
        outcome.files.append(str(pr_path))

        outcome.reason = "gate_refused" if reasons else "ready"
        return outcome


def write_summary(outcomes: Sequence[AlertOutcome], out_dir: Path) -> Path:
    """Write ``summary.json`` and return its path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.json"
    path.write_text(
        json.dumps(
            [outcome.to_summary_dict() for outcome in outcomes],
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def summary_table(outcomes: Sequence[AlertOutcome]) -> str:
    """Human-readable table: alert, class, votes, reason (+ detail when any)."""
    details = [" ".join(outcome.detail.split())[:DETAIL_CLIP_CHARS] for outcome in outcomes]
    show_detail = any(details)
    header = ("ALERT", "CLASS", "VOTES", "REASON")
    if show_detail:
        header += ("DETAIL",)
    rows: list[tuple[str, ...]] = []
    for outcome, detail in zip(outcomes, details, strict=True):
        row = (
            outcome.alert,
            outcome.classification or "-",
            outcome.votes_text or "-",
            outcome.reason,
        )
        rows.append(row + (detail,) if show_detail else row)
    widths = [max(len(row[index]) for row in (header, *rows)) for index in range(len(header))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(header, widths, strict=True))]
    lines.append("  ".join("-" * width for width in widths))
    lines.extend(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        for row in rows
    )
    return "\n".join(lines)


def run(
    records: Sequence[AlertRecord],
    *,
    runner: Runner,
    echo: Callable[[str], None] = print,
) -> list[AlertOutcome]:
    """Run every record, then write ``summary.json`` and print the table."""
    outcomes: list[AlertOutcome] = []
    for record in records:
        try:
            outcome = runner.run_alert(record)
        except ModelUnreachable as exc:
            # The endpoint is unusable: no later alert can succeed either.
            raise ModelUnreachable(
                f"model endpoint is unreachable at {record.alert}: {exc}"
            ) from exc
        outcomes.append(outcome)

    write_summary(outcomes, Path(runner.out_dir))
    if outcomes:
        echo(summary_table(outcomes))
    else:
        echo("no alerts to process")
    return outcomes


__all__ = [
    "DEAD_CANDIDATE_MIN_WINDOW_DAYS",
    "DEAD_CANDIDATE_PATCH_TEXT",
    "DEFAULT_API_KEY",
    "DEFAULT_BASE_URL",
    "DEFAULT_DAYS",
    "DEFAULT_INPUTS",
    "DEFAULT_MIN_FIRES",
    "DEFAULT_MIN_FIRES_PER_DAY",
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_VERSION",
    "DEFAULT_OUT_DIR",
    "DEFAULT_REPO",
    "DEFAULT_RULES_GLOB",
    "DEFAULT_SAMPLES",
    "DEFAULT_VM_URL",
    "DEFAULT_VMALERT_URL",
    "DEFAULT_WINDOW_DAYS",
    "DEAD_ISSUE_HINT",
    "AlertOutcome",
    "AlertRecord",
    "Chat",
    "DeadVerdict",
    "InputError",
    "ModelUnreachable",
    "PipelineError",
    "PoorPatch",
    "Proposal",
    "ProposalNotTunable",
    "REASONS",
    "Runner",
    "SampleInvalid",
    "SeriesCount",
    "UnstableClass",
    "build_bundle",
    "checks_for_plan",
    "dead_candidate_series",
    "dead_check",
    "default_tool_runner",
    "embedded_rules_documents",
    "evidence_detail",
    "evidence_gate",
    "expression_metrics",
    "fires_per_day_of",
    "is_dead_candidate",
    "load_records",
    "make_chat",
    "make_series_count",
    "plan_step",
    "propose",
    "promtool_check",
    "render_issue",
    "render_pr_text",
    "replay_step",
    "run",
    "sample_temperatures",
    "select_records",
    "summary_table",
    "to_alert_record",
    "utc_timestamp",
    "votes_of",
    "window_days_of",
    "write_summary",
]
