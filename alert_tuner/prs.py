"""Turn a verified proposal bundle into one Forgejo pull request per alert.

The module is split in two halves:

* **Pure helpers** -- bundle validation, :func:`gate`, and the branch/title/
  commit/body renderers.  They make no I/O and are fully unit-tested.
* **Execution** -- git via :mod:`subprocess` (argument lists, never a shell) and
  the Forgejo REST API via :mod:`urllib.request`.  Every HTTP call goes through
  :func:`request`, which tests replace.

Safety properties, by construction:

* Dry run is the default.  Nothing leaves the process unless ``execute=True``.
* The token is read from the ``FORGEJO_TOKEN`` environment variable only.  It is
  never accepted on the command line, never logged, and never appears in a URL;
  it is sent as the ``Authorization: token ...`` request header.
* A non-empty refusal list from :func:`gate` blocks both dry and real runs.
* Never merges, never force-pushes and never passes ``--no-verify``.  A dirty
  working tree is refused before anything happens; an existing remote branch is
  only reused with ``update=True``, which adds a commit on top.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

TOKEN_ENV = "FORGEJO_TOKEN"
DEFAULT_REMOTE = "forgejo"
DEFAULT_BASE = "main"
DEFAULT_FORGEJO_URL = "https://git.example.invalid"
BRANCH_PREFIX = "alert-tuner/"
PR_LABELS = ("alert-tuning", "needs-review")

TUNEABLE_CLASSIFICATIONS = ("flapping", "noisy")
CRITICAL = "critical"
PATCH_FIELDS = ("expr", "for", "severity")
HTTP_TIMEOUT_SECONDS = 30

#: Upper bound for a diagnosis without any sentence terminator.
_MAX_SENTENCE_CHARS = 200
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_SENTENCE_SEPARATOR = re.compile(r"(?<=[.!?])\s+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_CODE_SPAN = re.compile(r"`([^`]+)`")

#: Word-start patterns for claims that can be checked against the statistics.
# Claims about how long fires last. "short" alone is too ambiguous ("short window"), and a
# sentence that negates the claim ("rather than sustained", "no flapping") is not a claim.
_SHORT_CLAIM = re.compile(
    r"\b(?:short-lived|short(?:\s+(?:mean|average))?\s+(?:durations?|[\d.]+[- ]?min)|"
    r"brief|transient|momentar|seconds)",
    re.IGNORECASE,
)
_LONG_CLAIM = re.compile(r"\b(?:long-running|prolonged|multi-hour|for hours)", re.IGNORECASE)
_FLAP_CLAIM = re.compile(r"\b(?:flap|oscillat|rapid)", re.IGNORECASE)
_NEGATION = re.compile(
    r"\b(?:no|not|never|without|zero|rather than|instead of|nor|neither|avoid|prevent|suppress)\b",
    re.IGNORECASE,
)
_COUNTED_NOUN = re.compile(r"\s+(?:samples|sentences|steps)\b", re.IGNORECASE)

_THIN_CONFIDENCE = "thin"

#: Exit codes, shared by the CLI.
EXIT_DIRTY = 1
EXIT_BAD_INPUT = 2
EXIT_REFUSED = 3
EXIT_EXECUTION = 4

#: 30-day statistics rendered in the Evidence section, in display order.
STAT_FIELDS = (
    ("fires", "Fires"),
    ("resolved", "Resolved"),
    ("flaps", "Flaps"),
    ("mean_fire_duration_minutes", "Mean fire duration (min)"),
    ("silences", "Silences"),
    ("last_fired", "Last fired"),
)


# --------------------------------------------------------------------------- #
# Bundle validation
# --------------------------------------------------------------------------- #


class BundleError(ValueError):
    """A bundle is unusable; ``key`` names the offending key."""

    def __init__(self, key: str, message: str) -> None:
        super().__init__(f"{key}: {message}")
        self.key = key
        self.message = message


@dataclass(frozen=True)
class Bundle:
    """A validated proposal bundle (see ``.orchestra/spec.md`` for the schema)."""

    alert: str
    classification: str
    action: str
    diagnosis: str
    patch: dict[str, str]
    before: dict[str, str]
    file: str
    diff: str
    stats_30d: dict[str, Any]
    replay: dict[str, Any] | None
    checks: tuple[dict[str, Any], ...]
    model: dict[str, str]
    generated_at: str | None = None


def _require_str(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise BundleError(key, "must be a non-empty string")
    return value


def _require_nested_str(data: Mapping[str, Any], key: str, *, prefix: str) -> str:
    try:
        return _require_str(data, key)
    except BundleError as exc:
        raise BundleError(f"{prefix}.{exc.key}", exc.message) from None


def _require_fields(data: Mapping[str, Any], key: str, fields: Sequence[str]) -> dict[str, str]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise BundleError(key, "must be an object")
    out: dict[str, str] = {}
    for name in fields:
        item = value.get(name)
        if not isinstance(item, str):
            raise BundleError(f"{key}.{name}", "must be a string")
        out[name] = item
    return out


def bundle_from_dict(raw: Any) -> Bundle:
    """Validate a decoded bundle.  Unknown keys are ignored; errors name the key."""
    if not isinstance(raw, dict):
        raise BundleError("<root>", "bundle must be a JSON object")

    checks = raw.get("checks")
    if not isinstance(checks, list):
        raise BundleError("checks", "must be a list")
    for index, check in enumerate(checks):
        if not isinstance(check, dict):
            raise BundleError(f"checks[{index}]", "must be an object")
        if not isinstance(check.get("name"), str) or not check["name"].strip():
            raise BundleError(f"checks[{index}].name", "must be a non-empty string")
        if not isinstance(check.get("ok"), bool):
            raise BundleError(f"checks[{index}].ok", "must be a boolean")
        detail = check.get("detail", "")
        if detail is not None and not isinstance(detail, str):
            raise BundleError(f"checks[{index}].detail", "must be a string")

    # ``stats_30d`` is required but may be empty; an explicit null is refused.
    stats = raw.get("stats_30d")
    if not isinstance(stats, dict):
        raise BundleError("stats_30d", "must be an object")

    replay = raw.get("replay")
    if replay is not None and not isinstance(replay, dict):
        raise BundleError("replay", "must be an object or null")

    generated_at = raw.get("generated_at")
    if generated_at is not None and not isinstance(generated_at, str):
        raise BundleError("generated_at", "must be a string")

    model = raw.get("model")
    if not isinstance(model, dict):
        raise BundleError("model", "must be an object")

    return Bundle(
        alert=_require_str(raw, "alert"),
        classification=_require_str(raw, "classification"),
        action=_require_str(raw, "action"),
        diagnosis=_require_str(raw, "diagnosis"),
        patch=_require_fields(raw, "patch", PATCH_FIELDS),
        before=_require_fields(raw, "before", PATCH_FIELDS),
        file=_require_str(raw, "file"),
        diff=_require_str(raw, "diff"),
        stats_30d=dict(stats),
        replay=dict(replay) if replay is not None else None,
        checks=tuple(
            {"name": c["name"], "ok": c["ok"], "detail": c.get("detail") or ""} for c in checks
        ),
        model={
            "name": _require_nested_str(model, "name", prefix="model"),
            "version": _require_nested_str(model, "version", prefix="model"),
        },
        generated_at=generated_at,
    )


def load_bundle(path: str | os.PathLike[str]) -> Bundle:
    """Read and validate a bundle file.  Raises :class:`BundleError`."""
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except json.JSONDecodeError as exc:
        raise BundleError("<root>", f"invalid JSON: {exc}") from exc
    except OSError as exc:
        raise BundleError("<root>", f"cannot read bundle: {exc}") from exc
    return bundle_from_dict(raw)


# --------------------------------------------------------------------------- #
# Gates
# --------------------------------------------------------------------------- #


def _replay_reduction(bundle: Bundle) -> float | None:
    replay = bundle.replay or {}
    value = replay.get("reduction_pct")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _replay_windows_lost(bundle: Bundle) -> int | None:
    replay = bundle.replay or {}
    value = replay.get("incident_windows_lost")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def gate(bundle: Bundle, *, allow_severity_downgrade: bool = False) -> list[str]:
    """Return the refusal reasons; an empty list means the bundle may open a PR."""
    reasons: list[str] = []

    # 1. Only flapping/noisy alerts with a tune_rule action are tunable.
    if bundle.classification == "healthy":
        reasons.append("healthy alerts get no PR")
    elif bundle.classification == "dead":
        reasons.append("dead alerts need a human: open an issue, do not patch")
    elif bundle.classification not in TUNEABLE_CLASSIFICATIONS:
        reasons.append(
            f"unsupported classification {bundle.classification!r}; "
            f"expected one of {', '.join(TUNEABLE_CLASSIFICATIONS)}"
        )
    if bundle.action != "tune_rule":
        reasons.append(
            f"unsupported action {bundle.action!r}; only 'tune_rule' may open a PR"
        )

    # 2. Every verification check must have passed.
    failed = [check["name"] for check in bundle.checks if check["ok"] is not True]
    if not bundle.checks:
        reasons.append("no verification checks recorded; refusing to open a PR")
    elif failed:
        reasons.append(f"verification check(s) failed: {', '.join(failed)}")

    # 3. Replay must show a real improvement without losing incidents.
    if bundle.replay is None:
        reasons.append("replay evidence is missing; refusing to open a PR")
    else:
        lost = _replay_windows_lost(bundle)
        if lost is None:
            reasons.append("replay.incident_windows_lost is missing or not an integer")
        elif lost != 0:
            reasons.append(
                f"replay lost {lost} incident window(s); a patch must not hide real incidents"
            )
        reduction = _replay_reduction(bundle)
        if reduction is None:
            reasons.append("replay.reduction_pct is missing or not a number")
        elif reduction <= 0:
            reasons.append(
                f"replay.reduction_pct is {reduction:g}; a patch must reduce firing by more than 0"
            )

    # 4. Dropping a critical alert to a lower severity needs an explicit opt-in.
    if (
        bundle.before["severity"] == CRITICAL
        and bundle.patch["severity"] != CRITICAL
        and not allow_severity_downgrade
    ):
        reasons.append(
            f"severity downgrade critical -> {bundle.patch['severity']} refused; "
            "pass --allow-severity-downgrade to accept it"
        )

    # 5. A patch that changes nothing is not a patch.
    if all(bundle.patch[name] == bundle.before[name] for name in PATCH_FIELDS):
        reasons.append("patch is identical to the current rule; nothing to tune")

    return reasons


# --------------------------------------------------------------------------- #
# Pure PR content
# --------------------------------------------------------------------------- #

_SLUG_UNSAFE = re.compile(r"[^a-z0-9]+")


def slugify_alert(alert: str) -> str:
    """Lower-case slug for a branch name: non-alphanumerics collapse to ``-``."""
    return _SLUG_UNSAFE.sub("-", alert.strip().lower()).strip("-")


def branch_name(alert: str) -> str:
    slug = slugify_alert(alert)
    if not slug:
        raise BundleError("alert", "does not contain any characters usable in a branch name")
    return f"{BRANCH_PREFIX}{slug}"


def pr_title(bundle: Bundle, *, update: bool = False) -> str:
    title = f"fix(alerts): tune {bundle.alert} ({bundle.classification})"
    if update:
        title = f"{title} [update]"
    return title


def first_sentence(text: str, *, limit: int = _MAX_SENTENCE_CHARS) -> str:
    """First sentence of ``text``; a run-on without a terminator is clipped."""
    collapsed = " ".join(text.split())
    if not collapsed:
        return ""
    match = _SENTENCE_END.search(collapsed)
    if match is not None:
        return collapsed[: match.start() + 1]
    if len(collapsed) <= limit:
        return collapsed
    clipped = collapsed[:limit]
    return clipped.rsplit(" ", 1)[0] + " ..."


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SEPARATOR.split(text.strip()) if part.strip()]


def _canonical_number(value: float) -> str:
    """One spelling per number, so ``8.40`` and ``8.4`` compare equal."""
    return f"{value:.12g}"


def _add_number(target: set[str], value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    number = float(value)
    if math.isfinite(number):
        target.add(_canonical_number(number))


def _add_numbers_from_text(target: set[str], text: str) -> None:
    for token in _NUMBER.findall(text):
        _add_number(target, float(token))


def _num(stats: Mapping[str, Any], key: str) -> float | None:
    value = stats.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _add_derived_numbers(target: set[str], stats: Mapping[str, Any]) -> None:
    """Ratios and unit conversions of the measured statistics."""
    fires, flaps = _num(stats, "fires"), _num(stats, "flaps")
    paged, true_pos = _num(stats, "paged_incidents"), _num(stats, "true_positive_incidents")
    window, mean = _num(stats, "window_days"), _num(stats, "mean_fire_duration_minutes")
    candidates: list[float] = []
    if fires and flaps is not None:
        candidates.append(flaps / fires * 100)
    if paged and true_pos is not None:
        candidates += [true_pos / paged * 100, (paged - true_pos) / paged * 100]
    if window:
        candidates.append(window * 24)
        if fires:
            candidates.append(fires / (window * 24))
    if mean:
        candidates.append(mean / 60)
    for value in candidates:
        _add_number(target, value)
        _add_number(target, round(value))
        _add_number(target, round(value, 1))


def _supported_numbers(
    diagnosis: str, stats: Mapping[str, Any], original: Mapping[str, Any] | None
) -> set[str]:
    """Every number the measured evidence can vouch for."""
    supported: set[str] = set()
    for value in stats.values():
        _add_number(supported, value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            _add_number(supported, round(value))
            _add_number(supported, round(value, 1))

    # Fractions are quoted as percentages ("0.52" -> "52%"), and a few obvious
    # derived figures (ratios, hours) are legitimate to cite.
    for value in stats.values():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value <= 1:
            _add_number(supported, round(value * 100))
            _add_number(supported, round(value * 100, 1))
    _add_derived_numbers(supported, stats)

    fires = stats.get("fires")
    window_days = stats.get("window_days")
    if (
        isinstance(fires, (int, float))
        and not isinstance(fires, bool)
        and isinstance(window_days, (int, float))
        and not isinstance(window_days, bool)
        and window_days != 0
    ):
        per_day = fires / window_days
        _add_number(supported, per_day)
        _add_number(supported, round(per_day))
        _add_number(supported, round(per_day, 1))

    for key in ("expr", "for", "patch"):
        text = original.get(key) if original else None
        if isinstance(text, str):
            _add_numbers_from_text(supported, text)

    # A number inside inline code is quoted from the evidence, not invented.
    for span in _CODE_SPAN.findall(diagnosis):
        _add_numbers_from_text(supported, span)
    return supported


def _number_supported(
    token: str, sentence: str, end: int, supported: set[str]
) -> bool:
    if re.fullmatch(r"\d+", token):
        value = int(token)
        # Tiny counts (zero/one/two) are not claims about the measurements.
        if value in (0, 1, 2):
            return True
        if value == 3 and _COUNTED_NOUN.match(sentence[end:]):
            return True
    return _canonical_number(float(token)) in supported


def _mean_duration(stats: Mapping[str, Any]) -> float | None:
    value = stats.get("mean_fire_duration_minutes")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _contradicts_measurements(
    sentence: str, stats: Mapping[str, Any]
) -> bool:
    if _NEGATION.search(sentence):
        return False
    mean = _mean_duration(stats)
    if mean is not None:
        if mean >= 30 and _SHORT_CLAIM.search(sentence):
            return True
        if mean <= 5 and _LONG_CLAIM.search(sentence):
            return True
    flaps = stats.get("flaps")
    if not isinstance(flaps, bool) and isinstance(flaps, (int, float)) and flaps == 0:
        if _FLAP_CLAIM.search(sentence):
            return True
    return False


def vet_diagnosis(
    diagnosis: str,
    stats: Mapping[str, Any],
    original: Mapping[str, Any] | None = None,
) -> tuple[str, list[str]]:
    """Keep only diagnosis sentences the measured statistics support.

    Returns ``(kept_text, dropped_sentences)``.  A sentence is dropped when it
    cites an unsupported number or contradicts the measured firing statistics;
    ``kept_text`` is empty when every sentence was dropped.  The input string is
    never modified.
    """
    supported = _supported_numbers(diagnosis, stats, original)
    kept: list[str] = []
    dropped: list[str] = []
    for sentence in _split_sentences(diagnosis):
        unsupported = any(
            not _number_supported(match.group(), sentence, match.end(), supported)
            for match in _NUMBER.finditer(sentence)
        )
        if unsupported or _contradicts_measurements(sentence, stats):
            dropped.append(sentence)
        else:
            kept.append(sentence)
    return " ".join(kept), dropped


def _original_rule(bundle: Bundle) -> dict[str, str]:
    """The rule text a diagnosis number may legitimately quote."""
    return {
        "expr": bundle.before["expr"],
        "for": bundle.before["for"],
        "patch": " ".join(bundle.patch[name] for name in PATCH_FIELDS),
    }


def _vet_bundle_diagnosis(bundle: Bundle) -> tuple[str, list[str]]:
    return vet_diagnosis(bundle.diagnosis, bundle.stats_30d, _original_rule(bundle))


def commit_message(bundle: Bundle, *, update: bool = False) -> str:
    kept_text, _dropped = _vet_bundle_diagnosis(bundle)
    explanation = first_sentence(kept_text) if kept_text else (
        f"Tune {bundle.alert} ({bundle.classification}) based on measured firing statistics."
    )
    return "\n".join(
        [
            pr_title(bundle, update=update),
            "",
            explanation,
            "",
            f"Generated-by: {bundle.model['name']} {bundle.model['version']}",
        ]
    )


def _cell(value: Any) -> str:
    if value is None or value == "":
        return "—"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return lines


def _count(value: Any) -> int | str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return int(value)


def _replay_side(replay: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    original = replay.get("original")
    patched = replay.get("patched")
    return (
        original if isinstance(original, Mapping) else {},
        patched if isinstance(patched, Mapping) else {},
    )


def _change_rows(before: Mapping[str, str], patch: Mapping[str, str]) -> list[list[str]]:
    return [[name, before[name], patch[name]] for name in PATCH_FIELDS]


def _data_span_hours(replay: Mapping[str, Any]) -> Any:
    """``replay.py`` nests the span under ``window``; older bundles had it top-level."""
    window = replay.get("window")
    if isinstance(window, Mapping) and window.get("data_span_hours") is not None:
        return window["data_span_hours"]
    return replay.get("data_span_hours")


def pr_body(bundle: Bundle, *, vmalert_url: str, prometheus: bool = False) -> str:
    """Render the Markdown PR body.  Diff content is never escaped.

    ``prometheus`` names Prometheus in the verify step (used when the URL comes
    from a plain-Prometheus deployment); the default wording names the rules
    evaluator generically, because the same ``/api/v1/rules`` API serves vmalert.
    """
    # Sections end with a blank line, so the next heading gets exactly one
    # separating blank line.
    replay = bundle.replay or {}
    original, patched = _replay_side(replay)
    reduction = replay.get("reduction_pct")
    lost = replay.get("incident_windows_lost")
    lost_count = _count(lost)
    confidence = replay.get("confidence")

    lines: list[str] = ["## What and why", ""]
    lines.append(f"- **Alert:** `{bundle.alert}`")
    lines.append(f"- **Classification:** {bundle.classification}")
    lines.append(f"- **File:** `{bundle.file}`")
    lines.append("")
    kept_text, dropped = _vet_bundle_diagnosis(bundle)
    if kept_text:
        lines.append("Model explanation (checked against the measured statistics):")
        lines.append("")
        lines.append(kept_text)
        lines.append("")
    if dropped:
        lines.append(
            f"_{len(dropped)} sentence(s) of the model's explanation were removed "
            "because they contradict or are not supported by the measured statistics._"
        )
        lines.append("")
        if not kept_text:
            lines.append(
                "The proposed change is justified by the measured statistics and "
                "replay below."
            )
            lines.append("")

    lines += ["## Change", ""]
    lines += _table(["Field", "Before", "After"], _change_rows(bundle.before, bundle.patch))
    lines.append("")
    lines.append(f"```diff\n{bundle.diff.rstrip(chr(10))}\n```")
    lines.append("")

    lines += ["## Evidence", ""]
    window_days = bundle.stats_30d.get("window_days")
    span = f"{window_days}-day" if isinstance(window_days, (int, float)) else "30-day"
    lines.append(f"Firing statistics over the {span} window:")
    lines.append("")
    stats_rows = [
        [label, bundle.stats_30d.get(key)] for key, label in STAT_FIELDS if key in bundle.stats_30d
    ]
    lines += _table(["Metric", "Value"], stats_rows) if stats_rows else ["_No 30-day stats._"]
    lines.append("")
    lines.append("Replay over the recorded history:")
    lines.append("")
    replay_rows: list[list[Any]] = [
        ["Episodes", original.get("episodes"), patched.get("episodes")],
        ["Firing minutes", original.get("firing_minutes"), patched.get("firing_minutes")],
        ["Flaps", original.get("flaps"), patched.get("flaps")],
    ]
    lines += _table(["Replay metric", "Before", "After"], replay_rows)
    lines.append("")
    lines += _table(
        ["Replay outcome", "Value"],
        [
            ["Reduction", f"{reduction}%" if isinstance(reduction, (int, float)) else "—"],
            ["Data span (hours)", _data_span_hours(replay)],
            ["Incident windows lost", lost],
            ["Confidence", confidence],
        ],
    )
    if confidence == _THIN_CONFIDENCE:
        lines.append("")
        lines.append(
            "> **Warning:** replay history is short (thin confidence). Treat these "
            "numbers as indicative, not proof."
        )
    lines.append("")

    lines += ["## Checks", ""]
    for check in bundle.checks:
        mark = "x" if check["ok"] else " "
        detail = f" — {check['detail']}" if check["detail"] else ""
        lines.append(f"- [{mark}] {check['name']}{detail}")
    lines.append("")

    lines += ["## Risk", ""]
    risk = (
        "A longer `for` or a higher threshold delays or suppresses the alert. "
        f"Replay found {lost_count} incident window(s) lost."
    )
    if bundle.before["severity"] != bundle.patch["severity"]:
        risk += (
            f" Severity changes from `{bundle.before['severity']}` to "
            f"`{bundle.patch['severity']}`."
        )
    lines.append(risk)

    lines += [
        "",
        "## Rollback",
        "",
        "`git revert <merge commit>` on the base branch; ArgoCD resyncs the cluster "
        "to the reverted rule set within its normal sync interval.",
    ]

    evaluator = "Prometheus" if prometheus else "the rules evaluator (vmalert or Prometheus)"
    lines += [
        "",
        "## Verify",
        "",
        f"After ArgoCD has synced, confirm {evaluator} loaded the new rule:",
        "",
        "```bash",
        "curl -s "
        + vmalert_url
        + "/api/v1/rules | jq '.data.groups[].rules[] | select(.name==\""
        + bundle.alert
        + "\")'",
        "```",
        "",
        f"Expect one rule named `{bundle.alert}` whose `expr`, `for` and `severity` "
        f"match the *After* column (`{bundle.patch['for']}`, "
        f"`{bundle.patch['severity']}`).",
    ]

    lines += [
        "",
        "---",
        "",
        f"Generated by `{bundle.model['name']} {bundle.model['version']}`. "
        "This PR is machine-generated and needs human review.",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Forgejo API
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ForgejoConfig:
    url: str
    repo: str  # OWNER/NAME
    token: str = field(repr=False)

    def __post_init__(self) -> None:
        if "/" not in self.repo:
            raise ValueError(f"--repo must be OWNER/NAME, got {self.repo!r}")


class ForgejoError(RuntimeError):
    """An API call failed; the message never contains the token."""


class _SameOriginRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects only within the configured origin.

    ``urllib`` copies request headers (including ``Authorization``) onto a
    redirect, so following a cross-origin redirect could hand the token to a
    different host.  Such redirects are refused instead.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old = urllib.parse.urlsplit(req.full_url)
        new = urllib.parse.urlsplit(newurl)
        if (old.scheme, old.netloc) != (new.scheme, new.netloc):
            raise ForgejoError(
                f"refusing cross-origin redirect from {old.netloc} to {new.netloc}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameOriginRedirect())


def _token() -> str:
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not token:
        raise ForgejoError(
            f"{TOKEN_ENV} is not set; export it (never pass tokens on the command line)"
        )
    return token


def request(
    method: str,
    path: str,
    payload: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    config: ForgejoConfig | None = None,
) -> Any:
    """Single choke point for Forgejo HTTP calls.  Tests replace this function.

    ``path`` is an absolute API path such as ``/api/v1/repos/owner/name/pulls``.
    Returns the decoded JSON body (``None`` for empty responses).
    """
    if config is None:
        raise ForgejoError("request() needs a ForgejoConfig")
    token = config.token or _token()
    url = config.url.rstrip("/") + path
    data = None
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/json",
        "User-Agent": "o11y-alert-tuner",
    }
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with _OPENER.open(req, timeout=HTTP_TIMEOUT_SECONDS) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:500]
        except Exception:  # pragma: no cover - defensive
            detail = ""
        raise ForgejoError(f"{method} {path} -> HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise ForgejoError(f"{method} {path} failed: {exc.reason}") from None
    if not body:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return body.decode("utf-8", "replace")


# --------------------------------------------------------------------------- #
# Git
# --------------------------------------------------------------------------- #


class GitError(RuntimeError):
    """A git command failed."""


class DirtyTreeError(GitError):
    """The working tree has uncommitted changes; the run must not proceed."""


@dataclass(frozen=True)
class GitConfig:
    repo_dir: str
    remote: str = DEFAULT_REMOTE
    base: str = DEFAULT_BASE
    name: str = "o11y-alert-tuner"
    email: str = "o11y-alert-tuner@localhost"


def git(args: Sequence[str], *, repo_dir: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run git in ``repo_dir`` with an argument list (never a shell)."""
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise GitError(
            f"git {' '.join(args)} failed ({proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    return proc


def is_dirty(repo_dir: str) -> bool:
    proc = git(["status", "--porcelain", "--untracked-files=all"], repo_dir=repo_dir)
    return bool(proc.stdout.strip())


def remote_branch_exists(config: GitConfig, branch: str) -> bool:
    proc = git(
        ["ls-remote", "--exit-code", "--heads", config.remote, f"refs/heads/{branch}"],
        repo_dir=config.repo_dir,
        check=False,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def apply_patch(config: GitConfig, diff: str) -> None:
    """Apply the bundle diff with ``git apply`` (staged, then committed as-is)."""
    proc = subprocess.run(
        ["git", "apply", "--index", "-"],
        cwd=config.repo_dir,
        input=diff,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise GitError(f"git apply failed: {(proc.stderr or proc.stdout).strip()}")


def _restore_tree(config: GitConfig) -> None:
    """Undo a staged patch so a failed run leaves the tree as it was."""
    git(["reset", "--quiet", "--hard", "HEAD"], repo_dir=config.repo_dir, check=False)


@dataclass
class Planning:
    """What the run would (or did) do."""

    branch: str
    title: str
    commit_message: str
    body: str


def plan(
    bundle: Bundle,
    *,
    update: bool = False,
    vmalert_url: str,
    prometheus: bool = False,
) -> Planning:
    return Planning(
        branch=branch_name(bundle.alert),
        title=pr_title(bundle, update=update),
        commit_message=commit_message(bundle, update=update),
        body=pr_body(bundle, vmalert_url=vmalert_url, prometheus=prometheus),
    )


def render_dry_run(bundle: Bundle, planning: Planning, *, remote: str) -> str:
    return "\n".join(
        [
            f"DRY RUN — would open a pull request on '{remote}' (nothing was pushed):",
            f"  branch: {planning.branch}",
            f"  title:  {planning.title}",
            f"  labels: {', '.join(PR_LABELS)}",
            f"  file:   {bundle.file}",
            "",
            planning.body,
        ]
    )


def _warn(message: str) -> None:
    """Default warning sink: stderr, so stdout stays parseable."""
    print(message, file=sys.stderr)


def _find_open_pr(config: ForgejoConfig, branch: str) -> Mapping[str, Any] | None:
    query = urllib.parse.urlencode({"state": "open", "head": branch, "limit": "50"})
    pulls = request("GET", f"/api/v1/repos/{config.repo}/pulls?{query}", config=config)
    if not isinstance(pulls, list):
        return None
    owner = config.repo.split("/", 1)[0]
    for pr in pulls:
        if not isinstance(pr, Mapping):
            continue
        head = pr.get("head") or {}
        label = f"{owner}/{branch}"
        if head.get("ref") == branch or head.get("label") == label:
            return pr
    return None


def open_or_update_pr(
    config: ForgejoConfig,
    planning: Planning,
    *,
    base: str,
    log: Callable[[str], None] = _warn,
) -> str:
    """Create or update the PR and set labels; return the PR URL."""
    existing = _find_open_pr(config, planning.branch)
    if existing is not None:
        index = existing.get("number")
        if not isinstance(index, int):
            raise ForgejoError("open PR response has no numeric 'number'")
        pull = request(
            "PATCH",
            f"/api/v1/repos/{config.repo}/pulls/{index}",
            {"title": planning.title, "body": planning.body},
            config=config,
        )
    else:
        pull = request(
            "POST",
            f"/api/v1/repos/{config.repo}/pulls",
            {
                "title": planning.title,
                "body": planning.body,
                "head": planning.branch,
                "base": base,
            },
            config=config,
        )
    if not isinstance(pull, Mapping):
        raise ForgejoError("Forgejo returned no pull request object")
    index = pull.get("number")
    if not isinstance(index, int):
        raise ForgejoError("pull request response has no numeric 'number'")

    try:
        request(
            "POST",
            f"/api/v1/repos/{config.repo}/issues/{index}/labels",
            {"labels": list(PR_LABELS)},
            config=config,
        )
    except ForgejoError as exc:
        # Labels are a convenience; an unknown label must not fail the run.
        log(f"warning: could not set labels {', '.join(PR_LABELS)}: {exc}")

    url = pull.get("html_url")
    if not isinstance(url, str):
        url = f"{config.url.rstrip('/')}/{config.repo}/pulls/{index}"
    return url


def execute(
    bundle: Bundle,
    planning: Planning,
    *,
    git_config: GitConfig,
    forgejo: ForgejoConfig,
    update: bool = False,
    log: Callable[[str], None] = _warn,
) -> str:
    """Create the branch, commit, push, and open/update the PR.  Returns the URL."""
    config = git_config
    branch = planning.branch

    if is_dirty(config.repo_dir):
        raise DirtyTreeError(
            "working tree has uncommitted changes; commit or stash them before --execute"
        )

    git(["fetch", config.remote, config.base], repo_dir=config.repo_dir)
    base_ref = f"{config.remote}/{config.base}"
    exists_on_remote = remote_branch_exists(config, branch)
    if exists_on_remote and not update:
        raise GitError(
            f"branch {branch} already exists on {config.remote}; "
            "rerun with --update to add a commit on top"
        )
    if exists_on_remote:
        log(f"updating existing branch {branch}")
        git(["fetch", config.remote, branch], repo_dir=config.repo_dir)
        git(["checkout", "-B", branch, "FETCH_HEAD"], repo_dir=config.repo_dir)
    else:
        git(["checkout", "-b", branch, "--no-track", base_ref], repo_dir=config.repo_dir)

    try:
        apply_patch(config, bundle.diff)
        git(
            [
                "-c",
                f"user.name={config.name}",
                "-c",
                f"user.email={config.email}",
                "commit",
                "--no-gpg-sign",
                "-m",
                planning.commit_message,
            ],
            repo_dir=config.repo_dir,
        )
    except GitError:
        _restore_tree(config)
        raise

    git(["push", "-u", config.remote, branch], repo_dir=config.repo_dir)
    return open_or_update_pr(forgejo, planning, base=config.base, log=log)


__all__ = [
    "BRANCH_PREFIX",
    "DEFAULT_BASE",
    "DEFAULT_FORGEJO_URL",
    "DEFAULT_REMOTE",
    "EXIT_BAD_INPUT",
    "EXIT_DIRTY",
    "EXIT_EXECUTION",
    "EXIT_REFUSED",
    "PR_LABELS",
    "TOKEN_ENV",
    "Bundle",
    "BundleError",
    "DirtyTreeError",
    "ForgejoConfig",
    "ForgejoError",
    "GitConfig",
    "GitError",
    "Planning",
    "apply_patch",
    "branch_name",
    "bundle_from_dict",
    "commit_message",
    "execute",
    "first_sentence",
    "gate",
    "git",
    "is_dirty",
    "load_bundle",
    "open_or_update_pr",
    "plan",
    "pr_body",
    "pr_title",
    "remote_branch_exists",
    "render_dry_run",
    "request",
    "slugify_alert",
    "vet_diagnosis",
]
