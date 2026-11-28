"""Schema, safety and PromQL validation for o11y-alert-tuner model output.

The result of grading a response is a :class:`GradeResult`:

* ``json_valid``   -- the raw text parsed as a JSON object (strictly, no fences)
* ``schema_valid`` -- exact keys/enums/types required by the system prompt
* ``safety_ok``    -- healthy alerts must remain ``noop`` with ``patch: null``
* ``rule_valid``   -- the rendered alerting rule passed YAML/PromQL/promtool checks

A response is only accepted (``ok``) when every applicable check passes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from alert_tuner.promql import DURATION_PATTERN, validate_rule_patch

CLASSIFICATIONS = ("flapping", "noisy", "dead", "healthy")
ACTIONS = ("tune_rule", "downgrade_severity", "noop")
SEVERITIES = ("critical", "warning", "info")

TOP_LEVEL_KEYS = frozenset({"classification", "action", "diagnosis", "patch"})
PATCH_KEYS = frozenset({"expr", "for", "severity"})
UNHEALTHY_CLASSIFICATIONS = frozenset({"flapping", "noisy", "dead"})

MAX_DIAGNOSIS_LENGTH = 600

_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class GradeIssue:
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class GradeResult:
    ok: bool
    json_valid: bool
    schema_valid: bool
    safety_ok: bool
    rule_valid: bool | None
    validation_mode: Literal["promtool", "fallback", "none"]
    errors: tuple[GradeIssue, ...]
    payload: dict[str, Any] | None = None
    rendered_rule: str | None = None
    salvaged: bool = False

    @property
    def error_codes(self) -> tuple[str, ...]:
        return tuple(issue.code for issue in self.errors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "json_valid": self.json_valid,
            "schema_valid": self.schema_valid,
            "safety_ok": self.safety_ok,
            "rule_valid": self.rule_valid,
            "validation_mode": self.validation_mode,
            "salvaged": self.salvaged,
            "errors": [issue.to_dict() for issue in self.errors],
            "payload": self.payload,
            "rendered_rule": self.rendered_rule,
        }


def _parse_failure(message: str, *, code: str = "invalid_json") -> GradeResult:
    return GradeResult(
        ok=False,
        json_valid=False,
        schema_valid=False,
        safety_ok=False,
        rule_valid=None,
        validation_mode="none",
        errors=(GradeIssue(code, message),),
        payload=None,
        rendered_rule=None,
    )


def validate_schema(payload: Any) -> list[GradeIssue]:
    """Validate the exact JSON schema demanded by ``prompts/system.txt``."""
    if not isinstance(payload, dict):
        return [GradeIssue("invalid_type", "Response must be a single JSON object.")]

    issues: list[GradeIssue] = []
    keys = set(payload)
    missing = sorted(TOP_LEVEL_KEYS - keys)
    extra = sorted(keys - TOP_LEVEL_KEYS)
    if missing:
        issues.append(
            GradeIssue("missing_fields", f"Missing required field(s): {', '.join(missing)}.")
        )
    if extra:
        issues.append(
            GradeIssue("unexpected_fields", f"Unexpected field(s): {', '.join(extra)}.")
        )

    classification = payload.get("classification")
    action = payload.get("action")
    diagnosis = payload.get("diagnosis")
    patch = payload.get("patch")

    if classification not in CLASSIFICATIONS:
        issues.append(
            GradeIssue(
                "invalid_classification",
                f"'classification' must be one of {', '.join(CLASSIFICATIONS)}.",
            )
        )
    if action not in ACTIONS:
        issues.append(
            GradeIssue("invalid_action", f"'action' must be one of {', '.join(ACTIONS)}.")
        )
    if not isinstance(diagnosis, str) or not diagnosis.strip():
        issues.append(
            GradeIssue("invalid_diagnosis", "'diagnosis' must be a non-empty string.")
        )
    elif len(diagnosis) > MAX_DIAGNOSIS_LENGTH:
        issues.append(
            GradeIssue(
                "diagnosis_too_long",
                f"'diagnosis' must be at most {MAX_DIAGNOSIS_LENGTH} characters.",
            )
        )

    if patch is not None:
        if not isinstance(patch, dict):
            issues.append(GradeIssue("invalid_patch", "'patch' must be an object or null."))
        else:
            issues.extend(_validate_patch(patch))

    if classification in UNHEALTHY_CLASSIFICATIONS and patch is None:
        issues.append(
            GradeIssue(
                "missing_patch",
                f"classification '{classification}' requires a non-null 'patch'.",
            )
        )
    if classification in UNHEALTHY_CLASSIFICATIONS and action == "noop":
        issues.append(
            GradeIssue(
                "noop_for_unhealthy",
                "'action' must be 'tune_rule' or 'downgrade_severity' for unhealthy alerts.",
            )
        )

    return issues


def _validate_patch(patch: Mapping[str, Any]) -> list[GradeIssue]:
    issues: list[GradeIssue] = []
    keys = set(patch)
    missing = sorted(PATCH_KEYS - keys)
    extra = sorted(keys - PATCH_KEYS)
    if missing:
        issues.append(
            GradeIssue(
                "missing_patch_fields",
                f"Patch is missing required field(s): {', '.join(missing)}.",
            )
        )
    if extra:
        issues.append(
            GradeIssue(
                "unexpected_patch_fields",
                f"Patch has unexpected field(s): {', '.join(extra)}.",
            )
        )

    expr = patch.get("expr")
    if not isinstance(expr, str) or not expr.strip():
        issues.append(
            GradeIssue("invalid_expr", "'patch.expr' must be a non-empty PromQL string.")
        )

    for_duration = patch.get("for")
    if not isinstance(for_duration, str) or not DURATION_PATTERN.fullmatch(for_duration):
        issues.append(
            GradeIssue(
                "invalid_for",
                "'patch.for' must be a Prometheus duration such as '5m' or '1h30m'.",
            )
        )

    severity = patch.get("severity")
    if severity not in SEVERITIES:
        issues.append(
            GradeIssue(
                "invalid_severity",
                f"'patch.severity' must be one of {', '.join(SEVERITIES)}.",
            )
        )

    return issues


def check_safety(payload: Mapping[str, Any]) -> list[GradeIssue]:
    """Refuse to weaken a healthy alert that is catching real incidents."""
    classification = payload.get("classification")
    if classification != "healthy":
        return []

    issues: list[GradeIssue] = []
    if payload.get("action") != "noop":
        issues.append(
            GradeIssue(
                "unsafe_healthy_action",
                "Healthy alerts must keep action='noop'; weakening a healthy alert is unsafe.",
            )
        )
    if payload.get("patch") is not None:
        issues.append(
            GradeIssue(
                "unsafe_healthy_patch",
                "Healthy alerts must keep patch=null; refusing to modify a healthy alert.",
            )
        )
    return issues


def grade_payload(
    payload: Any,
    *,
    alert_name: str = "TunedAlert",
) -> GradeResult:
    """Grade an already-parsed JSON payload."""
    schema_issues = validate_schema(payload)
    schema_valid = not schema_issues

    safety_issues: list[GradeIssue] = []
    if isinstance(payload, dict):
        safety_issues = check_safety(payload)
    safety_ok = not safety_issues

    errors = [*schema_issues, *safety_issues]
    rule_valid: bool | None = None
    validation_mode: Literal["promtool", "fallback", "none"] = "none"
    rendered_rule: str | None = None

    if schema_valid and isinstance(payload, dict):
        patch = payload.get("patch")
        if patch is None:
            # Nothing to validate: a healthy/noop response is vacuously safe.
            rule_valid = True
        else:
            check = validate_rule_patch(
                patch,
                alert_name=alert_name,
            )
            rule_valid = check.valid
            validation_mode = check.mode
            rendered_rule = check.rendered_rule
            errors.extend(GradeIssue("invalid_rule", message) for message in check.errors)

    ok = schema_valid and safety_ok and rule_valid is not False
    return GradeResult(
        ok=ok,
        json_valid=True,
        schema_valid=schema_valid,
        safety_ok=safety_ok,
        rule_valid=rule_valid,
        validation_mode=validation_mode,
        errors=tuple(errors),
        payload=dict(payload) if isinstance(payload, dict) else None,
        rendered_rule=rendered_rule,
    )


def _balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def salvage_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from a fenced/chatty response.

    Used only by distillation, which re-serialises accepted payloads into a clean
    training target.  Benchmarking uses :func:`grade_response` without salvage.
    """
    candidates: list[str] = []
    fenced = _FENCED_BLOCK.search(text)
    if fenced is not None:
        candidates.append(fenced.group(1))
    candidates.append(text)
    balanced = _balanced_object(text)
    if balanced is not None:
        candidates.append(balanced)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate.strip())
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def grade_response(
    text: str,
    *,
    alert_name: str = "TunedAlert",
    allow_salvage: bool = False,
) -> GradeResult:
    """Grade raw model output.  Strict by default; salvage is distillation-only."""
    if not isinstance(text, str):
        return _parse_failure("Model response is not a string.")

    raw = text.strip()
    if not raw:
        return _parse_failure("Model response was empty.")

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        if not allow_salvage:
            return _parse_failure(f"Response is not valid JSON: {exc}")
        payload = salvage_json_object(raw)
        if payload is None:
            return _parse_failure(f"Response is not valid JSON and could not be salvaged: {exc}")
        result = grade_payload(payload, alert_name=alert_name)
        return replace(result, json_valid=False, salvaged=True)

    if not isinstance(payload, dict):
        return _parse_failure("Response JSON must be an object, not an array or scalar.")
    return grade_payload(payload, alert_name=alert_name)


def canonicalize_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a schema-ordered copy suitable for a clean training target."""
    ordered: dict[str, Any] = {
        key: payload[key] for key in ("classification", "action", "diagnosis", "patch")
    }
    patch = ordered["patch"]
    if isinstance(patch, Mapping):
        ordered["patch"] = {key: patch[key] for key in ("expr", "for", "severity")}
    return ordered


def format_grade_errors(result: GradeResult, limit: int = 3) -> str:
    messages = [f"{issue.code}: {issue.message}" for issue in result.errors[:limit]]
    return "; ".join(messages) if messages else "unknown validation error"


__all__ = [
    "ACTIONS",
    "CLASSIFICATIONS",
    "MAX_DIAGNOSIS_LENGTH",
    "PATCH_KEYS",
    "SEVERITIES",
    "TOP_LEVEL_KEYS",
    "GradeIssue",
    "GradeResult",
    "canonicalize_payload",
    "check_safety",
    "format_grade_errors",
    "grade_payload",
    "grade_response",
    "salvage_json_object",
    "validate_schema",
]
