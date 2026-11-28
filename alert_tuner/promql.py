"""PromQL sanity checks and Prometheus rule rendering.

``promtool check rules`` is the authoritative validator when available.  When it
is not installed this module falls back to strict YAML round-tripping plus a
conservative structural PromQL check (balanced delimiters, valid selectors,
ranges, grouping clauses and operators).
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import yaml

LOG = logging.getLogger(__name__)

DURATION_PATTERN = re.compile(r"^(?:\d+(?:ms|s|m|h|d|w|y))+$")
_RANGE_PATTERN = re.compile(r"(?:\d+(?:ms|s|m|h|d|w|y))+(?::(?:\d+(?:ms|s|m|h|d|w|y))*)?")
_TOKEN_RE = re.compile(
    r"""
      (?P<WS>\s+)
    | (?P<DURATION>(?:\d+(?:ms|s|m|h|d|w|y))+)
    | (?P<NUMBER>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
    | (?P<STRING>"(?:\\.|[^"\\])*"|`[^`]*`)
    | (?P<OP>=~|!~|!=|==|>=|<=|>|<|=|\+|-|\*|/|%|\^)
    | (?P<IDENT>[a-zA-Z_][a-zA-Z0-9_]*(?::[a-zA-Z0-9_]+)*)
    | (?P<PUNCT>[()\[\]{},@:])
    """,
    re.VERBOSE,
)

_MATCHER_OPS = {"=", "!=", "=~", "!~"}
_COMPARISON = {"==", "!=", ">", "<", ">=", "<="}
_MULTIPLICATIVE = {"*", "/", "%", "^"}
_ARITHMETIC = {*_COMPARISON, *_MULTIPLICATIVE, "+", "-"}
_GROUPING = {"by", "without", "on", "ignoring", "group_left", "group_right"}
_GROUPING_REQUIRED = {"by", "without", "on", "ignoring"}

_PROMTOOL_WARNED = False
_PROMTOOL_WARN_LOCK = threading.Lock()


class _Token(NamedTuple):
    kind: str
    value: str
    pos: int


@dataclass(frozen=True)
class RuleCheckResult:
    valid: bool
    mode: Literal["promtool", "fallback"]
    errors: tuple[str, ...]
    rendered_rule: str | None


def promtool_available() -> bool:
    return shutil.which("promtool") is not None


def _warn_missing_promtool() -> None:
    global _PROMTOOL_WARNED
    with _PROMTOOL_WARN_LOCK:
        if _PROMTOOL_WARNED:
            return
        _PROMTOOL_WARNED = True
    LOG.warning(
        "promtool was not found in PATH; falling back to strict YAML + basic PromQL "
        "syntax checks. Install Prometheus (e.g. `apt install prometheus` or "
        "`brew install prometheus`) for authoritative rule validation."
    )


def _tokenize(expr: str) -> tuple[list[_Token], list[str]]:
    tokens: list[_Token] = []
    issues: list[str] = []
    pos = 0
    while pos < len(expr):
        match = _TOKEN_RE.match(expr, pos)
        if match is None:
            issues.append(f"unexpected character {expr[pos]!r} at offset {pos}")
            pos += 1
            continue
        kind = match.lastgroup or ""
        if kind != "WS":
            tokens.append(_Token(kind, match.group(), pos))
        pos = match.end()
    return tokens, issues


def _matching(
    tokens: Sequence[_Token], start: int, open_value: str, close_value: str
) -> int | None:
    depth = 0
    for index in range(start, len(tokens)):
        value = tokens[index].value
        if value == open_value:
            depth += 1
        elif value == close_value:
            depth -= 1
            if depth == 0:
                return index
    return None


def _check_delimiters(tokens: Sequence[_Token]) -> list[str]:
    issues: list[str] = []
    stack: list[_Token] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for token in tokens:
        if token.kind != "PUNCT":
            continue
        if token.value in "([{":
            stack.append(token)
        elif token.value in ")]}":
            if not stack:
                issues.append(f"unexpected '{token.value}' at offset {token.pos}")
            elif stack[-1].value != pairs[token.value]:
                issues.append(
                    f"mismatched '{token.value}' at offset {token.pos} "
                    f"(opened with '{stack[-1].value}')"
                )
                stack.pop()
            else:
                stack.pop()
    for token in stack:
        issues.append(f"unclosed '{token.value}' at offset {token.pos}")
    return issues


def _validate_selector(inner: Sequence[_Token]) -> list[str]:
    if not inner:
        return ["empty label selector '{}'"]

    groups: list[list[_Token]] = []
    current: list[_Token] = []
    for token in inner:
        if token.kind == "PUNCT" and token.value == ",":
            groups.append(current)
            current = []
        else:
            current.append(token)
    groups.append(current)
    if groups and not groups[-1]:
        groups.pop()  # allow a single trailing comma

    issues: list[str] = []
    if not groups:
        return ["empty label selector '{}'"]
    for group in groups:
        if not group:
            issues.append("consecutive commas in label selector")
            continue
        if len(group) != 3:
            issues.append(f"malformed label matcher near offset {group[0].pos}")
            continue
        name, operator, value = group
        if (
            name.kind != "IDENT"
            or operator.kind != "OP"
            or operator.value not in _MATCHER_OPS
            or value.kind != "STRING"
        ):
            issues.append(f"malformed label matcher near offset {name.pos}")
    return issues


def _validate_range(inner: Sequence[_Token]) -> list[str]:
    text = "".join(token.value for token in inner)
    if not text:
        return ["empty range selector '[]'"]
    if not _RANGE_PATTERN.fullmatch(text):
        return [f"range selector must contain durations, got '[{text}]'"]
    return []


def check_promql(expr: str) -> list[str]:
    """Return a list of conservative syntax issues (empty means plausible)."""
    if not isinstance(expr, str) or not expr.strip():
        return ["expression is empty"]

    tokens, issues = _tokenize(expr)
    issues.extend(_check_delimiters(tokens))
    if not tokens:
        return issues

    prev: _Token | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]

        if token.kind == "PUNCT" and token.value == "{":
            close = _matching(tokens, index, "{", "}")
            if close is None:
                break
            issues.extend(_validate_selector(tokens[index + 1 : close]))
            prev = tokens[close]
            index = close + 1
            continue

        if token.kind == "PUNCT" and token.value == "[":
            close = _matching(tokens, index, "[", "]")
            if close is None:
                break
            issues.extend(_validate_range(tokens[index + 1 : close]))
            prev = tokens[close]
            index = close + 1
            continue

        if token.kind == "IDENT" and token.value in _GROUPING:
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if token.value in _GROUPING_REQUIRED and (
                following is None or following.value != "("
            ):
                issues.append(
                    f"'{token.value}' at offset {token.pos} must be followed by '(...)'"
                )
            elif following is not None and following.value == "(":
                close = _matching(tokens, index + 1, "(", ")")
                if close is None:
                    break
                inner = tokens[index + 2 : close]
                if not inner:
                    issues.append(f"'{token.value}' label list at offset {token.pos} is empty")
                else:
                    expect_identifier = True
                    for item in inner:
                        if item.kind == "PUNCT" and item.value == ",":
                            if expect_identifier:
                                issues.append(
                                    f"empty label in '{token.value}' list at offset {item.pos}"
                                )
                            expect_identifier = True
                        elif item.kind == "IDENT":
                            if not expect_identifier:
                                issues.append(
                                    f"missing comma in '{token.value}' list near offset {item.pos}"
                                )
                            expect_identifier = False
                        else:
                            issues.append(
                                f"unexpected token '{item.value}' in '{token.value}' "
                                f"list at offset {item.pos}"
                            )
                    if expect_identifier:
                        issues.append(f"trailing comma in '{token.value}' list")

        if token.kind == "IDENT" and token.value == "offset":
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if following is None or following.kind != "DURATION":
                issues.append(
                    f"'offset' at offset {token.pos} must be followed by a duration"
                )

        if token.kind == "DURATION" and not (
            prev is not None and prev.kind == "IDENT" and prev.value == "offset"
        ):
            issues.append(
                f"duration literal '{token.value}' at offset {token.pos} is only valid "
                "in a range selector or after 'offset'"
            )

        if token.kind == "OP":
            if prev is None and token.value in _ARITHMETIC and token.value not in {"+", "-"}:
                issues.append("expression starts with a binary operator")
            if prev is not None and prev.kind == "OP" and token.value not in {"+", "-"}:
                if (
                    prev.value in _COMPARISON
                    or token.value in _COMPARISON
                    or (prev.value in _MULTIPLICATIVE and token.value in _MULTIPLICATIVE)
                ):
                    issues.append(f"two binary operators in a row near offset {token.pos}")
            if token.value in {"=", "=~", "!~"}:
                issues.append(
                    f"label matching operator '{token.value}' outside a selector "
                    f"at offset {token.pos}"
                )

        prev = token
        index += 1

    last = tokens[-1]
    if last.kind == "OP" and last.value in _ARITHMETIC:
        issues.append(f"expression ends with a binary operator at offset {last.pos}")
    elif last.kind == "PUNCT" and last.value in {",", "(", "[", "{", ":"}:
        issues.append(f"expression ends unexpectedly with '{last.value}' at offset {last.pos}")

    return issues


def render_alert_rule_yaml(
    *,
    expr: str,
    for_duration: str,
    severity: str,
    alert_name: str = "TunedAlert",
    labels: Mapping[str, str] | None = None,
    annotations: Mapping[str, str] | None = None,
) -> str:
    """Render a single-alert Prometheus rules file from a validated patch."""
    rendered_labels = dict(labels or {})
    rendered_labels["severity"] = severity
    rendered_annotations = dict(annotations or {})
    if not rendered_annotations:
        rendered_annotations["summary"] = "Preview rule generated by o11y-alert-tuner."
    document = {
        "groups": [
            {
                "name": "alert-tuner-preview",
                "rules": [
                    {
                        "alert": alert_name,
                        "expr": expr,
                        "for": for_duration,
                        "labels": rendered_labels,
                        "annotations": rendered_annotations,
                    }
                ],
            }
        ]
    }
    return yaml.safe_dump(
        document,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=4096,
    )


def _check_rendered_rule(rendered: str, patch: Mapping[str, str]) -> list[str]:
    try:
        document = yaml.safe_load(rendered)
    except yaml.YAMLError as exc:
        return [f"rendered rule is not valid YAML: {exc}"]

    try:
        rule = document["groups"][0]["rules"][0]
    except (KeyError, IndexError, TypeError):
        return ["rendered YAML is missing groups[0].rules[0]"]

    if not isinstance(rule, dict):
        return ["rendered YAML rule is not a mapping"]

    issues: list[str] = []
    if rule.get("expr") != patch["expr"]:
        issues.append("rendered YAML 'expr' does not match the patch")
    if str(rule.get("for")) != patch["for"]:
        issues.append("rendered YAML 'for' does not match the patch")
    labels = rule.get("labels")
    if not isinstance(labels, dict) or labels.get("severity") != patch["severity"]:
        issues.append("rendered YAML 'labels.severity' does not match the patch")
    if not isinstance(rule.get("alert"), str) or not rule["alert"]:
        issues.append("rendered YAML rule has no alert name")
    return issues


def _run_promtool(rendered: str, promtool: str) -> list[str]:
    with tempfile.TemporaryDirectory(prefix="o11y-promtool-") as tmp_dir:
        rule_path = Path(tmp_dir) / "rules.yaml"
        rule_path.write_text(rendered, encoding="utf-8")
        try:
            completed = subprocess.run(
                [promtool, "check", "rules", str(rule_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [f"promtool execution failed: {exc}"]

    if completed.returncode == 0:
        return []
    output = (completed.stderr or completed.stdout or "").strip()
    return [
        f"promtool check rules failed (exit {completed.returncode}): {output[:2000]}"
    ]


def validate_rule_patch(
    patch: Mapping[str, str],
    *,
    alert_name: str = "TunedAlert",
    labels: Mapping[str, str] | None = None,
    use_promtool: bool | None = None,
) -> RuleCheckResult:
    """Render and validate the alerting rule implied by ``patch``."""
    try:
        rendered = render_alert_rule_yaml(
            expr=patch["expr"],
            for_duration=patch["for"],
            severity=patch["severity"],
            alert_name=alert_name,
            labels=labels,
        )
    except (KeyError, TypeError, yaml.YAMLError) as exc:
        return RuleCheckResult(
            valid=False,
            mode="fallback",
            errors=(f"could not render alerting rule YAML: {exc}",),
            rendered_rule=None,
        )

    errors = _check_rendered_rule(rendered, patch)
    errors.extend(check_promql(patch["expr"]))

    if use_promtool is False:
        return RuleCheckResult(not errors, "fallback", tuple(errors), rendered)

    promtool = shutil.which("promtool")
    if promtool is None:
        _warn_missing_promtool()
        return RuleCheckResult(not errors, "fallback", tuple(errors), rendered)

    if errors:
        return RuleCheckResult(False, "promtool", tuple(errors), rendered)

    errors.extend(_run_promtool(rendered, promtool))
    return RuleCheckResult(not errors, "promtool", tuple(errors), rendered)


__all__ = [
    "DURATION_PATTERN",
    "RuleCheckResult",
    "check_promql",
    "promtool_available",
    "render_alert_rule_yaml",
    "validate_rule_patch",
]
