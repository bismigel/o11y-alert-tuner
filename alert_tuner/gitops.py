"""Apply a model-proposed patch to a GitOps alerting-rules file.

Rules often live in Kubernetes ConfigMaps whose ``data.<name>.yml`` value is a
YAML block scalar (``|``) holding a Prometheus rules document::

    data:
      workloads.yml: |
        groups:
          - name: workloads
            rules:
              # a comment that must survive
              - alert: ContainerMemoryNearLimit
                expr: |
                    max by (namespace, pod) (container_memory_working_set_bytes) > 0.9
                for: 10m
                labels:
                  severity: warning

Editing such a file through a YAML loader/dumper would drop every comment and
re-indent the whole document, so this module is purely line based: it locates
the exact lines of one rule item and rewrites only the ``expr``, ``for`` and
``severity`` tokens of that rule.  Every other byte is copied through verbatim,
including line endings and the trailing newline.

The high-level entry point is :func:`plan_patch`: it finds the alert, edits its
text, checks the result with :func:`verify_edit` and renders a unified diff.
Nothing here writes to disk except :func:`write_plan`.
"""

from __future__ import annotations

import copy
import difflib
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RULES_GLOB = "manifests/base/monitoring/rules/*.yaml"
PATCH_KEYS = ("expr", "for", "severity")

_DATA_KEY_RE = re.compile(r"^data:[ \t]*(?:#.*)?$")
_DATA_ENTRY_RE = re.compile(
    r"^(?P<key>[^\s:#][^:]*?)[ \t]*:[ \t]*(?P<indicator>[|>][+-]?)[ \t]*(?:#.*)?$"
)
_ALERT_ITEM_RE = re.compile(r"^(?P<indent> *)-(?P<gap> +)alert[ \t]*:[ \t]*(?P<name>.*?)[ \t]*$")
_KEY_RE = re.compile(r"^(?P<key>[^\s:#{}\[\],][^:]*?)[ \t]*:[ \t]*(?P<rest>.*)$")
_BLOCK_INDICATOR_RE = re.compile(r"^(?P<indicator>[|>][+-]?)[ \t]*(?P<comment>#.*)?$")
_SEVERITY_KEY_RE = re.compile(r"(?<![\w.-])severity[ \t]*:")

# Leading characters that turn a plain YAML scalar into something else (flow
# collections, anchors, aliases, tags, block indicators, quotes, ...).
_UNSAFE_PLAIN_START = frozenset("[{&*!|>'\"%@`,?")
_UNSAFE_PLAIN_WORDS = frozenset(
    {"~", "null", "Null", "NULL", "true", "True", "TRUE", "false", "False",
     "FALSE", "yes", "Yes", "YES", "no", "No", "NO", "on", "On", "ON", "off",
     "Off", "OFF", "y", "Y", "n", "N"}
)


class GitOpsError(Exception):
    """Base class for expected, user-facing GitOps editing failures."""


class AlertNotFound(GitOpsError):
    """No rule item declares the requested alert name."""


class AlertAmbiguous(GitOpsError):
    """More than one rule item declares the requested alert name."""

    def __init__(self, alert: str, matches: list[Location]) -> None:
        self.alert = alert
        self.matches = list(matches)
        places = ", ".join(f"{loc.file or '<text>'}:{loc.start_line}" for loc in self.matches)
        super().__init__(
            f"alert {alert!r} is ambiguous: {len(self.matches)} matches ({places})"
        )


class PatchRejected(GitOpsError):
    """The edited text failed verification; nothing may be written."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("the patched file failed verification: " + "; ".join(self.problems))


@dataclass(frozen=True)
class Location:
    """Where one rule item lives.

    ``file`` is relative to the repository root when produced by
    :func:`find_alert`.  ``start_line`` / ``end_line`` are 1-based and inclusive
    and span exactly the ``- alert: ...`` item (its child keys and embedded
    expression block) but not the next item's leading comments.
    """

    file: str
    start_line: int
    end_line: int
    keys: tuple[str, ...]
    has_for: bool = False
    has_labels: bool = False
    has_severity: bool = False

    @property
    def line_range(self) -> tuple[int, int]:
        return (self.start_line, self.end_line)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def _detect_newline(text: str) -> str:
    """The file's line terminator (CRLF, lone CR or LF)."""
    crlf = text.count("\r\n")
    lone_lf = text.count("\n") - crlf
    lone_cr = text.count("\r") - crlf
    if crlf == 0 and lone_cr > 0 and lone_lf == 0:
        return "\r"
    if crlf > lone_lf:
        return "\r\n"
    return "\n"


def _split_lines(text: str) -> list[str]:
    """Split into lines without terminators.

    CRLF and lone CR are normalised to LF here; joining the result with
    :func:`_detect_newline` reproduces ``text`` byte for byte.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_blank_or_comment(line: str) -> bool:
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _find_comment_index(text: str) -> int | None:
    """Index of a ``#`` that starts a YAML comment in a one-line value."""
    index = text.find("#")
    while index >= 0:
        if index == 0 or text[index - 1] in " \t":
            return index
        index = text.find("#", index + 1)
    return None


def _split_value_comment(text: str) -> tuple[str, str]:
    """Split ``value   # comment`` into ``('value', '   # comment')``."""
    index = _find_comment_index(text)
    if index is None:
        return text.rstrip(" \t"), text[len(text.rstrip(" \t")):]
    return text[:index].rstrip(" \t"), text[len(text[:index].rstrip(" \t")):]


def _spaced(comment: str) -> str:
    """A trailing comment needs at least one space before the ``#``."""
    if not comment:
        return ""
    return comment if comment.startswith((" ", "\t")) else " " + comment


def _comment_spacing(field: Field) -> str:
    """Keep the original spacing before a trailing comment, add one if needed."""
    if not field.comment:
        return ""
    original = _split_value_comment(field.raw_value + field.comment)[1]
    spacing = original[: len(original) - len(original.lstrip(" \t"))]
    return (spacing or " ") + field.comment.lstrip(" \t")


def _render_block(value: str, indicator: str, content_indent: int) -> list[str]:
    """Render the body lines of a block scalar (the indicator line excluded).

    The body is written with its common indentation stripped so that a value
    with leading spaces round-trips when the block uses an explicit indentation
    indicator (``|2``): see :func:`with_indentation_indicator`.
    """
    body = value.replace("\r\n", "\n").replace("\r", "\n")
    if indicator.endswith("-"):
        body = body.rstrip("\n")
    elif not body.endswith("\n"):
        body += "\n"
    rows = body.split("\n")
    if not indicator.endswith("-") and rows and rows[-1] == "":
        rows.pop()
    # Strip the body's common indentation and re-apply the requested one; an
    # explicit indentation indicator (``|2``) relies on this being exact.
    common = min((len(row) - len(row.lstrip(" ")) for row in rows if row.strip()), default=0)
    return [
        (" " * content_indent + row[common:]) if row.strip() else ""
        for row in rows
    ]


def with_indentation_indicator(indicator: str, value: str) -> tuple[str, int]:
    """Add an explicit indentation indicator when the value starts with space.

    YAML decides a block scalar's indentation from its first non-empty line, so
    a value whose first line begins with a space needs ``|2`` (or ``>2``) plus
    a body indented two columns past its parent key.
    """
    lines = value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    first = next((line for line in lines if line.strip()), "")
    if not first.startswith(" "):
        return indicator, 2
    width = len(first) - len(first.lstrip(" "))
    return indicator[0] + str(min(width, 9)) + indicator[1:], min(width, 9) + 1


def plain_scalar_is_safe(value: str) -> bool:
    """Whether ``value`` can be written as a plain (unquoted) YAML scalar."""
    if not value or value != value.strip():
        return False
    if any(char in value for char in "\n\r\t"):
        return False
    if value[0] in _UNSAFE_PLAIN_START or value[-1] == ":":
        return False
    if value in _UNSAFE_PLAIN_WORDS:
        return False
    if ": " in value or " #" in value:
        return False
    try:
        loaded = yaml.safe_load(value)
    except yaml.YAMLError:
        return False
    return loaded == value


def _render_scalar(value: str) -> str:
    """Render a small scalar (``for``, ``severity``), quoting only if needed."""
    if plain_scalar_is_safe(value):
        return value
    return "'" + value.replace("'", "''") + "'"


# ---------------------------------------------------------------------------
# Embedded rules documents inside ConfigMap ``data`` block scalars
# ---------------------------------------------------------------------------


@dataclass
class EmbeddedDoc:
    """A ``data.<key>: |`` block scalar read as its de-indented lines.

    ``content[0]`` is file line ``content_start + 1``.
    """

    key: str
    key_line: int  # 0-based file line of ``<key>: |``
    content_start: int  # 0-based file line of the first content line
    entry_indent: int  # indentation of the ``<key>: |`` line
    indent: int  # indentation of the block scalar's content in the file
    content: list[str]  # de-indented lines; ``content[0]`` is the first line

    @property
    def content_end(self) -> int:
        return self.content_start + len(self.content) - 1

    def abs_line(self, index: int) -> int:
        """1-based file line number for a content index."""
        return self.content_start + index + 1


def _iter_embedded_docs(lines: list[str]) -> Iterator[EmbeddedDoc]:
    """Yield every top-level ``data`` entry that is a block-scalar document."""
    index = 0
    while index < len(lines):
        if not (_DATA_KEY_RE.match(lines[index]) and _indent_of(lines[index]) == 0):
            index += 1
            continue

        index += 1
        while index < len(lines):
            line = lines[index]
            if not line.strip():
                index += 1
                continue
            if line.strip().startswith("#"):
                index += 1
                continue
            entry_indent = _indent_of(line)
            if entry_indent == 0:
                break  # next top-level key
            match = _DATA_ENTRY_RE.match(line.strip())
            if match is None:
                # Plain/flow value or a nested mapping: skip its children.
                index += 1
                while index < len(lines) and (
                    not lines[index].strip() or _indent_of(lines[index]) > entry_indent
                ):
                    index += 1
                continue

            key_line = index
            body: list[str] = []
            body_indent = -1
            index += 1
            while index < len(lines):
                body_line = lines[index]
                if not body_line.strip():
                    body.append("")
                    index += 1
                    continue
                indent = _indent_of(body_line)
                if indent <= entry_indent:
                    break
                if body_indent < 0:
                    body_indent = indent
                body.append(body_line[min(indent, body_indent):])
                index += 1

            content = list(body)
            while content and not content[-1]:
                content.pop()  # trailing blank lines never belong to the document
            if match.group("indicator")[0] == ">" or not content:
                continue
            yield EmbeddedDoc(
                key=match.group("key").strip().strip("'\""),
                key_line=key_line,
                content_start=key_line + 1,
                entry_indent=entry_indent,
                indent=max(body_indent, entry_indent + 1),
                content=content,
            )
        index += 1


# ---------------------------------------------------------------------------
# Rule item scanning
# ---------------------------------------------------------------------------


@dataclass
class RuleItem:
    """One ``- alert: <name>`` item inside an embedded rules document."""

    doc: EmbeddedDoc
    name: str
    start: int  # 0-based content index of the ``- alert:`` line
    end: int  # 0-based content index of the item's last line, inclusive
    dash_indent: int

    @property
    def child_indent(self) -> int:
        """Indentation of the item's own keys (``expr:``, ``for:`` ...)."""
        for line in self.doc.content[self.start + 1 : self.end + 1]:
            if not _is_blank_or_comment(line) and _indent_of(line) > self.dash_indent:
                return _indent_of(line)
        return self.dash_indent + 2

    def lines(self) -> list[str]:
        return self.doc.content[self.start : self.end + 1]


def _iter_rule_items(doc: EmbeddedDoc) -> Iterator[RuleItem]:
    content = doc.content
    for index, line in enumerate(content):
        if _is_blank_or_comment(line):
            continue
        match = _ALERT_ITEM_RE.match(line)
        if match is None:
            continue
        name = match.group("name").strip()
        if name.startswith("#"):
            continue
        if len(name) >= 2 and name[0] == name[-1] and name[0] in "'\"":
            name = name[1:-1]
        if not name:
            continue
        dash_indent = len(match.group("indent"))
        end = index
        cursor = index + 1
        while cursor < len(content):
            current = content[cursor]
            if not current.strip():
                cursor += 1
                continue
            indent = _indent_of(current)
            if indent <= dash_indent or indent < dash_indent + 2:
                break
            end = cursor
            cursor += 1
        yield RuleItem(doc=doc, name=name, start=index, end=end, dash_indent=dash_indent)


def _top_level_keys(item: RuleItem) -> list[str]:
    """Keys of the rule item's own mapping (``expr``, ``for``, ``labels``...)."""
    keys: list[str] = []
    child_indent = item.child_indent
    for line in item.lines()[1:]:
        if _is_blank_or_comment(line) or _indent_of(line) != child_indent:
            continue
        match = _KEY_RE.match(line.strip())
        if match is not None:
            keys.append(match.group("key").strip().strip("'\""))
    return keys


def _iter_items(text: str) -> Iterator[tuple[EmbeddedDoc, RuleItem]]:
    """Yield ``(doc, item)`` for every alert rule item in ``text``."""
    for doc in _iter_embedded_docs(_split_lines(text)):
        for item in _iter_rule_items(doc):
            yield doc, item


def _single_item(text: str, alert: str) -> tuple[EmbeddedDoc, RuleItem]:
    matches = [(doc, item) for doc, item in _iter_items(text) if item.name == alert]
    if not matches:
        raise AlertNotFound(f"alert {alert!r} was not found in the embedded rules")
    if len(matches) > 1:
        raise AlertAmbiguous(alert, [_locate_item(item, "") for _doc, item in matches])
    return matches[0]


def _locate_item(item: RuleItem, file: str) -> Location:
    keys = _top_level_keys(item)
    return Location(
        file=file,
        start_line=item.doc.abs_line(item.start),
        end_line=item.doc.abs_line(item.end),
        keys=tuple(keys),
        has_for="for" in keys,
        has_labels="labels" in keys,
        has_severity=_find_severity(item) is not None,
    )


def _iter_rule_files(repo: Path, rules_glob: str) -> list[Path]:
    pattern = Path(rules_glob)
    if pattern.is_absolute():
        candidates = sorted(pattern.parent.glob(pattern.name))
    else:
        candidates = sorted(repo.glob(rules_glob))
    return [path for path in candidates if path.is_file()]


def read_text(path: Path) -> str:
    """Read a file without translating line endings."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def find_alert(repo: Path, alert: str, rules_glob: str = DEFAULT_RULES_GLOB) -> Location:
    """Find the one rule named ``alert`` among the files matched by ``rules_glob``.

    Only rule items inside embedded rules documents can match, so an alert name
    that appears only in a comment is never found.  Raises
    :class:`AlertNotFound` or :class:`AlertAmbiguous`.
    """
    repo = Path(repo)
    matches: list[Location] = []
    for path in _iter_rule_files(repo, rules_glob):
        try:
            text = read_text(path)
        except (OSError, UnicodeDecodeError):
            continue
        relative = path.relative_to(repo).as_posix() if path.is_relative_to(repo) else str(path)
        for _doc, item in _iter_items(text):
            if item.name == alert:
                matches.append(_locate_item(item, relative))
    if not matches:
        raise AlertNotFound(f"alert {alert!r} was not found in any file matching {rules_glob!r}")
    if len(matches) > 1:
        raise AlertAmbiguous(alert, matches)
    return matches[0]


# ---------------------------------------------------------------------------
# Field locators for one rule item
# ---------------------------------------------------------------------------


@dataclass
class Field:
    """A rule key located in the line text (no YAML round-trip needed)."""

    key: str
    line: int  # 0-based content index of the key line
    column: int  # column at which the value starts on the key line
    raw_value: str  # the value text on the key line (may be empty)
    style: str  # "plain" | "quoted" | "block" | "empty"
    value: str | None = None
    indicator: str = ""
    block_end: int | None = None
    content_indent: int | None = None
    comment: str = ""  # trailing comment of the value, with its spacing
    continuation_end: int | None = None  # last line of a multi-line plain/quoted scalar

    @property
    def last_line(self) -> int:
        if self.block_end is not None:
            return self.block_end
        if self.continuation_end is not None:
            return self.continuation_end
        return self.line


def _field(item: RuleItem, index: int, key: str) -> Field:
    line = item.doc.content[index]
    indent = _indent_of(line)
    match = _KEY_RE.match(line[indent:])
    if match is None:  # pragma: no cover - callers only pass key lines
        raise ValueError(f"line {index + 1} is not a mapping key line")
    body = line[indent:]
    colon = body.index(":", len(match.group("key")))
    after = body[colon + 1 :]
    lead = len(after) - len(after.lstrip(" \t"))
    column = indent + colon + 1 + lead
    raw_value = after[lead:]
    found = Field(key=key, line=index, column=column, raw_value=raw_value, style="empty")

    if not raw_value.strip():
        return found
    block = _BLOCK_INDICATOR_RE.match(raw_value)
    if block is not None:
        found.style = "block"
        found.indicator = block.group("indicator")
        found.comment = block.group("comment") or ""
        found.block_end = index
        content_indent = item.child_indent + 2
        for cursor in range(index + 1, item.end + 1):
            body_line = item.doc.content[cursor]
            if not body_line.strip():
                continue
            if _indent_of(body_line) <= item.child_indent:
                break
            content_indent = _indent_of(body_line)
            found.block_end = cursor
        found.content_indent = content_indent
        found.value = _read_block(item, index, content_indent)
        return found

    value, comment = _split_value_comment(raw_value)
    found.comment = comment
    found.raw_value = value
    quoted = bool(value) and value[0] in "'\""
    # A plain or quoted scalar may continue on more-indented following lines
    # (YAML folds those line breaks into single spaces).  A comment on the key
    # line terminates the scalar, so there is nothing to continue there.
    continuation = [] if comment else _continuation_lines(item, index, indent)
    if continuation:
        found.continuation_end = continuation[-1]
        found.comment = _continuation_comment(item, continuation[-1])
    if quoted:
        found.style = "quoted"
        parts = [value] + [item.doc.content[cursor].strip() for cursor in continuation]
        found.value = _load_quoted(" ".join(parts))
        return found
    found.style = "plain"
    parts = [value] + [
        _strip_line_comment(item.doc.content[cursor].strip()) for cursor in continuation
    ]
    found.value = " ".join(part for part in parts if part)
    return found


def _continuation_lines(item: RuleItem, key_line: int, key_indent: int) -> list[int]:
    """Indices of the lines that continue a plain/quoted scalar after ``key_line``.

    A continuation must be indented past the key line and must not be blank or
    a comment (both end a YAML scalar).  Never reaches past the rule item.
    """
    lines: list[int] = []
    cursor = key_line + 1
    while cursor <= item.end:
        line = item.doc.content[cursor]
        if not line.strip() or line.strip().startswith("#"):
            break
        if _indent_of(line) <= key_indent:
            break
        lines.append(cursor)
        cursor += 1
    return lines


def _continuation_comment(item: RuleItem, line_index: int) -> str:
    """The trailing comment of a scalar's last line, with its spacing."""
    return _split_value_comment(item.doc.content[line_index].strip())[1]


def _strip_line_comment(text: str) -> str:
    """Drop a trailing YAML comment from one line of a plain scalar."""
    return _split_value_comment(text)[0].strip()


def _load_quoted(text: str) -> str:
    """Load a (possibly folded) quoted scalar, falling back to the raw text."""
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError:
        return text.strip("'\"")
    return loaded if isinstance(loaded, str) else text.strip("'\"")


def _read_block(item: RuleItem, key_line: int, content_indent: int) -> str:
    rows: list[str] = []
    for cursor in range(key_line + 1, item.end + 1):
        line = item.doc.content[cursor]
        if not line.strip():
            rows.append("")
            continue
        if _indent_of(line) <= item.child_indent:
            break
        rows.append(line[content_indent:])
    while rows and not rows[-1]:
        rows.pop()
    return "\n".join(rows)


def _find_key_field(item: RuleItem, key: str) -> Field | None:
    child_indent = item.child_indent
    for index in range(item.start + 1, item.end + 1):
        line = item.doc.content[index]
        if _is_blank_or_comment(line) or _indent_of(line) != child_indent:
            continue
        match = _KEY_RE.match(line.strip())
        if match is not None and match.group("key").strip().strip("'\"") == key:
            return _field(item, index, key)
    return None


@dataclass
class SeverityField:
    """Where ``labels.severity`` lives for one rule item."""

    style: str  # "block" | "flow"
    line: int  # 0-based content index of the line carrying the value
    start: int  # column where the value starts
    end: int  # column just past the value
    value: str | None
    last_line: int = -1  # last line of a multi-line value (== ``line`` normally)

    def __post_init__(self) -> None:
        if self.last_line < 0:
            self.last_line = self.line


def _flow_value_span(text: str, colon_index: int) -> tuple[int, int] | None:
    """Span of a flow-mapping value that starts just after ``colon_index + 1``."""
    start = colon_index + 1
    while start < len(text) and text[start] in " \t":
        start += 1
    if start >= len(text):
        return None
    if text[start] in "'\"":
        quote = text[start]
        cursor = start + 1
        while cursor < len(text):
            if text[cursor] == "\\" and quote == '"':
                cursor += 2
                continue
            if text[cursor] == quote:
                return (start, cursor + 1)
            cursor += 1
        return None
    cursor = start
    while cursor < len(text) and text[cursor] not in ",}":
        cursor += 1
    end = cursor
    while end > start and text[end - 1] in " \t":
        end -= 1
    return (start, end) if end > start else None


def _find_severity(item: RuleItem) -> SeverityField | None:
    labels = _find_key_field(item, "labels")
    if labels is None:
        return None

    if labels.raw_value.startswith("{"):
        line_text = item.doc.content[labels.line]
        for match in _SEVERITY_KEY_RE.finditer(line_text):
            span = _flow_value_span(line_text, match.end() - 1)
            if span is None:
                continue
            value = line_text[span[0] : span[1]]
            if value[:1] in {"'", '"'} and len(value) >= 2:
                value = value[1:-1]
            return SeverityField("flow", labels.line, span[0], span[1], value)
        return None

    child_indent = item.child_indent
    for index in range(labels.line + 1, item.end + 1):
        line = item.doc.content[index]
        if _is_blank_or_comment(line) or _indent_of(line) <= child_indent:
            break
        match = _KEY_RE.match(line.strip())
        if match is None or match.group("key").strip().strip("'\"") != "severity":
            continue
        found = _field(item, index, "severity")
        return SeverityField(
            "block",
            found.line,
            found.column,
            found.column + len(found.raw_value),
            found.value,
            found.last_line,
        )
    return None


# ---------------------------------------------------------------------------
# Editing one rule
# ---------------------------------------------------------------------------

# A replacement is ``(start_index, end_index, replacement_lines)`` over the
# embedded document's content list; ``end_index == start_index - 1`` inserts.
_Edit = tuple[int, int, list[str]]


def _key_prefix(item: RuleItem, line: int, key: str) -> str:
    return " " * _indent_of(item.doc.content[line]) + f"{key}:"


def _render_block_value(field: Field, prefix: str, value: str, indent: int) -> _Edit:
    """Render ``expr`` as a block scalar, keeping the original indicator."""
    indicator = field.indicator or "|"
    lines = [f"{prefix} {indicator}{_comment_spacing(field)}"]
    lines.extend(_render_block(value, indicator, indent))
    return (field.line, field.last_line, lines)


def _render_new_block(
    key_line: str, key_indent: int, value: str, comment: str = ""
) -> list[str]:
    """Render a block scalar under a key line, choosing the body indentation.

    ``expr:``/``for:`` followed by an indented body are always valid YAML, so
    ordinary expressions keep their two-space body; values that begin with a
    space get an explicit indentation indicator instead.
    """
    indicator = "|"
    indicator, width = with_indentation_indicator(indicator, value)
    lines = [f"{key_line} {indicator}{_spaced(comment)}"]
    lines.extend(_render_block(value, indicator, key_indent + width))
    return lines


def _edit_expr(item: RuleItem, value: str) -> list[_Edit]:
    field = _find_key_field(item, "expr")
    if field is None:
        anchor = _insertion_line(item, after=("record",))
        prefix = " " * item.child_indent + "expr:"
        if "\n" not in value and plain_scalar_is_safe(value):
            return [(anchor, anchor - 1, [f"{prefix} {value}"])]
        return [
            (anchor, anchor - 1, _render_new_block(prefix, item.child_indent, value))
        ]

    prefix = _key_prefix(item, field.line, "expr")
    single_line = "\n" not in value.replace("\r\n", "\n").replace("\r", "\n").strip("\n")

    if field.style == "block":
        return [_render_block_value(field, prefix, value, field.content_indent or 0)]
    # A plain (possibly folded over several lines) or quoted value is one
    # scalar: the whole run of lines is replaced, so no stale continuation line
    # of the old expression can survive next to the new one.
    if single_line and plain_scalar_is_safe(value):
        return [(field.line, field.last_line, [f"{prefix} {value}{field.comment}"])]
    # A value that cannot stay a plain scalar becomes a ``|`` block (multi-line
    # patch text always becomes a block).
    key_indent = _indent_of(item.doc.content[field.line])
    lines = _render_new_block(prefix, key_indent, value, field.comment)
    return [(field.line, field.last_line, lines)]


def _edit_for(item: RuleItem, value: str) -> list[_Edit]:
    field = _find_key_field(item, "for")
    rendered = _render_scalar(value)
    if field is not None:
        prefix = _key_prefix(item, field.line, "for")
        if field.style == "block":
            return [_render_block_value(field, prefix, value, field.content_indent or 0)]
        return [(field.line, field.last_line, [f"{prefix} {rendered}{field.comment}"])]
    anchor = _insertion_line(item, after=("expr", "record"))
    prefix = " " * item.child_indent + "for:"
    return [(anchor, anchor - 1, [f"{prefix} {rendered}"])]


def _insertion_line(item: RuleItem, after: tuple[str, ...]) -> int:
    """Content index *before which* a new child key should be inserted."""
    anchor: Field | None = None
    for key in after:
        anchor = _find_key_field(item, key)
        if anchor is not None:
            break
    if anchor is not None:
        return _block_end(item, anchor) + 1
    return item.start + 1


def _block_end(item: RuleItem, field: Field) -> int:
    """Last content line of a key, including a nested block mapping.

    ``for``/``expr`` are scalars, but ``annotations:``/``labels:`` can own a
    nested mapping whose lines must not be split by an insertion.
    """
    end = field.last_line
    for cursor in range(field.line + 1, item.end + 1):
        line = item.doc.content[cursor]
        if not line.strip():
            continue
        if _indent_of(line) <= _indent_of(item.doc.content[field.line]):
            break
        end = cursor
    return end


def _edit_severity(item: RuleItem, value: str) -> list[_Edit]:
    rendered = _render_scalar(value)
    severity = _find_severity(item)
    labels = _find_key_field(item, "labels")
    if severity is not None:
        line = item.doc.content[severity.line]
        return [
            (
                severity.line,
                severity.last_line,
                [line[: severity.start] + rendered + line[severity.end :]],
            )
        ]

    if labels is None:
        anchor = _insertion_line(item, after=("annotations", "for", "expr", "record"))
        indent = item.child_indent
        return [
            (
                anchor,
                anchor - 1,
                [" " * indent + "labels:", " " * (indent + 2) + f"severity: {rendered}"],
            )
        ]

    if labels.raw_value.startswith("{"):
        line = item.doc.content[labels.line]
        brace = line.find("{")
        close = line.find("}", brace + 1)
        if close < 0:
            close = len(line)
        head = line[:close].rstrip()
        gap = line[len(head):close]  # original spacing before ``}``
        tail = line[close:]
        if head.endswith("{"):
            new_line = f"{head} severity: {rendered}{(gap or ' ')}{tail}"
        else:
            new_line = f"{head}, severity: {rendered}{gap}{tail}"
        return [(labels.line, labels.line, [new_line])]

    # Block-style labels mapping without a severity key: append at its end.
    insert_at = labels.line + 1
    content = item.doc.content
    cursor = labels.line + 1
    child_indent = item.child_indent
    while cursor <= item.end:
        line = content[cursor]
        if not line.strip():
            cursor += 1
            continue
        if _indent_of(line) <= child_indent:
            break
        insert_at = cursor + 1
        cursor += 1
    label_indent = child_indent + 2
    for cursor in range(labels.line + 1, item.end + 1):
        line = content[cursor]
        if _is_blank_or_comment(line):
            continue
        if _indent_of(line) > child_indent:
            label_indent = _indent_of(line)
            break
    return [(insert_at, insert_at - 1, [" " * label_indent + f"severity: {rendered}"])]


def apply_patch(text: str, alert: str, patch: Mapping[str, Any]) -> str:
    """Edit only ``expr``/``for``/``severity`` of one rule and return the text.

    Comments, blank lines, quoting and line endings everywhere else are kept
    byte for byte.
    """
    newline = _detect_newline(text)
    lines = _split_lines(text)
    doc, item = _single_item(text, alert)
    content = list(doc.content)

    edits: list[_Edit] = []
    for key in PATCH_KEYS:
        if key not in patch or patch[key] is None:
            continue
        value = str(patch[key])
        if key == "expr":
            edits.extend(_edit_expr(item, value))
        elif key == "for":
            edits.extend(_edit_for(item, value))
        else:
            edits.extend(_edit_severity(item, value))

    # Apply bottom-up against the *original* indices.  An insertion at index
    # ``i`` (``end == start - 1``) must run after a replacement that ends at
    # ``i - 1``; sorting by ``(start, end)`` descending does that while keeping
    # every other edit independent of the ones already applied.
    for start, end, replacement in sorted(edits, reverse=True):
        content[start : end + 1] = replacement

    rendered = [
        (" " * doc.indent + line) if line.strip() else "" for line in content
    ]
    merged = lines[: doc.content_start] + rendered + lines[doc.content_end + 1 :]
    return newline.join(merged)


# ---------------------------------------------------------------------------
# Read-only helpers
# ---------------------------------------------------------------------------


def _rule_values(rule: Mapping[str, Any] | None) -> dict[str, str | None]:
    if not rule:
        return {key: None for key in PATCH_KEYS}
    labels = rule.get("labels")
    severity = labels.get("severity") if isinstance(labels, Mapping) else None
    return {"expr": rule.get("expr"), "for": rule.get("for"), "severity": severity}


def _read_values(text: str, alert: str) -> dict[str, str | None]:
    _doc, item = _single_item(text, alert)
    expr = _find_key_field(item, "expr")
    for_value = _find_key_field(item, "for")
    severity = _find_severity(item)
    return {
        "expr": expr.value if expr is not None else None,
        "for": for_value.value if for_value is not None else None,
        "severity": severity.value if severity is not None else None,
    }


def read_rule_values(text: str, alert: str) -> dict[str, str | None]:
    """Read ``expr``/``for``/``severity`` of ``alert`` from a file's text."""
    return _read_values(text, alert)


def _parse_embedded(text: str) -> list[tuple[EmbeddedDoc, Any]]:
    """Parse every embedded rules document; raise ``yaml.YAMLError`` on bad YAML."""
    parsed: list[tuple[EmbeddedDoc, Any]] = []
    for doc in _iter_embedded_docs(_split_lines(text)):
        parsed.append((doc, yaml.safe_load("\n".join(doc.content) + "\n")))
    return parsed


def _find_alert_rule(document: Any, alert: str) -> dict[str, Any] | None:
    if not isinstance(document, Mapping):
        return None
    found: dict[str, Any] | None = None
    for group in document.get("groups") or []:
        if not isinstance(group, Mapping):
            continue
        for rule in group.get("rules") or []:
            if isinstance(rule, Mapping) and rule.get("alert") == alert and found is None:
                found = copy.deepcopy(dict(rule))
    return found


def _normalise_expression(value: Any) -> Any:
    """Compare expressions ignoring the block scalar's trailing newline chomp."""
    if isinstance(value, str):
        return value.replace("\r\n", "\n").strip("\n")
    return value


def _canonical(value: Any) -> Any:
    """Comparison form: dict order is irrelevant, mappings compare by value."""
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    return value


def _without_tunables(document: Any, alert: str) -> Any:
    """Deep copy of a rules document with the target rule's tunables removed."""
    if not isinstance(document, Mapping):
        return document
    result = copy.deepcopy(dict(document))
    for group in result.get("groups") or []:
        if not isinstance(group, dict):
            continue
        for rule in group.get("rules") or []:
            if isinstance(rule, dict) and rule.get("alert") == alert:
                rule.pop("expr", None)
                rule.pop("for", None)
                labels = rule.get("labels")
                if isinstance(labels, dict):
                    labels.pop("severity", None)
                    if not labels:
                        rule.pop("labels", None)  # a labels block added by the patch
    return result


def verify_edit(before: str, after: str, alert: str, patch: Mapping[str, Any]) -> list[str]:
    """Check that ``after`` is ``before`` plus exactly the intended rule edits.

    Returns a list of human-readable problems; empty means the edit is safe to
    write.  Every check is independent so callers see all problems at once.
    """
    problems: list[str] = []

    for label, text in (("before", before), ("after", after)):
        try:
            list(yaml.safe_load_all(text))
        except yaml.YAMLError as exc:
            problems.append(f"{label} text is not valid YAML: {exc}")
        try:
            _parse_embedded(text)
        except yaml.YAMLError as exc:
            problems.append(f"{label} embedded rules document is not valid YAML: {exc}")
    if problems:
        return problems

    newline = _detect_newline(before)
    before_lines = _split_lines(before)
    after_lines = _split_lines(after)

    try:
        location = _find_alert("<before>", before, alert)
    except GitOpsError as exc:
        return [str(exc)]
    if len(location) != 1:
        return [f"expected exactly one rule named {alert!r} before the edit, found {len(location)}"]
    target = location[0]

    before_rules = _embedded_rule_map(before)
    after_rules = _embedded_rule_map(after)
    if before_rules is None or after_rules is None:
        return ["could not parse the embedded rules documents"]

    before_rule = before_rules.get(alert)
    after_rule = after_rules.get(alert)
    if before_rule is None:
        return [f"alert {alert!r} is missing from the original text"]
    if after_rule is None:
        problems.append(f"alert {alert!r} is missing after the edit")
        return problems

    for key in PATCH_KEYS:
        if key not in patch or patch[key] is None:
            continue
        expected = str(patch[key]) if key != "expr" else patch[key]
        actual = _rule_values(after_rule)[key]
        if key == "expr":
            same = _normalise_expression(actual) == _normalise_expression(expected)
        elif key == "for":
            same = actual is not None and str(actual) == str(expected)
        else:
            same = actual == expected
        if not same:
            problems.append(
                f"rule field {key!r} is {actual!r} after the edit, expected {expected!r}"
            )

    tuned = set(patch)
    before_rest = {key: value for key, value in before_rule.items() if key not in tuned}
    after_rest = {key: value for key, value in after_rule.items() if key not in tuned}
    if "severity" in tuned:
        before_labels = dict(before_rule.get("labels") or {})
        after_labels = dict(after_rule.get("labels") or {})
        before_labels.pop("severity", None)
        after_labels.pop("severity", None)
        before_rest["labels"] = before_labels
        after_rest["labels"] = after_labels
    if _canonical(before_rest) != _canonical(after_rest):
        problems.append(f"other keys of rule {alert!r} changed")

    for key, value in before_rules.items():
        if key == alert:
            continue
        other = after_rules.get(key)
        if other is None:
            problems.append(f"rule {key!r} disappeared")
        elif _canonical(_normalise_rule(value)) != _canonical(_normalise_rule(other)):
            problems.append(f"rule {key!r} changed")

    before_top = _canonical_documents(before, alert)
    after_top = _canonical_documents(after, alert)
    if len(before_top) != len(after_top):
        problems.append(
            f"the file's document count changed ({len(before_top)} -> {len(after_top)})"
        )
    else:
        for index, (old_doc, new_doc) in enumerate(
            zip(before_top, after_top, strict=True), start=1
        ):
            if old_doc == new_doc:
                continue
            changed = _outside_rule_keys(old_doc, new_doc)
            where = "in document 1" if len(before_top) == 1 else f"in document {index}"
            if changed:
                problems.append(
                    f"key(s) outside the edited rule changed {where}: {', '.join(changed)}"
                )
            else:
                problems.append(f"a key outside the edited rule changed {where}")

    allowed = set(range(target.start_line, target.end_line + 1))
    if len(before_lines) != len(after_lines):
        # Line counts may only differ inside the target rule's range (e.g. a
        # ``for:`` line or a block scalar was inserted).
        if not _only_range_differs(before_lines, after_lines, allowed):
            problems.append("a line outside the rule's line range changed")
    else:
        for index, (old, new) in enumerate(zip(before_lines, after_lines, strict=True), start=1):
            if index in allowed:
                continue
            if old != new:
                problems.append(f"line {index} outside the rule's line range changed")
                break

    if _detect_newline(after) != newline:
        problems.append("line endings changed")
    if before.endswith(("\n", "\r")) != after.endswith(("\n", "\r")):
        problems.append("the trailing newline changed")
    return problems


def _normalise_rule(rule: Mapping[str, Any]) -> dict[str, Any]:
    normalised = dict(rule)
    if "expr" in normalised:
        normalised["expr"] = _normalise_expression(normalised["expr"])
    return normalised


def _embedded_rule_map(text: str) -> dict[str, dict[str, Any]] | None:
    """Map alert name -> parsed rule for every embedded rules document."""
    rules: dict[str, dict[str, Any]] = {}
    for _doc, document in _parse_embedded(text):
        if not isinstance(document, Mapping):
            continue
        for group in document.get("groups") or []:
            if not isinstance(group, Mapping):
                continue
            for rule in group.get("rules") or []:
                if isinstance(rule, Mapping) and isinstance(rule.get("alert"), str):
                    rules[rule["alert"]] = copy.deepcopy(dict(rule))
    return rules


def _canonical_documents(text: str, alert: str) -> list[Any]:
    """The whole file (a YAML document stream) as comparable data.

    Each document keeps its position, so a reordered ``---`` stream shows up as
    a change; the target rule's tunable fields are removed.  ``data`` values
    that are YAML documents are parsed so that a re-indented or re-wrapped
    embedded document still compares equal to the original.
    """
    return [_canonical_document(document, alert) for document in yaml.safe_load_all(text)]


def _canonical_document(document: Any, alert: str) -> Any:
    """One outer document, canonicalised with the target rule's tunables removed."""
    if not isinstance(document, Mapping):
        return _canonical(document)
    result: dict[str, Any] = {}
    for key, value in document.items():
        if key == "data" and isinstance(value, Mapping):
            parsed_data: dict[str, Any] = {}
            for data_key, data_value in value.items():
                if isinstance(data_value, str):
                    try:
                        inner: Any = yaml.safe_load(data_value)
                    except yaml.YAMLError:
                        inner = data_value
                else:
                    inner = data_value
                parsed_data[str(data_key)] = _without_tunables(inner, alert)
            result["data"] = parsed_data
        else:
            result[str(key)] = value
    return _canonical(result)


def _outside_rule_keys(before: Any, after: Any, prefix: str = "") -> list[str]:
    """Dotted paths of top-level keys whose values differ (for error messages)."""
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        return [prefix.rstrip(".") or "<document>"]
    changed: list[str] = []
    for key in set(before) | set(after):
        path = f"{prefix}{key}"
        left = before.get(key)
        right = after.get(key)
        if left == right:
            continue
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            changed.extend(_outside_rule_keys(left, right, f"{path}."))
        else:
            changed.append(path)
    return sorted(changed)


def _only_range_differs(before_lines: list[str], after_lines: list[str], allowed: set[int]) -> bool:
    """Whether the only differing lines lie between the rule's line numbers."""
    lo = min(allowed) - 1
    hi = max(allowed)
    matcher = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=False)
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i1 < lo or i2 > hi:
            return False
    return True


def _find_alert(file_label: str, text: str, alert: str) -> list[Location]:
    """Locations of ``alert`` in a single text (raises when ambiguous)."""
    matches = [
        _locate_item(item, file_label) for _doc, item in _iter_items(text) if item.name == alert
    ]
    if not matches:
        raise AlertNotFound(f"alert {alert!r} was not found in {file_label}")
    if len(matches) > 1:
        raise AlertAmbiguous(alert, matches)
    return matches


# ---------------------------------------------------------------------------
# Diff and high-level plan
# ---------------------------------------------------------------------------


def unified_diff(before: str, after: str, path: str) -> str:
    """Unified diff with ``a/``/``b/`` prefixes; empty when nothing changed."""
    if before == after:
        return ""
    name = path or "rules.yaml"
    if name.startswith("a/") and name.count("/") == 1:
        name = name[2:]
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{name}",
            tofile=f"b/{name}",
        )
    )


@dataclass
class PatchPlan:
    """Everything needed to review, then optionally write, one patch."""

    file: Path
    location: Location
    alert: str
    before: str
    after: str
    before_values: dict[str, str | None] = field(default_factory=dict)
    after_values: dict[str, str | None] = field(default_factory=dict)
    diff: str = ""
    problems: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.before != self.after

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_json(self) -> dict[str, Any]:
        return {
            "file": self.location.file,
            "alert": self.alert,
            "before": self.before_values,
            "after": self.after_values,
            "diff": self.diff,
            "problems": list(self.problems),
        }


def plan_patch(
    repo: Path,
    alert: str,
    patch: Mapping[str, Any],
    rules_glob: str = DEFAULT_RULES_GLOB,
) -> PatchPlan:
    """Locate ``alert``, edit it and verify the result; never writes to disk."""
    repo = Path(repo)
    location = find_alert(repo, alert, rules_glob)
    path = repo / location.file
    before = read_text(path)
    after = apply_patch(before, alert, patch)
    problems = verify_edit(before, after, alert, patch)
    return PatchPlan(
        file=path,
        location=location,
        alert=alert,
        before=before,
        after=after,
        before_values=_read_values(before, alert),
        after_values=_read_values(after, alert),
        diff=unified_diff(before, after, location.file),
        problems=problems,
    )


def write_plan(plan: PatchPlan) -> None:
    """Write the verified plan, preserving line endings; refuses bad plans."""
    if not plan.ok:
        raise PatchRejected(plan.problems)
    with plan.file.open("w", encoding="utf-8", newline="") as handle:
        handle.write(plan.after)


__all__ = [
    "DEFAULT_RULES_GLOB",
    "PATCH_KEYS",
    "AlertAmbiguous",
    "AlertNotFound",
    "GitOpsError",
    "Location",
    "PatchPlan",
    "PatchRejected",
    "apply_patch",
    "find_alert",
    "plan_patch",
    "plain_scalar_is_safe",
    "read_rule_values",
    "read_text",
    "unified_diff",
    "verify_edit",
    "write_plan",
]
