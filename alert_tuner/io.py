"""JSONL, prompt, and fingerprint helpers shared by every pipeline stage."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from alert_tuner.paths import SYSTEM_PROMPT_PATH

Message = dict[str, str]


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSONL file, failing loudly with line context."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"{path}:{lineno}: expected a JSON object, "
                    f"got {type(value).__name__}"
                )
            yield value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Atomically write JSONL (temp file + ``os.replace``) and return the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    count = 0
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)
    return count


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one record and flush so a crash never loses completed work."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_system_prompt(path: str | Path | None = None) -> str:
    prompt_path = Path(path) if path is not None else SYSTEM_PROMPT_PATH
    if not prompt_path.is_file():
        raise FileNotFoundError(
            f"System prompt not found at {prompt_path}. "
            "Run from the repository root or set O11Y_ROOT."
        )
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"System prompt at {prompt_path} is empty")
    return text


def build_user_message(record_input: Mapping[str, Any]) -> str:
    """Render the task payload as a single deterministic user message."""
    body = json.dumps(dict(record_input), indent=2, ensure_ascii=False)
    return (
        "Alert rule, 30-day firing statistics, and on-call ack notes:\n\n"
        f"{body}"
    )


def build_messages(
    record_input: Mapping[str, Any],
    system_prompt: str | None = None,
) -> list[Message]:
    return [
        {"role": "system", "content": system_prompt or load_system_prompt()},
        {"role": "user", "content": build_user_message(record_input)},
    ]


def request_fingerprint(messages: Iterable[Mapping[str, str]]) -> str:
    """Stable hash of the non-assistant messages, used for resumable distillation."""
    digest = hashlib.sha256()
    for message in messages:
        if message.get("role") == "assistant":
            continue
        digest.update(message.get("role", "").encode("utf-8"))
        digest.update(b"\x00")
        digest.update(message.get("content", "").encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def slugify(value: str) -> str:
    """Filesystem-safe identifier for result files."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-").lower()
    return slug or "model"


__all__ = [
    "Message",
    "iter_jsonl",
    "read_jsonl",
    "write_jsonl",
    "append_jsonl",
    "load_system_prompt",
    "build_user_message",
    "build_messages",
    "request_fingerprint",
    "slugify",
]
