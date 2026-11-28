#!/usr/bin/env python3
"""Automated validator for o11y-alert-tuner responses.

Checks, in order:
1. the raw response is strictly valid JSON matching the exact schema;
2. healthy alerts are never weakened (``action == "noop"`` and ``patch is None``);
3. the patch renders to valid alerting-rule YAML and passes PromQL validation,
   using ``promtool check rules`` when it is installed.

Usage:
    python -m eval.grader response.json
    cat response.txt | python eval/grader.py --alert-name HighHTTP5xxRate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.grader import (  # noqa: E402
    ACTIONS,
    CLASSIFICATIONS,
    PATCH_KEYS,
    SEVERITIES,
    TOP_LEVEL_KEYS,
    GradeIssue,
    GradeResult,
    canonicalize_payload,
    check_safety,
    format_grade_errors,
    grade_payload,
    grade_response,
    salvage_json_object,
    validate_schema,
)

__all__ = [
    "ACTIONS",
    "CLASSIFICATIONS",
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a single o11y-alert-tuner model response."
    )
    parser.add_argument(
        "response",
        nargs="?",
        default="-",
        help="File containing the raw response, or '-' for stdin (default).",
    )
    parser.add_argument(
        "--alert-name",
        default="TunedAlert",
        help="Alert name to use when rendering the patched rule (default: TunedAlert).",
    )
    parser.add_argument(
        "--allow-salvage",
        action="store_true",
        help="Try to recover JSON from markdown fences/chatty output (distillation only).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.response == "-":
        text = sys.stdin.read()
    else:
        path = Path(args.response)
        if not path.is_file():
            print(f"error: response file not found: {path}", file=sys.stderr)
            return 2
        text = path.read_text(encoding="utf-8")

    result = grade_response(
        text,
        alert_name=args.alert_name,
        allow_salvage=args.allow_salvage,
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
