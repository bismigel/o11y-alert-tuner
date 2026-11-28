#!/usr/bin/env python3
"""Apply a model-proposed patch to a GitOps alerting-rules file.

The proposal is a JSON file with an ``alert`` name and a ``patch`` object::

    {
      "alert": "ContainerMemoryNearLimit",
      "patch": {
        "expr": "max by (namespace, pod) (container_memory_working_set_bytes) > 0.95",
        "for": "15m",
        "severity": "warning"
      }
    }

Only the rule's ``expr``, ``for`` and ``severity`` are touched; every comment,
blank line and brace elsewhere in the file is preserved byte for byte.  The
default is a dry run that prints the unified diff:

    python scripts/apply_patch.py --repo ../gitops --proposal patch.json
    python scripts/apply_patch.py --repo ../gitops --proposal patch.json --write
    python scripts/apply_patch.py --repo ../gitops --proposal patch.json --json

Exit codes: ``0`` success (including "no change"), ``1`` alert not found /
ambiguous / patch failed verification / invalid proposal, ``2`` usage error.
Nothing is ever written unless ``--write`` is given *and* verification passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.gitops import (  # noqa: E402
    DEFAULT_RULES_GLOB,
    PATCH_KEYS,
    GitOpsError,
    PatchPlan,
    PatchRejected,
    plan_patch,
    write_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Apply a model-proposed expr/for/severity patch to one alerting rule "
            "in a GitOps repository, preserving everything else in the file."
        ),
    )
    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Root of the GitOps checkout to edit.",
    )
    parser.add_argument(
        "--proposal",
        type=Path,
        required=True,
        help="JSON file with 'alert' and 'patch' keys.",
    )
    parser.add_argument(
        "--rules-glob",
        default=DEFAULT_RULES_GLOB,
        help=f"Glob (relative to --repo) of rule files (default: {DEFAULT_RULES_GLOB}).",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write the file in place (default: dry run, print the diff only).",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print a JSON report instead of the unified diff.",
    )
    return parser


def _load_proposal(path: Path) -> tuple[str, dict[str, str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"proposal file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"proposal is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("proposal must be a JSON object with 'alert' and 'patch'")
    alert = payload.get("alert")
    if not isinstance(alert, str) or not alert:
        raise ValueError("proposal 'alert' must be a non-empty string")
    patch = payload.get("patch")
    if not isinstance(patch, dict):
        raise ValueError("proposal 'patch' must be an object")
    cleaned: dict[str, str] = {}
    for key in PATCH_KEYS:
        value = patch.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(f"proposal patch '{key}' must be a string")
        cleaned[key] = value
    if not cleaned:
        raise ValueError("proposal patch must set at least one of expr, for, severity")
    return alert, cleaned


def _report(plan: PatchPlan, as_json: bool) -> None:
    if as_json:
        print(json.dumps(plan.to_json(), indent=2, ensure_ascii=False))
        return
    if not plan.changed:
        print("no change")
        return
    diff = plan.diff if plan.diff.endswith("\n") else plan.diff + "\n"
    print(diff, end="")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        alert, patch = _load_proposal(args.proposal)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not args.repo.is_dir():
        print(f"error: --repo is not a directory: {args.repo}", file=sys.stderr)
        return 2

    try:
        plan = plan_patch(args.repo, alert, patch, args.rules_glob)
    except GitOpsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if plan.problems:
        print(f"error: refusing to apply the patch to {plan.location.file}", file=sys.stderr)
        for problem in plan.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    _report(plan, args.as_json)

    if not plan.changed:
        return 0
    if not args.write:
        return 0

    try:
        write_plan(plan)
    except (GitOpsError, PatchRejected) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: could not write {plan.location.file}: {exc}", file=sys.stderr)
        return 1
    if not args.as_json:
        print(f"wrote {plan.location.file}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
