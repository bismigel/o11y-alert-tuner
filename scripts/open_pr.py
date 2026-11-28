#!/usr/bin/env python3
"""Open (or update) one Forgejo pull request from a verified proposal bundle.

Dry run by default: the gates still run and the PR that *would* be opened is
printed, but nothing leaves the process.  ``--execute`` creates the branch,
commits, pushes and opens/updates the PR.  The tool never merges and never
force-pushes.

The token is read from ``FORGEJO_TOKEN`` only; it is never a flag, never printed
and never placed in a URL.

Examples:
    python scripts/open_pr.py --bundle bundle.json
    export FORGEJO_TOKEN=...   # never commit it
    python scripts/open_pr.py --bundle bundle.json --execute \\
        --repo-dir ~/src/k8s-config --repo owner/k8s-config \\
        --forgejo-url https://forgejo.example.com
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.prs import (  # noqa: E402
    DEFAULT_BASE,
    DEFAULT_FORGEJO_URL,
    DEFAULT_REMOTE,
    EXIT_BAD_INPUT,
    EXIT_DIRTY,
    EXIT_EXECUTION,
    EXIT_REFUSED,
    TOKEN_ENV,
    BundleError,
    DirtyTreeError,
    ForgejoConfig,
    ForgejoError,
    GitConfig,
    GitError,
    execute,
    gate,
    load_bundle,
    plan,
    render_dry_run,
)

#: Default vmalert endpoint used in the "Verify" section of the PR body.
#: Override with VMALERT_URL when a cluster does not expose this Service name.
DEFAULT_VMALERT_URL = "http://vmalert.monitoring.svc:8880"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="open_pr.py",
        description=(
            "Turn a verified proposal bundle into one Forgejo pull request per alert. "
            "Dry run by default; --execute is required to push anything."
        ),
    )
    parser.add_argument(
        "--bundle",
        required=True,
        metavar="FILE",
        help="proposal bundle JSON file",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="actually create the branch, commit, push and open/update the PR",
    )
    parser.add_argument(
        "--repo-dir",
        default=".",
        metavar="DIR",
        help="local clone of the rules repository (default: .)",
    )
    parser.add_argument(
        "--remote",
        default=DEFAULT_REMOTE,
        help=f"git remote pointing at Forgejo (default: {DEFAULT_REMOTE})",
    )
    parser.add_argument(
        "--base",
        default=DEFAULT_BASE,
        help=f"base branch (default: {DEFAULT_BASE})",
    )
    parser.add_argument(
        "--forgejo-url",
        default=os.environ.get("FORGEJO_URL") or DEFAULT_FORGEJO_URL,
        metavar="URL",
        help=f"Forgejo base URL (default: $FORGEJO_URL or {DEFAULT_FORGEJO_URL})",
    )
    parser.add_argument(
        "--repo",
        metavar="OWNER/NAME",
        help="Forgejo repository (required with --execute)",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="add a commit on top of an existing remote branch and refresh its PR",
    )
    parser.add_argument(
        "--allow-severity-downgrade",
        action="store_true",
        help="allow a critical alert to be lowered to a lesser severity",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        bundle = load_bundle(args.bundle)
    except BundleError as exc:
        print(f"error: invalid bundle ({exc.key}): {exc.message}", file=sys.stderr)
        return EXIT_BAD_INPUT

    vmalert_url = os.environ.get("VMALERT_URL") or DEFAULT_VMALERT_URL
    try:
        planning = plan(bundle, update=args.update, vmalert_url=vmalert_url)
    except BundleError as exc:
        print(f"error: invalid bundle ({exc.key}): {exc.message}", file=sys.stderr)
        return EXIT_BAD_INPUT

    reasons = gate(bundle, allow_severity_downgrade=args.allow_severity_downgrade)
    if reasons:
        print(f"refused: no pull request for {bundle.alert}", file=sys.stderr)
        for reason in reasons:
            print(f"  - {reason}", file=sys.stderr)
        if not args.execute:
            # A refused dry run still shows the PR it *would* have opened, so a
            # human can see what the bundle proposed next to the refusal reasons.
            print("REFUSED — this pull request would NOT be opened:")
            print(render_dry_run(bundle, planning, remote=args.remote))
        return EXIT_REFUSED

    if not args.execute:
        print(render_dry_run(bundle, planning, remote=args.remote))
        return 0

    if not os.environ.get(TOKEN_ENV, "").strip():
        print(
            f"error: {TOKEN_ENV} is not set; export it in your shell before --execute",
            file=sys.stderr,
        )
        return EXIT_BAD_INPUT
    if not args.repo or "/" not in args.repo:
        print("error: --repo OWNER/NAME is required with --execute", file=sys.stderr)
        return EXIT_BAD_INPUT

    try:
        forgejo = ForgejoConfig(
            url=args.forgejo_url,
            repo=args.repo,
            token=os.environ[TOKEN_ENV],
        )
        url = execute(
            bundle,
            planning,
            git_config=GitConfig(
                repo_dir=args.repo_dir,
                remote=args.remote,
                base=args.base,
            ),
            forgejo=forgejo,
            update=args.update,
        )
    except DirtyTreeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_DIRTY
    except GitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_EXECUTION
    except ForgejoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_EXECUTION

    print(url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
