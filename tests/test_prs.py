"""Tests for the bundle -> Forgejo pull request flow (no network, temp git repos)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from alert_tuner import prs
from alert_tuner.prs import (
    Bundle,
    BundleError,
    ForgejoConfig,
    GitConfig,
    branch_name,
    bundle_from_dict,
    commit_message,
    execute,
    gate,
    plan,
    pr_body,
    pr_title,
    slugify_alert,
    vet_diagnosis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "open_pr.py"
ALERT = "ContainerMemoryNearLimit"
RULES_PATH = "manifests/base/monitoring/rules/alerting-workloads.yaml"

SECTION_ORDER = ["## What and why", "## Change", "## Evidence", "## Checks", "## Risk",
                 "## Rollback", "## Verify"]

BEFORE_RULE = f"""groups:
  - name: workloads
    rules:
      - alert: {ALERT}
        expr: container_memory_working_set_bytes > 1e9
        for: 10m
        labels:
          severity: warning
"""
PATCHED_RULE = f"""groups:
  - name: workloads
    rules:
      - alert: {ALERT}
        expr: container_memory_working_set_bytes > 2e9
        for: 15m
        labels:
          severity: warning
"""

DIFF = f"""diff --git a/{RULES_PATH} b/{RULES_PATH}
--- a/{RULES_PATH}
+++ b/{RULES_PATH}
@@ -1,8 +1,8 @@
 groups:
   - name: workloads
     rules:
       - alert: {ALERT}
-        expr: container_memory_working_set_bytes > 1e9
-        for: 10m
+        expr: container_memory_working_set_bytes > 2e9
+        for: 15m
         labels:
           severity: warning
"""


def make_bundle(**overrides: object) -> dict:
    """A fictional, gate-passing proposal bundle."""
    bundle: dict = {
        "alert": ALERT,
        "classification": "noisy",
        "action": "tune_rule",
        "diagnosis": (
            "Raw working-set bytes without a headroom ratio page on every GC spike. "
            "The alert also never resolves."
        ),
        "patch": {
            "expr": "container_memory_working_set_bytes > 2e9",
            "for": "15m",
            "severity": "warning",
        },
        "before": {
            "expr": "container_memory_working_set_bytes > 1e9",
            "for": "10m",
            "severity": "warning",
        },
        "file": RULES_PATH,
        "diff": DIFF,
        "stats_30d": {
            "fires": 812,
            "resolved": 800,
            "flaps": 2,
            "mean_fire_duration_minutes": 8.4,
            "silences": 11,
            "last_fired": "2026-11-26T09:12:00Z",
        },
        "replay": {
            "reduction_pct": 71.4,
            "incident_windows_lost": 0,
            "confidence": "ok",
            "original": {"episodes": 7, "firing_minutes": 90.0, "flaps": 3},
            "patched": {"episodes": 2, "firing_minutes": 60.0, "flaps": 0},
            "data_span_hours": 96.0,
        },
        "checks": [
            {"name": "promtool", "ok": True, "detail": "SUCCESS"},
            {"name": "kustomize", "ok": True, "detail": ""},
        ],
        "model": {"name": "o11y-alert-tuner-4b", "version": "v0.1.0"},
        "generated_at": "2026-11-27T10:00:00Z",
    }
    bundle.update(overrides)
    return bundle


def as_bundle(**overrides: object) -> Bundle:
    return bundle_from_dict(make_bundle(**overrides))


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def test_valid_bundle_parses() -> None:
    bundle = bundle_from_dict(make_bundle(unknown_key="ignored"))

    assert bundle.alert == ALERT
    assert bundle.patch["for"] == "15m"
    assert len(bundle.checks) == 2


@pytest.mark.parametrize(
    "mutate, key",
    [
        (lambda b: b.pop("alert"), "alert"),
        (lambda b: b.__setitem__("diff", 12), "diff"),
        (lambda b: b.__setitem__("checks", "promtool"), "checks"),
        (lambda b: b["checks"][0].pop("ok"), "checks[0].ok"),
        (lambda b: b["checks"][1].__setitem__("ok", "true"), "checks[1].ok"),
        (lambda b: b["patch"].pop("severity"), "patch.severity"),
        (lambda b: b.__setitem__("before", None), "before"),
        (lambda b: b.__setitem__("replay", "ok"), "replay"),
        (lambda b: b["model"].pop("version"), "model.version"),
        (lambda b: b.__setitem__("stats_30d", []), "stats_30d"),
    ],
)
def test_invalid_bundle_names_the_key(mutate, key: str) -> None:
    payload = make_bundle()
    mutate(payload)

    with pytest.raises(BundleError) as excinfo:
        bundle_from_dict(payload)

    assert excinfo.value.key == key
    assert key in str(excinfo.value)


def test_replay_may_be_null() -> None:
    bundle = as_bundle(replay=None)

    assert bundle.replay is None
    assert gate(bundle)  # ... but the replay gate refuses it


# --------------------------------------------------------------------------- #
# Gates
# --------------------------------------------------------------------------- #


def test_allowed_bundle_has_no_refusal() -> None:
    assert gate(as_bundle()) == []


def test_gate_accepts_flapping() -> None:
    assert gate(as_bundle(classification="flapping")) == []


def test_gate_refuses_healthy() -> None:
    reasons = gate(as_bundle(classification="healthy", action="noop"))

    assert "healthy alerts get no PR" in reasons


def test_gate_refuses_dead() -> None:
    reasons = gate(as_bundle(classification="dead"))

    assert "dead alerts need a human: open an issue, do not patch" in reasons


def test_gate_refuses_non_tune_action() -> None:
    reasons = gate(as_bundle(action="downgrade_severity"))

    assert any("tune_rule" in reason for reason in reasons)


def test_gate_refuses_failed_check() -> None:
    bundle = make_bundle()
    bundle["checks"][0]["ok"] = False

    reasons = gate(bundle_from_dict(bundle))

    assert any("promtool" in reason and "failed" in reason for reason in reasons)


def test_gate_refuses_empty_checks() -> None:
    assert any("no verification checks" in r for r in gate(as_bundle(checks=[])))


def test_gate_refuses_missing_replay() -> None:
    assert any("replay" in r and "missing" in r for r in gate(as_bundle(replay=None)))


def test_gate_refuses_lost_incident_windows() -> None:
    bundle = make_bundle()
    bundle["replay"]["incident_windows_lost"] = 2

    reasons = gate(bundle_from_dict(bundle))

    assert any("lost 2 incident window" in reason for reason in reasons)


def test_gate_refuses_non_positive_reduction() -> None:
    bundle = make_bundle()
    bundle["replay"]["reduction_pct"] = 0

    reasons = gate(bundle_from_dict(bundle))

    assert any("reduction_pct" in reason for reason in reasons)


def test_gate_refuses_severity_downgrade_unless_allowed() -> None:
    bundle = make_bundle()
    bundle["before"]["severity"] = "critical"

    refused = gate(bundle_from_dict(bundle))
    allowed = gate(bundle_from_dict(bundle), allow_severity_downgrade=True)

    assert any("severity downgrade critical -> warning" in r for r in refused)
    assert not any("severity downgrade" in r for r in allowed)


def test_gate_allows_critical_to_critical() -> None:
    bundle = make_bundle()
    bundle["before"]["severity"] = "critical"
    bundle["patch"]["severity"] = "critical"

    assert gate(bundle_from_dict(bundle)) == []


def test_gate_refuses_unchanged_patch() -> None:
    bundle = make_bundle()
    bundle["patch"] = copy.deepcopy(bundle["before"])

    assert any("identical" in r for r in gate(bundle_from_dict(bundle)))


# --------------------------------------------------------------------------- #
# Pure PR content
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "alert, expected",
    [
        ("ContainerMemoryNearLimit", "alert-tuner/containermemorynearlimit"),
        ("HighHTTP5xxRate", "alert-tuner/highhttp5xxrate"),
        ("Pod Restarts (prod)", "alert-tuner/pod-restarts-prod"),
        ("Kubelet__Down!!", "alert-tuner/kubelet-down"),
    ],
)
def test_branch_slug(alert: str, expected: str) -> None:
    assert branch_name(alert) == expected


def test_empty_slug_is_rejected() -> None:
    assert slugify_alert("!!!") == ""
    with pytest.raises(BundleError):
        branch_name("!!!")


def test_title() -> None:
    assert pr_title(as_bundle()) == f"fix(alerts): tune {ALERT} (noisy)"


def test_update_title_is_distinguishable() -> None:
    assert pr_title(as_bundle(), update=True).endswith("[update]")


def test_commit_message_first_sentence_and_trailer() -> None:
    message = commit_message(as_bundle())

    lines = message.split("\n")
    assert lines[0] == f"fix(alerts): tune {ALERT} (noisy)"
    assert lines[1] == ""
    assert lines[2] == (
        "Raw working-set bytes without a headroom ratio page on every GC spike."
    )
    assert message.endswith("\n\nGenerated-by: o11y-alert-tuner-4b v0.1.0")


def test_first_sentence_without_terminator_is_clipped() -> None:
    from alert_tuner.prs import first_sentence

    assert first_sentence("no terminator here just words") == "no terminator here just words"
    long_text = "word " * 100
    clipped = first_sentence(long_text.strip(), limit=40)
    assert clipped.endswith("...")
    assert len(clipped) <= 44


def test_body_sections_in_order() -> None:
    body = pr_body(as_bundle(), vmalert_url="http://vmalert.monitoring.svc:8880")

    positions = [body.index(heading) for heading in SECTION_ORDER]
    assert positions == sorted(positions)


def test_body_carries_the_real_numbers() -> None:
    body = pr_body(as_bundle(), vmalert_url="http://vmalert.monitoring.svc:8880")

    for expected in (
        "812",  # fires
        "800",  # resolved
        "8.4",  # mean fire duration
        "11",  # silences
        "2026-11-26T09:12:00Z",
        "71.4%",
        "96.0",
        "| Episodes | 7 | 2 |",
        "| Firing minutes | 90.0 | 60.0 |",
        "Replay found 0 incident window(s) lost.",
        "noisy",
        "ContainerMemoryNearLimit",
    ):
        assert expected in body, expected


def test_body_checklist_marks_pass_and_fail() -> None:
    bundle = make_bundle(checks=[
        {"name": "promtool", "ok": True, "detail": "SUCCESS"},
        {"name": "kustomize", "ok": False, "detail": "boom"},
    ])

    body = pr_body(bundle_from_dict(bundle), vmalert_url="http://vmalert:8880")

    assert "- [x] promtool — SUCCESS" in body
    assert "- [ ] kustomize — boom" in body


def test_body_contains_unfenced_and_fenced_diff_exactly() -> None:
    body = pr_body(as_bundle(), vmalert_url="http://vmalert:8880")

    assert f"```diff\n{DIFF}```" in body


def test_body_verify_step_names_the_rules_evaluator_generically() -> None:
    body = pr_body(as_bundle(), vmalert_url="http://vmalert:8880")

    # The same /api/v1/rules API serves vmalert and Prometheus, so the default
    # wording names neither engine alone.
    assert "the rules evaluator (vmalert or Prometheus) loaded the new rule" in body


def test_body_verify_step_names_prometheus_when_the_url_is_prometheus() -> None:
    body = pr_body(as_bundle(), vmalert_url="http://prom:9090", prometheus=True)

    assert "confirm Prometheus loaded the new rule" in body
    assert "the rules evaluator (vmalert or Prometheus)" not in body
    assert "curl -s http://prom:9090/api/v1/rules | jq" in body


def test_body_thin_confidence_warns() -> None:
    bundle = make_bundle()
    bundle["replay"]["confidence"] = "thin"

    body = pr_body(bundle_from_dict(bundle), vmalert_url="http://vmalert:8880")

    assert "Warning" in body
    assert "history is short" in body


def test_body_no_thin_warning_when_confident() -> None:
    body = pr_body(as_bundle(), vmalert_url="http://vmalert:8880")

    assert "history is short" not in body


def test_body_reports_severity_change_and_verify_command() -> None:
    bundle = make_bundle()
    bundle["before"]["severity"] = "critical"

    body = pr_body(
        bundle_from_dict(bundle), vmalert_url="http://vmalert.monitoring.svc:8880"
    )

    assert "Severity changes from `critical` to `warning`." in body
    assert (
        "curl -s http://vmalert.monitoring.svc:8880/api/v1/rules | jq "
        '\'.data.groups[].rules[] | select(.name=="ContainerMemoryNearLimit")\''
    ) in body
    assert "git revert <merge commit>" in body
    assert "machine-generated and needs human review" in body


# --------------------------------------------------------------------------- #
# Git fixtures
# --------------------------------------------------------------------------- #


def _git(repo: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test Bot",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A local clone whose ``forgejo`` remote is a bare repo in the temp dir."""
    bare = tmp_path / "forgejo.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "--quiet", "-b", "main", ".")

    work = tmp_path / "work"
    work.mkdir()
    _git(work, "init", "--quiet", "-b", "main", ".")
    (work / RULES_PATH).parent.mkdir(parents=True)
    (work / RULES_PATH).write_text(BEFORE_RULE, encoding="utf-8")
    _git(work, "add", "-A")
    _git(work, "commit", "--quiet", "-m", "initial rules")
    _git(work, "remote", "add", "forgejo", str(bare))
    _git(work, "push", "--quiet", "-u", "forgejo", "main")
    return work


class FakeForgejo:
    """Records the calls the library makes through ``prs.request``."""

    def __init__(self, existing_pr: dict | None = None) -> None:
        self.calls: list[tuple[str, str, object]] = []
        self.existing_pr = existing_pr
        self.label_error: Exception | None = None

    def __call__(self, method, path, payload=None, *, config=None):
        self.calls.append((method, path, payload))
        if method == "GET" and path.startswith("/api/v1/repos/acme/k8s-config/pulls?"):
            return [self.existing_pr] if self.existing_pr else []
        if method == "POST" and path == "/api/v1/repos/acme/k8s-config/pulls":
            return {"number": 42, "html_url": "https://forgejo.example.com/o/r/pulls/42"}
        if method == "PATCH" and path.startswith("/api/v1/repos/acme/k8s-config/pulls/"):
            number = int(path.rsplit("/", 1)[1])
            return {"number": number, "html_url": f"https://forgejo.example.com/o/r/pulls/{number}"}
        if method == "POST" and "/issues/" in path and path.endswith("/labels"):
            if self.label_error is not None:
                raise self.label_error
            return [{"name": "alert-tuner"}]
        raise AssertionError(f"unexpected request {method} {path}")


def _git_config(work: Path) -> GitConfig:
    return GitConfig(repo_dir=str(work), remote="forgejo", base="main")


def _forgejo() -> ForgejoConfig:
    return ForgejoConfig(
        url="https://forgejo.example.com", repo="acme/k8s-config", token="fake-token-1234"
    )


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #


def _run_cli(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO_ROOT)}
    env.update(kwargs.get("env", {}))
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=kwargs.get("cwd", str(REPO_ROOT)),
        env=kwargs.get("clean_env", env),
        check=False,
    )


def _write_bundle(tmp_path: Path, bundle: dict | str) -> Path:
    path = tmp_path / "bundle.json"
    if isinstance(bundle, str):
        path.write_text(bundle, encoding="utf-8")
    else:
        path.write_text(json.dumps(bundle), encoding="utf-8")
    return path


def test_dry_run_prints_pr_and_touches_nothing(tmp_path: Path, repo: Path) -> None:
    status_before = _git(repo, "status", "--porcelain", "--untracked-files=all")
    head_before = _git(repo, "rev-parse", "HEAD")
    refs_before = _git(repo, "ls-remote", "--heads", "forgejo")
    branches_before = _git(repo, "branch", "--list")

    bundle_path = _write_bundle(tmp_path, make_bundle())
    proc = _run_cli(
        [
            "--bundle",
            str(bundle_path),
            "--repo-dir",
            str(repo),
            "--repo",
            "acme/k8s-config",
        ]
    )

    assert proc.returncode == 0, proc.stderr
    assert "alert-tuner/containermemorynearlimit" in proc.stdout
    assert f"fix(alerts): tune {ALERT} (noisy)" in proc.stdout
    assert "DRY RUN" in proc.stdout
    for heading in SECTION_ORDER:
        assert heading in proc.stdout

    # No git state changed and nothing was pushed...
    assert _git(repo, "status", "--porcelain", "--untracked-files=all") == status_before
    assert _git(repo, "rev-parse", "HEAD") == head_before
    assert _git(repo, "ls-remote", "--heads", "forgejo") == refs_before
    assert _git(repo, "branch", "--list") == branches_before
    # ...and the run reports no HTTP/token activity.
    assert "urllib.request" not in proc.stderr
    assert "fake-token" not in proc.stdout + proc.stderr


def test_refused_execute_changes_nothing(tmp_path: Path, repo: Path) -> None:
    head_before = _git(repo, "rev-parse", "HEAD")
    bundle_path = _write_bundle(tmp_path, make_bundle(classification="dead"))

    proc = _run_cli(
        [
            "--bundle",
            str(bundle_path),
            "--repo-dir",
            str(repo),
            "--repo",
            "acme/k8s-config",
            "--execute",
        ],
        env={"FORGEJO_TOKEN": "fake-token-1234"},
    )

    assert proc.returncode == 3
    assert "dead alerts need a human" in proc.stderr
    # --execute must not print a would-be PR for a refused bundle.
    assert "## Evidence" not in proc.stdout
    assert _git(repo, "rev-parse", "HEAD") == head_before


def test_dry_run_makes_no_network_call(tmp_path: Path, repo: Path) -> None:
    """Dry run must not reach the Forgejo API even when a token is present."""
    bundle_path = _write_bundle(tmp_path, make_bundle())
    proc = _run_cli(
        ["--bundle", str(bundle_path), "--repo-dir", str(repo)],
        # A bogus proxy would surface any attempted HTTP call as an error.
        env={"FORGEJO_TOKEN": "fake-token-1234", "HTTPS_PROXY": "http://127.0.0.1:9"},
    )

    assert proc.returncode == 0, proc.stderr
    assert "DRY RUN" in proc.stdout
    assert "fake-token-1234" not in proc.stdout + proc.stderr


def test_dry_run_still_reports_gate_refusals(tmp_path: Path) -> None:
    bundle_path = _write_bundle(tmp_path, make_bundle(classification="healthy"))

    proc = _run_cli(["--bundle", str(bundle_path), "--repo-dir", str(tmp_path)])

    assert proc.returncode == 3
    assert "healthy alerts get no PR" in proc.stderr
    # Dry run also shows the PR it would have opened (spec: "prints the PR it
    # would open, plus the refusal reasons"), clearly marked as refused.
    assert "REFUSED" in proc.stdout
    assert f"fix(alerts): tune {ALERT} (healthy)" in proc.stdout
    assert "## Evidence" in proc.stdout


# --------------------------------------------------------------------------- #
# CLI errors
# --------------------------------------------------------------------------- #


def test_cli_help_works() -> None:
    proc = _run_cli(["--help"])

    assert proc.returncode == 0
    assert "--execute" in proc.stdout


def test_malformed_bundle_exits_2_naming_the_key(tmp_path: Path) -> None:
    bundle_path = _write_bundle(tmp_path, "{not json")
    proc = _run_cli(["--bundle", str(bundle_path)])
    assert proc.returncode == 2
    assert "invalid bundle" in proc.stderr

    bundle_path = _write_bundle(tmp_path, make_bundle(diff=None))
    proc = _run_cli(["--bundle", str(bundle_path)])
    assert proc.returncode == 2
    assert "diff" in proc.stderr


def test_execute_without_token_exits_2_and_never_leaks(tmp_path: Path, repo: Path) -> None:
    fake_token = "sekrit-token-value-9f8e7d"
    bundle_path = _write_bundle(tmp_path, make_bundle())

    proc = _run_cli(
        [
            "--bundle",
            str(bundle_path),
            "--repo-dir",
            str(repo),
            "--repo",
            "acme/k8s-config",
            "--execute",
        ],
        env={"FORGEJO_TOKEN": ""},
    )
    assert proc.returncode == 2
    assert "FORGEJO_TOKEN" in proc.stderr
    assert fake_token not in proc.stdout + proc.stderr

    # With a token set the run proceeds to git; nothing is leaked either way.
    proc = _run_cli(
        [
            "--bundle",
            str(bundle_path),
            "--repo-dir",
            str(repo),
            "--repo",
            "acme/k8s-config",
            "--execute",
        ],
        env={"FORGEJO_TOKEN": fake_token, "HTTPS_PROXY": "http://127.0.0.1:9"},
    )
    assert fake_token not in proc.stdout + proc.stderr
    assert "sekrit" not in proc.stdout + proc.stderr


def test_dirty_tree_exits_1(tmp_path: Path, repo: Path) -> None:
    (repo / "scratch.txt").write_text("uncommitted\n", encoding="utf-8")
    bundle_path = _write_bundle(tmp_path, make_bundle())

    proc = _run_cli(
        [
            "--bundle",
            str(bundle_path),
            "--repo-dir",
            str(repo),
            "--repo",
            "acme/k8s-config",
            "--execute",
        ],
        env={"FORGEJO_TOKEN": "fake-token-1234"},
    )

    assert proc.returncode == 1, proc.stderr
    assert "uncommitted changes" in proc.stderr


# --------------------------------------------------------------------------- #
# Full execution
# --------------------------------------------------------------------------- #


def _remote_branches(work: Path) -> list[str]:
    return _git(work, "ls-remote", "--heads", "forgejo").split()


def test_execute_creates_branch_commits_pushes_and_opens_pr(
    repo: Path, monkeypatch, capsys
) -> None:
    fake = FakeForgejo()
    monkeypatch.setattr(prs, "request", fake)
    bundle = as_bundle()
    planning = plan(bundle, vmalert_url="http://vmalert:8880")

    url = execute(bundle, planning, git_config=_git_config(repo), forgejo=_forgejo())

    assert url == "https://forgejo.example.com/o/r/pulls/42"
    branch = "alert-tuner/containermemorynearlimit"

    # Branch exists locally, tracks the remote, and exists on the bare remote.
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == branch
    assert _git(repo, "rev-parse", "--abbrev-ref", "@{upstream}").strip() == f"forgejo/{branch}"
    assert f"refs/heads/{branch}" in _remote_branches(repo)[1::2]

    # The file was patched through the diff, not overwritten wholesale.
    assert (repo / RULES_PATH).read_text(encoding="utf-8") == PATCHED_RULE

    message = _git(repo, "log", "-1", "--format=%B")
    assert message.split("\n")[0] == f"fix(alerts): tune {ALERT} (noisy)"
    assert "Generated-by: o11y-alert-tuner-4b v0.1.0" in message

    # Exactly one PR was POSTed with the right fields, then labels were set.
    posts = [call for call in fake.calls if call[0] == "POST" and call[1].endswith("/pulls")]
    assert len(posts) == 1
    _, path, payload = posts[0]
    assert path == "/api/v1/repos/acme/k8s-config/pulls"
    assert payload["head"] == branch
    assert payload["base"] == "main"
    assert payload["title"] == f"fix(alerts): tune {ALERT} (noisy)"
    assert "## Evidence" in payload["body"]
    assert fake.calls[-1][:2] == (
        "POST",
        "/api/v1/repos/acme/k8s-config/issues/42/labels",
    )
    assert fake.calls[-1][2] == {"labels": ["alert-tuning", "needs-review"]}
    assert not any(call[0] == "DELETE" for call in fake.calls)

    # The token never shows up in what the caller prints.
    captured = capsys.readouterr()
    assert "fake-token-1234" not in captured.out + captured.err


def test_execute_updates_existing_pr(repo: Path, monkeypatch) -> None:
    branch = "alert-tuner/containermemorynearlimit"
    fake = FakeForgejo(existing_pr={"number": 7, "head": {"ref": branch}})
    monkeypatch.setattr(prs, "request", fake)
    bundle = as_bundle()

    url = execute(
        bundle,
        plan(bundle, vmalert_url="http://vmalert:8880"),
        git_config=_git_config(repo),
        forgejo=_forgejo(),
    )

    assert url.endswith("/pulls/7")
    methods = [(call[0], call[1]) for call in fake.calls]
    assert ("GET", "/api/v1/repos/acme/k8s-config/pulls?state=open&head=alert-tuner%2F"
            "containermemorynearlimit&limit=50") in methods
    patches = [call for call in fake.calls if call[0] == "PATCH"]
    assert len(patches) == 1
    assert patches[0][1] == "/api/v1/repos/acme/k8s-config/pulls/7"
    assert set(patches[0][2]) == {"title", "body"}
    assert not [call for call in fake.calls if call[0] == "POST" and
                call[1].endswith("/pulls")]


def test_execute_update_rerun_adds_commit(repo: Path, monkeypatch) -> None:
    fake = FakeForgejo()
    monkeypatch.setattr(prs, "request", fake)
    bundle = as_bundle()
    git_config = _git_config(repo)
    branch = "alert-tuner/containermemorynearlimit"

    first_url = execute(
        bundle,
        plan(bundle, update=True, vmalert_url="http://vmalert:8880"),
        git_config=git_config,
        forgejo=_forgejo(),
    )
    first = _git(repo, "rev-parse", "HEAD").strip()

    # A rerun gets a *new* bundle pointing at the already-patched rule.
    rerun_diff = (
        f"diff --git a/{RULES_PATH} b/{RULES_PATH}\n"
        f"--- a/{RULES_PATH}\n"
        f"+++ b/{RULES_PATH}\n"
        "@@ -3,5 +3,5 @@\n"
        "     rules:\n"
        f"       - alert: {ALERT}\n"
        "         expr: container_memory_working_set_bytes > 2e9\n"
        "-        for: 15m\n"
        "+        for: 20m\n"
        "         labels:\n"
    )
    rerun_bundle = as_bundle(
        before=dict(bundle.patch),
        patch={**bundle.patch, "for": "20m"},
        diff=rerun_diff,
        replay={**make_bundle()["replay"], "reduction_pct": 80.0},
    )
    url = execute(
        rerun_bundle,
        plan(rerun_bundle, update=True, vmalert_url="http://vmalert:8880"),
        git_config=git_config,
        forgejo=_forgejo(),
        update=True,
    )

    assert url and first_url
    assert _git(repo, "rev-parse", "HEAD").strip() != first
    assert _git(repo, "rev-list", "--count", f"main..{branch}").strip() == "2"
    assert _git(repo, "log", "-1", "--format=%s").strip().endswith("[update]")
    assert "for: 20m" in (repo / RULES_PATH).read_text(encoding="utf-8")


def test_existing_remote_branch_without_update_exits_4(repo: Path, monkeypatch) -> None:
    fake = FakeForgejo()
    monkeypatch.setattr(prs, "request", fake)
    branch = "alert-tuner/containermemorynearlimit"
    # Simulate a previous run: branch already on the remote.
    _git(repo, "checkout", "--quiet", "-b", branch)
    _git(repo, "commit", "--allow-empty", "--quiet", "-m", "earlier attempt")
    _git(repo, "push", "--quiet", "forgejo", branch)
    _git(repo, "checkout", "--quiet", "main")
    _git(repo, "branch", "--quiet", "-D", branch)
    head_before = _git(repo, "rev-parse", "HEAD").strip()

    bundle_path = _write_bundle(repo.parent, make_bundle())
    proc = _run_cli(
        [
            "--bundle",
            str(bundle_path),
            "--repo-dir",
            str(repo),
            "--repo",
            "acme/k8s-config",
            "--execute",
        ],
        env={"FORGEJO_TOKEN": "fake-token-1234"},
    )

    assert proc.returncode == 4, proc.stderr
    assert "already exists" in proc.stderr
    assert fake.calls == []
    assert _git(repo, "rev-parse", "HEAD").strip() == head_before


def test_failed_apply_restores_tree(repo: Path, monkeypatch) -> None:
    fake = FakeForgejo()
    monkeypatch.setattr(prs, "request", fake)
    broken = make_bundle(
        diff="diff --git a/nope b/nope\n--- a/nope\n+++ b/nope\n@@ -1 +1 @@\n-a\n+b\n"
    )
    bundle = bundle_from_dict(broken)
    before = (repo / RULES_PATH).read_text(encoding="utf-8")

    with pytest.raises(prs.GitError):
        execute(
            bundle,
            plan(bundle, vmalert_url="http://vmalert:8880"),
            git_config=_git_config(repo),
            forgejo=_forgejo(),
        )

    assert (repo / RULES_PATH).read_text(encoding="utf-8") == before
    assert _git(repo, "status", "--porcelain", "--untracked-files=all") == ""
    assert fake.calls == []


def test_label_failure_is_a_warning_not_an_error(repo: Path, monkeypatch) -> None:
    fake = FakeForgejo()
    fake.label_error = prs.ForgejoError("POST ... -> HTTP 422: unknown label")
    monkeypatch.setattr(prs, "request", fake)
    warnings: list[str] = []
    bundle = as_bundle()

    url = execute(
        bundle,
        plan(bundle, vmalert_url="http://vmalert:8880"),
        git_config=_git_config(repo),
        forgejo=_forgejo(),
        log=warnings.append,
    )

    assert url.endswith("/pulls/42")
    assert warnings and "could not set labels" in warnings[0]


# --------------------------------------------------------------------------- #
# Forgejo client
# --------------------------------------------------------------------------- #


def test_config_repr_hides_token() -> None:
    assert "fake-token-1234" not in repr(_forgejo())


def test_request_without_token_raises_naming_the_variable(monkeypatch) -> None:
    monkeypatch.delenv(prs.TOKEN_ENV, raising=False)
    config = ForgejoConfig(url="https://forgejo.example.com", repo="acme/k8s-config", token="")

    with pytest.raises(prs.ForgejoError) as excinfo:
        prs.request("GET", "/api/v1/version", config=config)

    assert "FORGEJO_TOKEN" in str(excinfo.value)


def test_cross_origin_redirect_is_refused() -> None:
    """A redirect must never carry the Authorization header to another host."""
    import urllib.parse
    import urllib.request

    handler = prs._SameOriginRedirect()
    req = urllib.request.Request(
        "https://forgejo.example.com/api/v1/version",
        headers={"Authorization": "token fake-token-1234"},
    )

    with pytest.raises(prs.ForgejoError) as excinfo:
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/steal")
    assert "cross-origin redirect" in str(excinfo.value)
    assert "fake-token-1234" not in str(excinfo.value)

    # Same-origin redirects (e.g. a trailing-slash normalisation) are still followed.
    same = handler.redirect_request(
        req, None, 302, "Found", {}, "https://forgejo.example.com/api/v1/version/"
    )
    assert urllib.parse.urlsplit(same.full_url).netloc == "forgejo.example.com"


def test_body_reads_span_from_replay_window_and_labels_window_days() -> None:
    raw = make_bundle()
    raw["replay"].pop("data_span_hours")
    raw["replay"]["window"] = {"data_span_hours": 44.1}
    raw["stats_30d"]["window_days"] = 1.83
    body = pr_body(bundle_from_dict(raw), vmalert_url="http://vmalert")
    assert "44.1" in body
    assert "1.83-day window" in body


# --------------------------------------------------------------------------- #
# Diagnosis vetting
# --------------------------------------------------------------------------- #


def test_vet_keeps_sentence_with_supported_numbers() -> None:
    stats = {"fires": 812, "mean_fire_duration_minutes": 116.0, "window_days": 30}
    diagnosis = "The alert fired 812 times over a 30-day window."

    kept, dropped = vet_diagnosis(diagnosis, stats)

    assert kept == diagnosis
    assert dropped == []


def test_vet_drops_unsupported_number() -> None:
    stats = {"fires": 812, "mean_fire_duration_minutes": 116.0, "window_days": 30}

    kept, dropped = vet_diagnosis("Each episode lasts about ~5 minutes.", stats)

    assert kept == ""
    assert dropped == ["Each episode lasts about ~5 minutes."]


def test_vet_drops_short_claim_when_mean_is_long() -> None:
    stats = {"mean_fire_duration_minutes": 116.0, "flaps": 2}
    diagnosis = "The rule produces short mean durations."

    kept, dropped = vet_diagnosis(diagnosis, stats)

    assert kept == ""
    assert dropped == [diagnosis]


def test_vet_keeps_short_claim_when_mean_is_short() -> None:
    stats = {"mean_fire_duration_minutes": 3.0, "flaps": 2}
    diagnosis = "The rule produces short mean durations."

    kept, dropped = vet_diagnosis(diagnosis, stats)

    assert kept == diagnosis
    assert dropped == []


def test_vet_drops_flapping_claim_when_no_flaps() -> None:
    stats = {"mean_fire_duration_minutes": 8.0, "flaps": 0}
    diagnosis = "It keeps flapping between states."

    kept, dropped = vet_diagnosis(diagnosis, stats)

    assert kept == ""
    assert dropped == [diagnosis]


def test_vet_keeps_numbers_inside_inline_code() -> None:
    stats = {"mean_fire_duration_minutes": 8.0}
    diagnosis = "The patched selector value is `12345`."

    kept, dropped = vet_diagnosis(diagnosis, stats)

    assert kept == diagnosis
    assert dropped == []


def test_vet_accepts_numbers_from_the_rule_and_patch() -> None:
    stats = {"mean_fire_duration_minutes": 8.0}
    original = {"expr": "up > 1e9", "for": "10m", "patch": "up > 2e9 for 15m"}

    kept, dropped = vet_diagnosis("Raise the threshold from 10m to 15m.", stats, original)

    assert kept == "Raise the threshold from 10m to 15m."
    assert dropped == []


def test_vet_all_dropped_renders_the_fallback_text() -> None:
    raw = make_bundle(diagnosis="It fires for ~5 minutes. It has short mean durations.")
    raw["stats_30d"]["mean_fire_duration_minutes"] = 116.0
    bundle = bundle_from_dict(raw)

    body = pr_body(bundle, vmalert_url="http://vmalert:8880")

    assert "Model explanation" not in body
    assert "~5 minutes" not in body
    assert "_2 sentence(s) of the model's explanation were removed" in body
    assert "The proposed change is justified by the measured statistics" in body


def test_vet_partial_drop_renders_notice_and_kept_text() -> None:
    raw = make_bundle(
        diagnosis=(
            "Raw working-set bytes page on every GC spike. "
            "Each episode lasts about ~5 minutes."
        )
    )
    bundle = bundle_from_dict(raw)

    body = pr_body(bundle, vmalert_url="http://vmalert:8880")

    assert "Model explanation (checked against the measured statistics):" in body
    assert "Raw working-set bytes page on every GC spike." in body
    assert "~5 minutes" not in body
    assert "_1 sentence(s) of the model's explanation were removed" in body


def test_commit_message_falls_back_when_every_sentence_is_dropped() -> None:
    raw = make_bundle(diagnosis="It fires for ~5 minutes.")

    message = commit_message(bundle_from_dict(raw))

    assert message.split("\n")[2] == (
        f"Tune {ALERT} (noisy) based on measured firing statistics."
    )


def test_vetting_leaves_the_raw_bundle_diagnosis_untouched() -> None:
    raw = make_bundle(diagnosis="Each episode lasts about ~5 minutes.")
    bundle = bundle_from_dict(raw)

    pr_body(bundle, vmalert_url="http://vmalert:8880")
    commit_message(bundle)

    assert bundle.diagnosis == "Each episode lasts about ~5 minutes."
    assert raw["diagnosis"] == "Each episode lasts about ~5 minutes."


def test_vet_diagnosis_is_deterministic() -> None:
    stats = {"fires": 812, "mean_fire_duration_minutes": 116.0, "flaps": 0}
    diagnosis = (
        "The alert fired 812 times. Each episode lasts about ~5 minutes. "
        "It keeps flapping."
    )

    first = vet_diagnosis(diagnosis, stats)
    second = vet_diagnosis(diagnosis, stats)

    assert first == second
    assert first[0] == "The alert fired 812 times."
    assert len(first[1]) == 2


def test_vet_diagnosis_accepts_fractions_as_percentages_and_derived_ratios() -> None:
    stats = {
        "window_days": 30, "fires": 400, "flaps": 20, "paged_incidents": 10,
        "true_positive_incidents": 4, "false_positive_rate": 0.6,
        "mean_fire_duration_minutes": 90.0, "silences": 0,
    }
    text = (
        "A 60% false-positive rate and 5% of fires being flaps over 720 hours "
        "with a 1.5 hour mean."
    )
    kept, dropped = prs.vet_diagnosis(text, stats, {"expr": "up == 0", "for": "5m"})
    assert dropped == [] and kept == text
