"""Tests for ``scripts/verify_data.py`` on tiny synthetic fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from alert_tuner.io import build_user_message

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_data.py"
VALID_EXPR = 'sum(rate(http_requests_total{job="checkout"}[5m])) > 5'
HEALTHY_EXPR = 'sum(rate(node_cpu_seconds_total{mode="idle"}[5m])) > 95'


def _scenario(
    scenario_id: str,
    classification: str,
    action: str,
    *,
    alert: str = "HighHTTP5xxRate",
    expr: str = VALID_EXPR,
) -> dict:
    """One input record in the shape written by ``scripts/generate_inputs.py``."""
    return {
        "id": scenario_id,
        "input": {
            "alert_rule": {
                "alert": alert,
                "expr": expr,
                "for": "5m",
                "labels": {"severity": "critical", "team": "edge-platform"},
                "annotations": {"summary": "synthetic", "description": "synthetic"},
            },
            "stats_30d": {
                "window_days": 30,
                "fires": 10,
                "resolved": 9,
                "flaps": 1,
                "paged_incidents": 4,
                "true_positive_incidents": 2,
                "false_positive_rate": 0.5,
                "mean_fire_duration_minutes": 6.0,
                "silences": 0,
                "distinct_series": 3,
                "last_fired": "2026-11-20T00:00:00Z",
            },
            "ack_notes": ["Synthetic call note."],
        },
        "metadata": {
            "scenario_id": scenario_id,
            "category": "http_5xx",
            "expected_classification": classification,
            "expected_action": action,
            "difficulty": "easy",
            "source": "synthetic",
        },
    }


def _payload(classification: str, action: str, patch: dict | None) -> dict:
    return {
        "classification": classification,
        "action": action,
        "diagnosis": "Synthetic diagnosis for the verify_data test.",
        "patch": patch,
    }


def _row(scenario: dict, payload: dict | str, *, prompt: str | None = None) -> dict:
    """A chat row whose user message renders ``scenario['input']``."""
    user_content = prompt if prompt is not None else build_user_message(scenario["input"])
    assistant_content = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    return {
        "messages": [
            {"role": "system", "content": "You are o11y-alert-tuner."},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def _tuned(classification: str = "flapping", action: str = "tune_rule") -> dict:
    return _payload(
        classification, action, {"expr": VALID_EXPR, "for": "10m", "severity": "warning"}
    )


def _healthy() -> dict:
    return _payload("healthy", "noop", None)


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def _run(tmp_path: Path, rows: list[dict], inputs: list[dict]) -> subprocess.CompletedProcess[str]:
    train_path = _write_jsonl(tmp_path / "train.jsonl", rows)
    inputs_path = _write_jsonl(tmp_path / "inputs.jsonl", inputs)
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--train",
            str(train_path),
            "--inputs",
            str(inputs_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_clean_file_exits_zero(tmp_path: Path) -> None:
    healthy = _scenario("healthy-cpu", "healthy", "noop", expr=HEALTHY_EXPR)
    flapping = _scenario("flapping-http", "flapping", "tune_rule")

    result = _run(
        tmp_path,
        [_row(healthy, _healthy()), _row(flapping, _tuned())],
        [healthy, flapping],
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "result: OK" in result.stdout
    assert "grade: 0 failing of 2 rows" in result.stdout
    assert "duplicates: 0 duplicate rows" in result.stdout
    assert "unmatched: 0 rows match no input" in result.stdout
    assert "none=" in result.stdout


def test_healthy_row_with_null_patch_is_accepted(tmp_path: Path) -> None:
    healthy = _scenario("healthy-cpu", "healthy", "noop", expr=HEALTHY_EXPR)

    result = _run(tmp_path, [_row(healthy, _healthy())], [healthy])

    assert result.returncode == 0, result.stdout + result.stderr
    assert "balance (assistant classification): flapping=0, noisy=0, dead=0, healthy=1" in (
        result.stdout
    )


def test_wrong_classification_fails_labels(tmp_path: Path) -> None:
    flapping = _scenario("flapping-http", "flapping", "tune_rule")

    result = _run(tmp_path, [_row(flapping, _tuned("noisy"))], [flapping])

    assert result.returncode == 1
    assert "[FAIL] labels" in result.stdout
    assert "classification 'noisy' != expected 'flapping'" in result.stdout
    assert "id=flapping-http" in result.stdout
    assert "[ok  ] grade" in result.stdout


def test_wrong_action_fails_labels(tmp_path: Path) -> None:
    noisy = _scenario("noisy-http", "noisy", "tune_rule")

    result = _run(tmp_path, [_row(noisy, _tuned("noisy", "downgrade_severity"))], [noisy])

    assert result.returncode == 1
    assert "[FAIL] labels" in result.stdout
    assert "action 'downgrade_severity' != expected 'tune_rule'" in result.stdout


def test_invalid_reply_fails_grade(tmp_path: Path) -> None:
    noisy = _scenario("noisy-http", "noisy", "tune_rule")

    result = _run(tmp_path, [_row(noisy, "this is not json")], [noisy])

    assert result.returncode == 1
    assert "[FAIL] grade" in result.stdout
    assert "invalid_json" in result.stdout
    assert "grade: 1 failing of 1 rows" in result.stdout


def test_broken_promql_fails_grade(tmp_path: Path) -> None:
    flapping = _scenario("flapping-http", "flapping", "tune_rule")
    broken = _payload(
        "flapping",
        "tune_rule",
        {"expr": "rate(http_requests_total[5m]", "for": "10m", "severity": "warning"},
    )

    result = _run(tmp_path, [_row(flapping, broken)], [flapping])

    assert result.returncode == 1
    assert "[FAIL] grade" in result.stdout
    assert "invalid_rule" in result.stdout


def test_malformed_row_counts_under_grade(tmp_path: Path) -> None:
    flapping = _scenario("flapping-http", "flapping", "tune_rule")
    missing_messages: dict = {"messages": []}

    result = _run(tmp_path, [missing_messages, _row(flapping, _tuned())], [flapping])

    assert result.returncode == 1
    assert "[FAIL] grade" in result.stdout
    assert "expected exactly one user message" in result.stdout
    assert "labels: 0 mismatches" in result.stdout


def test_duplicate_row_fails(tmp_path: Path) -> None:
    flapping = _scenario("flapping-http", "flapping", "tune_rule")
    row = _row(flapping, _tuned())

    result = _run(tmp_path, [row, row], [flapping])

    assert result.returncode == 1
    assert "[FAIL] duplicates" in result.stdout
    assert "duplicates: 1 duplicate rows" in result.stdout
    assert "prompt seen 2 times" in result.stdout


def test_unmatched_row_fails(tmp_path: Path) -> None:
    flapping = _scenario("flapping-http", "flapping", "tune_rule")
    stranger = _scenario("flapping-elsewhere", "flapping", "tune_rule")
    stranger["input"]["stats_30d"]["fires"] = 99

    result = _run(tmp_path, [_row(stranger, _tuned())], [flapping])

    assert result.returncode == 1
    assert "[FAIL] unmatched" in result.stdout
    assert "unmatched: 1 rows match no input" in result.stdout
    assert "[ok  ] grade" in result.stdout


def test_missing_input_is_informational_only(tmp_path: Path) -> None:
    covered = _scenario("flapping-http", "flapping", "tune_rule")
    missing = _scenario("noisy-http", "noisy", "tune_rule", expr=HEALTHY_EXPR)

    result = _run(tmp_path, [_row(covered, _tuned())], [covered, missing])

    assert result.returncode == 0, result.stdout + result.stderr
    assert "coverage: 1 inputs have no row" in result.stdout
    assert "    - noisy-http" in result.stdout
    assert "result: OK" in result.stdout


def test_balance_reports_assistant_classifications(tmp_path: Path) -> None:
    healthy = _scenario("healthy-cpu", "healthy", "noop", expr=HEALTHY_EXPR)
    flapping = _scenario("flapping-http", "flapping", "tune_rule")

    result = _run(
        tmp_path, [_row(healthy, _healthy()), _row(flapping, _tuned())], [healthy, flapping]
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "balance (assistant classification): flapping=1, noisy=0, dead=0, healthy=1" in (
        result.stdout
    )


def test_unreadable_train_path_exits_two(tmp_path: Path) -> None:
    inputs_path = _write_jsonl(tmp_path / "inputs.jsonl", [])
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--train",
            str(tmp_path / "missing.jsonl"),
            "--inputs",
            str(inputs_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "error: cannot read --train file" in result.stderr
    assert result.stdout == ""


def test_invalid_jsonl_input_exits_two(tmp_path: Path) -> None:
    inputs_path = tmp_path / "inputs.jsonl"
    inputs_path.write_text("{not json}\n", encoding="utf-8")
    train_path = _write_jsonl(tmp_path / "train.jsonl", [])
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--train",
            str(train_path),
            "--inputs",
            str(inputs_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "error: cannot read --inputs file" in result.stderr


def test_limit_examples(tmp_path: Path) -> None:
    inputs = [_scenario(f"flapping-{i}", "flapping", "tune_rule") for i in range(3)]
    rows = [_row(scenario, _tuned("noisy")) for scenario in inputs]
    train_path = _write_jsonl(tmp_path / "train.jsonl", rows)
    inputs_path = _write_jsonl(tmp_path / "inputs.jsonl", inputs)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--train",
            str(train_path),
            "--inputs",
            str(inputs_path),
            "--examples",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "labels: 3 mismatches" in result.stdout
    assert result.stdout.count("classification 'noisy' != expected 'flapping'") == 1
