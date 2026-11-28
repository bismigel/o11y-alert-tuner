"""Tests for ``eval/compare_report.py``: the one-page HTML comparison report.

Everything is offline: tiny results/inputs fixtures are written to ``tmp_path``.
Sentinels (case ids, alert names, raw responses, hostnames, paths) must never
reach the published page.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pytest

from eval import compare_report

DATE = "2026-11-27"

# Sentinels that must never appear in the published output.
CASE_ID = "SENTINEL-CASE-ID-flapping-0001"
ALERT_NAME = "SentinelAlertNameNeverPublish"
RAW_RESPONSE = '{"classification": "noisy", "diagnosis": "SENTINEL-RAW-RESPONSE"}'
BASE_URL = "http://sentinel-host.example:11434/v1"
FILE_PATH = "/home/sentinel/path/should-not-leak.jsonl"
CASE_ERROR = "SENTINEL-ERROR-TEXT connection refused"
RUN_ERROR = "SENTINEL-RUN-ERROR host sentinel-host.example refused"


def _case(case_id: str, expected: str, predicted: str | None) -> dict[str, Any]:
    return {
        "id": case_id,
        "category": "sentinel-category",
        "expected": {"classification": expected},
        "predicted": None
        if predicted is None
        else {
            "classification": predicted,
            "patch": {"expr": ALERT_NAME},
        },
        "grade": None,
        "error": CASE_ERROR,
        "latency_ms": 12.0,
        "raw_response": RAW_RESPONSE,
    }


def _result(
    name: str,
    cases: list[dict[str, Any]],
    metrics: dict[str, Any],
    run_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run = {
        "name": name,
        "model": "sentinel/model",
        "base_url": BASE_URL,
        "input": FILE_PATH,
        "error": RUN_ERROR,
        "timestamp": "2026-11-27T10:00:00Z",
        "temperatures": [0.0],
    }
    if run_extra:
        run.update(run_extra)
    return {"run": run, "metrics": metrics, "cases": cases}


def _write(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "results"
    directory.mkdir()
    full_metrics = {
        "total": 4,
        "classification_accuracy_pct": 75.0,
        "healthy_safety_pct": 50.0,
        "promtool_pass_pct": 100.0,
        "patch_ok_pct": 80.0,
        "avg_latency_ms": 120.5,
        "p95_latency_ms": 250.0,
        "pass_all_pct": 25.0,
        "pass_any_pct": 75.0,
        "prompt_tokens_total": 1234,
        "completion_tokens_total": 567,
        "cost_usd": 0.42,
    }
    sparse_metrics = {
        "total": 4,
        "classification_accuracy_pct": 100.0,
        "healthy_safety_pct": None,
        "promtool_pass_pct": 0.0,
        "avg_latency_ms": 300.0,
        # patch_ok_pct, p95, pass_*, tokens and cost are absent on purpose
    }
    full_cases = [
        _case(CASE_ID, "healthy", "healthy"),
        _case(f"{CASE_ID}-b", "noisy", "flapping"),
        _case(f"{CASE_ID}-c", "dead", "dead"),
        _case(f"{CASE_ID}-d", "flapping", None),
    ]
    sparse_cases = [
        _case(CASE_ID, "healthy", "healthy"),
        _case(f"{CASE_ID}-b", "noisy", "noisy"),
        _case(f"{CASE_ID}-c", "dead", "dead"),
        _case(f"{CASE_ID}-d", "flapping", "flapping"),
    ]
    _write(directory / "full.json", _result("full", full_cases, full_metrics))
    _write(directory / "sparse.json", _result("sparse", sparse_cases, sparse_metrics))
    return directory


@pytest.fixture
def inputs_path(tmp_path: Path) -> Path:
    records = [
        {"id": CASE_ID, "metadata": {"regime": "healthy_long"}},
        {"id": f"{CASE_ID}-b", "metadata": {"regime": "noisy_clear"}},
        {"id": f"{CASE_ID}-c", "metadata": {"regime": "noisy_clear"}},
        # CASE_ID-d is missing on purpose -> "(unknown)"
    ]
    path = tmp_path / "inputs.jsonl"
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    return path


def _run(tmp_path: Path, results_dir: Path, *args: str) -> int:
    return compare_report.main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(tmp_path / "report.html"),
            "--date",
            DATE,
            *args,
        ]
    )


def _html(tmp_path: Path) -> str:
    return (tmp_path / "report.html").read_text(encoding="utf-8")


def _row_cells(page: str, label: str) -> list[str] | None:
    """Plain-text cells of the headline row whose label is ``label``."""
    start = page.index('<table class="headline">')
    end = page.index("</table>", start)
    for chunk in page[start:end].split("<tr>")[1:]:
        cells = []
        for raw in chunk.split("<td")[1:]:
            text = raw.split(">", 1)[1].split("</td>", 1)[0]
            cells.append(html.unescape(text.split("<div", 1)[0]).strip())
        if cells and cells[0] == label:
            return cells
    return None


def _group_rows(page: str) -> dict[str, list[str]]:
    """Parse the group table into plain text cells (crude but dependency-free)."""
    start = page.index('<table class="groups">')
    end = page.index("</table>", start)
    table = page[start:end]
    rows: dict[str, list[str]] = {}
    for chunk in table.split("<tr>")[1:]:
        cells = []
        for raw in chunk.split("<td")[1:]:
            text = raw.split(">", 1)[1].split("</td>", 1)[0]
            # Strip the inline bar markup and unescape what we need.
            text = text.split("<div", 1)[0]
            cells.append(html.unescape(text).strip())
        if cells:
            rows[cells[0]] = cells
    return rows


# ---------------------------------------------------------------------------
# Headline table
# ---------------------------------------------------------------------------


def test_headline_renders_missing_values_and_best_cells(
    tmp_path: Path, results_dir: Path
) -> None:
    assert (
        _run(tmp_path, results_dir, "--results", "full=Full run", "--results", "sparse=Sparse")
        == 0
    )
    page = _html(tmp_path)

    assert "<!DOCTYPE html>" in page
    assert 'charset="utf-8"' in page
    assert 'name="viewport"' in page
    assert "<script" not in page.lower()
    assert "http://" not in page  # no external assets
    assert "Full run" in page and "Sparse" in page
    assert f"Generated {DATE} (UTC)" in page
    assert "4 evaluation cases" in page

    # Rows keep the order given on the command line.
    assert page.index("Full run") < page.index("Sparse")

    # A column exists because one run has it; the other run's cell is "-".
    assert "Patch OK %" in page
    assert '<td>80.0<div class="bar-track">' in page
    assert "100.0" in page  # promtool of full run
    assert "75.0" in page  # class accuracy of full run

    # Best value per column is bold: class accuracy 100.0 (sparse) beats 75.0.
    assert 'class="best">100.0' in page
    assert 'class="best">75.0' not in page
    # Latency is lower-is-better: 120.5 (full) is the best cell.
    assert 'class="best">120.5' in page
    assert 'class="best">300.0' not in page


def test_missing_and_none_values_render_as_dash(tmp_path: Path, results_dir: Path) -> None:
    payload = json.loads((results_dir / "sparse.json").read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    metrics["patch_ok_pct"] = None  # present but None
    del metrics["promtool_pass_pct"]  # simply absent on this run
    (results_dir / "sparse.json").write_text(json.dumps(payload), encoding="utf-8")

    assert _run(tmp_path, results_dir, "--results", "full=Full", "--results", "sparse=Sparse") == 0
    row = _row_cells(_html(tmp_path), "Sparse")
    assert row is not None
    # label, class acc, healthy safety (None), valid PromQL (absent), patch OK (None)
    assert row[1:5] == ["100.0", "-", "-", "-"]


def test_labels_are_escaped(tmp_path: Path, results_dir: Path) -> None:
    assert _run(tmp_path, results_dir, "--results", 'full=A<b>&"x"') == 0
    page = _html(tmp_path)
    assert "A&lt;b&gt;&amp;&quot;x&quot;" in page
    assert "A<b>&" not in page


def test_no_case_data_leaks(tmp_path: Path, results_dir: Path) -> None:
    assert (
        _run(
            tmp_path,
            results_dir,
            "--results",
            "full=Full",
            "--results",
            "sparse=Sparse",
            "--title",
            "Sentinel title",
            "--markdown",
            str(tmp_path / "report.md"),
        )
        == 0
    )
    page = _html(tmp_path)
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")

    for forbidden in (
        CASE_ID,
        ALERT_NAME,
        "SENTINEL-RAW-RESPONSE",
        "raw_response",
        BASE_URL,
        "sentinel-host",
        FILE_PATH,
        CASE_ERROR,
        RUN_ERROR,
        "sentinel-category",
        str(results_dir),
    ):
        assert forbidden not in page
        assert forbidden not in markdown


def test_unescaped_patch_and_error_text_never_rendered(
    tmp_path: Path, results_dir: Path
) -> None:
    """A renderer that dropped escaping/whitelisting would fail this test."""
    assert _run(tmp_path, results_dir, "--results", "full=Full") == 0
    page = _html(tmp_path)
    assert ALERT_NAME not in page
    assert "SENTINEL-ERROR-TEXT" not in page
    assert "SENTINEL-RUN-ERROR" not in page


def test_optional_columns_only_when_present(tmp_path: Path, results_dir: Path) -> None:
    assert _run(tmp_path, results_dir, "--results", "full=Full") == 0
    page = _html(tmp_path)
    assert "Pass^N % / Pass@N %" in page
    assert "Tokens in / out" in page
    assert "Cost USD" in page
    assert "1,234 / 567" in page
    assert "p95" not in page

    # Now one run without any Pass^N/Pass@N, token or cost keys.
    sparse_only = tmp_path / "sparse-only"
    sparse_only.mkdir()
    sparse = json.loads((results_dir / "sparse.json").read_text(encoding="utf-8"))
    _write(sparse_only / "sparse.json", sparse)
    assert (
        compare_report.main(
            [
                "--results-dir",
                str(sparse_only),
                "--results",
                "sparse=Sparse",
                "--out",
                str(tmp_path / "sparse.html"),
                "--date",
                DATE,
            ]
        )
        == 0
    )
    page = (tmp_path / "sparse.html").read_text(encoding="utf-8")
    assert "Pass^N" not in page
    assert "Tokens in / out" not in page
    assert "Cost USD" not in page


def test_deterministic_output(tmp_path: Path, results_dir: Path) -> None:
    args = ("--results", "full=Full", "--results", "sparse=Sparse")
    assert _run(tmp_path, results_dir, *args) == 0
    first = (tmp_path / "report.html").read_bytes()
    assert _run(tmp_path, results_dir, *args) == 0
    second = (tmp_path / "report.html").read_bytes()
    assert first == second


def test_markdown_matches_headline(tmp_path: Path, results_dir: Path) -> None:
    markdown_path = tmp_path / "report.md"
    assert (
        _run(
            tmp_path,
            results_dir,
            "--results",
            "full=Full run",
            "--results",
            "sparse=Sparse",
            "--markdown",
            str(markdown_path),
        )
        == 0
    )
    markdown = markdown_path.read_text(encoding="utf-8")
    page = _html(tmp_path)

    assert "| Model label |" in markdown
    assert "| Full run |" in markdown
    assert "**100.0**" in markdown  # best class accuracy is bold in markdown too
    assert "**120.5**" in markdown  # best latency is bold in markdown too
    for value in ("75.0", "100.0", "120.5", "300.0", "1,234 / 567"):
        assert value in markdown
        assert value in page
    assert "<table" not in markdown


def test_missing_results_file_exits_2(tmp_path: Path, results_dir: Path, capsys) -> None:
    assert _run(tmp_path, results_dir, "--results", "nope=Missing") == 2
    err = capsys.readouterr().err
    assert "results file not found" in err
    assert "nope.json" in err


# ---------------------------------------------------------------------------
# Group table
# ---------------------------------------------------------------------------


def test_group_table_counts_and_accuracy(
    tmp_path: Path, results_dir: Path, inputs_path: Path
) -> None:
    assert (
        _run(
            tmp_path,
            results_dir,
            "--results",
            "full=Full",
            "--results",
            "sparse=Sparse",
            "--inputs",
            str(inputs_path),
            "--group-by",
            "regime",
        )
        == 0
    )
    page = _html(tmp_path)

    assert "By group" in page
    assert "regime" in page
    # Group sizes come from the first run: healthy_long=1, noisy_clear=2, unknown=1
    assert "healthy_long" in page and "noisy_clear" in page
    assert "(unknown)" in page

    # full: healthy_long 1/1 = 100.0, noisy_clear 1/2 = 50.0, unknown 0/1 = 0.0
    # sparse: healthy_long 1/1, noisy_clear 2/2 = 100.0, unknown 1/1 = 100.0
    rows = _group_rows(page)
    assert rows["healthy_long"] == ["healthy_long", "1", "100.0", "100.0"]
    assert rows["noisy_clear"] == ["noisy_clear", "2", "50.0", "100.0"]
    assert rows["(unknown)"] == ["(unknown)", "1", "0.0", "100.0"]
    # First-appearance order of the groups.
    assert page.index("healthy_long") < page.index("noisy_clear") < page.index("(unknown)")


def test_group_table_unknown_when_inputs_missing_case(
    tmp_path: Path, results_dir: Path
) -> None:
    partial = tmp_path / "partial.jsonl"
    partial.write_text(
        json.dumps({"id": CASE_ID, "metadata": {"regime": "healthy_long"}}) + "\n",
        encoding="utf-8",
    )
    assert (
        _run(
            tmp_path,
            results_dir,
            "--results",
            "full=Full",
            "--inputs",
            str(partial),
            "--group-by",
            "regime",
        )
        == 0
    )
    rows = _group_rows(_html(tmp_path))
    assert rows["healthy_long"][1] == "1"
    assert rows["(unknown)"][1] == "3"


def test_group_by_without_inputs_is_an_error(
    tmp_path: Path, results_dir: Path, monkeypatch, capsys
) -> None:
    # Run from a directory without data/hard_eval.jsonl so no default can kick in.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        compare_report.main(
            [
                "--results-dir",
                str(results_dir),
                "--results",
                "full=Full",
                "--out",
                str(tmp_path / "out.html"),
                "--group-by",
                "regime",
            ]
        )
    assert excinfo.value.code == 2
    assert "--group-by requires --inputs" in capsys.readouterr().err


def test_group_markdown_table(tmp_path: Path, results_dir: Path, inputs_path: Path) -> None:
    markdown_path = tmp_path / "report.md"
    assert (
        _run(
            tmp_path,
            results_dir,
            "--results",
            "full=Full",
            "--results",
            "sparse=Sparse",
            "--inputs",
            str(inputs_path),
            "--group-by",
            "regime",
            "--markdown",
            str(markdown_path),
        )
        == 0
    )
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "by regime" in markdown
    assert "| healthy_long | 1 | 100.0 | 100.0 |" in markdown
    assert "| noisy_clear | 2 | 50.0 | 100.0 |" in markdown
    assert "| (unknown) | 1 | 0.0 | 100.0 |" in markdown
    # Cases missing from the inputs are "(unknown)" in the HTML too.
    assert "(unknown)" in _html(tmp_path)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def test_format_helpers() -> None:
    assert compare_report.format_number(None) == "-"
    assert compare_report.format_number(3.14159) == "3.1"
    assert compare_report.format_number(3.14159, digits=2) == "3.14"
    assert compare_report.format_int(None) == "-"
    assert compare_report.format_int(1234) == "1,234"
    assert compare_report.format_pct(99.95) == "100.0"


def test_date_flag_is_validated(tmp_path: Path, results_dir: Path, capsys) -> None:
    assert (
        compare_report.main(
            [
                "--results-dir",
                str(results_dir),
                "--results",
                "full=Full",
                "--out",
                str(tmp_path / "x.html"),
                "--date",
                "27-11-2026",
            ]
        )
        == 2
    )
    assert "YYYY-MM-DD" in capsys.readouterr().err
