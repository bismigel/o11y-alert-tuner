"""Tests for the multi-sample (Pass^N / Pass@N / consensus) mode of ``eval/run_eval.py``.

Everything is offline: a fake OpenAI-compatible client returns scripted replies
so the numbers are exact. All alert names and diagnoses are fictional.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import eval.run_eval as run_eval
from eval.run_eval import (
    build_parser,
    compute_metrics,
    evaluate_case,
    main,
    render_consistency,
)

# --------------------------------------------------------------------------- #
# fixtures (all fictional)
# --------------------------------------------------------------------------- #
CPU_EXPR = (
    "sum by (namespace, pod) (rate(container_cpu_usage_seconds_total"
    '{namespace="checkout", container!=""}[1m])) > 0.9'
)


def make_response(classification: str) -> str:
    payload = {
        "classification": classification,
        "action": "noop" if classification == "healthy" else "tune_rule",
        "diagnosis": "Fictional diagnosis for the consistency test.",
        "patch": None
        if classification == "healthy"
        else {"expr": CPU_EXPR, "for": "10m", "severity": "warning"},
    }
    return json.dumps(payload)


def reply(classification: str, *, prompt: int = 100, completion: int = 20) -> tuple[str, Any]:
    """A ``(text, (prompt_tokens, completion_tokens))`` reply for the fake client."""
    return make_response(classification), (prompt, completion)


def noisy() -> tuple[str, Any]:
    """A fresh valid ``noisy`` reply with usage, for repeatable clients."""
    return reply("noisy")


def make_record(
    expected: str = "noisy",
    *,
    case_id: str = "case-1",
    valid_input: bool = True,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": case_id,
        "metadata": {"category": "cpu", "expected_classification": expected},
    }
    if valid_input:
        record["input"] = {
            "alert_rule": {
                "alert": "FictionalCPUAlert",
                "expr": CPU_EXPR,
                "for": "0m",
                "labels": {"severity": "warning"},
            },
            "stats_30d": {"window_days": 30, "fires": 400, "flaps": 40},
            "ack_notes": ["Fictional ack note."],
        }
    return record


class FakeCompletions:
    """Serves scripted replies in order; a callable factory answers every call."""

    def __init__(self, replies: Any) -> None:
        self.replies = replies
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        reply_value = self.replies() if callable(self.replies) else self.replies.pop(0)
        if isinstance(reply_value, Exception):
            raise reply_value
        text, usage = reply_value
        usage_obj = (
            None
            if usage is None
            else SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=usage_obj,
        )


class FakeClient:
    def __init__(self, replies: Any) -> None:
        self.chat = SimpleNamespace(
            completions=FakeCompletions(replies if callable(replies) else list(replies))
        )

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.chat.completions.calls


def run_case(
    replies: Any,
    *,
    expected: str = "noisy",
    samples: int = 1,
    temperature: float = 0.0,
    sample_temperature: float = 0.7,
    valid_input: bool = True,
) -> tuple[dict[str, Any], list[tuple[int, int] | None], FakeClient]:
    client = FakeClient(replies)
    case, usage = evaluate_case(
        make_record(expected, valid_input=valid_input),
        client=client,
        model="fake-model",
        system_prompt="fictional system prompt",
        temperature=temperature,
        max_tokens=900,
        samples=samples,
        sample_temperature=sample_temperature,
    )
    return case, usage, client


def write_records(tmp_path: Path, count: int) -> Path:
    records = tmp_path / "inputs.jsonl"
    records.write_text(
        "\n".join(json.dumps(make_record(case_id=f"c{i}")) for i in range(count)) + "\n",
        encoding="utf-8",
    )
    return records


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch):
    """Replace ``eval.run_eval.OpenAI``; call the fixture to script the replies."""

    def install(replies: Any) -> None:
        class Client:
            def __init__(self, **_kwargs: Any) -> None:
                self.chat = SimpleNamespace(
                    completions=FakeCompletions(
                        list(replies) if isinstance(replies, list) else replies
                    )
                )

        monkeypatch.setattr(run_eval, "OpenAI", Client)
        monkeypatch.setattr(run_eval, "_OPENAI_AVAILABLE", True)

    return install


# --------------------------------------------------------------------------- #
# CLI surface
# --------------------------------------------------------------------------- #
def test_samples_defaults_and_temperatures():
    args = build_parser().parse_args([])
    assert args.samples == 1
    assert args.temperature == 0.0
    assert args.sample_temperature == 0.7
    assert args.price_in_per_m is None and args.price_out_per_m is None


@pytest.mark.parametrize("value", ["0", "-2"])
def test_samples_below_one_is_an_argparse_error(value: str):
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--samples", value])
    assert excinfo.value.code == 2


def test_samples_zero_exits_2_from_main(tmp_path: Path):
    # argparse rejects it before any input file or endpoint is touched
    records = write_records(tmp_path, 1)
    with pytest.raises(SystemExit) as excinfo:
        main(["--input", str(records), "--results-dir", str(tmp_path), "--samples", "0"])
    assert excinfo.value.code == 2


# --------------------------------------------------------------------------- #
# N == 1 keeps today's shape
# --------------------------------------------------------------------------- #
def test_single_sample_case_shape_unchanged_apart_from_tokens():
    case, usage, client = run_case([noisy()])
    assert list(case) == [
        "id",
        "category",
        "expected",
        "predicted",
        "grade",
        "error",
        "latency_ms",
        "raw_response",
        "patch_quality",
    ]
    assert case["predicted"]["classification"] == "noisy"
    assert len(client.calls) == 1
    assert client.calls[0]["temperature"] == 0.0
    assert usage == [(100, 20)]

    metrics = compute_metrics([case], usage=usage)
    # the pre-existing keys are untouched ...
    assert metrics["classification_correct"] == 1
    assert metrics["classification_accuracy_pct"] == 100.0
    # ... and only the token metrics are new
    assert metrics["prompt_tokens_total"] == 100
    assert metrics["completion_tokens_total"] == 20
    assert metrics["usage_missing_count"] == 0
    assert metrics["avg_completion_tokens"] == 20.0
    for absent in ("pass_all_pct", "pass_any_pct", "consensus_pct", "samples_per_case"):
        assert absent not in metrics
    assert "cost_usd" not in metrics


def test_single_sample_without_usage_is_counted_not_crashing():
    case, usage, _ = run_case([(make_response("noisy"), None)])
    metrics = compute_metrics([case], usage=usage)
    assert metrics["prompt_tokens_total"] == 0
    assert metrics["completion_tokens_total"] == 0
    assert metrics["usage_missing_count"] == 1
    assert metrics["avg_completion_tokens"] == 0.0


# --------------------------------------------------------------------------- #
# N > 1: per-case samples
# --------------------------------------------------------------------------- #
def test_three_samples_use_the_documented_temperatures_and_fields():
    replies = [
        reply("noisy", prompt=100, completion=10),
        reply("noisy", prompt=110, completion=11),
        reply("healthy", prompt=120, completion=12),
    ]
    case, usage, client = run_case(replies, samples=3)
    assert [call["temperature"] for call in client.calls] == [0.0, 0.7, 0.7]
    assert usage == [(100, 10), (110, 11), (120, 12)]
    # the case fields describe sample 0 only
    assert json.loads(case["raw_response"])["classification"] == "noisy"
    assert case["error"] is None
    assert len(case["samples"]) == 3
    assert list(case["samples"][0]) == [
        "predicted_classification",
        "correct",
        "error",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "healthy_safe",
    ]
    assert [entry["predicted_classification"] for entry in case["samples"]] == [
        "noisy",
        "noisy",
        "healthy",
    ]
    assert [entry["correct"] for entry in case["samples"]] == [True, True, False]
    # per-sample tokens are None in the JSON; the totals live in the metrics
    assert [entry["prompt_tokens"] for entry in case["samples"]] == [None, None, None]
    assert [entry["completion_tokens"] for entry in case["samples"]] == [None, None, None]
    # raw text is kept for sample 0 only; the other samples carry no text
    text_keys = {"raw_response", "text", "content", "response", "raw"}
    assert not any(text_keys & set(entry) for entry in case["samples"])
    assert "Fictional diagnosis" not in json.dumps(case["samples"])


def test_custom_temperatures_are_applied():
    _, _, client = run_case(
        [noisy(), noisy()], samples=2, temperature=0.2, sample_temperature=1.1
    )
    assert [call["temperature"] for call in client.calls] == [0.2, 1.1]


# --------------------------------------------------------------------------- #
# N > 1: exact metrics over four scripted cases
# --------------------------------------------------------------------------- #
def test_pass_all_pass_any_consensus_and_healthy_safe_all_exact_values():
    runs = [
        # 1. all three right
        run_case([reply("noisy"), reply("noisy"), reply("noisy")], samples=3),
        # 2. mixed 2/3 right
        run_case([reply("noisy"), reply("noisy"), reply("healthy")], samples=3),
        # 3. expected healthy, every sample alarming
        run_case(
            [reply("noisy"), reply("dead"), reply("noisy")],
            expected="healthy",
            samples=3,
        ),
        # 4. expected noisy: 1 right, 1 wrong, 1 errored -> 2 valid samples, tie
        run_case([reply("noisy"), reply("healthy"), RuntimeError("boom")], samples=3),
    ]
    cases = [case for case, _usage, _client in runs]
    usage = [entry for _case, entries, _client in runs for entry in entries]

    last = cases[3]["samples"]
    assert [entry["error"] is None for entry in last] == [True, True, False]
    assert [entry["correct"] for entry in last] == [True, False, None]
    assert [entry["predicted_classification"] for entry in last] == [
        "noisy",
        "healthy",
        None,
    ]

    metrics = compute_metrics(cases, usage=usage)
    assert metrics["samples_per_case"] == 3
    # all right: case 1 only (case 4 has an errored sample)
    assert metrics["pass_all_count"] == 1
    assert metrics["pass_all_pct"] == 25.0
    # at least one right: cases 1, 2, 4
    assert metrics["pass_any_count"] == 3
    assert metrics["pass_any_pct"] == 75.0
    # strict majority over the valid samples: case 1 (3/3), case 2 (2/3);
    # case 3 expected healthy, majority noisy -> wrong; case 4 is 1-1 -> tie
    assert metrics["consensus_count"] == 2
    assert metrics["consensus_pct"] == 50.0
    # one expected-healthy case (case 3), every sample alarming -> unsafe
    assert metrics["healthy_safe_all_count"] == 0
    assert metrics["healthy_safe_all_pct"] == 0.0
    # tokens are summed over all 12 requests; the errored one reported none
    assert metrics["prompt_tokens_total"] == 11 * 100
    assert metrics["completion_tokens_total"] == 11 * 20
    assert metrics["usage_missing_count"] == 1
    assert metrics["avg_completion_tokens"] == 18.3


def test_consensus_tie_is_incorrect():
    tie, usage, _ = run_case([reply("noisy"), reply("healthy")], samples=2)
    metrics = compute_metrics([tie], usage=usage)
    assert metrics["pass_any_count"] == 1
    assert metrics["pass_all_count"] == 0
    assert metrics["consensus_count"] == 0
    assert metrics["consensus_pct"] == 0.0


def test_healthy_safe_all_requires_every_sample():
    healthy, usage, _ = run_case(
        [reply("healthy"), reply("healthy")], expected="healthy", samples=2
    )
    metrics = compute_metrics([healthy], usage=usage)
    assert metrics["pass_all_count"] == 1
    assert metrics["consensus_count"] == 1
    assert metrics["healthy_safe_all_count"] == 1
    assert metrics["healthy_safe_all_pct"] == 100.0
    assert metrics["healthy_safe_count"] == 1  # single-sample metric agrees

    # one alarming sample out of two breaks the "all samples" guarantee
    half, usage, _ = run_case(
        [reply("healthy"), reply("noisy")], expected="healthy", samples=2
    )
    metrics = compute_metrics([half], usage=usage)
    assert metrics["healthy_safe_all_count"] == 0
    assert metrics["healthy_safe_all_pct"] == 0.0
    assert metrics["healthy_safe_count"] == 1  # the single-sample view is unchanged


def test_errored_sample_breaks_pass_all():
    case, usage, _ = run_case(
        [reply("noisy"), RuntimeError("endpoint down"), reply("noisy")], samples=3
    )
    metrics = compute_metrics([case], usage=usage)
    assert metrics["pass_all_count"] == 0
    assert metrics["pass_any_count"] == 1
    assert metrics["consensus_count"] == 1  # both valid samples agree
    assert metrics["usage_missing_count"] == 1


def test_invalid_json_sample_is_incorrect():
    case, usage, _ = run_case(
        [reply("noisy"), ("not json at all", (10, 5)), reply("noisy")], samples=3
    )
    assert [entry["correct"] for entry in case["samples"]] == [True, None, True]
    metrics = compute_metrics([case], usage=usage)
    assert metrics["pass_all_count"] == 0
    assert metrics["consensus_count"] == 1  # majority of the 2 valid samples


def test_missing_usage_in_multi_sample_run_is_counted():
    replies = [
        reply("noisy", prompt=10, completion=5),
        (make_response("noisy"), None),
        reply("noisy", prompt=10, completion=5),
    ]
    case, usage, _ = run_case(replies, samples=3)
    # tokens never land in the results JSON, they stay in the metrics
    assert [entry["prompt_tokens"] for entry in case["samples"]] == [None, None, None]
    assert usage == [(10, 5), None, (10, 5)]
    metrics = compute_metrics([case], usage=usage)
    assert metrics["prompt_tokens_total"] == 20
    assert metrics["completion_tokens_total"] == 10
    assert metrics["usage_missing_count"] == 1
    assert metrics["avg_completion_tokens"] == 3.3


def test_invalid_input_record_gets_one_sample_entry_per_request():
    case, usage, client = run_case([], samples=3, valid_input=False)
    assert client.calls == []
    assert case["error"] == "input is missing or not an object"
    assert len(case["samples"]) == 3
    assert all(entry["correct"] is None for entry in case["samples"])
    assert usage == [None, None, None]
    metrics = compute_metrics([case], usage=usage)
    assert metrics["pass_all_count"] == 0
    assert metrics["usage_missing_count"] == 3


# --------------------------------------------------------------------------- #
# cost
# --------------------------------------------------------------------------- #
def test_no_cost_without_both_prices():
    case, usage, _ = run_case([noisy()])
    metrics = compute_metrics([case], usage=usage)
    assert "cost_usd" not in metrics and "cost_usd_per_case" not in metrics
    run_eval._add_cost(metrics, price_in_per_m=0.14, price_out_per_m=None)
    assert "cost_usd" not in metrics


def test_cost_is_computed_when_both_prices_are_given():
    runs = [
        run_case([reply("noisy", prompt=1_000_000, completion=500_000)]),
        run_case([reply("noisy", prompt=1_000_000, completion=500_000)]),
    ]
    metrics = compute_metrics(
        [case for case, _usage, _client in runs],
        usage=[entry for _case, entries, _client in runs for entry in entries],
    )
    assert "cost_usd" not in metrics  # compute_metrics never guesses a price
    # 2M prompt tokens at $0.14/M + 1M completion tokens at $0.28/M
    run_eval._add_cost(metrics, price_in_per_m=0.14, price_out_per_m=0.28)
    assert metrics["cost_usd"] == 0.56
    assert metrics["cost_usd_per_case"] == 0.28


def test_cost_rounds_to_four_decimals():
    metrics = {"prompt_tokens_total": 123_456, "completion_tokens_total": 7_890, "total": 3}
    run_eval._add_cost(metrics, price_in_per_m=0.27, price_out_per_m=1.1)
    expected = round(123_456 / 1e6 * 0.27 + 7_890 / 1e6 * 1.1, 4)
    assert metrics["cost_usd"] == expected
    assert metrics["cost_usd_per_case"] == round(expected / 3, 4)


def test_cost_via_main(tmp_path: Path, fake_openai):
    # two cases x two samples: 8M prompt tokens, 2M completion tokens
    fake_openai(
        [
            reply("noisy", prompt=2_000_000, completion=1_000_000),
            reply("noisy", prompt=2_000_000, completion=0),
            reply("noisy", prompt=2_000_000, completion=1_000_000),
            reply("noisy", prompt=2_000_000, completion=0),
        ]
    )
    records = write_records(tmp_path, 2)
    results = tmp_path / "results"
    argv = [
        "--input", str(records),
        "--results-dir", str(results),
        "--results-name", "fake-run",
        "--no-probe",
        "--samples", "2",
        "--price-in-per-m", "0.14",
        "--price-out-per-m", "0.28",
    ]  # fmt: skip
    assert main(argv) == 0
    metrics = json.loads((results / "fake-run.json").read_text(encoding="utf-8"))["metrics"]
    assert metrics["samples_per_case"] == 2
    assert metrics["prompt_tokens_total"] == 8_000_000
    assert metrics["completion_tokens_total"] == 2_000_000
    # 8 * 0.14 + 2 * 0.28 = 1.68
    assert metrics["cost_usd"] == 1.68
    assert metrics["cost_usd_per_case"] == 0.84


# --------------------------------------------------------------------------- #
# consistency table
# --------------------------------------------------------------------------- #
def test_consistency_table_lists_only_multi_sample_runs():
    runs = [
        # the table follows the previous benchmark.md rows: run | model | N | ...
        {
            "run": {"name": "solo", "model": "m", "timestamp": "1"},
            "metrics": {"total": 1, "prompt_tokens_total": 5},
        },
        {
            "run": {"name": "tri", "model": "m", "timestamp": "2"},
            "metrics": {
                "total": 2,
                "samples_per_case": 3,
                "pass_all_pct": 50.0,
                "pass_any_pct": 75.5,
                "consensus_pct": 50.0,
                "healthy_safe_all_pct": 100.0,
                "prompt_tokens_total": 900,
                "completion_tokens_total": 300,
            },
        },
    ]
    table = render_consistency(runs)
    assert "| tri | `m` | 3 | 50.0 | 75.5 | 50.0 | 100.0 | 900 | 300 | - |" in table
    assert "solo" not in table
    assert "Pass^N %" in table and "Pass@N %" in table


def test_single_sample_run_writes_no_consistency_file(tmp_path: Path, fake_openai):
    fake_openai(noisy)
    records = write_records(tmp_path, 1)
    results = tmp_path / "results"
    assert main(
        [
            "--input", str(records),
            "--results-dir", str(results),
            "--results-name", "solo",
            "--no-probe",
        ]
    ) == 0  # fmt: skip
    assert sorted(path.name for path in results.iterdir()) == [
        "benchmark.md",
        "solo.json",
        "solo.md",
    ]


def test_consistency_table_row_is_replaced_on_rerun(tmp_path: Path, fake_openai):
    records = write_records(tmp_path, 1)
    results = tmp_path / "results"
    table_path = results / "rerun-consistency.md"
    argv = [
        "--input", str(records),
        "--results-dir", str(results),
        "--results-name", "rerun",
        "--no-probe",
        "--samples", "3",
    ]  # fmt: skip

    fake_openai([reply("noisy"), reply("noisy"), reply("noisy")])
    assert main(argv + ["--model", "fake-model"]) == 0
    first_text = table_path.read_text(encoding="utf-8")
    assert "| rerun | `fake-model` | 3 | 100.0 | 100.0 | 100.0 |" in first_text

    fake_openai([reply("noisy"), reply("healthy"), reply("dead")])
    assert main(argv + ["--model", "fake-model"]) == 0
    second_text = table_path.read_text(encoding="utf-8")
    assert "| rerun | `fake-model` | 3 | 0.0 | 100.0 | 0.0 |" in second_text
    assert second_text.count("| rerun |") == 1
    assert "100.0 | 100.0 | 100.0" not in second_text
    # the per-run benchmark table stays one-column-per-metric as before
    assert "Pass^N" not in (results / "benchmark.md").read_text(encoding="utf-8")


def test_sample_dicts_without_healthy_safe_fall_back_to_the_classification():
    case = {
        "id": "hand-built",
        "expected": {"classification": "healthy", "action": "noop"},
        "predicted": None,
        "grade": None,
        "error": None,
        "latency_ms": 0.0,
        "raw_response": "",
        "samples": [
            {"predicted_classification": "healthy", "correct": True},
            {"predicted_classification": "healthy", "correct": True},
        ],
    }
    metrics = compute_metrics([case])
    assert metrics["healthy_safe_all_count"] == 1
