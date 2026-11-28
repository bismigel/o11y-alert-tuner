from __future__ import annotations

import json
from typing import Any

from scripts.distill import _distill_one

NOISY = {
    "classification": "noisy",
    "action": "tune_rule",
    "diagnosis": "Pages on every spike.",
    "patch": {"expr": "up == 0", "for": "10m", "severity": "warning"},
}
FLAPPING = {**NOISY, "classification": "flapping"}


class FakeTeacher:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, int], float]:
        self.calls += 1
        return json.dumps(self.replies.pop(0)), {}, 1.0


def _record(expected: str = "flapping") -> dict[str, Any]:
    return {
        "id": "case-1",
        "input": {"alert_rule": {"alert": "A", "expr": "up == 0"}},
        "metadata": {"expected_classification": expected, "expected_action": "tune_rule"},
    }


def _run(replies: list[dict[str, Any]], repairs: int = 1):
    teacher = FakeTeacher(replies)
    outcome = _distill_one(
        _record(), teacher=teacher, system_prompt="sys", repair_attempts=repairs  # type: ignore[arg-type]
    )
    return outcome, teacher


def test_label_mismatch_is_repaired_with_ground_truth() -> None:
    outcome, teacher = _run([NOISY, FLAPPING])
    assert outcome.ok and teacher.calls == 2 and outcome.repair_attempts == 1


def test_label_mismatch_without_repair_is_rejected() -> None:
    outcome, _ = _run([NOISY, NOISY])
    assert not outcome.ok and outcome.reason == "label_mismatch"
    assert outcome.messages is None


def test_matching_label_needs_no_repair() -> None:
    outcome, teacher = _run([FLAPPING])
    assert outcome.ok and teacher.calls == 1


class RecordingTeacher(FakeTeacher):
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        super().__init__(replies)
        self.seen: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, int], float]:
        self.seen.append(messages)
        return super().complete(messages)


def test_reveal_label_hints_teacher_but_keeps_stored_prompt_clean() -> None:
    teacher = RecordingTeacher([FLAPPING])
    outcome = _distill_one(
        _record(),
        teacher=teacher,  # type: ignore[arg-type]
        system_prompt="sys",
        repair_attempts=0,
        reveal_label=True,
    )
    assert outcome.ok and outcome.messages is not None
    assert "classification=flapping" in teacher.seen[0][-1]["content"]
    stored_user = outcome.messages[1]["content"]
    assert "ground truth" not in stored_user and "classification=" not in stored_user


def test_teacher_disables_thinking_by_default() -> None:
    from scripts.distill import RateLimiter, TeacherClient

    calls: list[dict[str, Any]] = []

    class _Msg:
        content = "{}"

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]
        usage = None

    class _Completions:
        def create(self, **kwargs: Any) -> _Resp:
            calls.append(kwargs)
            return _Resp()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    for thinking in (False, True):
        TeacherClient(
            _Client(), "m", RateLimiter(0), max_retries=0, temperature=0.0,
            max_tokens=10, json_mode=False, thinking=thinking,
        ).complete([{"role": "user", "content": "x"}])
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "extra_body" not in calls[1]


def test_interrupt_cancels_queued_cases() -> None:
    import inspect

    import scripts.distill as distill

    source = inspect.getsource(distill.main)
    assert "except KeyboardInterrupt" in source and "cancel_futures=True" in source


def _quality_record() -> dict[str, Any]:
    return {
        "id": "case-q",
        "input": {
            "alert_rule": {
                "alert": "HighErrors",
                "expr": "rate(http_errors_total[1m]) > 5",
                "for": "1m",
                "labels": {"severity": "warning"},
            }
        },
        "metadata": {"expected_classification": "flapping", "expected_action": "tune_rule"},
    }


def _quality_run(replies: list[dict[str, Any]], repairs: int = 2):
    teacher = FakeTeacher(replies)
    outcome = _distill_one(
        _quality_record(),
        teacher=teacher,  # type: ignore[arg-type]
        system_prompt="sys",
        repair_attempts=repairs,
        patch_quality=True,
    )
    return outcome, teacher


_REWRITE = {
    **FLAPPING,
    "patch": {"expr": "sum(up) == 0", "for": "10m", "severity": "warning"},
}
_GOOD = {
    **FLAPPING,
    "patch": {"expr": "rate(http_errors_total[5m]) > 5", "for": "10m", "severity": "warning"},
}


def test_patch_quality_repairs_a_rewritten_expression() -> None:
    outcome, teacher = _quality_run([_REWRITE, _GOOD])
    assert outcome.ok and teacher.calls == 2 and outcome.repair_attempts == 1


def test_patch_quality_rejects_when_never_fixed() -> None:
    outcome, _ = _quality_run([_REWRITE, _REWRITE, _REWRITE])
    assert not outcome.ok and outcome.reason == "patch_quality"
    assert "same_metrics" in (outcome.error or "")


def test_patch_quality_is_off_by_default() -> None:
    teacher = FakeTeacher([_REWRITE])
    outcome = _distill_one(
        _quality_record(), teacher=teacher, system_prompt="sys", repair_attempts=1  # type: ignore[arg-type]
    )
    assert outcome.ok and teacher.calls == 1
