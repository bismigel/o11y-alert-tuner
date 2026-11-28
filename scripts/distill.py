#!/usr/bin/env python3
"""Distill teacher labels from the DeepSeek API into verified chat JSONL.

Every response is graded by :mod:`eval.grader`; only responses that pass schema,
safety, and PromQL/rule validation are written to the training file.  Failures
are logged with the raw response for inspection.  The output is standard chat
JSONL, so it can be fed directly to TRL's ``SFTTrainer``.

Examples:
    export DEEPSEEK_API_KEY=sk-...
    python scripts/distill.py --concurrency 8 --rpm 120
    python scripts/distill.py --limit 20 --output /tmp/verified.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.grader import (  # noqa: E402
    GradeResult,
    canonicalize_payload,
    format_grade_errors,
    grade_response,
)
from alert_tuner.io import (  # noqa: E402
    append_jsonl,
    build_messages,
    iter_jsonl,
    load_system_prompt,
    read_jsonl,
    request_fingerprint,
)
from alert_tuner.paths import DATA_DIR, SYSTEM_PROMPT_PATH  # noqa: E402
from alert_tuner.promql import promtool_available  # noqa: E402
from alert_tuner.prs import vet_diagnosis  # noqa: E402
from eval.patch_quality import score_patch  # noqa: E402

try:
    from openai import (
        APIConnectionError,
        APITimeoutError,
        BadRequestError,
        InternalServerError,
        OpenAI,
        RateLimitError,
    )

    _OPENAI_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without the dependency
    APIConnectionError = APITimeoutError = BadRequestError = Exception  # type: ignore[assignment,misc]
    InternalServerError = RateLimitError = Exception  # type: ignore[assignment,misc]
    OpenAI = None  # type: ignore[assignment]
    _OPENAI_AVAILABLE = False

LOG = logging.getLogger("distill")

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"


class RateLimiter:
    """Simple sliding-window limiter that spaces request starts evenly."""

    def __init__(self, requests_per_minute: int) -> None:
        self._interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._lock = threading.Lock()
        self._next_start = 0.0

    def acquire(self) -> None:
        if self._interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_start - now)
            self._next_start = max(now, self._next_start) + self._interval
        if wait > 0:
            time.sleep(wait)


class TeacherClient:
    """OpenAI-compatible client with retries and graceful JSON-mode fallback."""

    def __init__(
        self,
        client: Any,
        model: str,
        limiter: RateLimiter,
        *,
        max_retries: int,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        thinking: bool = False,
    ) -> None:
        self._thinking = thinking
        self._client = client
        self._model = model
        self._limiter = limiter
        self._max_retries = max_retries
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._json_mode = json_mode
        self._json_mode_lock = threading.Lock()

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, int], float]:
        attempt = 0
        while True:
            self._limiter.acquire()
            started = time.perf_counter()
            kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": messages,
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
            }
            if self._json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if not self._thinking:
                # DeepSeek V4 thinks by default and bills the hidden reasoning as output tokens.
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

            try:
                response = self._client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                if self._json_mode and "response_format" in str(exc).lower():
                    with self._json_mode_lock:
                        self._json_mode = False
                    LOG.warning(
                        "Endpoint rejected response_format=json_object; "
                        "disabling JSON mode and retrying."
                    )
                    continue
                if attempt >= self._max_retries:
                    raise
                self._retry_wait(attempt, exc)
                attempt += 1
                continue
            except (
                RateLimitError,
                APITimeoutError,
                APIConnectionError,
                InternalServerError,
            ) as exc:
                if attempt >= self._max_retries:
                    raise
                self._retry_wait(attempt, exc)
                attempt += 1
                continue

            latency_ms = (time.perf_counter() - started) * 1000.0
            choice = response.choices[0]
            content = choice.message.content or ""
            usage: dict[str, int] = {}
            if response.usage is not None:
                usage = {
                    "prompt_tokens": int(response.usage.prompt_tokens or 0),
                    "completion_tokens": int(response.usage.completion_tokens or 0),
                }
            return content, usage, latency_ms

    @staticmethod
    def _retry_wait(attempt: int, exc: Exception) -> None:
        delay = min(60.0, 2.0**attempt) + random.uniform(0.0, 1.0)
        LOG.warning(
            "Teacher request failed (%s); retrying in %.1fs",
            type(exc).__name__,
            delay,
        )
        time.sleep(delay)


@dataclass
class Outcome:
    record_id: str
    ok: bool
    result: GradeResult | None
    messages: list[dict[str, str]] | None
    raw_response: str
    latency_ms: float
    usage: dict[str, int] = field(default_factory=dict)
    repair_attempts: int = 0
    error: str | None = None
    reason: str | None = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distill and validate teacher labels for o11y-alert-tuner."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "train_inputs.jsonl",
        help="Input scenarios (default: data/train_inputs.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "train_verified.jsonl",
        help="Verified chat-format JSONL (default: data/train_verified.jsonl).",
    )
    parser.add_argument(
        "--failures",
        type=Path,
        default=DATA_DIR / "distill_failures.jsonl",
        help="Rejected responses for debugging (default: data/distill_failures.jsonl).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DATA_DIR / "distill_report.json",
        help="Run summary JSON (default: data/distill_report.json).",
    )
    parser.add_argument("--system-prompt", type=Path, default=SYSTEM_PROMPT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (default: $DEEPSEEK_API_KEY).",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--rpm",
        type=int,
        default=60,
        help="Request starts per minute; 0 disables rate limiting (default: 60).",
    )
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument(
        "--repair-attempts",
        type=int,
        default=1,
        help="Follow-up attempts asking the teacher to fix invalid output (default: 1).",
    )
    parser.add_argument(
        "--reveal-label",
        action="store_true",
        help=(
            "Tell the teacher the ground-truth class/action (stored training prompts stay clean). "
            "Cuts label-mismatch repairs and cost."
        ),
    )
    parser.add_argument(
        "--patch-quality",
        action="store_true",
        help=(
            "Also require the teacher's patch to pass eval/patch_quality.py (minimal edit, same "
            "metrics, comparison kept, damps sensitivity, dead rules change the expr). A failing "
            "patch gets repair turns listing the failing checks, then is dropped as "
            "patch_quality. Adds a guidance hint to the prompt so most cases pass first time."
        ),
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Let the teacher reason first (default: off; reasoning is billed as output).",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--json-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send response_format=json_object when supported (default: on).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip inputs already present in --output (default: on).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N input records (0 = all).",
    )
    parser.add_argument(
        "--probe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Make a tiny request before processing to fail fast (default: on).",
    )
    return parser


def _label_mismatch(result: GradeResult, metadata: Any) -> str | None:
    """Describe how the teacher's labels differ from the generator's ground truth."""
    if not isinstance(metadata, dict) or result.payload is None:
        return None
    problems = []
    for field_name, key in (
        ("classification", "expected_classification"),
        ("action", "expected_action"),
    ):
        expected = metadata.get(key)
        if expected is not None and result.payload.get(field_name) != expected:
            problems.append(f'"{field_name}" must be "{expected}"')
    return "; ".join(problems) or None


PATCH_GUIDANCE = (
    " Patch rules: make a minimal edit of the original expression (keep every metric name, the "
    "comparison operator and most of the original text; change only a threshold, a range window, "
    "the aggregation or add one guard such as `unless`, `and` or a `*_over_time` smoothing). For "
    "flapping and noisy alerts the patch must make the alert less sensitive (longer `for`, wider "
    "window, a higher/lower threshold in the quieter direction, or a guard). For a dead alert the "
    "expression itself must change (do not only touch `for` or severity). Never raise severity."
)


def _patch_problem(result: GradeResult, record_input: dict[str, Any]) -> str | None:
    """Why the answer is a poor training target (patch quality, length, unsupported claims)."""
    if not result.ok or result.payload is None:
        return None
    rule = record_input.get("alert_rule")
    rule = rule if isinstance(rule, dict) else {}
    quality = score_patch(rule, result.payload)
    if quality.applicable and not quality.all_ok:
        failed = [name for name, passed in quality.checks.items() if not passed]
        return (
            "the patch is a poor fix (failing checks: " + ", ".join(failed) + "; "
            + "; ".join(quality.notes) + "). Edit the ORIGINAL expression minimally instead of "
            "rewriting it; dead-alert patches must change the expression; flapping/noisy patches "
            "must reduce sensitivity; keep metrics and the comparison operator"
        )
    patch = result.payload.get("patch")
    if isinstance(patch, dict) and isinstance(rule.get("expr"), str):
        original, patched = len(rule["expr"]), len(str(patch.get("expr", "")))
        if patched > max(2.5 * original, original + 250):
            return (
                f"the patched expression is {patched} characters against {original} originally; "
                "keep it close to the original size (add at most one short guard)"
            )
    annotations = " ".join(str(v) for v in (rule.get("annotations") or {}).values())
    _, dropped = vet_diagnosis(
        str(result.payload.get("diagnosis", "")),
        record_input.get("stats_30d") or {},
        {
            "expr": f"{rule.get('expr', '')} {annotations}",
            "for": str(rule.get("for", "")),
            "patch": json.dumps(patch),
        },
    )
    if dropped:
        return (
            "the diagnosis makes claims the statistics do not support (" + " | ".join(dropped)[:300]
            + "). Use only numbers that appear in the statistics or the rule, and do not "
            "describe durations or flapping the statistics contradict"
        )
    return None


def _distill_one(
    record: dict[str, Any],
    *,
    teacher: TeacherClient,
    system_prompt: str,
    repair_attempts: int,
    reveal_label: bool = False,
    patch_quality: bool = False,
) -> Outcome:
    record_id = str(record.get("id", "unknown"))
    record_input = record.get("input")
    if not isinstance(record_input, dict):
        return Outcome(
            record_id=record_id,
            ok=False,
            result=None,
            messages=None,
            raw_response="",
            latency_ms=0.0,
            error="input is missing or not an object",
        )

    alert_name = "TunedAlert"
    rule = record_input.get("alert_rule")
    if isinstance(rule, dict) and isinstance(rule.get("alert"), str):
        alert_name = rule["alert"]

    messages = build_messages(record_input, system_prompt)
    teacher_messages = messages
    metadata_ = record.get("metadata")
    if reveal_label and isinstance(metadata_, dict) and metadata_.get("expected_classification"):
        hint = (
            "\n\nVerified ground truth for this alert: classification="
            f"{metadata_['expected_classification']}, action={metadata_.get('expected_action')}. "
            "Use exactly these values and write a diagnosis and patch consistent with them. "
            "Do not mention that the label was given."
            + (PATCH_GUIDANCE if patch_quality else "")
        )
        teacher_messages = [
            *messages[:-1],
            {"role": "user", "content": messages[-1]["content"] + hint},
        ]
    raw_response = ""
    total_latency = 0.0
    usage_totals: Counter[str] = Counter()
    repairs = 0

    try:
        text, usage, latency = teacher.complete(teacher_messages)
        raw_response = text
        total_latency += latency
        usage_totals.update(usage)
        result = grade_response(text, alert_name=alert_name, allow_salvage=True)

        metadata = record.get("metadata")
        while repairs < repair_attempts:
            mismatch = _label_mismatch(result, metadata) if result.ok else None
            if mismatch is None and patch_quality:
                mismatch = _patch_problem(result, record_input)
            if result.ok and mismatch is None:
                break
            repairs += 1
            problem = format_grade_errors(result) if not result.ok else mismatch
            feedback = (
                "Your previous response was rejected by the validator: "
                f"{problem}. "
                "Reply with ONLY a single JSON object matching the required schema. "
                "No markdown fences, no prose, and no extra fields."
            )
            repair_messages = [
                *teacher_messages,
                {"role": "assistant", "content": text},
                {"role": "user", "content": feedback},
            ]
            text, usage, latency = teacher.complete(repair_messages)
            raw_response = text
            total_latency += latency
            usage_totals.update(usage)
            result = grade_response(text, alert_name=alert_name, allow_salvage=True)
    except Exception as exc:  # noqa: BLE001 - keep one bad case from killing the run
        return Outcome(
            record_id=record_id,
            ok=False,
            result=None,
            messages=None,
            raw_response=raw_response,
            latency_ms=total_latency,
            usage=dict(usage_totals),
            repair_attempts=repairs,
            error=f"{type(exc).__name__}: {exc}",
        )

    if not result.ok or result.payload is None:
        return Outcome(
            record_id=record_id,
            ok=False,
            result=result,
            messages=None,
            raw_response=raw_response,
            latency_ms=total_latency,
            usage=dict(usage_totals),
            repair_attempts=repairs,
        )

    mismatch = _label_mismatch(result, record.get("metadata"))
    if mismatch is None and patch_quality:
        problem = _patch_problem(result, record_input)
        if problem is not None:
            return Outcome(
                record_id=record_id,
                ok=False,
                result=result,
                messages=None,
                raw_response=raw_response,
                latency_ms=total_latency,
                usage=dict(usage_totals),
                repair_attempts=repairs,
                reason="patch_quality",
                error=problem,
            )
    if mismatch is not None:
        return Outcome(
            record_id=record_id,
            ok=False,
            result=result,
            messages=None,
            raw_response=raw_response,
            latency_ms=total_latency,
            usage=dict(usage_totals),
            repair_attempts=repairs,
            reason="label_mismatch",
            error=mismatch,
        )

    canonical = canonicalize_payload(result.payload)
    assistant_content = json.dumps(canonical, indent=2, ensure_ascii=False)
    chat_messages = [*messages, {"role": "assistant", "content": assistant_content}]
    return Outcome(
        record_id=record_id,
        ok=True,
        result=result,
        messages=chat_messages,
        raw_response=raw_response,
        latency_ms=total_latency,
        usage=dict(usage_totals),
        repair_attempts=repairs,
    )


def _drop_reason(result: GradeResult | None) -> str:
    if result is None:
        return "request_error"
    if not result.json_valid and not result.salvaged:
        return "invalid_json"
    if not result.schema_valid:
        return "schema"
    if not result.safety_ok:
        return "safety"
    if result.rule_valid is False:
        return "rule"
    return "unknown"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _resolve_api_key(args: argparse.Namespace) -> str | None:
    return args.api_key or os.environ.get("DEEPSEEK_API_KEY")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)

    if args.concurrency < 1:
        print("error: --concurrency must be >= 1", file=sys.stderr)
        return 2
    if args.limit < 0:
        print("error: --limit must be >= 0", file=sys.stderr)
        return 2
    if args.repair_attempts < 0:
        print("error: --repair-attempts must be >= 0", file=sys.stderr)
        return 2
    if not _OPENAI_AVAILABLE:
        print(
            "error: the 'openai' package is required. Run `make setup` or "
            "`pip install openai`.",
            file=sys.stderr,
        )
        return 2

    api_key = _resolve_api_key(args)
    if not api_key:
        print(
            "error: DEEPSEEK_API_KEY is not set. Export it or pass --api-key.",
            file=sys.stderr,
        )
        return 2

    if not args.input.is_file():
        print(
            f"error: input file not found: {args.input}. Run `make generate` first.",
            file=sys.stderr,
        )
        return 2
    if args.input.resolve() == args.output.resolve():
        print(
            "error: --input and --output must be different files",
            file=sys.stderr,
        )
        return 2

    try:
        system_prompt = load_system_prompt(args.system_prompt)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    started_at = datetime.now(UTC)
    started_monotonic = time.monotonic()

    records = read_jsonl(args.input)
    if args.limit:
        records = records[: args.limit]

    seen: set[str] = set()
    if args.resume and args.output.is_file():
        try:
            for existing in iter_jsonl(args.output):
                messages = existing.get("messages")
                if isinstance(messages, list) and messages:
                    seen.add(request_fingerprint(messages))
        except ValueError as exc:
            print(
                f"error: cannot resume from {args.output}: {exc}. "
                "Fix the file or rerun with --no-resume.",
                file=sys.stderr,
            )
            return 2
    elif not args.resume:
        if args.output.exists():
            LOG.warning("--no-resume: truncating %s", args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("", encoding="utf-8")
        if args.failures.exists():
            args.failures.write_text("", encoding="utf-8")

    pending: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        try:
            messages = build_messages(record["input"], system_prompt)
        except (KeyError, TypeError):
            pending.append(record)  # let the worker report the malformed record
            continue
        if request_fingerprint(messages) in seen:
            skipped += 1
            continue
        pending.append(record)

    LOG.info(
        "input=%d pending=%d skipped_resume=%d model=%s base_url=%s",
        len(records),
        len(pending),
        skipped,
        args.model,
        args.base_url,
    )

    counts: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    failure_reasons: Counter[str] = Counter()
    usage_totals: Counter[str] = Counter()

    if not pending:
        LOG.info("Nothing to do: all inputs already verified.")
        _atomic_write_json(
            args.report,
            {
                "model": args.model,
                "base_url": args.base_url,
                "input": str(args.input),
                "output": str(args.output),
                "started_at": started_at.isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "counts": {"pending": 0, "skipped_resume": skipped},
            },
        )
        return 0

    client = OpenAI(
        base_url=args.base_url,
        api_key=api_key,
        timeout=args.timeout,
        max_retries=0,
    )

    if args.probe:
        try:
            client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": "Reply with the single word: ok"}],
                max_tokens=5,
                temperature=0.0,
                timeout=min(30.0, args.timeout),
            )
        except Exception as exc:  # noqa: BLE001 - any failure means we should stop early
            print(
                "error: teacher endpoint probe failed "
                f"({type(exc).__name__}: {exc}).\n"
                "Check --base-url, --model, network access, and DEEPSEEK_API_KEY. "
                "Use --no-probe to skip this check.",
                file=sys.stderr,
            )
            return 2

    teacher = TeacherClient(
        client,
        args.model,
        RateLimiter(args.rpm),
        max_retries=args.max_retries,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        json_mode=args.json_mode,
        thinking=args.thinking,
    )

    def worker(record: dict[str, Any]) -> Outcome:
        return _distill_one(
            record,
            teacher=teacher,
            system_prompt=system_prompt,
            repair_attempts=args.repair_attempts,
            reveal_label=args.reveal_label,
            patch_quality=args.patch_quality,
        )

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        try:
            outcomes = executor.map(worker, pending)
            for outcome in tqdm(outcomes, total=len(pending), desc="distill", unit="case"):
                usage_totals.update(outcome.usage)
                if outcome.ok and outcome.messages is not None:
                    append_jsonl(args.output, {"messages": outcome.messages})
                    counts["verified"] += 1
                    if outcome.result is not None:
                        modes[outcome.result.validation_mode] += 1
                        if outcome.result.salvaged:
                            counts["salvaged"] += 1
                    if outcome.repair_attempts:
                        counts["repaired"] += 1
                    continue

                counts["dropped"] += 1
                reason = outcome.reason or _drop_reason(outcome.result)
                failure_reasons[reason] += 1
                append_jsonl(
                    args.failures,
                    {
                        "id": outcome.record_id,
                        "reason": reason,
                        "errors": [
                            issue.to_dict()
                            for issue in (outcome.result.errors if outcome.result else [])
                        ],
                        "error": outcome.error,
                        "raw_response": outcome.raw_response[:8000],
                        "repair_attempts": outcome.repair_attempts,
                    },
                )
        except KeyboardInterrupt:
            # Drop queued cases so Ctrl-C stops billing at once; in-flight requests still finish.
            executor.shutdown(wait=False, cancel_futures=True)
            LOG.warning("Interrupted: cancelled queued cases; rerun the same command to resume.")
            raise

    finished_at = datetime.now(UTC)
    duration = time.monotonic() - started_monotonic
    report = {
        "model": args.model,
        "base_url": args.base_url,
        "input": str(args.input),
        "output": str(args.output),
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": round(duration, 1),
        "counts": {
            "pending": len(pending),
            "skipped_resume": skipped,
            **counts,
        },
        "failure_reasons": dict(failure_reasons),
        "validation_modes": dict(modes),
        "promtool_available": promtool_available(),
        "usage": dict(usage_totals),
        "concurrency": args.concurrency,
        "rpm": args.rpm,
    }
    _atomic_write_json(args.report, report)

    dropped_detail = ", ".join(
        f"{reason}={count}" for reason, count in sorted(failure_reasons.items())
    )
    LOG.info(
        "done in %.1fs: verified=%d dropped=%d skipped=%d%s",
        duration,
        counts["verified"],
        counts["dropped"],
        skipped,
        f" ({dropped_detail})" if dropped_detail else "",
    )
    LOG.info("verified chat JSONL: %s", args.output)
    if counts["dropped"]:
        LOG.info("rejected responses: %s", args.failures)
    LOG.info("report: %s", args.report)

    if counts["verified"] == 0:
        print("error: no responses passed validation; inspect the failure log.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
