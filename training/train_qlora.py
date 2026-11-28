#!/usr/bin/env python3
"""QLoRA fine-tuning for ``o11y-alert-tuner-4b`` (Qwen3-4B-Instruct-2507).

Trains a LoRA adapter (r=16, alpha=32) on ``data/train_verified.jsonl`` using
4-bit NF4 quantization, cosine LR, and 3 epochs.  By default the adapter is
merged into a float16 HF checkpoint ready for llama.cpp GGUF conversion.

Training dependencies live in ``training/requirements-train.txt`` and are not
installed by ``make setup`` (local evals stay lightweight).

Example:
    pip install -r training/requirements-train.txt
    python training/train_qlora.py --model Qwen/Qwen3-4B-Instruct-2507
    python training/train_qlora.py --no-merge   # adapter only
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib.util
import inspect
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_tuner.paths import DATA_DIR, TRAINING_OUTPUT_DIR  # noqa: E402

LOG = logging.getLogger("train_qlora")

# Qwen3.5-4B on Hugging Face is a multimodal VLM (Qwen3_5ForConditionalGeneration),
# which is incompatible with the plain AutoModelForCausalLM QLoRA path used here.
# Qwen3-4B-Instruct-2507 is the official text-only ~4B causal LM: instruction-tuned,
# Apache-2.0, and its chat template is non-thinking (clean JSON output).
DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REQUIRED_MODULES = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tune o11y-alert-tuner-4b on verified distillation data."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Base model (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_DIR / "train_verified.jsonl",
        help="Verified chat JSONL from `make distill`.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TRAINING_OUTPUT_DIR,
        help=f"Output directory (default: {TRAINING_OUTPUT_DIR}).",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument(
        "--save-strategy",
        choices=("epoch", "steps", "no"),
        default="epoch",
    )
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--optim",
        default="paged_adamw_8bit",
        help="Transformers optimizer (default: paged_adamw_8bit).",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--assistant-only-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train only on assistant tokens (requires a chat template with generation tags).",
    )
    parser.add_argument(
        "--completion-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Compute the loss on the final assistant answer only (prompt-completion format). "
            "Runs v0.1-v0.4 trained on every token, ~80%% of which is the fixed system prompt and "
            "the input statistics. Works with chat templates that have no generation tags."
        ),
    )
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument(
        "--merge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge the adapter into a float16 HF checkpoint for GGUF conversion.",
    )
    parser.add_argument("--merge-device", default="cpu")
    parser.add_argument(
        "--merge-dtype",
        choices=("float16", "bfloat16"),
        default="float16",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--attn-implementation",
        default=None,
        help="Optional Transformers attention implementation, e.g. flash_attention_2.",
    )
    return parser


def _check_dependencies() -> list[str]:
    missing = [
        module
        for module in REQUIRED_MODULES
        if importlib.util.find_spec(module) is None
    ]
    return missing


def _validate_dataset(dataset: Any) -> None:
    if "messages" not in dataset.column_names:
        raise SystemExit(
            "error: dataset must contain a 'messages' column (standard chat JSONL)."
        )

    problems: list[str] = []
    for index, messages in enumerate(dataset["messages"]):
        if not isinstance(messages, list) or len(messages) < 2:
            problems.append(f"row {index}: 'messages' must be a list of at least 2 turns")
            continue
        roles: list[str] = []
        for turn in messages:
            if not isinstance(turn, dict):
                problems.append(f"row {index}: every message must be an object")
                break
            role = turn.get("role")
            content = turn.get("content")
            roles.append(str(role))
            if role not in {"system", "user", "assistant"}:
                problems.append(f"row {index}: unsupported role {role!r}")
            if not isinstance(content, str) or not content.strip():
                problems.append(f"row {index}: empty content for role {role!r}")
        if "user" not in roles or "assistant" not in roles:
            problems.append(f"row {index}: expected both user and assistant turns")

    if problems:
        print("error: invalid training data:", file=sys.stderr)
        for problem in problems[:10]:
            print(f"  - {problem}", file=sys.stderr)
        raise SystemExit(2)


def to_prompt_completion(example: dict[str, Any]) -> dict[str, Any]:
    """Split a chat example into prompt (all turns but the last) and completion (last turn)."""
    messages = example["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def _supported_fields(cls: type) -> set[str]:
    try:
        return {field.name for field in dataclasses.fields(cls)}
    except TypeError:  # pragma: no cover - future TRL may use attrs/pydantic
        return set(inspect.signature(cls).parameters)


def _build_sft_config(args: argparse.Namespace, *, use_cuda: bool, bf16: bool) -> Any:
    from trl import SFTConfig

    fields = _supported_fields(SFTConfig)
    config: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        "save_strategy": args.save_strategy,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "optim": args.optim,
        "gradient_checkpointing": args.gradient_checkpointing,
        "bf16": bf16,
        "fp16": use_cuda and not bf16,
        "report_to": "none",
        "seed": args.seed,
        "packing": False,
    }

    if "max_length" in fields:
        config["max_length"] = args.max_seq_length
    elif "max_seq_length" in fields:
        config["max_seq_length"] = args.max_seq_length
    else:  # pragma: no cover - very old/new TRL
        LOG.warning("SFTConfig has no max_length field; relying on model defaults.")

    if getattr(args, "completion_only", False):
        if "completion_only_loss" not in fields:
            raise SystemExit("error: this TRL version has no completion_only_loss; upgrade trl.")
        config["completion_only_loss"] = True

    if args.assistant_only_loss:
        if "assistant_only_loss" in fields:
            config["assistant_only_loss"] = True
        else:
            LOG.warning("This TRL version has no assistant_only_loss; training on all tokens.")

    unknown = sorted(set(config) - fields)
    if unknown:
        LOG.warning("Ignoring unsupported SFTConfig fields: %s", ", ".join(unknown))
    return SFTConfig(**{key: value for key, value in config.items() if key in fields})


def _merge_adapter(
    base_model_id: str,
    adapter_dir: Path,
    merged_dir: Path,
    tokenizer: Any,
    *,
    dtype: str,
    device: str,
    trust_remote_code: bool,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
    LOG.info("Merging adapter into %s on %s (%s)...", merged_dir, device, dtype)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = merged.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    LOG.info("Merged checkpoint saved to %s", merged_dir)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)

    missing = _check_dependencies()
    if missing:
        print(
            "error: missing training dependencies: "
            + ", ".join(missing)
            + "\nInstall them with:\n  pip install -r training/requirements-train.txt",
            file=sys.stderr,
        )
        return 2

    if not args.dataset.is_file():
        print(
            f"error: dataset not found: {args.dataset}. Run `make distill` first.",
            file=sys.stderr,
        )
        return 2

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTTrainer

    use_cuda = torch.cuda.is_available()
    bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    if not use_cuda:
        LOG.warning(
            "No CUDA GPU detected. 4-bit QLoRA training will be extremely slow or "
            "unsupported; a 16GB+ NVIDIA GPU is recommended."
        )
    optim = args.optim
    if not use_cuda and optim == "paged_adamw_8bit":
        LOG.warning("No CUDA: falling back from paged_adamw_8bit to adamw_torch.")
        optim = "adamw_torch"
        args.optim = optim

    LOG.info("Loading dataset from %s", args.dataset)
    dataset = load_dataset("json", data_files=str(args.dataset), split="train")
    _validate_dataset(dataset)
    dataset = dataset.select_columns(["messages"])
    if args.completion_only:
        dataset = dataset.map(to_prompt_completion, remove_columns=["messages"])
        LOG.info("Completion-only loss: loss is computed on the final assistant answer only.")
    LOG.info("Training examples: %d", len(dataset))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("Loading %s in 4-bit NF4...", args.model)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
    )
    model_kwargs: dict[str, Any] = {
        "quantization_config": quantization_config,
        "device_map": "auto",
        "trust_remote_code": args.trust_remote_code,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if not getattr(tokenizer, "chat_template", None):
        print(
            "error: base model tokenizer has no chat template; cannot format chat JSONL.",
            file=sys.stderr,
        )
        return 2

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    training_args = _build_sft_config(args, use_cuda=use_cuda, bf16=bf16)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset,
        "peft_config": lora_config,
    }
    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    LOG.info(
        "Starting QLoRA: r=%d alpha=%d epochs=%s lr=%s optimizer=%s",
        args.lora_r,
        args.lora_alpha,
        args.epochs,
        args.lr,
        args.optim,
    )
    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)

    adapter_dir = args.output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    LOG.info("Adapter saved to %s", adapter_dir)

    metadata = {
        "base_model": args.model,
        "dataset": str(args.dataset),
        "train_examples": len(dataset),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_seq_length": args.max_seq_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "optim": args.optim,
        "seed": args.seed,
        "completion_only": bool(args.completion_only),
        "adapter_dir": str(adapter_dir),
        "finished_at": datetime.now(UTC).isoformat(),
    }
    (args.output_dir / "train_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    del trainer
    del model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    if not args.merge:
        LOG.info(
            "Skipping merge (--no-merge). Convert later with merge_and_unload or "
            "llama.cpp's LoRA support."
        )
        return 0

    merged_dir = args.output_dir / "merged"
    try:
        _merge_adapter(
            args.model,
            adapter_dir,
            merged_dir,
            tokenizer,
            dtype=args.merge_dtype,
            device=args.merge_device,
            trust_remote_code=args.trust_remote_code,
        )
    except Exception as exc:  # noqa: BLE001 - adapter is already safely saved
        LOG.error("Adapter was saved, but merge failed: %s: %s", type(exc).__name__, exc)
        LOG.error(
            "Re-run with --no-merge, or merge manually on a machine with enough RAM/GPU."
        )
        return 1

    print("\nNext step: quantize the merged checkpoint with llama.cpp:")
    print(
        "  python convert_hf_to_gguf.py "
        f"{merged_dir} --outfile {merged_dir}/o11y-alert-tuner-4b-f16.gguf --outtype f16"
    )
    print(
        "  llama-quantize "
        f"{merged_dir}/o11y-alert-tuner-4b-f16.gguf "
        f"{merged_dir}/o11y-alert-tuner-4b-Q4_K_M.gguf Q4_K_M"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
