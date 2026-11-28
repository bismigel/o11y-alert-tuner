"""CPU smoke test for --completion-only: tiny model, 2 steps, loss mask covers only the answer.

Run in a throwaway venv with `pip install torch trl transformers peft datasets` (CPU wheels):
    python training/smoke_completion_only.py
It prints the fraction of tokens that carry loss; for our data it must be ~15-25%, not 100%.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.train_qlora import to_prompt_completion  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
rows = [json.loads(line) for line in open("data/train_v4.jsonl")][:16]
dataset = Dataset.from_list(rows).map(to_prompt_completion, remove_columns=["messages"])
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL)
config = SFTConfig(
    output_dir="/tmp/smoke_co", max_steps=2, per_device_train_batch_size=2, report_to="none",
    completion_only_loss=True, max_length=2048, save_strategy="no", use_cpu=True,
)
trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=tokenizer)
example = trainer.train_dataset[0]
print("columns:", sorted(example))
total = len(example["input_ids"])
if "labels" in example:  # newer TRL stores -100 for masked tokens
    loss_tokens = sum(1 for label in example["labels"] if label != -100)
elif "completion_mask" in example:
    loss_tokens = sum(example["completion_mask"])
else:
    raise SystemExit("error: no labels/completion_mask in the tokenized example")
share = loss_tokens / total
print(f"tokens: {total}  loss tokens: {loss_tokens}  ({share:.0%})")
assert 0.05 < share < 0.5, "loss should cover only the answer"
trainer.train()
print("OK")
