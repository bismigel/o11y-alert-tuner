"""Repository paths resolved independently of the current working directory."""

from __future__ import annotations

import os
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent


def _find_root() -> Path:
    override = os.environ.get("O11Y_ROOT")
    if override:
        return Path(override).expanduser().resolve()

    candidates = [_PACKAGE_DIR.parent, Path.cwd(), *Path.cwd().parents]
    for candidate in candidates:
        if (candidate / "prompts" / "system.txt").is_file():
            return candidate
    return _PACKAGE_DIR.parent


ROOT = _find_root()
PROMPTS_DIR = ROOT / "prompts"
SYSTEM_PROMPT_PATH = PROMPTS_DIR / "system.txt"
DATA_DIR = ROOT / "data"
EVAL_RESULTS_DIR = ROOT / "eval" / "results"
TRAINING_OUTPUT_DIR = ROOT / "training" / "output"

__all__ = [
    "ROOT",
    "PROMPTS_DIR",
    "SYSTEM_PROMPT_PATH",
    "DATA_DIR",
    "EVAL_RESULTS_DIR",
    "TRAINING_OUTPUT_DIR",
]
