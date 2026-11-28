"""Shared library for the o11y-alert-tuner pipeline.

The top-level ``eval/``, ``scripts/`` and ``training/`` directories are thin CLIs
around this package so that the grading rules and prompt format stay in one
place.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
