"""Compatibility helpers for Hugging Face training arguments."""

from __future__ import annotations

import inspect
from typing import Any, TypeVar

T = TypeVar("T")


def _supports_arg(cls: type, name: str) -> bool:
    try:
        return name in inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False


def build_training_args(cls: type[T], **kwargs: Any) -> T:
    """Create TrainingArguments with compatibility across HF versions."""
    if "evaluation_strategy" in kwargs and not _supports_arg(cls, "evaluation_strategy"):
        if _supports_arg(cls, "eval_strategy"):
            kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    if "eval_strategy" in kwargs and not _supports_arg(cls, "eval_strategy"):
        if _supports_arg(cls, "evaluation_strategy"):
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return cls(**kwargs)
