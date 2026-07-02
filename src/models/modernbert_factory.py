"""
modernbert_factory.py — Load ModernBERT model and tokenizer.

Tries local path first, falls back to HuggingFace Hub.
Configurable via config YAML.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from transformers import AutoTokenizer

from src.common.logging_utils import get_logger

logger = get_logger(__name__)


def resolve_model_path(cfg: Dict[str, Any]) -> str:
    """
    Determine the model path to use.

    Priority:
    1. training.model_local_path if it exists on disk
    2. base_model.local_path if it exists on disk
    3. training.model_fallback_hub_id
    4. base_model.fallback_hub_id

    Returns:
        Path string (local or HuggingFace model ID)
    """
    candidates = [
        cfg.get("training", {}).get("model_local_path"),
        cfg.get("model", {}).get("local_path"),
        "R:\\modernbert_project\\models\\modernbert-base",
    ]
    fallbacks = [
        cfg.get("training", {}).get("model_fallback_hub_id"),
        cfg.get("model", {}).get("fallback_hub_id"),
        "answerdotai/ModernBERT-base",
    ]

    for path_str in candidates:
        if path_str:
            p = Path(path_str)
            if p.exists():
                logger.info(f"Using local model path: {p}")
                return str(p)

    # Fallback to HuggingFace Hub
    for hub_id in fallbacks:
        if hub_id:
            logger.info(f"Local model not found. Using HuggingFace model: {hub_id}")
            return hub_id

    return "answerdotai/ModernBERT-base"


def load_tokenizer(
    model_path: str,
    max_length: int = 512,
    cache_dir: Optional[str] = None,
) -> AutoTokenizer:
    """Load and configure the tokenizer."""
    logger.info(f"Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        cache_dir=cache_dir,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.debug("Set pad_token = eos_token")
    return tokenizer


def load_model_for_binary(
    model_path: str,
    num_labels: int = 2,
    cache_dir: Optional[str] = None,
) -> Any:
    """Load ModernBERT for sequence classification (binary)."""
    from transformers import AutoModelForSequenceClassification
    logger.info(f"Loading binary classification model from: {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
        cache_dir=cache_dir,
        trust_remote_code=False,
    )
    return model


def load_model_for_multilabel(
    model_path: str,
    num_labels: int = 12,
    cache_dir: Optional[str] = None,
) -> Any:
    """Load ModernBERT for multilabel classification (sigmoid output)."""
    from transformers import AutoModelForSequenceClassification
    logger.info(f"Loading multilabel model from: {model_path} ({num_labels} labels)")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
        cache_dir=cache_dir,
        trust_remote_code=False,
        problem_type="multi_label_classification",
    )
    return model


def load_model_for_multiclass(
    model_path: str,
    num_labels: int = 22,
    cache_dir: Optional[str] = None,
) -> Any:
    """Load ModernBERT for multiclass classification (softmax output)."""
    from transformers import AutoModelForSequenceClassification
    logger.info(f"Loading multiclass model from: {model_path} ({num_labels} labels)")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
        cache_dir=cache_dir,
        trust_remote_code=False,
        problem_type="single_label_classification",
    )
    return model


def load_trained_model(
    model_dir: str,
    task_type: str,
    num_labels: int,
) -> Tuple[Any, AutoTokenizer]:
    """
    Load a trained expert model from a saved directory.

    Args:
        model_dir: directory containing model + tokenizer files
        task_type: "binary" | "multilabel" | "multiclass"
        num_labels: number of output labels

    Returns:
        (model, tokenizer)
    """
    path = str(model_dir)
    tokenizer = load_tokenizer(path)

    if task_type == "binary":
        model = load_model_for_binary(path, num_labels=num_labels)
    elif task_type == "multilabel":
        model = load_model_for_multilabel(path, num_labels=num_labels)
    elif task_type == "multiclass":
        model = load_model_for_multiclass(path, num_labels=num_labels)
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    return model, tokenizer
