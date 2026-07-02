"""
metrics.py — Metric computation for all three expert types.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Binary metrics
# ---------------------------------------------------------------------------

def compute_binary_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute binary classification metrics.

    Args:
        labels: true labels (0/1)
        preds: predicted labels (0/1)
        probs: predicted probabilities for the positive class

    Returns:
        dict of metrics
    """
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="binary", zero_division=0)),
        "precision": float(precision_score(labels, preds, average="binary", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="binary", zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(labels, preds, average="micro", zero_division=0)),
    }

    if probs is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(labels, probs))
        except Exception:
            metrics["roc_auc"] = None

    try:
        metrics["classification_report"] = classification_report(
            labels, preds, output_dict=True, zero_division=0
        )
        metrics["confusion_matrix"] = confusion_matrix(labels, preds).tolist()
    except Exception:
        pass

    return metrics


# ---------------------------------------------------------------------------
# Multilabel metrics
# ---------------------------------------------------------------------------

def compute_multilabel_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute multilabel classification metrics.

    Args:
        labels: true binary matrix (n_samples, n_labels)
        preds: predicted binary matrix (n_samples, n_labels)
        label_names: list of label names

    Returns:
        dict of metrics
    """
    metrics = {
        "micro_f1": float(f1_score(labels, preds, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "samples_f1": float(f1_score(labels, preds, average="samples", zero_division=0)),
        "micro_precision": float(precision_score(labels, preds, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(labels, preds, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
    }

    # Per-label metrics
    if label_names and labels.shape[1] == len(label_names):
        per_label = {}
        for i, name in enumerate(label_names):
            per_label[name] = {
                "f1": float(f1_score(labels[:, i], preds[:, i], zero_division=0)),
                "precision": float(precision_score(labels[:, i], preds[:, i], zero_division=0)),
                "recall": float(recall_score(labels[:, i], preds[:, i], zero_division=0)),
                "support": int(labels[:, i].sum()),
            }
        metrics["per_label"] = per_label

    return metrics


# ---------------------------------------------------------------------------
# Multiclass metrics
# ---------------------------------------------------------------------------

def compute_multiclass_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute multiclass classification metrics.

    Args:
        labels: true label IDs
        preds: predicted label IDs
        label_names: list of label names

    Returns:
        dict of metrics
    """
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, preds, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
    }

    try:
        metrics["confusion_matrix"] = confusion_matrix(labels, preds).tolist()
    except Exception:
        pass

    try:
        target_names = label_names if label_names else None
        metrics["classification_report"] = classification_report(
            labels, preds,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )
    except Exception:
        pass

    return metrics


# ---------------------------------------------------------------------------
# HuggingFace Trainer compute_metrics callbacks
# ---------------------------------------------------------------------------

def make_binary_compute_metrics(label_names: Optional[List[str]] = None):
    """Return a compute_metrics function for HF Trainer (binary)."""
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        import torch
        import torch.nn.functional as F
        probs = F.softmax(
            torch.tensor(logits, dtype=torch.float32), dim=-1
        ).numpy()
        preds = np.argmax(logits, axis=-1)
        phishing_probs = probs[:, 1]
        result = compute_binary_metrics(labels, preds, probs=phishing_probs)
        return {
            "accuracy": result["accuracy"],
            "f1": result["f1"],
            "precision": result["precision"],
            "recall": result["recall"],
            "roc_auc": result.get("roc_auc", 0.0) or 0.0,
        }
    return compute_metrics


def make_multilabel_compute_metrics(
    all_labels: List[str],
    thresholds: Optional[Dict[str, float]] = None,
):
    """Return a compute_metrics function for HF Trainer (multilabel)."""
    default_thresh = {l: 0.5 for l in all_labels}
    thresh = {**default_thresh, **(thresholds or {})}

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        import torch
        probs = torch.sigmoid(
            torch.tensor(logits, dtype=torch.float32)
        ).numpy()
        preds = np.zeros_like(probs, dtype=int)
        for i, lbl in enumerate(all_labels):
            preds[:, i] = (probs[:, i] >= thresh[lbl]).astype(int)

        result = compute_multilabel_metrics(labels, preds, label_names=all_labels)
        return {
            "micro_f1": result["micro_f1"],
            "macro_f1": result["macro_f1"],
            "samples_f1": result["samples_f1"],
        }
    return compute_metrics


def make_multiclass_compute_metrics(all_labels: List[str]):
    """Return a compute_metrics function for HF Trainer (multiclass)."""
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        result = compute_multiclass_metrics(labels, preds, label_names=all_labels)
        return {
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "weighted_f1": result["weighted_f1"],
        }
    return compute_metrics
