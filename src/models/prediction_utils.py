"""
prediction_utils.py — Shared inference utilities.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def binary_predict(logits: torch.Tensor) -> dict:
    """
    Convert binary classification logits to prediction dict.

    Args:
        logits: shape (2,) or (batch, 2)

    Returns:
        dict with phishing_score, legitimate_score, binary_label, confidence
    """
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    probs = F.softmax(logits, dim=-1)
    phishing_score = float(probs[0, 1].item())
    legitimate_score = float(probs[0, 0].item())
    label_id = int(torch.argmax(probs, dim=-1)[0].item())
    label_name = "phishing" if label_id == 1 else "legitimate"
    confidence = max(phishing_score, legitimate_score)

    return {
        "phishing_score": round(phishing_score, 4),
        "legitimate_score": round(legitimate_score, 4),
        "binary_label": label_name,
        "binary_confidence": round(confidence, 4),
        "label_id": label_id,
    }


def multilabel_predict(
    logits: torch.Tensor,
    all_labels: list,
    thresholds: dict,
) -> dict:
    """
    Convert multilabel logits (BCE) to prediction dict.

    Args:
        logits: shape (num_labels,) or (batch, num_labels)
        all_labels: list of label names
        thresholds: dict {label_name: threshold_float}

    Returns:
        dict with probabilities, active_labels, cyber_context_score
    """
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    probs = torch.sigmoid(logits)[0]

    probabilities = {}
    active_labels = []
    for i, label in enumerate(all_labels):
        prob = float(probs[i].item())
        probabilities[label] = round(prob, 4)
        thresh = thresholds.get(label, 0.5)
        if prob >= thresh:
            active_labels.append(label)

    active_count = len(active_labels)

    # Weighted cyber context score
    total_weight = sum(1.0 for _ in all_labels)
    weighted_sum = sum(probabilities[l] for l in all_labels)
    cyber_context_score = weighted_sum / max(total_weight, 1)

    return {
        "probabilities": probabilities,
        "active_labels": active_labels,
        "cyber_active_label_count": active_count,
        "cyber_context_score": round(cyber_context_score, 4),
    }


def multiclass_predict(
    logits: torch.Tensor,
    all_labels: list,
    attack_risk_weights: dict,
    legit_context_weights: dict,
) -> dict:
    """
    Convert multiclass logits to prediction dict with risk weights.

    Args:
        logits: shape (num_labels,) or (batch, num_labels)
        all_labels: list of label names
        attack_risk_weights: dict {label: weight}
        legit_context_weights: dict {label: weight}

    Returns:
        dict with intent_context_label, intent_confidence, weights
    """
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    probs = F.softmax(logits, dim=-1)[0]

    label_id = int(torch.argmax(probs, dim=-1).item())
    label_name = all_labels[label_id] if label_id < len(all_labels) else "no_attack_or_unknown"
    confidence = float(probs[label_id].item())

    attack_weight = attack_risk_weights.get(label_name, 0.0)
    legit_weight = legit_context_weights.get(label_name, 0.0)

    all_probs = {all_labels[i]: round(float(probs[i].item()), 4)
                 for i in range(len(all_labels))}

    return {
        "intent_context_label": label_name,
        "intent_confidence": round(confidence, 4),
        "attack_risk_weight": round(attack_weight, 4),
        "legit_context_weight": round(legit_weight, 4),
        "label_id": label_id,
        "all_probabilities": all_probs,
    }


@torch.no_grad()
def run_inference_batch(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids=None,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Run a single forward pass and return logits.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids.to(device)

    outputs = model(**kwargs)
    return outputs.logits.cpu()
