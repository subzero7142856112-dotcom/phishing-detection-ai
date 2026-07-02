"""
expert_multilabel.py — Dataset and collator for Cybersecurity Context Expert.
Uses BCEWithLogitsLoss (sigmoid, not softmax).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


class CyberContextDataset(Dataset):
    """
    PyTorch Dataset for multilabel cybersecurity context classification.

    Expects df to have:
      - input_text column (built by text_builder)
      - label_urgency, label_fear, ... columns (12 binary columns)
    """

    LABEL_NAMES = [
        "urgency", "fear", "authority_pressure", "trust_building",
        "generic_greeting", "call_to_action", "confidentiality_pressure",
        "credential_theft", "bec", "brand_impersonation",
        "sender_spoofing", "email_security_language",
    ]

    def __init__(
        self,
        texts: List[str],
        labels: Optional[List[List[float]]] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        max_length: int = 512,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }
        if "token_type_ids" in encoding:
            item["token_type_ids"] = encoding["token_type_ids"].squeeze(0)
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item


def make_multilabel_dataset(
    df: Any,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    text_col: str = "input_text",
    all_labels: Optional[List[str]] = None,
    inference_mode: bool = False,
) -> CyberContextDataset:
    """Build CyberContextDataset from a DataFrame."""
    import pandas as pd

    if all_labels is None:
        all_labels = CyberContextDataset.LABEL_NAMES

    texts = df[text_col].fillna("").tolist()
    labels = None

    if not inference_mode:
        label_matrix = []
        for _, row in df.iterrows():
            row_labels = []
            for lbl in all_labels:
                col = f"label_{lbl}"
                if col in df.columns:
                    row_labels.append(float(row[col]))
                else:
                    row_labels.append(0.0)
            label_matrix.append(row_labels)
        labels = label_matrix

    return CyberContextDataset(
        texts=texts,
        labels=labels,
        tokenizer=tokenizer,
        max_length=max_length,
    )
