"""
expert_multiclass.py — Dataset for Intent and Legitimate Context Expert.
Uses CrossEntropyLoss (softmax, single-label).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


class IntentContextDataset(Dataset):
    """
    PyTorch Dataset for multiclass intent/context classification.

    Expects df to have:
      - input_text column (built by text_builder)
      - label_id column (0..N-1)
    """

    def __init__(
        self,
        texts: List[str],
        labels: Optional[List[int]] = None,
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
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def make_multiclass_dataset(
    df: Any,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    text_col: str = "input_text",
    label_col: str = "label_id",
    inference_mode: bool = False,
) -> IntentContextDataset:
    """Build IntentContextDataset from a DataFrame."""
    texts = df[text_col].fillna("").tolist()
    labels = None
    if not inference_mode and label_col in df.columns:
        labels = df[label_col].astype(int).tolist()

    return IntentContextDataset(
        texts=texts,
        labels=labels,
        tokenizer=tokenizer,
        max_length=max_length,
    )
