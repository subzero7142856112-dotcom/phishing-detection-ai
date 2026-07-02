"""
expert_runner.py — Load and run a single trained expert model.

Handles all three task types: binary, multilabel, multiclass.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.common.device import get_device
from src.common.json_utils import load_json
from src.common.logging_utils import get_logger
from src.models.modernbert_factory import load_tokenizer
from src.models.prediction_utils import (
    binary_predict,
    multilabel_predict,
    multiclass_predict,
    run_inference_batch,
)

logger = get_logger(__name__)


class ExpertRunner:
    """
    Wrapper that loads a trained expert model and exposes a predict() method.

    Automatically reads label_mapping.json, thresholds.json, risk_weights.json
    from the model directory.
    """

    def __init__(
        self,
        model_dir: str | Path,
        task_type: str,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.task_type = task_type
        self.device = device or get_device()

        self._load_artifacts()
        self._load_model()

    def _load_artifacts(self) -> None:
        """Load label mappings, thresholds, risk weights from model dir."""
        label_mapping = load_json(self.model_dir / "label_mapping.json")
        if label_mapping is None:
            raise FileNotFoundError(
                f"label_mapping.json not found in {self.model_dir}"
            )
        self.label_mapping = label_mapping
        self.all_labels = label_mapping.get("labels") or [
            label_mapping["id2label"][str(i)]
            for i in range(len(label_mapping.get("id2label", {})))
        ]
        self.num_labels = len(self.all_labels)

        # Thresholds (multilabel)
        thresholds_path = self.model_dir / "thresholds.json"
        self.thresholds = load_json(thresholds_path) or {l: 0.5 for l in self.all_labels}

        # Risk weights (intent context)
        risk_weights_path = self.model_dir / "risk_weights.json"
        risk_data = load_json(risk_weights_path) or {}
        self.attack_risk_weights = risk_data.get("attack_risk_weights", {})
        self.legit_context_weights = risk_data.get("legit_context_weights", {})

    def _load_model(self) -> None:
        """Load model and tokenizer."""
        from src.models.modernbert_factory import load_trained_model
        self.model, self.tokenizer = load_trained_model(
            str(self.model_dir),
            task_type=self.task_type,
            num_labels=self.num_labels,
        )
        self.model.to(self.device)
        self.model.eval()
        logger.info(
            f"Loaded {self.task_type} expert from {self.model_dir} "
            f"({self.num_labels} labels) on {self.device}"
        )

    @torch.no_grad()
    def predict_text(self, text: str, max_length: int = 512) -> Dict[str, Any]:
        """
        Run inference on a single text string.

        Returns task-specific prediction dict.
        """
        encoding = self.tokenizer(
            text,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        token_type_ids = encoding.get("token_type_ids")

        logits = run_inference_batch(
            self.model, input_ids, attention_mask, token_type_ids, device=self.device
        )[0]  # Take first (and only) row

        if self.task_type == "binary":
            return binary_predict(logits)
        elif self.task_type == "multilabel":
            return multilabel_predict(logits, self.all_labels, self.thresholds)
        elif self.task_type == "multiclass":
            return multiclass_predict(
                logits,
                self.all_labels,
                self.attack_risk_weights,
                self.legit_context_weights,
            )
        else:
            raise ValueError(f"Unknown task_type: {self.task_type}")

    @torch.no_grad()
    def predict_batch(
        self, texts: List[str], max_length: int = 512, batch_size: int = 8
    ) -> List[Dict[str, Any]]:
        """Run inference on a list of texts."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i: i + batch_size]
            encodings = self.tokenizer(
                batch_texts,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = encodings["input_ids"]
            attention_mask = encodings["attention_mask"]
            token_type_ids = encodings.get("token_type_ids")

            batch_logits = run_inference_batch(
                self.model, input_ids, attention_mask, token_type_ids, device=self.device
            )

            for j in range(batch_logits.shape[0]):
                logit = batch_logits[j]
                if self.task_type == "binary":
                    results.append(binary_predict(logit))
                elif self.task_type == "multilabel":
                    results.append(multilabel_predict(logit, self.all_labels, self.thresholds))
                elif self.task_type == "multiclass":
                    results.append(
                        multiclass_predict(
                            logit,
                            self.all_labels,
                            self.attack_risk_weights,
                            self.legit_context_weights,
                        )
                    )
        return results
