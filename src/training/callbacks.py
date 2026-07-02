"""
callbacks.py — Custom HuggingFace Trainer callbacks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from src.common.logging_utils import get_logger

logger = get_logger(__name__)


class LogMetricsCallback(TrainerCallback):
    """
    Callback that saves evaluation metrics to a JSON file after each evaluation.
    """

    def __init__(self, output_dir: str, expert_name: str = "expert") -> None:
        self.output_dir = Path(output_dir)
        self.expert_name = expert_name
        self.history: list = []

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: Dict[str, Any] = None,
        **kwargs,
    ) -> None:
        if metrics:
            entry = {
                "step": state.global_step,
                "epoch": state.epoch,
                **metrics,
            }
            self.history.append(entry)
            out_path = self.output_dir / f"{self.expert_name}_training_metrics.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2)
            logger.debug(f"Metrics saved to {out_path}")

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        logger.info(
            f"Training complete for {self.expert_name}. "
            f"Total steps: {state.global_step}"
        )


class EarlyStoppingOnMetric(TrainerCallback):
    """
    Early stopping callback (wraps transformers EarlyStoppingCallback logic).
    Uses the 'metric_for_best_model' from TrainingArguments.
    Note: Transformers' built-in EarlyStoppingCallback handles this well.
    This callback is an alternative for custom logic.
    """

    def __init__(self, patience: int = 3, greater_is_better: bool = True) -> None:
        self.patience = patience
        self.greater_is_better = greater_is_better
        self.best_score = None
        self.no_improve_count = 0

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: Dict[str, Any] = None,
        **kwargs,
    ) -> None:
        if metrics is None:
            return
        metric_key = f"eval_{args.metric_for_best_model}"
        score = metrics.get(metric_key)
        if score is None:
            return

        if self.best_score is None:
            self.best_score = score
            return

        improved = (score > self.best_score) if self.greater_is_better else (score < self.best_score)
        if improved:
            self.best_score = score
            self.no_improve_count = 0
        else:
            self.no_improve_count += 1
            logger.info(
                f"No improvement in {metric_key} for {self.no_improve_count}/{self.patience} evaluations."
            )
            if self.no_improve_count >= self.patience:
                logger.info("Early stopping triggered.")
                control.should_training_stop = True
