"""
train_cyber_context.py — Training script for the Cybersecurity Context Expert.

Uses BCEWithLogitsLoss for multilabel classification.

Usage:
    python -m src.training.train_cyber_context --config configs/expert_cyber_context.yaml
    python -m src.training.train_cyber_context --config configs/expert_cyber_context.yaml --resume auto
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

from src.common.config import get, load_expert_config
from src.common.device import device_info, get_device, is_bf16_safe, is_fp16_safe
from src.common.json_utils import save_json
from src.common.logging_utils import configure_root_logger, get_logger
from src.common.paths import ensure_dir, resolve_path
from src.common.seed import set_seed
from src.data.cleaners import clean_dataframe
from src.data.label_mapping import build_multilabel_label_mapping, normalize_multilabel_columns
from src.data.load_any_dataset import load_dataset_from_config
from src.data.report_generator import generate_dataset_report, print_report_summary
from src.data.schema_resolver import resolve_all_fields
from src.data.splitters import save_splits, split_dataframe
from src.data.text_builder import build_text_column
from src.models.expert_multilabel import make_multilabel_dataset
from src.models.modernbert_factory import (
    load_model_for_multilabel,
    load_tokenizer,
    resolve_model_path,
)
from src.training.callbacks import LogMetricsCallback
from src.training.checkpoint_utils import get_resume_checkpoint, save_training_args_snapshot
from src.training.metrics import compute_multilabel_metrics, make_multilabel_compute_metrics

configure_root_logger()
logger = get_logger(__name__)


class MultilabelTrainer(Trainer):
    """
    Custom Trainer that uses BCEWithLogitsLoss for multilabel classification.
    """

    def __init__(self, *args, pos_weight=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self.pos_weight is not None:
            pw = torch.tensor(self.pos_weight, dtype=torch.float32, device=logits.device)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            loss_fn = nn.BCEWithLogitsLoss()

        loss = loss_fn(logits, labels.float())
        return (loss, outputs) if return_outputs else loss


def prepare_data(cfg: dict) -> tuple:
    """Load, clean, label-normalize, build text, and split the dataset."""
    logger.info("=== Cyber Context Data Preparation ===")

    df_raw = load_dataset_from_config(cfg)
    logger.info(f"Raw dataset: {len(df_raw)} rows × {len(df_raw.columns)} cols")

    schema_cfg = cfg.get("dataset_schema", {})
    resolved = resolve_all_fields(df_raw, schema_cfg, task_type="multilabel")
    body_col = resolved["body"]

    cleaning_cfg = cfg.get("cleaning", {})
    clean_df, rejected_clean = clean_dataframe(df_raw, body_col, cleaning_cfg)

    # Resolve multilabel columns
    all_labels = cfg["labels"]["all_labels"]
    label_mode = schema_cfg.get("label_mode") or schema_cfg.get("required", {}).get("label_mode", "columns")
    label_list_col = resolved.get("label_list_column")
    label_json_col = resolved.get("label_json_column")

    # For "columns" mode, build per-label resolved map
    from src.data.schema_resolver import resolve_column
    label_col_map = {}
    if label_mode == "columns":
        for lbl in all_labels:
            label_col_map[lbl] = resolve_column(lbl, clean_df)

    clean_df, rejected_labels = normalize_multilabel_columns(
        clean_df,
        all_labels=all_labels,
        label_mode=label_mode,
        label_col_map=label_col_map,
        label_list_column=label_list_col,
        label_json_column=label_json_col,
    )
    all_rejected = pd.concat([rejected_clean, rejected_labels], ignore_index=True)

    template_cfg = cfg.get("text_template", {})
    clean_df = build_text_column(
        clean_df,
        resolved,
        use_template=template_cfg.get("use_template", True),
        fields_order=template_cfg.get("fields_order"),
        output_col="input_text",
    )

    processed_dir = resolve_path(cfg["paths"]["processed_data"])
    ensure_dir(processed_dir)
    rejected_dir = resolve_path(cfg["paths"]["rejected_data"])
    ensure_dir(rejected_dir)
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    ensure_dir(reports_dir)

    clean_df.to_csv(processed_dir / "processed.csv", index=False, encoding="utf-8")
    if not all_rejected.empty:
        all_rejected.to_csv(rejected_dir / "rejected.csv", index=False, encoding="utf-8")

    report = generate_dataset_report(
        raw_df=df_raw,
        clean_df=clean_df,
        rejected_df=all_rejected,
        resolved_columns=resolved,
        label_col=None,
        expert_name="cyber_context",
        output_path=str(reports_dir / "dataset_report.json"),
    )
    print_report_summary(report)

    split_cfg = cfg.get("splitting", {})
    train_df, val_df, test_df = split_dataframe(
        clean_df,
        test_size=split_cfg.get("test_size", 0.15),
        val_size=split_cfg.get("val_size", 0.15),
        stratify_col=None,  # Multilabel stratification is complex
        random_state=split_cfg.get("random_state", 42),
    )

    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    save_splits(
        {"train": train_df, "val": val_df, "test": test_df},
        str(splits_dir),
        prefix="cyber_context",
    )

    return train_df, val_df, test_df, resolved, all_labels


def run_training(cfg: dict, resume: str = "none") -> None:
    train_cfg = cfg.get("training", {})
    seed = train_cfg.get("seed", 42)
    set_seed(seed)

    device = get_device(prefer_cuda=True)
    logger.info(f"Device: {device_info(device)}")

    train_df, val_df, test_df, resolved, all_labels = prepare_data(cfg)

    model_path = resolve_model_path(cfg)
    max_length = train_cfg.get("max_length", 512)
    tokenizer = load_tokenizer(model_path, max_length=max_length)

    num_labels = len(all_labels)
    label_mapping = build_multilabel_label_mapping(all_labels)
    final_model_dir = resolve_path(cfg["paths"]["output_model_dir"])
    ensure_dir(final_model_dir)
    save_json(label_mapping, final_model_dir / "label_mapping.json")

    # Save per-label thresholds
    thresholds = cfg["labels"].get("thresholds", {l: 0.5 for l in all_labels})
    save_json(thresholds, final_model_dir / "thresholds.json")

    model = load_model_for_multilabel(model_path, num_labels=num_labels)
    model.config.label2id = label_mapping["label2id"]
    model.config.id2label = label_mapping["id2label"]

    train_dataset = make_multilabel_dataset(train_df, tokenizer, max_length, all_labels=all_labels)
    val_dataset = make_multilabel_dataset(val_df, tokenizer, max_length, all_labels=all_labels)
    test_dataset = make_multilabel_dataset(test_df, tokenizer, max_length, all_labels=all_labels)

    output_dir = resolve_path(cfg["paths"]["checkpoint_dir"])
    ensure_dir(output_dir)

    use_fp16 = train_cfg.get("fp16", True) and is_fp16_safe(device)
    use_bf16 = train_cfg.get("bf16", False) and is_bf16_safe(device)
    if use_bf16:
        use_fp16 = False

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=train_cfg.get("num_epochs", 3),
        per_device_train_batch_size=train_cfg.get("train_batch_size", 2),
        per_device_eval_batch_size=train_cfg.get("eval_batch_size", 4),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=float(train_cfg.get("learning_rate", 2e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.1)),
        fp16=use_fp16,
        bf16=use_bf16,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=train_cfg.get("save_total_limit", 3),
        logging_steps=train_cfg.get("logging_steps", 100),
        load_best_model_at_end=train_cfg.get("load_best_model_at_end", True),
        metric_for_best_model=train_cfg.get("metric_for_best_model", "micro_f1"),
        greater_is_better=train_cfg.get("greater_is_better", True),
        seed=seed,
        dataloader_num_workers=train_cfg.get("dataloader_num_workers", 0),
        report_to=train_cfg.get("report_to", "none"),
        remove_unused_columns=False,  # CRITICAL for multilabel
    )

    save_training_args_snapshot(
        training_args.to_dict(), final_model_dir, "training_config.yaml"
    )

    checkpoint_dir = resolve_path(cfg["paths"]["checkpoint_dir"])
    resume_ckpt = get_resume_checkpoint(checkpoint_dir, resume_mode=resume)

    # pos_weight for class imbalance
    pos_weight_cfg = train_cfg.get("pos_weight", None)

    trainer = MultilabelTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=make_multilabel_compute_metrics(all_labels, thresholds),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=train_cfg.get("early_stopping_patience", 3)
            ),
            LogMetricsCallback(str(final_model_dir), expert_name="cyber_context"),
        ],
        pos_weight=pos_weight_cfg,
    )

    logger.info("=== Starting Cyber Context Training ===")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    logger.info(f"Saving final model to {final_model_dir}")
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    # Evaluate on test
    logger.info("=== Evaluating on Test Set ===")
    test_results = trainer.predict(test_dataset)
    logits = test_results.predictions
    true_labels = test_results.label_ids

    probs = torch.sigmoid(torch.tensor(logits, dtype=torch.float32)).numpy()
    preds = np.zeros_like(probs, dtype=int)
    for i, lbl in enumerate(all_labels):
        preds[:, i] = (probs[:, i] >= thresholds.get(lbl, 0.5)).astype(int)

    test_metrics = compute_multilabel_metrics(true_labels, preds, label_names=all_labels)
    save_json(test_metrics, final_model_dir / "test_metrics.json")
    logger.info(
        f"Test metrics: micro_F1={test_metrics['micro_f1']:.4f}, "
        f"macro_F1={test_metrics['macro_f1']:.4f}"
    )

    logger.info(f"Cyber Context expert training complete. Model saved: {final_model_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train Cybersecurity Context Expert")
    parser.add_argument("--config", required=True, help="Path to expert config YAML")
    parser.add_argument("--resume", default="none")
    args = parser.parse_args()

    cfg = load_expert_config(args.config)
    run_training(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
