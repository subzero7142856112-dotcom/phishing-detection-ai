"""
train_binary.py — Training script for the Binary Phishing Risk Expert.

Usage:
    python -m src.training.train_binary --config configs/expert_binary.yaml
    python -m src.training.train_binary --config configs/expert_binary.yaml --resume auto
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is in sys.path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.common.config import get, load_expert_config
from src.common.device import device_info, get_device, is_bf16_safe, is_fp16_safe
from src.common.json_utils import save_json
from src.common.logging_utils import configure_root_logger, get_logger
from src.common.paths import ensure_dir, project_root, resolve_path
from src.common.seed import set_seed
from src.data.cleaners import clean_dataframe
from src.data.label_mapping import build_binary_label_mapping, normalize_binary_labels
from src.data.load_any_dataset import load_dataset_from_config
from src.data.report_generator import generate_dataset_report, print_report_summary
from src.data.schema_resolver import resolve_all_fields
from src.data.splitters import save_splits, split_dataframe
from src.data.text_builder import build_text_column
from src.models.expert_binary import make_binary_dataset
from src.models.modernbert_factory import load_model_for_binary, load_tokenizer, resolve_model_path
from src.training.callbacks import LogMetricsCallback
from src.training.checkpoint_utils import get_resume_checkpoint, save_training_args_snapshot
from src.training.metrics import (
    compute_binary_metrics,
    make_binary_compute_metrics,
)

configure_root_logger()
logger = get_logger(__name__)


def prepare_data(cfg: dict) -> tuple:
    """Load, clean, label-normalize, build text, and split the dataset."""
    logger.info("=== Data Preparation ===")

    # Load raw dataset
    df_raw = load_dataset_from_config(cfg)
    logger.info(f"Raw dataset: {len(df_raw)} rows × {len(df_raw.columns)} cols")

    # Resolve column mapping
    schema_cfg = cfg.get("dataset_schema", {})
    resolved = resolve_all_fields(df_raw, schema_cfg, task_type="binary")
    body_col = resolved["body"]
    label_col = resolved["label"]

    # Clean text
    cleaning_cfg = cfg.get("cleaning", {})
    clean_df, rejected_clean = clean_dataframe(df_raw, body_col, cleaning_cfg)

    # Normalize labels
    labels_cfg = cfg.get("labels", {})
    clean_df, rejected_labels = normalize_binary_labels(clean_df, label_col, labels_cfg)
    all_rejected = pd.concat([rejected_clean, rejected_labels], ignore_index=True)

    # Build template text
    template_cfg = cfg.get("text_template", {})
    clean_df = build_text_column(
        clean_df,
        resolved,
        use_template=template_cfg.get("use_template", True),
        fields_order=template_cfg.get("fields_order"),
        output_col="input_text",
    )

    # Save reports
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    ensure_dir(reports_dir)
    processed_dir = resolve_path(cfg["paths"]["processed_data"])
    ensure_dir(processed_dir)
    rejected_dir = resolve_path(cfg["paths"]["rejected_data"])
    ensure_dir(rejected_dir)

    clean_df.to_csv(processed_dir / "processed.csv", index=False, encoding="utf-8")
    if not all_rejected.empty:
        all_rejected.to_csv(rejected_dir / "rejected.csv", index=False, encoding="utf-8")
        logger.info(f"Saved {len(all_rejected)} rejected rows → {rejected_dir / 'rejected.csv'}")

    report = generate_dataset_report(
        raw_df=df_raw,
        clean_df=clean_df,
        rejected_df=all_rejected,
        resolved_columns=resolved,
        label_col="normalized_label",
        expert_name="binary_phishing_risk",
        output_path=str(reports_dir / "dataset_report.json"),
    )
    print_report_summary(report)

    # Split
    split_cfg = cfg.get("splitting", {})
    train_df, val_df, test_df = split_dataframe(
        clean_df,
        test_size=split_cfg.get("test_size", 0.15),
        val_size=split_cfg.get("val_size", 0.15),
        stratify_col="normalized_label" if split_cfg.get("stratify", True) else None,
        random_state=split_cfg.get("random_state", 42),
    )

    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    save_splits(
        {"train": train_df, "val": val_df, "test": test_df},
        str(splits_dir),
        prefix="binary",
    )

    return train_df, val_df, test_df, resolved


def run_training(cfg: dict, resume: str = "none") -> None:
    """Full training pipeline."""
    train_cfg = cfg.get("training", {})
    seed = train_cfg.get("seed", 42)
    set_seed(seed)

    device = get_device(prefer_cuda=True)
    logger.info(f"Device: {device_info(device)}")

    # Prepare data
    train_df, val_df, test_df, resolved = prepare_data(cfg)

    # Load model
    model_path = resolve_model_path(cfg)
    max_length = train_cfg.get("max_length", 512)
    tokenizer = load_tokenizer(model_path, max_length=max_length)

    labels_cfg = cfg.get("labels", {})
    label_mapping = build_binary_label_mapping(labels_cfg)
    save_json(label_mapping, resolve_path(cfg["paths"]["output_model_dir"]) / "label_mapping.json")

    model = load_model_for_binary(
        model_path,
        num_labels=2,
    )
    model.config.label2id = label_mapping["label2id"]
    model.config.id2label = label_mapping["id2label"]

    # Build torch datasets
    train_dataset = make_binary_dataset(train_df, tokenizer, max_length)
    val_dataset = make_binary_dataset(val_df, tokenizer, max_length)
    test_dataset = make_binary_dataset(test_df, tokenizer, max_length)

    # Training arguments
    output_dir = resolve_path(cfg["paths"]["checkpoint_dir"])
    final_model_dir = resolve_path(cfg["paths"]["output_model_dir"])
    ensure_dir(output_dir)
    ensure_dir(final_model_dir)

    # Determine fp16/bf16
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
        metric_for_best_model=train_cfg.get("metric_for_best_model", "f1"),
        greater_is_better=train_cfg.get("greater_is_better", True),
        seed=seed,
        dataloader_num_workers=train_cfg.get("dataloader_num_workers", 0),
        report_to=train_cfg.get("report_to", "none"),
        remove_unused_columns=True,
    )

    save_training_args_snapshot(
        training_args.to_dict(), final_model_dir, "training_config.yaml"
    )

    # Resume checkpoint
    checkpoint_dir = resolve_path(cfg["paths"]["checkpoint_dir"])
    resume_ckpt = get_resume_checkpoint(checkpoint_dir, resume_mode=resume)
    if resume_ckpt:
        logger.info(f"Resuming from checkpoint: {resume_ckpt}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=make_binary_compute_metrics(),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=train_cfg.get("early_stopping_patience", 3)
            ),
            LogMetricsCallback(str(final_model_dir), expert_name="binary"),
        ],
    )

    logger.info("=== Starting Training ===")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    # Save final model
    logger.info(f"Saving final model to {final_model_dir}")
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    # Evaluate on test set
    logger.info("=== Evaluating on Test Set ===")
    test_results = trainer.predict(test_dataset)
    logits = test_results.predictions
    true_labels = test_results.label_ids

    import torch
    import torch.nn.functional as F
    probs = F.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
    preds = np.argmax(logits, axis=-1)

    test_metrics = compute_binary_metrics(true_labels, preds, probs=probs[:, 1])
    save_json(test_metrics, final_model_dir / "test_metrics.json")
    logger.info(f"Test metrics: F1={test_metrics['f1']:.4f}, "
                f"Precision={test_metrics['precision']:.4f}, "
                f"Recall={test_metrics['recall']:.4f}")

    # Save thresholds
    thresholds = cfg.get("thresholds", {"phishing": 0.5})
    save_json(thresholds, final_model_dir / "thresholds.json")

    logger.info(f"Binary expert training complete. Model saved: {final_model_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train Binary Phishing Risk Expert")
    parser.add_argument("--config", required=True, help="Path to expert config YAML")
    parser.add_argument(
        "--resume",
        default="none",
        help="Resume mode: 'auto' | 'none' | path to checkpoint",
    )
    args = parser.parse_args()

    cfg = load_expert_config(args.config)
    run_training(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
