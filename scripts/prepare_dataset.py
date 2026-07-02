"""
scripts/prepare_dataset.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.config import load_expert_config
from src.common.logging_utils import configure_root_logger, get_logger
from src.common.seed import set_seed
from src.data.load_any_dataset import load_dataset_from_config
from src.data.cleaners import clean_dataframe
from src.data.label_mapping import normalize_binary_labels
from src.data.splitters import split_dataframe, save_splits
from src.data.report_generator import generate_dataset_report

configure_root_logger()
logger = get_logger(__name__)


def prepare(config_path: str) -> None:
    cfg = load_expert_config(config_path)
    seed = cfg.get("training", {}).get("seed", 42)
    set_seed(seed)

    expert_type = cfg.get("expert", {}).get("task_type", "binary")
    logger.info("Preparing dataset for expert: %s", expert_type)

    df = load_dataset_from_config(cfg)
    logger.info("Loaded: %d rows", len(df))

    clean_cfg = cfg.get("cleaning", {})
    text_col = df.columns[0] if "cleaned_text" not in df.columns else "cleaned_text"
    # اكتشف عمود النص
    for col in ["text", "body", "email_body", "message", "cleaned_text"]:
        if col in df.columns:
            text_col = col
            break
    df, rejected_clean = clean_dataframe(df, text_col, clean_cfg)
    logger.info("After cleaning: %d rows (%d rejected)", len(df), len(rejected_clean))

    label_cfg = cfg.get("labels", {})
    label_col = "label"
    for col in ["label", "labels", "target", "class", "type", "Email Type", "email_type"]:
        if col in df.columns:
            label_col = col
            break
    df, rejected_labels = normalize_binary_labels(df, label_col, label_cfg)
    label_mapping = {"phishing": 1, "legitimate": 0}
    logger.info("After label norm: %d rows (%d rejected)", len(df), len(rejected_labels))

    split_cfg = cfg.get("splitting", {})
    train_df, val_df, test_df = split_dataframe(
        df,
        test_size=split_cfg.get("test_size", 0.15),
        val_size=split_cfg.get("val_size", 0.15),
        stratify_col="label_normalized",
        random_state=split_cfg.get("random_state", 42),
    )
    splits = {"train": train_df, "val": val_df, "test": test_df}

    splits_dir = Path(cfg.get("paths", {}).get("splits_dir", "data/splits/binary"))
    save_splits(splits, splits_dir)
    logger.info("Splits saved to %s", splits_dir)

    model_dir = Path(cfg.get("paths", {}).get("output_model_dir", "artifacts/expert_models/binary_phishing_risk"))
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "label_mapping.json").write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")

    reports_dir = Path(cfg.get("paths", {}).get("reports_dir", "data/reports/binary"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    generate_dataset_report(
        raw_df=df,
        clean_df=df,
        rejected_df=rejected_labels,
        resolved_columns={},
        label_col="label_normalized",
        expert_name=cfg.get("expert", {}).get("name", "binary"),
        output_path=str(reports_dir / "dataset_report.json"),
    )

    logger.info("Dataset preparation complete.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    prepare(args.config)
