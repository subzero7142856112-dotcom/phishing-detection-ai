"""
scripts/rebuild_fusion_with_hard_cases.py

1. يشغّل الـ 3 experts على الـ 46 hard emails
2. يدمج النتائج مع fusion_train.csv الحالي
3. يعيد تدريب الـ Fusion Layer

Usage:
    python scripts/rebuild_fusion_with_hard_cases.py ^
        --hard_emails data/hard_46_for_fusion.csv ^
        --existing_fusion data/fusion/fusion_train.csv ^
        --experts_dir artifacts/expert_models_collected ^
        --output_fusion data/fusion/fusion_train_v2.csv ^
        --output_model artifacts/fusion_v2
"""

from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
from src.common.logging_utils import configure_root_logger, get_logger
from src.common.device import get_device
from src.inference.ensemble_runner import EnsembleRunner
from src.fusion.build_fusion_dataset import ensemble_output_to_features
from src.fusion.train_fusion import train_fusion

configure_root_logger()
logger = get_logger(__name__)


def run(hard_emails, existing_fusion, experts_dir, output_fusion, output_model, device=None):
    if device is None:
        device = get_device()

    # Load hard emails
    hard_df = pd.read_csv(hard_emails, encoding="utf-8")
    logger.info("Hard emails loaded: %d rows", len(hard_df))

    # Load experts
    base = Path(experts_dir)
    runner = EnsembleRunner.from_dirs(
        binary_dir=str(base / "binary_phishing_risk"),
        cyber_context_dir=str(base / "cyber_context"),
        intent_context_dir=str(base / "intent_context"),
        device=device,
    )

    # Run inference on hard emails
    logger.info("Running inference on hard emails...")
    texts = hard_df["text"].fillna("").astype(str).tolist()
    true_labels = hard_df["label"].tolist()

    ensemble_outputs = runner.predict_batch(texts, batch_size=8)

    # Build feature rows
    hard_rows = []
    for eo, label in zip(ensemble_outputs, true_labels):
        feats = ensemble_output_to_features(eo)
        feats["final_label"] = label
        feats["intent_label"] = eo.get("intent_context", {}).get("intent_context_label", "")
        hard_rows.append(feats)

    hard_feat_df = pd.DataFrame(hard_rows)
    logger.info("Hard email features built: %d rows", len(hard_feat_df))

    # Load existing fusion dataset
    existing_df = pd.read_csv(existing_fusion, encoding="utf-8", low_memory=False)
    logger.info("Existing fusion dataset: %d rows", len(existing_df))

    # Combine
    combined = pd.concat([existing_df, hard_feat_df], ignore_index=True)
    logger.info("Combined fusion dataset: %d rows", len(combined))

    # Save
    out_path = Path(output_fusion)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("Saved combined fusion dataset to %s", output_fusion)

    # Retrain fusion
    logger.info("Retraining Fusion Layer...")
    metrics = train_fusion(
        input_file=output_fusion,
        output_dir=output_model,
        model_type="auto",
        n_splits=5,
        random_state=42,
    )

    logger.info("Fusion retrained!")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hard_emails",      required=True)
    p.add_argument("--existing_fusion",  required=True)
    p.add_argument("--experts_dir",      required=True)
    p.add_argument("--output_fusion",    required=True)
    p.add_argument("--output_model",     required=True)
    p.add_argument("--device",           default=None)
    args = p.parse_args()

    run(
        hard_emails=args.hard_emails,
        existing_fusion=args.existing_fusion,
        experts_dir=args.experts_dir,
        output_fusion=args.output_fusion,
        output_model=args.output_model,
        device=args.device,
    )
