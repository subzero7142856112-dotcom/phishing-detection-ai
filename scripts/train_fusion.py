"""
scripts/train_fusion.py

Train the fusion meta-classifier on a pre-built fusion dataset.

Usage:
    python scripts/train_fusion.py \
        --input data/fusion/fusion_train.csv \
        --output artifacts/fusion \
        [--model auto|lr|xgb|rf] \
        [--cv 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.logging_utils import configure_root_logger as setup_logging
from src.fusion.train_fusion import train_fusion


def _parse_args():
    p = argparse.ArgumentParser(description="Train the fusion meta-classifier.")
    p.add_argument("--input",    required=True)
    p.add_argument("--output",   required=True)
    p.add_argument("--model",    default="auto", choices=["auto", "lr", "xgb", "rf"])
    p.add_argument("--cv",       type=int, default=5)
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--threshold_phishing",   type=float, default=0.70)
    p.add_argument("--threshold_suspicious", type=float, default=0.40)
    return p.parse_args()


if __name__ == "__main__":
    setup_logging()
    args = _parse_args()
    metrics = train_fusion(
        input_file=args.input,
        output_dir=args.output,
        model_type=args.model,
        n_splits=args.cv,
        random_state=args.seed,
        threshold_phishing=args.threshold_phishing,
        threshold_suspicious=args.threshold_suspicious,
    )
    import json
    print(json.dumps(metrics, indent=2))
