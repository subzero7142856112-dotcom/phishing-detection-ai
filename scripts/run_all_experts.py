"""
scripts/run_all_experts.py

Run all available expert models on a dataset and save per-row predictions.
Useful for building the fusion training dataset or evaluating the ensemble.

Usage:
    python scripts/run_all_experts.py \
        --input data/validation/final_validation.csv \
        --experts_dir artifacts/expert_models_collected \
        --output data/fusion/fusion_train.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.logging_utils import configure_root_logger as setup_logging
from src.fusion.build_fusion_dataset import build_fusion_dataset


def _parse_args():
    p = argparse.ArgumentParser(
        description="Run all experts on a dataset and save fusion-ready features."
    )
    p.add_argument("--input",       required=True, help="Input CSV/JSONL file.")
    p.add_argument("--experts_dir", required=True, help="Collected experts root directory.")
    p.add_argument("--output",      required=True, help="Output fusion CSV path.")
    p.add_argument("--label_col",   default=None)
    p.add_argument("--text_col",    default=None)
    p.add_argument("--body_col",    default=None)
    p.add_argument("--subject_col", default=None)
    p.add_argument("--batch_size",  type=int, default=16)
    p.add_argument("--device",      default=None)
    return p.parse_args()


if __name__ == "__main__":
    setup_logging()
    args = _parse_args()
    build_fusion_dataset(
        input_file=args.input,
        experts_dir=args.experts_dir,
        output_file=args.output,
        label_col=args.label_col,
        text_col=args.text_col,
        body_col=args.body_col,
        subject_col=args.subject_col,
        batch_size=args.batch_size,
        device=args.device,
    )
