"""
scripts/predict_email.py

Predict on a single email file using the trained experts and optional fusion layer.

Usage:
    # Rule-based fusion (default)
    python scripts/predict_email.py \
        --email_file samples/test_email.txt \
        --experts_dir artifacts/expert_models_collected

    # With trained fusion
    python scripts/predict_email.py \
        --email_file samples/test_email.txt \
        --experts_dir artifacts/expert_models_collected \
        --fusion_dir artifacts/fusion \
        --use_fusion

    # Save output to file
    python scripts/predict_email.py \
        --email_file samples/test_email.txt \
        --experts_dir artifacts/expert_models_collected \
        --output_file results/prediction.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.logging_utils import configure_root_logger as setup_logging
from src.inference.single_email_predict import predict_from_file


def _parse_args():
    p = argparse.ArgumentParser(
        description="Predict phishing risk for a single email file."
    )
    p.add_argument("--email_file",  required=True, help="Path to .txt or .json email file.")
    p.add_argument("--experts_dir", default=None,
                   help="Root dir containing expert sub-folders (binary_phishing_risk, etc.).")
    p.add_argument("--binary_dir",       default=None)
    p.add_argument("--cyber_context_dir", default=None)
    p.add_argument("--intent_context_dir", default=None)
    p.add_argument("--fusion_dir",  default=None,  help="Fusion artifacts directory.")
    p.add_argument("--use_fusion",  action="store_true",
                   help="Use trained fusion meta-classifier (requires --fusion_dir).")
    p.add_argument("--output_file", default=None,  help="Save prediction JSON to this path.")
    p.add_argument("--device",      default=None,  help="'cuda' or 'cpu' (auto-detect if omitted).")
    return p.parse_args()


def _print_result(result: dict) -> None:
    verdict    = result.get("final_verdict", "unknown").upper()
    risk_score = result.get("final_risk_score", 0.0)
    confidence = result.get("confidence", 0.0)

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  VERDICT:     {verdict}")
    print(f"  Risk Score:  {risk_score:.4f}")
    print(f"  Confidence:  {confidence:.4f}")
    print(sep)

    expert_out = result.get("expert_outputs", {})
    binary = expert_out.get("binary", {})
    if binary:
        print(f"\n  Binary Expert:")
        print(f"    phishing_score:   {binary.get('phishing_score', 0):.4f}")
        print(f"    legitimate_score: {binary.get('legitimate_score', 0):.4f}")
        print(f"    label:            {binary.get('binary_label', '')}")

    cyber = expert_out.get("cyber_context", {})
    if cyber:
        active = cyber.get("active_labels", [])
        print(f"\n  Cyber Context Expert:")
        print(f"    Active labels: {active or '(none)'}")
        print(f"    Context score: {cyber.get('cyber_context_score', 0):.4f}")

    intent = expert_out.get("intent_context", {})
    if intent:
        print(f"\n  Intent Context Expert:")
        print(f"    Intent label:       {intent.get('intent_context_label', '')}")
        print(f"    Intent confidence:  {intent.get('intent_confidence', 0):.4f}")
        print(f"    Attack risk weight: {intent.get('attack_risk_weight', 0):.4f}")

    evidence = result.get("evidence", [])
    if evidence:
        print(f"\n  Evidence:")
        for e in evidence[:6]:
            print(f"    • {e}")

    print(f"\n{sep}\n")


if __name__ == "__main__":
    setup_logging()
    args = _parse_args()

    result = predict_from_file(
        email_file=args.email_file,
        experts_dir=args.experts_dir,
        binary_dir=args.binary_dir,
        cyber_context_dir=args.cyber_context_dir,
        intent_context_dir=args.intent_context_dir,
        fusion_dir=args.fusion_dir,
        use_fusion=args.use_fusion,
        device=args.device,
        output_file=args.output_file,
    )

    _print_result(result)

    if args.output_file:
        print(f"Full prediction JSON saved to: {args.output_file}")
    else:
        print("(Use --output_file to save the full JSON prediction.)")
