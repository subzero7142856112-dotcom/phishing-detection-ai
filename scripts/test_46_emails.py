"""
scripts/test_46_emails.py

Test the full system on the 46 real labelled emails
and produce a detailed comparison report.

Usage:
    python scripts/test_46_emails.py \
        --input data/test_46_emails.csv \
        --experts_dir artifacts/expert_models_collected \
        --fusion_dir artifacts/fusion
"""

from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path
from collections import Counter

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
from src.common.logging_utils import configure_root_logger, get_logger
from src.common.device import get_device
from src.inference.ensemble_runner import EnsembleRunner
from src.inference.single_email_predict import _rule_based_fusion, _format_expert_outputs
from src.inference.explain import generate_evidence

configure_root_logger()
logger = get_logger(__name__)


def predict_text(text, runner, fusion_predictor=None):
    eo = runner.predict(text)
    if fusion_predictor:
        result = fusion_predictor.predict(eo)
    else:
        result = _rule_based_fusion(eo)
    fmt = _format_expert_outputs(eo)
    evidence = generate_evidence(eo, result["final_verdict"], result["final_risk_score"])
    return result, fmt, evidence


def run_test(input_file, experts_dir, fusion_dir=None, device=None):
    if device is None:
        device = get_device()

    df = pd.read_csv(input_file, encoding="utf-8")
    logger.info("Loaded %d emails for testing", len(df))

    # Load experts
    base = Path(experts_dir)
    runner = EnsembleRunner.from_dirs(
        binary_dir=str(base / "binary_phishing_risk"),
        cyber_context_dir=str(base / "cyber_context"),
        intent_context_dir=str(base / "intent_context"),
        device=device,
    )

    # Load fusion
    fusion_predictor = None
    if fusion_dir and Path(fusion_dir).exists():
        try:
            from src.fusion.fusion_predictor import FusionPredictor
            fusion_predictor = FusionPredictor.load(fusion_dir)
            logger.info("Fusion predictor loaded")
        except Exception as e:
            logger.warning("Fusion load failed: %s", e)

    # Run predictions
    results = []
    correct = 0
    wrong = []

    print(f"\n{'='*70}")
    print(f"  TESTING ON {len(df)} REAL EMAILS")
    print(f"{'='*70}\n")

    for i, row in df.iterrows():
        text = str(row["text"])
        true_label = str(row["true_label"]).lower().strip()

        result, fmt, evidence = predict_text(text, runner, fusion_predictor)

        predicted = result["final_verdict"]
        risk_score = result["final_risk_score"]
        confidence = result["confidence"]

        is_correct = predicted == true_label
        if is_correct:
            correct += 1
            status = "✅"
        else:
            status = "❌"
            wrong.append({
                "email_num": i + 1,
                "true": true_label,
                "predicted": predicted,
                "risk_score": risk_score,
                "text_preview": text[:100],
            })

        print(f"  #{i+1:02d} {status} | True: {true_label:12s} | Predicted: {predicted:12s} | Score: {risk_score:.3f} | Conf: {confidence:.3f}")
        if not is_correct:
            print(f"       ↳ Binary: {fmt['binary']['phishing_score']:.3f} | Cyber: {fmt['cyber_context']['cyber_context_score']:.3f} | Intent: {fmt['intent_context']['intent_context_label']}")
            print(f"       ↳ Text: {text[:100].replace(chr(10),' ')}...")

        results.append({
            "email_num": i + 1,
            "true_label": true_label,
            "predicted": predicted,
            "correct": is_correct,
            "risk_score": risk_score,
            "confidence": confidence,
            "binary_score": fmt["binary"]["phishing_score"],
            "cyber_score": fmt["cyber_context"]["cyber_context_score"],
            "intent_label": fmt["intent_context"]["intent_context_label"],
        })

    # Summary
    total = len(df)
    accuracy = correct / total * 100

    print(f"\n{'='*70}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  Total emails  : {total}")
    print(f"  Correct       : {correct}")
    print(f"  Wrong         : {total - correct}")
    print(f"  Accuracy      : {accuracy:.1f}%")

    # Per-class accuracy
    true_labels = [r["true_label"] for r in results]
    pred_labels = [r["predicted"] for r in results]

    print(f"\n  Per-class breakdown:")
    for cls in ["phishing", "suspicious", "legitimate"]:
        cls_total = sum(1 for t in true_labels if t == cls)
        cls_correct = sum(1 for t, p in zip(true_labels, pred_labels) if t == cls and p == cls)
        if cls_total > 0:
            print(f"    {cls:12s}: {cls_correct}/{cls_total} ({100*cls_correct/cls_total:.0f}%)")

    if wrong:
        print(f"\n  ❌ Wrong predictions ({len(wrong)}):")
        for w in wrong:
            print(f"    #{w['email_num']:02d}: True={w['true']:12s} → Predicted={w['predicted']:12s} (score={w['risk_score']:.3f})")
            print(f"         {w['text_preview'].replace(chr(10),' ')[:80]}...")

    print(f"\n{'='*70}\n")

    # Save results
    out = Path(input_file).parent / "test_results_46.csv"
    pd.DataFrame(results).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"  Full results saved to: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--experts_dir", required=True)
    p.add_argument("--fusion_dir", default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    run_test(
        input_file=args.input,
        experts_dir=args.experts_dir,
        fusion_dir=args.fusion_dir,
        device=args.device,
    )
