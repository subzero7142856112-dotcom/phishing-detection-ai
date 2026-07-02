"""
telegram_bot.py — Phishing Detection Telegram Bot

Setup:
1. pip install python-telegram-bot
2. Create .env file with your token:
   BOT_TOKEN=your_token_here
   EXPERTS_DIR=artifacts/expert_models_collected
   FUSION_DIR=artifacts/fusion
3. Run: python telegram_bot.py

Commands:
    /start  — Welcome message
    /help   — Usage instructions
    /check  — Check an email (then paste the email text)

Or just paste any email text directly — the bot will analyze it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

# Add project root to path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ============================================================
# Configuration — reads from .env or environment variables
# ============================================================
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BOT_TOKEN   = os.getenv("BOT_TOKEN", "")
EXPERTS_DIR = os.getenv("EXPERTS_DIR", "artifacts/expert_models_collected")
FUSION_DIR  = os.getenv("FUSION_DIR",  "artifacts/fusion")
DEVICE      = os.getenv("DEVICE",      None)

if not BOT_TOKEN:
    print("ERROR: BOT_TOKEN not set. Create a .env file with BOT_TOKEN=your_token")
    sys.exit(1)

# ============================================================
# Load the phishing detection system (once at startup)
# ============================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

print("Loading phishing detection system...")

from src.common.logging_utils import configure_root_logger
from src.common.device import get_device
from src.inference.ensemble_runner import EnsembleRunner
from src.inference.single_email_predict import _rule_based_fusion, _format_expert_outputs
from src.inference.explain import generate_evidence
from src.fusion.fusion_predictor import FusionPredictor

configure_root_logger()

_device = get_device() if not DEVICE else DEVICE
_base = Path(EXPERTS_DIR)

_runner = EnsembleRunner.from_dirs(
    binary_dir=str(_base / "binary_phishing_risk"),
    cyber_context_dir=str(_base / "cyber_context"),
    intent_context_dir=str(_base / "intent_context"),
    device=_device,
)

_fusion = None
fusion_path = Path(FUSION_DIR)
if fusion_path.exists():
    try:
        _fusion = FusionPredictor.load(str(fusion_path))
        print(f"Fusion predictor loaded from {FUSION_DIR}")
    except Exception as e:
        print(f"Fusion load failed: {e} — using rule-based")

print("System ready!")

# ============================================================
# Verdict formatting
# ============================================================

VERDICT_EMOJI = {
    "phishing":   "🚨",
    "suspicious": "⚠️",
    "legitimate": "✅",
}

VERDICT_AR = {
    "phishing":   "PHISHING — خطر عالي",
    "suspicious": "SUSPICIOUS — مشبوه",
    "legitimate": "LEGITIMATE — آمن",
}


def analyze_email(text: str) -> str:
    """Run full analysis and return formatted message."""
    try:
        eo = _runner.predict(text)

        if _fusion:
            result = _fusion.predict(eo)
        else:
            result = _rule_based_fusion(eo)

        verdict    = result["final_verdict"]
        risk_score = result["final_risk_score"]
        confidence = result["confidence"]
        fmt        = _format_expert_outputs(eo)
        evidence   = generate_evidence(eo, verdict, risk_score)

        emoji = VERDICT_EMOJI.get(verdict, "❓")
        verdict_text = VERDICT_AR.get(verdict, verdict.upper())

        # Build response
        active = fmt["cyber_context"]["active_labels"]
        cyber_str = ", ".join(active) if active else "none detected"
        intent_lbl = fmt["intent_context"]["intent_context_label"]
        intent_conf = fmt["intent_context"]["intent_confidence"]
        bin_phish = fmt["binary"]["phishing_score"]
        bin_legit = fmt["binary"]["legitimate_score"]

        msg = (
            f"{emoji} *{verdict_text}*

"
            f"📊 *Risk Score:* `{risk_score:.3f}`
"
            f"🎯 *Confidence:* `{confidence:.3f}`

"
            f"━━━━━━━━━━━━━━━━━━━━
"
            f"*Expert Analysis:*

"
            f"🔹 *Binary:* `{bin_phish:.3f}` phishing | `{bin_legit:.3f}` legit
"
            f"🔹 *Cyber signals:* {cyber_str}
"
            f"🔹 *Intent:* {intent_lbl} ({intent_conf:.2f})

"
            f"━━━━━━━━━━━━━━━━━━━━
"
            f"*Evidence:*
"
        )
        for ev in evidence[:4]:
            msg += f"• {ev}
"
        return msg

    except Exception as exc:
        logger.error("Analysis failed: %s", exc)
        return f"❌ Analysis failed: {exc}"


# ============================================================
# Bot handlers
# ============================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "👋 *Phishing Detection Bot*\n\n"
        "أرسل لي أي إيميل وأحلله لك فوراً.\n\n"
        "الأوامر:\n"
        "/help — تعليمات الاستخدام\n"
        "/check — تحليل إيميل\n\n"
        "أو فقط الصق نص الإيميل مباشرة 👇",
        parse_mode="Markdown"
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "📖 *كيفية الاستخدام:*\n\n"
        "1. الصق نص الإيميل كاملاً (الموضوع + المرسل + المحتوى)\n"
        "2. سيحلله النظام خلال ثوانٍ\n\n"
        "📊 *نتائج التحليل:*\n"
        "🚨 PHISHING — إيميل احتيالي خطير\n"
        "⚠️ SUSPICIOUS — مشبوه، راجعه بعناية\n"
        "✅ LEGITIMATE — آمن على الأرجح\n\n"
        "💡 *نصيحة:* كلما أرسلت نصاً أطول وأكثر تفصيلاً، كانت النتائج أدق.",
        parse_mode="Markdown"
    )


async def check_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "📧 الصق نص الإيميل الذي تريد تحليله:",
        parse_mode="Markdown"
    )


async def analyze(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = update.message.text.strip()

    if len(text) < 20:
        await update.message.reply_text(
            "⚠️ النص قصير جداً. أرسل نص الإيميل كاملاً للحصول على تحليل دقيق."
        )
        return

    # Show typing indicator
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action="typing"
    )

    # Analyze
    result_text = analyze_email(text)

    await update.message.reply_text(result_text, parse_mode="Markdown")


# ============================================================
# Main
# ============================================================

def main() -> None:
    app = Application.builder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help",  help_cmd))
    app.add_handler(CommandHandler("check", check_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, analyze))

    print(f"Bot running... (Device: {_device})")
    print("Press Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
