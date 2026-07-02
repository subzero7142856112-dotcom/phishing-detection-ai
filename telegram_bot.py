# -*- coding: utf-8 -*-
"""
telegram_bot.py - Phishing Detection Telegram Bot
"""
from __future__ import annotations
import os, sys, logging
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BOT_TOKEN   = os.getenv("BOT_TOKEN", "")
EXPERTS_DIR = os.getenv("EXPERTS_DIR", "artifacts/expert_models_collected")
FUSION_DIR  = os.getenv("FUSION_DIR",  "artifacts/fusion_v2")
DEVICE      = os.getenv("DEVICE",      None)

if not BOT_TOKEN:
    print("ERROR: BOT_TOKEN not set in .env file")
    sys.exit(1)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

print("Loading phishing detection system...")

from src.common.logging_utils import configure_root_logger
from src.common.device import get_device
from src.inference.ensemble_runner import EnsembleRunner
from src.inference.single_email_predict import _rule_based_fusion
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
if Path(FUSION_DIR).exists():
    try:
        _fusion = FusionPredictor.load(FUSION_DIR)
        print("Fusion loaded from " + FUSION_DIR)
    except Exception as e:
        print("Fusion load failed: " + str(e))

print("System ready!")


def analyze_email(text):
    try:
        eo = _runner.predict(text)
        result = _fusion.predict(eo) if _fusion else _rule_based_fusion(eo)
        verdict = result["final_verdict"]
        risk_score = result["final_risk_score"]
        score_pct = int(risk_score * 100)

        if verdict == "phishing":
            lines = [
                "\U0001f6a8 PHISHING - This email is DANGEROUS",
                "",
                "\u274c Do NOT click any links",
                "\u274c Do NOT share personal information",
                "\u274c Do NOT open any attachments",
                "",
                "Risk Score: " + str(score_pct) + "%",
            ]
        elif verdict == "suspicious":
            lines = [
                "\u26a0 SUSPICIOUS - This email needs caution",
                "",
                "\U0001f50d Verify the sender before replying",
                "\U0001f50d Do not click unknown links",
                "\U0001f50d Contact the organization directly",
                "",
                "Risk Score: " + str(score_pct) + "%",
            ]
        else:
            lines = [
                "\u2705 SAFE - This email appears legitimate",
                "",
                "Risk Score: " + str(score_pct) + "%",
                "",
                "Note: No system is 100% accurate.",
            ]
        return "\n".join(lines)
    except Exception as exc:
        return "Error: " + str(exc)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Phishing Detection Bot\n\n"
        "Paste any email text and I will analyze it.\n\n"
        "/help - Instructions"
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "How to use:\n\n"
        "1. Paste the full email text\n"
        "2. The system analyzes it in seconds\n\n"
        "Results:\n"
        "\U0001f6a8 PHISHING - Dangerous, do not interact\n"
        "\u26a0 SUSPICIOUS - Be careful\n"
        "\u2705 SAFE - Appears legitimate"
    )


async def analyze(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    if len(text) < 20:
        await update.message.reply_text("Please send the full email text.")
        return
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    result = analyze_email(text)
    await update.message.reply_text(result)


def main():
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, analyze))
    print("Bot running... Press Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
