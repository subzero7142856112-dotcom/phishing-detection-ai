"""
src/analyzers/analyzer_pipeline.py

Unified pipeline — يشغّل كل الـ analyzers دفعة واحدة على إيميل واحد
ويرجع dict جاهز للـ Fusion Layer.

الاستخدام:
    from src.analyzers.analyzer_pipeline import run_analyzers

    scores = run_analyzers(
        body="email body text...",
        subject="Subject line",
        from_addr="sender@example.com",
        reply_to="other@gmail.com",
        spf_result="fail",
        dkim_result="fail",
    )
    # scores = {
    #     "url_score": 0.85,
    #     "sender_score": 0.60,
    #     "blacklist_hit": 1.0,
    #     "domain_age_score": 0.75,
    #     "typosquat_score": 0.90,
    #     "header_score": 0.70,
    # }
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def run_analyzers(
    body: str = "",
    subject: str = "",
    from_addr: str = "",
    reply_to: str = "",
    return_path: str = "",
    spf_result: str = "",
    dkim_result: str = "",
    dmarc_result: str = "",
    sender: str = "",
    urls: str = "",
    use_domain_age: bool = False,  # يحتاج internet + python-whois
    use_blacklist_apis: bool = False,  # يحتاج API keys
    phishtank_key: Optional[str] = None,
    gsb_key: Optional[str] = None,
) -> Dict[str, float]:
    """
    شغّل كل الـ analyzers وارجع scores موحّدة.

    Parameters
    ----------
    body            : نص الإيميل
    subject         : الموضوع
    from_addr       : عنوان المرسل
    reply_to        : Reply-To header
    return_path     : Return-Path header
    spf_result      : 'pass' / 'fail' / 'neutral'
    dkim_result     : 'pass' / 'fail' / 'neutral'
    dmarc_result    : 'pass' / 'fail' / 'none'
    sender          : Sender header
    urls            : URLs إضافية (مفصولة بمسافة أو سطر)
    use_domain_age  : تفعيل WHOIS lookup (بطيء، يحتاج internet)
    use_blacklist_apis : تفعيل PhishTank/Google Safe Browsing
    phishtank_key   : API key لـ PhishTank
    gsb_key         : API key لـ Google Safe Browsing

    Returns
    -------
    dict مع keys:
        url_score        : risk score من URL analysis
        sender_score     : risk score من header analysis
        blacklist_hit    : 1.0 إذا URL في blacklist، 0.0 إذا لا
        domain_age_score : risk score من domain age (0.0 إذا disabled)
        typosquat_score  : risk score من typosquatting detection
        header_score     : risk score من header analysis
    """
    full_text = f"{subject} {from_addr} {body} {urls}".strip()

    scores: Dict[str, float] = {
        "url_score":        0.0,
        "sender_score":     0.0,
        "blacklist_hit":    0.0,
        "domain_age_score": 0.0,
        "typosquat_score":  0.0,
        "header_score":     0.0,
    }

    # --- 1. URL Analyzer (ML model اذا موجود، وإلا rule-based) ---
    try:
        from src.analyzers.ml_scorer import URLRiskScorer
        url_scorer = URLRiskScorer.load()
        scores["url_score"] = url_scorer.score_from_text(full_text)
    except Exception:
        try:
            from src.analyzers.url_analyzer import score_urls_in_text
            scores["url_score"] = score_urls_in_text(full_text)
        except Exception as exc:
            logger.warning("URL analyzer failed: %s", exc)

    # --- 1b. Sender ML Scorer ---
    try:
        from src.analyzers.ml_scorer import SenderRiskScorer
        sender_scorer = SenderRiskScorer.load()
        ml_sender_score = sender_scorer.score(from_addr)
        if ml_sender_score > scores.get("sender_score", 0.0):
            scores["sender_score"] = ml_sender_score
    except Exception:
        pass

    # --- 2. Header Analyzer ---
    try:
        from src.analyzers.header_analyzer import analyze_headers
        header_result = analyze_headers(
            from_addr=from_addr,
            reply_to=reply_to,
            return_path=return_path,
            spf_result=spf_result,
            dkim_result=dkim_result,
            dmarc_result=dmarc_result,
            sender=sender,
        )
        scores["sender_score"]  = header_result["total_score"]
        scores["header_score"]  = header_result["total_score"]
    except Exception as exc:
        logger.warning("Header analyzer failed: %s", exc)

    # --- 3. Typosquat Detector ---
    try:
        from src.analyzers.typosquat import score_urls_in_text as typo_score
        scores["typosquat_score"] = typo_score(full_text)
    except Exception as exc:
        logger.warning("Typosquat analyzer failed: %s", exc)

    # --- 4. Blacklist Checker ---
    try:
        from src.analyzers.blacklist import BlacklistChecker
        checker = BlacklistChecker(
            phishtank_api_key=phishtank_key if use_blacklist_apis else None,
            google_safebrowsing_key=gsb_key if use_blacklist_apis else None,
        )
        scores["blacklist_hit"] = checker.score(full_text, from_addr=from_addr)
    except Exception as exc:
        logger.warning("Blacklist checker failed: %s", exc)

    # --- 5. Domain Age (اختياري — بطيء) ---
    if use_domain_age:
        try:
            from src.analyzers.domain_age import score_urls_in_text as age_score
            scores["domain_age_score"] = age_score(full_text)
        except Exception as exc:
            logger.warning("Domain age analyzer failed: %s", exc)

    # Round all scores
    scores = {k: round(float(v), 4) for k, v in scores.items()}

    logger.debug("Analyzer scores: %s", scores)
    return scores


def run_analyzers_from_dict(email_data: Dict[str, Any], **kwargs) -> Dict[str, float]:
    """
    نفس run_analyzers لكن يقبل dict من بيانات الإيميل.
    """
    return run_analyzers(
        body=str(email_data.get("body") or email_data.get("body_plain") or ""),
        subject=str(email_data.get("subject") or ""),
        from_addr=str(email_data.get("from_address") or email_data.get("from_addr") or ""),
        reply_to=str(email_data.get("reply_to") or ""),
        return_path=str(email_data.get("return_path") or ""),
        spf_result=str(email_data.get("spf_result") or ""),
        dkim_result=str(email_data.get("dkim_result") or ""),
        dmarc_result=str(email_data.get("dmarc_result") or ""),
        sender=str(email_data.get("sender") or ""),
        urls=str(email_data.get("urls") or ""),
        **kwargs,
    )
