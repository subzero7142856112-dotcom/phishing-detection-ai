"""
src/analyzers/header_analyzer.py

Email Header Analyzer — يكشف التناقضات في headers الإيميل.

المبدأ:
    الإيميل الشرعي: From = Reply-To = Return-Path (كلها متطابقة)
    إيميل المحتال: From: paypal@paypal.com لكن Reply-To: hacker@gmail.com

الفحوصات:
    1. From vs Reply-To mismatch
    2. From vs Return-Path mismatch
    3. Domain mismatch بين From و Reply-To
    4. Free email في Reply-To مع brand name في From
    5. SPF / DKIM / DMARC failures
    6. Suspicious sender domain patterns
"""

from __future__ import annotations

import re
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Free email providers — لو Reply-To من هنا وFrom يدّعي شركة = خطر
FREE_EMAIL_PROVIDERS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "proton.me",
    "protonmail.com", "icloud.com", "aol.com", "mail.com", "gmx.com",
    "yandex.com", "tutanota.com", "zoho.com", "fastmail.com",
}

# Domains شرعية معروفة — loaded from Tranco top 100k list
def _load_trusted_domains():
    import json
    from pathlib import Path
    paths = [
        Path(__file__).parent.parent.parent / "data" / "trusted_domains.json",
        Path("data/trusted_domains.json"),
    ]
    for p in paths:
        if p.exists():
            domains = set(json.load(open(p, encoding="utf-8")))
            return domains
    # Fallback minimal list
    return {
        "google.com", "microsoft.com", "apple.com", "amazon.com", "paypal.com",
        "facebook.com", "instagram.com", "twitter.com", "linkedin.com", "github.com",
        "netflix.com", "spotify.com", "steam.com", "steampowered.com", "epicgames.com",
        "udemy.com", "binance.com", "coinbase.com", "okx.com",
    }

TRUSTED_SENDER_DOMAINS = _load_trusted_domains()

# (legacy — kept for compatibility)
_LEGACY_TRUSTED = {
    "google.com", "microsoft.com", "apple.com", "amazon.com", "paypal.com",
    "facebook.com", "instagram.com", "twitter.com", "linkedin.com", "github.com",
    "netflix.com", "spotify.com", "dropbox.com", "adobe.com", "zoom.us",
    "slack.com", "salesforce.com", "stripe.com", "coinbase.com", "binance.com",
    "chase.com", "wellsfargo.com", "bankofamerica.com", "fedex.com", "dhl.com",
    "ups.com", "usps.com", "cisco.com", "oracle.com", "ibm.com",
    "okx.com", "kraken.com", "isc2.org", "netacad.com", "udemy.com",
    "coursera.org", "edx.org", "duolingo.com", "gamma.app",
}

# Known academic/official institutions
OFFICIAL_INSTITUTIONS = [
    "stanford", "harvard", "mit", "yale", "oxford", "cambridge",
    "unicef", "who", "un.org", "unesco", "fbi", "irs", "nasa",
    "google", "microsoft", "apple", "amazon", "paypal", "facebook",
    "linkedin", "github", "dropbox", "adobe", "zoom", "slack",
]

# Free email providers used for reply-to mismatch
FREE_PROVIDERS_SET = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
                      "proton.me", "icloud.com", "aol.com", "mail.com"}

# Suspicious patterns في sender domain
SUSPICIOUS_DOMAIN_PATTERNS = [
    r"secure[\-.]",
    r"[\-.]verify",
    r"[\-.]account",
    r"[\-.]update",
    r"[\-.]confirm",
    r"[\-.]alert",
    r"[\-.]notification",
    r"[\-.]support[\-.]",
    r"[\-.]helpdesk",
    r"[\-.]portal",
    r"[\-.]login",
    r"[\-.]banking",
    r"[\-.]service[\-.]",
    r"[\-.]security[\-.]",
    r"\d{4,}",  # أرقام طويلة في الـ domain
    r"\.(xyz|top|click|work|gq|ml|tk|cf|ga|pw|cc|link|biz)$",
]


def extract_email_domain(email: str) -> Optional[str]:
    """استخرج الـ domain من عنوان إيميل."""
    if not email:
        return None
    match = re.search(r"@([a-zA-Z0-9.-]+)", email.strip())
    if match:
        return match.group(1).lower()
    return None


def analyze_headers(
    from_addr: Optional[str] = None,
    reply_to: Optional[str] = None,
    return_path: Optional[str] = None,
    spf_result: Optional[str] = None,
    dkim_result: Optional[str] = None,
    dmarc_result: Optional[str] = None,
    sender: Optional[str] = None,
) -> Dict[str, float]:
    """
    تحليل headers الإيميل وإرجاع scores تفصيلية.

    Parameters
    ----------
    from_addr   : عنوان المرسل (From:)
    reply_to    : عنوان الرد (Reply-To:)
    return_path : مسار العودة (Return-Path:)
    spf_result  : نتيجة SPF ('pass', 'fail', 'neutral', 'none')
    dkim_result : نتيجة DKIM ('pass', 'fail', 'neutral')
    dmarc_result: نتيجة DMARC ('pass', 'fail', 'none')
    sender      : Sender header (اختياري)

    Returns
    -------
    dict مع keys:
        total_score      : الـ score الإجمالي (0.0 - 1.0)
        reply_to_mismatch: تناقض Reply-To
        return_path_mismatch: تناقض Return-Path
        domain_mismatch  : domains مختلفة
        free_email_reply : Reply-To من free provider
        auth_failures    : فشل SPF/DKIM/DMARC
        suspicious_domain: domain مشبوه
        signals          : قائمة الإشارات المكتشفة
    """
    scores = {
        "reply_to_mismatch": 0.0,
        "return_path_mismatch": 0.0,
        "domain_mismatch": 0.0,
        "free_email_reply": 0.0,
        "auth_failures": 0.0,
        "suspicious_domain": 0.0,
    }
    signals = []

    from_domain = extract_email_domain(from_addr or "")
    reply_domain = extract_email_domain(reply_to or "")
    return_domain = extract_email_domain(return_path or "")
    sender_domain = extract_email_domain(sender or "")

    # --- فحص 1: Reply-To يختلف عن From ---
    if from_addr and reply_to:
        from_norm = from_addr.lower().strip()
        reply_norm = reply_to.lower().strip()
        if from_norm != reply_norm:
            scores["reply_to_mismatch"] = 0.40
            signals.append(f"Reply-To mismatch: {from_addr} → {reply_to}")

    # --- فحص 2: Return-Path يختلف عن From ---
    if from_domain and return_domain and from_domain != return_domain:
        scores["return_path_mismatch"] = 0.30
        signals.append(f"Return-Path domain mismatch: {from_domain} vs {return_domain}")

    # --- فحص 3: Domain مختلف بين From وReply-To ---
    if from_domain and reply_domain and from_domain != reply_domain:
        scores["domain_mismatch"] = 0.35
        signals.append(f"Domain mismatch: from={from_domain}, reply={reply_domain}")

    # --- فحص 4: Reply-To من free email provider مع From يدّعي شركة ---
    if reply_domain and from_domain:
        if (reply_domain in FREE_EMAIL_PROVIDERS and
                from_domain not in FREE_EMAIL_PROVIDERS and
                from_domain not in TRUSTED_SENDER_DOMAINS):
            scores["free_email_reply"] = 0.50
            signals.append(f"Free email Reply-To with corporate From: {from_domain} → {reply_domain}")
        elif (reply_domain in FREE_EMAIL_PROVIDERS and
              from_domain in TRUSTED_SENDER_DOMAINS):
            # أخطر: يدّعي PayPal لكن Reply-To في Gmail
            scores["free_email_reply"] = 0.70
            signals.append(f"CRITICAL: Trusted brand From with free email Reply-To: {from_domain} → {reply_domain}")

    # --- فحص 5: SPF / DKIM / DMARC ---
    auth_score = 0.0
    spf = (spf_result or "").lower().strip()
    dkim = (dkim_result or "").lower().strip()
    dmarc = (dmarc_result or "").lower().strip()

    if spf == "fail":
        auth_score += 0.25
        signals.append("SPF: FAIL")
    if dkim == "fail":
        auth_score += 0.25
        signals.append("DKIM: FAIL")
    if dmarc == "fail":
        auth_score += 0.20
        signals.append("DMARC: FAIL")
    if spf == "fail" and dkim == "fail":
        auth_score = min(auth_score + 0.10, 0.80)
        signals.append("Both SPF and DKIM failed — high spoofing risk")

    scores["auth_failures"] = min(auth_score, 0.80)

    # --- فحص 6: Suspicious sender domain ---
    check_domain = from_domain or sender_domain or ""
    if check_domain and check_domain not in TRUSTED_SENDER_DOMAINS:
        for pat in SUSPICIOUS_DOMAIN_PATTERNS:
            if re.search(pat, check_domain, re.IGNORECASE):
                scores["suspicious_domain"] = 0.60
                signals.append(f"Suspicious domain pattern: {check_domain}")
                break

    # --- فحص 7: Academic/Official impersonation with free email reply ---
    # مثال: يدّعي Stanford لكن Reply-To على Gmail
    full_text = f"{from_addr or ''} {reply_to or ''} {sender or ''}"
    for institution in OFFICIAL_INSTITUTIONS:
        if institution in full_text.lower():
            # Check if reply domain is free email
            if reply_domain and reply_domain in FREE_PROVIDERS_SET:
                scores["suspicious_domain"] = max(scores["suspicious_domain"], 0.85)
                signals.append(f"CRITICAL: '{institution}' claim with free email reply: {reply_to}")
                break
            # Check if from domain doesn't match institution
            if from_domain and institution not in from_domain:
                if reply_domain and reply_domain in FREE_PROVIDERS_SET:
                    scores["suspicious_domain"] = max(scores["suspicious_domain"], 0.90)
                    signals.append(f"Institution impersonation: claims '{institution}' but reply goes to {reply_domain}")
                    break

    # --- الـ Score الإجمالي ---
    # نأخذ أعلى score + مجموع مرجح للباقي
    max_score = max(scores.values()) if scores.values() else 0.0
    sum_others = sum(s for s in scores.values() if s != max_score) * 0.3
    total = min(max_score + sum_others, 1.0)

    return {
        "total_score": round(total, 4),
        **{k: round(v, 4) for k, v in scores.items()},
        "signals": signals,
    }


def score_from_dict(email_data: dict) -> float:
    """
    واجهة بسيطة — مرّر dict من بيانات الإيميل وارجع total_score.

    Parameters
    ----------
    email_data : dict يحتوي على أي من:
        from_address, from_addr, from
        reply_to
        return_path
        spf_result
        dkim_result
        dmarc_result
        sender
    """
    from_addr = (email_data.get("from_address") or
                 email_data.get("from_addr") or
                 email_data.get("from") or "")
    reply_to    = email_data.get("reply_to", "")
    return_path = email_data.get("return_path", "")
    spf         = email_data.get("spf_result", "")
    dkim        = email_data.get("dkim_result", "")
    dmarc       = email_data.get("dmarc_result", "")
    sender      = email_data.get("sender", "")

    result = analyze_headers(
        from_addr=from_addr,
        reply_to=reply_to,
        return_path=return_path,
        spf_result=spf,
        dkim_result=dkim,
        dmarc_result=dmarc,
        sender=sender,
    )
    return result["total_score"]
