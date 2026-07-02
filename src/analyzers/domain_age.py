"""
src/analyzers/domain_age.py

Domain Age Checker — كلما كان الـ domain أحدث، كلما زاد الخطر.

المبدأ:
- المواقع الشرعية عمرها سنوات
- المحتال يشتري domain جديد للهجوم ويستخدمه أسابيع

Score:
    0 - 30  يوم  → 1.00 (خطر عالي جداً)
    31 - 90 يوم  → 0.75
    91 - 180 يوم → 0.50
    181 - 365 يوم→ 0.25
    > 365 يوم    → 0.00 (آمن)
    فشل الاستعلام → 0.30 (افتراضي)

المكتبة المطلوبة: pip install python-whois
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Domains نعرف إنها شرعية — نتجاوز الفحص عليها
TRUSTED_DOMAINS = {
    "google.com", "microsoft.com", "apple.com", "amazon.com", "paypal.com",
    "facebook.com", "instagram.com", "twitter.com", "linkedin.com", "github.com",
    "netflix.com", "spotify.com", "dropbox.com", "adobe.com", "zoom.us",
    "slack.com", "salesforce.com", "stripe.com", "shopify.com", "ebay.com",
    "walmart.com", "fedex.com", "dhl.com", "ups.com", "usps.com",
    "chase.com", "wellsfargo.com", "bankofamerica.com", "barclays.com",
    "hsbc.com", "coinbase.com", "binance.com", "okx.com", "kraken.com",
    "gmail.com", "outlook.com", "yahoo.com", "proton.me", "icloud.com",
    "office.com", "live.com", "hotmail.com", "aol.com",
    "youtube.com", "tiktok.com", "reddit.com", "pinterest.com",
    "cisco.com", "oracle.com", "ibm.com", "aws.amazon.com",
}


def extract_domain(text: str) -> Optional[str]:
    """استخرج الـ domain الأول من نص أو URL."""
    # Try URL parsing first
    for word in text.split():
        word = word.strip(".,;:<>\"'()")
        if word.startswith(("http://", "https://")):
            try:
                parsed = urlparse(word)
                domain = parsed.netloc.lower()
                if domain:
                    return domain.replace("www.", "")
            except Exception:
                pass

    # Fallback: regex for domain patterns
    match = re.search(
        r"(?:https?://)?(?:www\.)?([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+)",
        text
    )
    if match:
        return match.group(1).lower()
    return None


def get_domain_age_days(domain: str) -> Optional[int]:
    """
    استعلام WHOIS للحصول على عمر الـ domain بالأيام.
    يرجع None في حالة الفشل.
    """
    try:
        import whois  # python-whois
        w = whois.whois(domain)
        created = w.creation_date
        if created is None:
            return None
        if isinstance(created, list):
            created = created[0]
        if isinstance(created, datetime):
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            return max(0, (now - created).days)
    except Exception as exc:
        logger.debug("WHOIS failed for '%s': %s", domain, exc)
    return None


def score_domain_age(domain: str) -> float:
    """
    أرجع score بين 0.0 و1.0 بناءً على عمر الـ domain.

    Parameters
    ----------
    domain : str
        اسم الـ domain مثل 'secure-verify.xyz'

    Returns
    -------
    float : risk score (1.0 = خطر عالي، 0.0 = آمن)
    """
    domain = domain.lower().replace("www.", "").strip()

    # إذا trusted → آمن مباشرة
    root = ".".join(domain.split(".")[-2:])
    if root in TRUSTED_DOMAINS or domain in TRUSTED_DOMAINS:
        return 0.0

    age_days = get_domain_age_days(domain)

    if age_days is None:
        logger.debug("Could not determine age for '%s', returning default 0.30", domain)
        return 0.30  # افتراضي عند الفشل

    if age_days <= 30:
        return 1.00
    elif age_days <= 90:
        return 0.75
    elif age_days <= 180:
        return 0.50
    elif age_days <= 365:
        return 0.25
    else:
        return 0.00


def score_urls_in_text(text: str) -> float:
    """
    استخرج كل URLs من النص وأرجع أعلى domain age score.
    """
    urls = re.findall(r"https?://[^\s<>\"']+", text)
    if not urls:
        return 0.0

    scores = []
    seen_domains = set()
    for url in urls[:5]:  # فحص أول 5 URLs فقط
        try:
            domain = urlparse(url).netloc.lower().replace("www.", "")
            if domain and domain not in seen_domains:
                seen_domains.add(domain)
                s = score_domain_age(domain)
                scores.append(s)
        except Exception:
            pass

    return max(scores) if scores else 0.0
