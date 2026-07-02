"""
src/analyzers/typosquat.py

Typosquatting Detector — يكشف domains مقلّدة للمواقع الشرعية.

المبدأ:
    paypa1.com   ← يشبه paypal.com (حرف L → 1)
    rnicrosft.com ← يشبه microsoft.com
    arnazon.com  ← يشبه amazon.com

الطرق المستخدمة:
    1. Levenshtein distance (فرق الأحرف)
    2. Homoglyph detection (حروف متشابهة بصرياً: 0→o, 1→l, rn→m)
    3. Subdomain impersonation (paypal.secure-verify.com)
    4. Hyphenation tricks (pay-pal.com)
    5. Extra TLD tricks (paypal.com.verify.net)

المكتبة المطلوبة: pip install python-Levenshtein
(اختيارية — يشتغل بدونها بطريقة بديلة)
"""

from __future__ import annotations

import re
import logging
from typing import List, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# قائمة المواقع الشرعية المستهدفة بالتقليد
LEGIT_BRANDS = [
    # البريد والإنتاجية
    ("google", ["google.com", "gmail.com", "youtube.com"]),
    ("microsoft", ["microsoft.com", "outlook.com", "office.com", "live.com", "hotmail.com"]),
    ("apple", ["apple.com", "icloud.com"]),
    # المدفوعات
    ("paypal", ["paypal.com"]),
    ("stripe", ["stripe.com"]),
    # التسوق
    ("amazon", ["amazon.com"]),
    ("ebay", ["ebay.com"]),
    ("walmart", ["walmart.com"]),
    # البنوك
    ("chase", ["chase.com"]),
    ("wellsfargo", ["wellsfargo.com"]),
    ("bankofamerica", ["bankofamerica.com"]),
    ("barclays", ["barclays.com"]),
    ("hsbc", ["hsbc.com"]),
    # الشبكات الاجتماعية
    ("facebook", ["facebook.com"]),
    ("instagram", ["instagram.com"]),
    ("linkedin", ["linkedin.com"]),
    ("twitter", ["twitter.com"]),
    ("tiktok", ["tiktok.com"]),
    # التقنية
    ("github", ["github.com"]),
    ("dropbox", ["dropbox.com"]),
    ("adobe", ["adobe.com"]),
    ("zoom", ["zoom.us"]),
    ("slack", ["slack.com"]),
    ("netflix", ["netflix.com"]),
    ("spotify", ["spotify.com"]),
    # التوصيل
    ("fedex", ["fedex.com"]),
    ("dhl", ["dhl.com"]),
    ("ups", ["ups.com"]),
    ("usps", ["usps.com"]),
    # الكريبتو
    ("coinbase", ["coinbase.com"]),
    ("binance", ["binance.com"]),
    ("okx", ["okx.com"]),
]

# خريطة الـ homoglyphs — أحرف تبدو متشابهة بصرياً
HOMOGLYPHS = {
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s",
    "6": "g", "7": "t", "8": "b", "@": "a",
    "rn": "m", "vv": "w", "cl": "d", "nn": "m",
}

SAFE_DOMAINS = {
    "google.com", "microsoft.com", "apple.com", "amazon.com", "paypal.com",
    "facebook.com", "instagram.com", "twitter.com", "linkedin.com", "github.com",
    "netflix.com", "spotify.com", "dropbox.com", "zoom.us", "slack.com",
    "chase.com", "wellsfargo.com", "bankofamerica.com", "coinbase.com",
    "binance.com", "okx.com", "fedex.com", "dhl.com", "ups.com",
    "gmail.com", "outlook.com", "yahoo.com", "icloud.com",
}


def _normalize_homoglyphs(domain: str) -> str:
    """حوّل الـ homoglyphs لأحرف عادية للمقارنة."""
    d = domain.lower()
    for fake, real in HOMOGLYPHS.items():
        d = d.replace(fake, real)
    return d


def _levenshtein(s1: str, s2: str) -> int:
    """حساب Levenshtein distance بدون مكتبات خارجية."""
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1,
                            prev[j] + (0 if c1 == c2 else 1)))
        prev = curr
    return prev[-1]


def _extract_root_domain(domain: str) -> str:
    """استخرج root domain: 'secure.paypal-verify.com' → 'paypal-verify.com'"""
    parts = domain.lower().replace("www.", "").split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return domain


def check_typosquat(domain: str) -> Tuple[bool, str, float]:
    """
    فحص domain واحد.

    Returns
    -------
    (is_typosquat, matched_brand, score)
    """
    domain = domain.lower().replace("www.", "").strip()
    root = _extract_root_domain(domain)

    # إذا safe domain → آمن
    if domain in SAFE_DOMAINS or root in SAFE_DOMAINS:
        return False, "", 0.0

    normalized = _normalize_homoglyphs(root.split(".")[0])

    best_score = 0.0
    best_brand = ""

    for brand_name, legit_domains in LEGIT_BRANDS:
        # --- فحص 1: Subdomain impersonation ---
        # paypal.secure-verify.com → يحتوي على 'paypal' في subdomain
        if brand_name in domain and root not in SAFE_DOMAINS:
            for ld in legit_domains:
                if domain != ld and brand_name in domain:
                    score = 0.90
                    if score > best_score:
                        best_score = score
                        best_brand = brand_name

        # --- فحص 2: Hyphenation tricks ---
        # pay-pal.com, pay.pal.com
        domain_no_sep = re.sub(r"[-.]", "", root.split(".")[0])
        brand_no_sep = re.sub(r"[-.]", "", brand_name)
        if domain_no_sep == brand_no_sep and root not in SAFE_DOMAINS:
            score = 0.95
            if score > best_score:
                best_score = score
                best_brand = brand_name

        # --- فحص 3: Homoglyph substitution ---
        if normalized == brand_name and root not in SAFE_DOMAINS:
            score = 0.95
            if score > best_score:
                best_score = score
                best_brand = brand_name

        # --- فحص 4: Levenshtein distance ---
        root_name = root.split(".")[0]
        dist = _levenshtein(root_name, brand_name)
        max_len = max(len(root_name), len(brand_name))
        if max_len > 0:
            similarity = 1.0 - dist / max_len
            if dist <= 2 and similarity >= 0.70 and root not in SAFE_DOMAINS:
                score = 0.60 + (0.30 * similarity)
                if score > best_score:
                    best_score = score
                    best_brand = brand_name

        # --- فحص 5: Extra TLD (paypal.com.verify.net) ---
        for ld in legit_domains:
            legit_base = ld.split(".")[0]
            if domain.startswith(legit_base + ".") and domain != ld:
                score = 0.90
                if score > best_score:
                    best_score = score
                    best_brand = brand_name

    is_typosquat = best_score >= 0.60
    return is_typosquat, best_brand, best_score


def score_typosquat(domain: str) -> float:
    """
    أرجع risk score بين 0.0 و1.0 لـ domain واحد.
    """
    _, _, score = check_typosquat(domain)
    return score


def score_urls_in_text(text: str) -> float:
    """
    استخرج كل URLs من النص وأرجع أعلى typosquat score.
    """
    urls = re.findall(r"https?://[^\s<>\"']+", text)
    # أيضاً فحص domains بدون http
    domains_in_text = re.findall(
        r"\b([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+){1,3})\b", text
    )

    all_domains = set()

    for url in urls[:10]:
        try:
            d = urlparse(url).netloc.lower().replace("www.", "")
            if d:
                all_domains.add(d)
        except Exception:
            pass

    for d in domains_in_text[:20]:
        d = d.lower()
        if "." in d and len(d) > 4:
            all_domains.add(d)

    if not all_domains:
        return 0.0

    scores = []
    for domain in list(all_domains)[:15]:
        s = score_typosquat(domain)
        if s > 0:
            scores.append(s)
            logger.debug("Typosquat detected: '%s' → score=%.2f", domain, s)

    return max(scores) if scores else 0.0
