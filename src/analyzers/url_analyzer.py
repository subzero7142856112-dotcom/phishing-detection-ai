"""
src/analyzers/url_analyzer.py

URL Analyzer — يحلل URLs في الإيميل ويعطي risk score.

الفحوصات:
    1. Suspicious TLDs (.xyz, .top, .click, ...)
    2. IP address بدل domain
    3. URL encoding/obfuscation
    4. Excessive subdomains
    5. Long URL (أكثر من 100 حرف)
    6. Suspicious keywords في الـ URL
    7. HTTP بدل HTTPS
    8. Port number غير اعتيادي
    9. Redirect chains (@symbol trick)
    10. Data URI schemes
"""

from __future__ import annotations

import re
import logging
from typing import List, Tuple
from urllib.parse import urlparse, unquote

logger = logging.getLogger(__name__)

# TLDs مشبوهة — يستخدمها المحتالون كثيراً
SUSPICIOUS_TLDS = {
    "xyz", "top", "click", "work", "gq", "ml", "tk", "cf", "ga",
    "pw", "cc", "link", "site", "biz", "info", "online", "win",
    "loan", "trade", "racing", "download", "stream", "review",
    "accountant", "science", "party", "date", "faith", "cricket",
}

# Domains شرعية معروفة — loaded from Tranco top 100k list
def _load_trusted_domains_url():
    import json as _json
    from pathlib import Path as _Path
    paths = [
        _Path(__file__).parent.parent.parent / "data" / "trusted_domains.json",
        _Path("data/trusted_domains.json"),
    ]
    for p in paths:
        if p.exists():
            return set(_json.load(open(p, encoding="utf-8")))
    return {
        "google.com","microsoft.com","apple.com","amazon.com","paypal.com",
        "facebook.com","instagram.com","twitter.com","linkedin.com","github.com",
        "netflix.com","spotify.com","dropbox.com","adobe.com","zoom.us",
        "slack.com","coinbase.com","binance.com","okx.com","udemy.com",
        "steampowered.com","epicgames.com","github.io","isc2.org","netacad.com",
    }

TRUSTED_DOMAINS = _load_trusted_domains_url()

# Keywords مشبوهة في الـ URL path
SUSPICIOUS_KEYWORDS = [
    "verify", "confirm", "secure", "update", "login", "signin",
    "account", "banking", "validate", "authenticate", "reset",
    "recover", "unlock", "restore", "reactivate", "suspend",
    "alert", "warning", "urgent", "limited", "expire",
    "click", "redirect", "track", "token", "session",
]


def extract_urls(text: str) -> List[str]:
    """استخرج كل URLs من النص."""
    pattern = r"https?://[^\s<>\"'\[\]{}|\\^`]+"
    urls = re.findall(pattern, text)
    # أيضاً URLs بدون http
    bare = re.findall(
        r"\b(?:www\.)[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?:/[^\s]*)?", text
    )
    return urls + ["http://" + b for b in bare]


def analyze_url(url: str) -> Tuple[float, List[str]]:
    """
    تحليل URL واحد.

    Returns
    -------
    (score: float, signals: List[str])
    """
    signals = []
    score = 0.0
    url = url.strip()

    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        path = parsed.path.lower()
        scheme = parsed.scheme.lower()
        full = url.lower()
    except Exception:
        return 0.20, ["URL parse failed"]

    # التحقق من الـ trusted domains أولاً
    root_domain = ".".join(domain.replace("www.", "").split(".")[-2:])
    if root_domain in TRUSTED_DOMAINS:
        return 0.0, []

    # --- فحص 1: IP address بدل domain ---
    if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", domain):
        score += 0.70
        signals.append(f"IP address used instead of domain: {domain}")

    # --- فحص 2: HTTP بدل HTTPS (مع domain مشبوه) ---
    if scheme == "http" and domain not in TRUSTED_DOMAINS:
        score += 0.20
        signals.append("HTTP (not HTTPS) used")

    # --- فحص 3: Suspicious TLD ---
    tld = domain.split(".")[-1] if "." in domain else ""
    if tld in SUSPICIOUS_TLDS:
        score += 0.50
        signals.append(f"Suspicious TLD: .{tld}")

    # --- فحص 4: URL encoding/obfuscation ---
    decoded = unquote(url)
    if decoded != url and len(decoded) > len(url) * 0.8:
        score += 0.25
        signals.append("URL encoding detected (obfuscation)")

    # --- فحص 5: Excessive subdomains (more than 3) ---
    subdomain_count = domain.count(".")
    if subdomain_count >= 4:
        score += 0.30
        signals.append(f"Excessive subdomains: {subdomain_count} levels")
    elif subdomain_count == 3:
        score += 0.15

    # --- فحص 6: Long URL ---
    if len(url) > 200:
        score += 0.20
        signals.append(f"Suspicious URL length: {len(url)} chars")
    elif len(url) > 100:
        score += 0.10

    # --- فحص 7: Suspicious keywords في path ---
    keyword_hits = [kw for kw in SUSPICIOUS_KEYWORDS if kw in path]
    if len(keyword_hits) >= 3:
        score += 0.40
        signals.append(f"Multiple suspicious keywords in path: {keyword_hits[:3]}")
    elif len(keyword_hits) >= 1:
        score += 0.20
        signals.append(f"Suspicious keyword in path: {keyword_hits[0]}")

    # --- فحص 8: @ symbol trick (user@evil.com/paypal.com) ---
    if "@" in domain or "@" in path:
        score += 0.60
        signals.append("@ symbol trick detected in URL")

    # --- فحص 9: Port number غير اعتيادي ---
    if ":" in domain:
        port_match = re.search(r":(\d+)$", domain)
        if port_match:
            port = int(port_match.group(1))
            if port not in (80, 443, 8080, 8443):
                score += 0.30
                signals.append(f"Unusual port: {port}")

    # --- فحص 10: Data URI ---
    if url.startswith("data:"):
        score += 0.80
        signals.append("Data URI scheme detected")

    # --- فحص 11: Brand name في subdomain مع مختلف root domain ---
    brand_names = ["paypal", "google", "microsoft", "apple", "amazon",
                   "facebook", "instagram", "netflix", "chase", "wellsfargo",
                   "coinbase", "binance", "linkedin", "github", "dropbox"]
    for brand in brand_names:
        subdomains = domain.split(".")[:-2]  # كل شيء قبل root
        if any(brand in s for s in subdomains) and root_domain not in TRUSTED_DOMAINS:
            score += 0.65
            signals.append(f"Brand '{brand}' in subdomain with untrusted root: {root_domain}")
            break

    # --- فحص 12: Random-looking domain (entropy عالي) ---
    root_name = root_domain.split(".")[0] if "." in root_domain else root_domain
    if len(root_name) > 15 and re.search(r"\d{3,}|[a-z]{2,}\d+[a-z]+", root_name):
        score += 0.25
        signals.append(f"Random-looking domain: {root_name}")

    return min(score, 1.0), signals


# Official institutions that attackers impersonate
_OFFICIAL_NAMES = [
    "stanford", "harvard", "mit", "yale", "oxford", "cambridge",
    "unicef", "who ", "united nations", "un ", "unesco", "fbi",
    "irs", "nasa", "world bank", "imf", "interpol",
]

_FREE_EMAIL_PATTERN = re.compile(
    r'[a-zA-Z0-9._%+\-]+@(?:gmail|yahoo|hotmail|outlook|protonmail|icloud|aol)\.com',
    re.IGNORECASE
)


def score_urls_in_text(text: str) -> float:
    """
    استخرج كل URLs من النص وأرجع أعلى risk score.
    يفحص أيضاً Gmail reply مع ادعاء جهة رسمية.
    """
    urls = extract_urls(text)
    text_lower = text.lower()

    max_score = 0.0

    # فحص URLs
    for url in urls[:10]:
        s, signals = analyze_url(url)
        if s > max_score:
            max_score = s

    # فحص Academic/Official impersonation with free email
    free_emails = _FREE_EMAIL_PATTERN.findall(text)
    if free_emails:
        for institution in _OFFICIAL_NAMES:
            if institution in text_lower:
                # Institution name + free email = high risk
                max_score = max(max_score, 0.80)
                logger.debug(
                    "Academic impersonation detected: '%s' + free email %s",
                    institution, free_emails[0]
                )
                break

    return round(max_score, 4)


def analyze_urls_detailed(text: str) -> dict:
    """
    تحليل تفصيلي لكل URLs في النص.
    """
    urls = extract_urls(text)
    results = []
    max_score = 0.0

    for url in urls[:10]:
        s, signals = analyze_url(url)
        results.append({
            "url": url[:200],
            "score": round(s, 4),
            "signals": signals,
        })
        max_score = max(max_score, s)

    return {
        "url_count": len(urls),
        "max_score": round(max_score, 4),
        "urls": results,
    }
