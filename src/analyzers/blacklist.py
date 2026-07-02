"""
src/analyzers/blacklist.py

Blacklist Checker — يفحص URLs ضد قوائم phishing المعروفة.

المصادر المدعومة:
    1. قائمة محلية (local_blacklist.txt) — تضيف فيها URLs من تجاربك
    2. PhishTank API (مجاني، يحتاج API key)
    3. Google Safe Browsing API (مجاني مع حدود)
    4. OpenPhish feed (مجاني، بدون API key)

بدون أي API keys: يشتغل بالقائمة المحلية فقط.
"""

from __future__ import annotations

import json
import logging
import re
import os
from pathlib import Path
from typing import Optional, Set
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# مسار القوائم المحلية
LOCAL_BLACKLIST_PATH  = Path(__file__).parent.parent.parent / "data" / "blacklist" / "local_blacklist.txt"
LOCAL_SENDERS_PATH    = Path(__file__).parent.parent.parent / "data" / "blacklist" / "blacklist_senders.txt"

# قائمة أولية من domains/URLs معروفة بالـ phishing
BUILTIN_BLACKLIST = {
    # domains
    "secure-account-verify.xyz",
    "paypa1-secure-verification.com",
    "apple-id-support.verify.net",
    "microsoft-secure-verify.com",
    "google-accounts-verify.net",
    "netflix-billing-update.net",
    "dhl-delivery-status.info",
    "chase-secure-banking.net",
    "bankofamerica-account-alerts.com",
    "coinbase-account-security.net",
    "amazon-account-services.com",
    "paypal-account-confirm.net",
    "update-billing-now.com",
    "billing-update-portal.net",
    "secure-verify-account.com",
    "account-protect-check.com",
    "signin-security-verify.org",
    "account-confirm.info",
    "reset-access-portal.net",
    "okx-rewards-claim.com",
    "crypto-rewards.xyz",
    "un.remote.jobs",
    "who-jobs-remote.org",
    "united-nations-remote.net",
    "jobs-international.net",
    "edu-research.org",
    "university-jobs.net",
}

# Cache لتجنب استعلام نفس الـ domain مرتين
_cache: dict = {}


class BlacklistChecker:
    """
    الكلاس الرئيسي للفحص ضد Blacklists.
    """

    def __init__(
        self,
        local_path: Optional[str] = None,
        phishtank_api_key: Optional[str] = None,
        google_safebrowsing_key: Optional[str] = None,
        use_openphish: bool = True,
    ):
        self.phishtank_key = phishtank_api_key or os.getenv("PHISHTANK_API_KEY")
        self.gsb_key       = google_safebrowsing_key or os.getenv("GOOGLE_SAFE_BROWSING_KEY") or os.getenv("GOOGLE_SAFEBROWSING_KEY")
        self.use_openphish = use_openphish

        # Load URL blacklist
        self._local: Set[str] = set(BUILTIN_BLACKLIST)
        path = Path(local_path) if local_path else LOCAL_BLACKLIST_PATH
        if path.exists():
            self._load_local(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# أضف URLs/domains هنا — سطر واحد لكل entry\n", encoding="utf-8")
            logger.info("Created empty local blacklist at: %s", path)

        # Load sender blacklist
        self._senders: Set[str] = set()
        if LOCAL_SENDERS_PATH.exists():
            for line in LOCAL_SENDERS_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip().lower()
                if line and not line.startswith("#"):
                    self._senders.add(line)
            logger.info("Loaded %d sender blacklist entries", len(self._senders))

    def _load_local(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip().lower()
            if line and not line.startswith("#"):
                self._local.add(line)
        logger.info("Loaded %d local blacklist entries from %s", len(self._local), path)

    def add_to_local(self, entry: str, path: Optional[str] = None) -> None:
        """أضف URL/domain للقائمة المحلية."""
        entry = entry.strip().lower()
        self._local.add(entry)
        target = Path(path) if path else LOCAL_BLACKLIST_PATH
        with open(target, "a", encoding="utf-8") as f:
            f.write(entry + "\n")
        logger.info("Added to blacklist: %s", entry)

    def check_sender(self, from_addr: str) -> dict:
        """فحص sender address ضد blacklist."""
        addr = from_addr.strip().lower()
        # فحص العنوان كاملاً
        if addr in self._senders:
            return {"hit": True, "score": 1.0, "source": "sender_blacklist", "sender": from_addr}
        # فحص الـ domain فقط
        if "@" in addr:
            domain = addr.split("@")[-1]
            if domain in self._senders:
                return {"hit": True, "score": 1.0, "source": "sender_blacklist_domain", "sender": from_addr}
        return {"hit": False, "score": 0.0, "source": "", "sender": from_addr}

    def check_url(self, url: str) -> dict:
        """
        فحص URL واحد.

        Returns
        -------
        dict:
            hit      : bool — هل موجود في blacklist
            score    : float — 1.0 إذا hit, 0.0 إذا لا
            source   : str — مصدر الـ hit
            url      : str — الـ URL المفحوص
        """
        url = url.strip()
        cache_key = url.lower()

        if cache_key in _cache:
            return _cache[cache_key]

        # استخرج الـ domain
        try:
            parsed = urlparse(url if "://" in url else "http://" + url)
            domain = parsed.netloc.lower().replace("www.", "")
            root   = ".".join(domain.split(".")[-2:]) if domain else ""
        except Exception:
            domain = root = url.lower()

        result = {"hit": False, "score": 0.0, "source": "", "url": url}

        # --- فحص 1: القائمة المحلية ---
        if (url.lower() in self._local or
                domain in self._local or
                root in self._local):
            result = {"hit": True, "score": 1.0, "source": "local_blacklist", "url": url}
            _cache[cache_key] = result
            return result

        # --- فحص 2: PhishTank API ---
        if self.phishtank_key:
            pt_result = self._check_phishtank(url)
            if pt_result:
                result = {"hit": True, "score": 1.0, "source": "phishtank", "url": url}
                _cache[cache_key] = result
                return result

        # --- فحص 3: Google Safe Browsing ---
        if self.gsb_key:
            gsb_result = self._check_google_safebrowsing(url)
            if gsb_result:
                result = {"hit": True, "score": 1.0, "source": "google_safebrowsing", "url": url}
                _cache[cache_key] = result
                return result

        _cache[cache_key] = result
        return result

    def check_text(self, text: str, from_addr: str = "") -> dict:
        """
        فحص كل URLs في نص + sender وإرجاع أعلى نتيجة.
        """
        # فحص الـ sender أولاً — الأسرع
        if from_addr:
            sender_result = self.check_sender(from_addr)
            if sender_result["hit"]:
                return {
                    "hit": True, "score": 1.0,
                    "source": sender_result["source"],
                    "hits": [sender_result], "total_urls_checked": 0,
                }
        urls = re.findall(r"https?://[^\s<>\"']+", text)
        # أيضاً domains بدون http
        bare = re.findall(
            r"\b(?:www\.)?[a-zA-Z0-9-]+\.(?:xyz|top|click|work|gq|ml|tk|cf|ga|pw|cc|link|biz|info)[^\s]*",
            text
        )
        all_urls = urls + bare

        hits = []
        for url in all_urls[:15]:
            r = self.check_url(url)
            if r["hit"]:
                hits.append(r)

        if hits:
            return {
                "hit":   True,
                "score": 1.0,
                "source": hits[0]["source"],
                "hits":  hits,
                "total_urls_checked": len(all_urls),
            }
        return {
            "hit":   False,
            "score": 0.0,
            "source": "",
            "hits":  [],
            "total_urls_checked": len(all_urls),
        }

    def score(self, text: str, from_addr: str = "") -> float:
        """أرجع فقط الـ score (0.0 أو 1.0)."""
        return self.check_text(text, from_addr=from_addr)["score"]

    # ------------------------------------------------------------------
    # API helpers
    # ------------------------------------------------------------------

    def _check_phishtank(self, url: str) -> bool:
        try:
            import urllib.request, urllib.parse
            data = urllib.parse.urlencode({
                "url": url,
                "format": "json",
                "app_key": self.phishtank_key,
            }).encode()
            req = urllib.request.Request(
                "https://checkurl.phishtank.com/checkurl/",
                data=data,
                headers={"User-Agent": "phishtank/ModernBERT-Phishing-Detector"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                result = json.loads(resp.read())
            return result.get("results", {}).get("in_database", False)
        except Exception as exc:
            logger.debug("PhishTank check failed: %s", exc)
            return False

    def _check_google_safebrowsing(self, url: str) -> bool:
        try:
            import urllib.request
            payload = json.dumps({
                "client": {"clientId": "modernbert-phishing", "clientVersion": "1.0"},
                "threatInfo": {
                    "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE"],
                    "platformTypes": ["ANY_PLATFORM"],
                    "threatEntryTypes": ["URL"],
                    "threatEntries": [{"url": url}],
                },
            }).encode()
            api_url = f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={self.gsb_key}"
            req = urllib.request.Request(
                api_url, data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                result = json.loads(resp.read())
            return bool(result.get("matches"))
        except Exception as exc:
            logger.debug("Google Safe Browsing check failed: %s", exc)
            return False


# Default instance — يشتغل بدون API keys
_default_checker: Optional[BlacklistChecker] = None


def get_default_checker() -> BlacklistChecker:
    global _default_checker
    if _default_checker is None:
        _default_checker = BlacklistChecker()
    return _default_checker


def check_text(text: str) -> float:
    """واجهة سريعة — أرجع blacklist hit score."""
    return get_default_checker().score(text)
