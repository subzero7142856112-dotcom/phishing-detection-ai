"""
src/analyzers/ml_scorer.py

ML-based risk scorers for URL and Sender analysis.
Loads trained XGBoost models and exposes simple score() interfaces.

Usage:
    from src.analyzers.ml_scorer import URLRiskScorer, SenderRiskScorer

    url_scorer    = URLRiskScorer.load()
    sender_scorer = SenderRiskScorer.load()

    url_score    = url_scorer.score_from_text("email body with http://evil.xyz/login")
    sender_score = sender_scorer.score("noreply@paypa1-secure.xyz")
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_MODELS_DIR = Path(__file__).parent / "models"


# ===========================================================================
# URL Risk Scorer
# ===========================================================================

class URLRiskScorer:
    """
    XGBoost-based URL risk scorer.
    Extracts 45 features from a URL and returns a risk score 0-1.
    """

    def __init__(self, model, feature_cols: List[str], threshold: float = 0.5):
        self.model        = model
        self.feature_cols = feature_cols
        self.threshold    = threshold

    @classmethod
    def load(cls, models_dir: Optional[str] = None) -> "URLRiskScorer":
        import joblib
        base = Path(models_dir) if models_dir else _MODELS_DIR
        model  = joblib.load(base / "url_risk_model.pkl")
        config = json.loads((base / "url_risk_config.json").read_text(encoding="utf-8"))
        logger.info("URLRiskScorer loaded (%d features)", len(config["feature_cols"]))
        return cls(model=model, feature_cols=config["feature_cols"],
                   threshold=config.get("threshold", 0.5))

    def score(self, url: str) -> float:
        """Score a single URL. Returns float 0-1."""
        try:
            feats = self._extract_features(url)
            import numpy as np
            X = np.array([[feats.get(c, 0) for c in self.feature_cols]], dtype=np.float32)
            prob = float(self.model.predict_proba(X)[0][1])
            return round(prob, 4)
        except Exception as exc:
            logger.debug("URLRiskScorer.score failed for '%s': %s", url[:80], exc)
            return 0.0

    def score_from_text(self, text: str) -> float:
        """Extract URLs from text and return max risk score."""
        urls = re.findall(r"https?://[^\s<>\"']+", text)
        if not urls:
            return 0.0
        scores = [self.score(u) for u in urls[:10]]
        return max(scores) if scores else 0.0

    def _extract_features(self, url: str) -> Dict[str, float]:
        """Extract numeric features from a URL."""
        try:
            parsed = urlparse(url if "://" in url else "http://" + url)
        except Exception:
            return {}

        domain  = parsed.netloc.lower()
        path    = parsed.path.lower()
        query   = parsed.query.lower()
        full    = url.lower()

        f: Dict[str, float] = {}

        f["URLLength"]        = len(url)
        f["DomainLength"]     = len(domain)
        f["IsDomainIP"]       = 1 if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", domain) else 0
        f["TLDLength"]        = len(domain.split(".")[-1]) if "." in domain else 0
        f["NoOfSubDomain"]    = max(0, domain.count(".") - 1)
        f["IsHTTPS"]          = 1 if parsed.scheme == "https" else 0
        f["URLLength"]        = len(url)

        # Character counts
        f["NoOfLettersInURL"]           = sum(c.isalpha() for c in url)
        f["LetterRatioInURL"]           = f["NoOfLettersInURL"] / max(len(url), 1)
        f["NoOfDegitsInURL"]            = sum(c.isdigit() for c in url)
        f["DegitRatioInURL"]            = f["NoOfDegitsInURL"] / max(len(url), 1)
        f["NoOfEqualsInURL"]            = url.count("=")
        f["NoOfQMarkInURL"]             = url.count("?")
        f["NoOfAmpersandInURL"]         = url.count("&")
        f["NoOfOtherSpecialCharsInURL"] = sum(1 for c in url if not c.isalnum() and c not in "/:.-_?=&#@%")
        f["SpacialCharRatioInURL"]      = f["NoOfOtherSpecialCharsInURL"] / max(len(url), 1)

        # Obfuscation
        f["HasObfuscation"]      = 1 if "%" in url else 0
        f["NoOfObfuscatedChar"]  = url.count("%")
        f["ObfuscationRatio"]    = f["NoOfObfuscatedChar"] / max(len(url), 1)
        f["CharContinuationRate"] = self._char_continuation(url)
        f["URLCharProb"]         = self._char_prob(url)

        # Content signals — set to 0 (not available at URL-scan time)
        for col in ["HasTitle", "HasFavicon", "Robots", "IsResponsive",
                    "HasDescription", "HasCopyrightInfo", "HasSocialNet",
                    "HasSubmitButton", "HasHiddenFields", "HasPasswordField",
                    "HasExternalFormSubmit", "Bank", "Pay", "Crypto",
                    "NoOfURLRedirect", "NoOfSelfRedirect", "NoOfPopup",
                    "NoOfiFrame", "NoOfImage", "NoOfCSS", "NoOfJS",
                    "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef",
                    "TLDLegitimateProb"]:
            f[col] = 0

        # TLD legitimacy proxy
        suspicious_tlds = {"xyz","top","click","work","gq","ml","tk","cf","ga","pw","cc","link","biz","info"}
        tld = domain.split(".")[-1] if "." in domain else ""
        f["TLDLegitimateProb"] = 0.0 if tld in suspicious_tlds else 0.5

        return f

    def _char_continuation(self, url: str) -> float:
        if len(url) < 2:
            return 1.0
        continuations = sum(1 for i in range(1, len(url)) if url[i] == url[i-1])
        return 1.0 - (continuations / len(url))

    def _char_prob(self, url: str) -> float:
        if not url:
            return 0.0
        freq: Dict[str, int] = {}
        for c in url:
            freq[c] = freq.get(c, 0) + 1
        n = len(url)
        return sum((v/n)**2 for v in freq.values())


# ===========================================================================
# Sender Risk Scorer
# ===========================================================================

class SenderRiskScorer:
    """
    XGBoost-based sender risk scorer.
    Extracts 15 features from an email address and returns a risk score 0-1.
    """

    BRAND_LIST = [
        "paypal", "google", "microsoft", "apple", "amazon", "facebook",
        "instagram", "linkedin", "twitter", "netflix", "dropbox", "adobe",
        "zoom", "slack", "github", "coinbase", "binance", "chase",
        "wellsfargo", "bankofamerica", "fedex", "dhl", "ups",
    ]

    SUSPICIOUS_KEYWORDS = [
        "secure", "verify", "account", "update", "confirm", "alert",
        "support", "helpdesk", "banking", "portal", "login", "service",
        "notification", "noreply", "no-reply", "mailer", "admin",
    ]

    FREE_PROVIDERS = {
        "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "proton.me",
        "protonmail.com", "icloud.com", "aol.com", "mail.com", "gmx.com",
        "yandex.com", "tutanota.com", "zoho.com", "fastmail.com",
    }

    SUSPICIOUS_TLDS = {
        "xyz", "top", "click", "work", "gq", "ml", "tk", "cf", "ga",
        "pw", "cc", "link", "biz", "info", "win", "loan",
    }

    def __init__(self, model, feature_cols: List[str], threshold: float = 0.5):
        self.model        = model
        self.feature_cols = feature_cols
        self.threshold    = threshold

    @classmethod
    def load(cls, models_dir: Optional[str] = None) -> "SenderRiskScorer":
        import joblib
        base = Path(models_dir) if models_dir else _MODELS_DIR
        model  = joblib.load(base / "sender_risk_model.pkl")
        config = json.loads((base / "sender_risk_config.json").read_text(encoding="utf-8"))
        logger.info("SenderRiskScorer loaded (%d features)", len(config["feature_cols"]))
        return cls(model=model, feature_cols=config["feature_cols"],
                   threshold=config.get("threshold", 0.5))

    def score(self, email_addr: str) -> float:
        """Score a single sender address. Returns float 0-1."""
        try:
            feats = self._extract_features(email_addr)
            import numpy as np
            X = np.array([[feats.get(c, 0) for c in self.feature_cols]], dtype=np.float32)
            prob = float(self.model.predict_proba(X)[0][1])
            return round(prob, 4)
        except Exception as exc:
            logger.debug("SenderRiskScorer.score failed for '%s': %s", email_addr, exc)
            return 0.0

    def _extract_features(self, email_addr: str) -> Dict[str, float]:
        email = email_addr.strip().lower()
        f: Dict[str, float] = {}

        # Split username and domain
        if "@" in email:
            username, domain = email.split("@", 1)
        else:
            username, domain = email, ""

        tld = domain.split(".")[-1] if "." in domain else ""

        # valid_email_format
        f["valid_email_format"] = 1 if re.match(r"^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$", email) else 0

        # role_username_flag
        role_names = {"noreply","no-reply","info","admin","support","mailer","postmaster","contact","billing","sales","hr","it","security","helpdesk","notifications","alerts"}
        f["role_username_flag"] = 1 if username in role_names else 0

        # username_many_digits_flag
        digit_count = sum(c.isdigit() for c in username)
        f["username_many_digits_flag"] = 1 if digit_count >= 4 else 0

        # suspicious_tld_v2
        f["suspicious_tld_v2"] = 1 if tld in self.SUSPICIOUS_TLDS else 0

        # free_provider_v2
        f["free_provider_v2"] = 1 if domain in self.FREE_PROVIDERS else 0

        # ip_domain_flag
        f["ip_domain_flag"] = 1 if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", domain) else 0

        # domain_has_punycode
        f["domain_has_punycode"] = 1 if "xn--" in domain else 0

        # many_subdomains_flag
        f["many_subdomains_flag"] = 1 if domain.count(".") >= 3 else 0

        # domain_entropy_v2
        f["domain_entropy_v2"] = self._entropy(domain.split(".")[0] if "." in domain else domain)

        # high_domain_entropy_flag
        f["high_domain_entropy_flag"] = 1 if f["domain_entropy_v2"] > 3.5 else 0

        # domain_contains_brand
        root_domain = ".".join(domain.split(".")[-2:]) if "." in domain else domain
        root_name   = root_domain.split(".")[0]
        f["domain_contains_brand"] = 1 if any(b in domain for b in self.BRAND_LIST) else 0

        # domain_brand_mimic_score (Levenshtein-based)
        mimic_score = 0.0
        for brand in self.BRAND_LIST:
            dist = self._levenshtein(root_name, brand)
            max_len = max(len(root_name), len(brand))
            if max_len > 0:
                sim = 1.0 - dist / max_len
                if dist <= 2 and sim > mimic_score:
                    mimic_score = sim
        f["domain_brand_mimic_score"] = mimic_score

        # brand_domain_mismatch
        trusted_roots = {f"{b}.com" for b in self.BRAND_LIST}
        f["brand_domain_mismatch"] = 1 if (f["domain_contains_brand"] == 1 and root_domain not in trusted_roots) else 0

        # brand_on_free_provider
        f["brand_on_free_provider"] = 1 if (f["domain_contains_brand"] == 1 and f["free_provider_v2"] == 1) else 0

        # has_any_suspicious_keyword
        f["has_any_suspicious_keyword"] = 1 if any(kw in domain for kw in self.SUSPICIOUS_KEYWORDS) else 0

        return f

    def _entropy(self, s: str) -> float:
        import math
        if not s:
            return 0.0
        freq = {}
        for c in s:
            freq[c] = freq.get(c, 0) + 1
        n = len(s)
        return -sum((v/n) * math.log2(v/n) for v in freq.values())

    def _levenshtein(self, s1: str, s2: str) -> int:
        if len(s1) < len(s2):
            return self._levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)
        prev = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            curr = [i + 1]
            for j, c2 in enumerate(s2):
                curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(0 if c1==c2 else 1)))
            prev = curr
        return prev[-1]
