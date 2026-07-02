"""
src/integrations/url_checker.py
Multi-layer URL analysis:
  Layer 1: Google Safe Browsing  (fast, known threats)
  Layer 2: URLScan.io            (live page + screenshot)
  Layer 3: VirusTotal            (manual trigger, 70 engines)
"""

import os
import json
import logging
import hashlib
import requests
from typing import Optional

logger = logging.getLogger(__name__)

SAFE_BROWSING_KEY = os.getenv("GOOGLE_SAFE_BROWSING_KEY", "")
VIRUSTOTAL_KEY    = os.getenv("VIRUSTOTAL_API_KEY", "")
URLSCAN_KEY       = os.getenv("URLSCAN_API_KEY", "")


# ============================================================
# Layer 1 — Google Safe Browsing
# ============================================================

def check_safe_browsing(url: str) -> dict:
    """
    Check URL against Google Safe Browsing API v4.
    Returns: {safe: bool, threats: list, source: 'safe_browsing'}
    """
    if not SAFE_BROWSING_KEY:
        return {"safe": None, "threats": [], "source": "safe_browsing", "error": "No API key"}

    endpoint = f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={SAFE_BROWSING_KEY}"

    payload = {
        "client": {
            "clientId": "phishing-detector",
            "clientVersion": "1.0.0"
        },
        "threatInfo": {
            "threatTypes": [
                "MALWARE",
                "SOCIAL_ENGINEERING",
                "UNWANTED_SOFTWARE",
                "POTENTIALLY_HARMFUL_APPLICATION"
            ],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}]
        }
    }

    try:
        resp = requests.post(endpoint, json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        matches = data.get("matches", [])
        threats = [m.get("threatType", "UNKNOWN") for m in matches]

        return {
            "safe": len(threats) == 0,
            "threats": threats,
            "source": "safe_browsing",
            "raw": data,
        }
    except Exception as e:
        logger.warning(f"Safe Browsing error for {url}: {e}")
        return {"safe": None, "threats": [], "source": "safe_browsing", "error": str(e)}


# ============================================================
# Layer 2 — URLScan.io
# ============================================================

def submit_urlscan(url: str) -> dict:
    """
    Submit URL to URLScan.io for scanning.
    Returns: {scan_id, result_url, screenshot_url, verdict, source: 'urlscan'}
    Note: scan takes ~10-30 seconds to complete.
    """
    if not URLSCAN_KEY:
        return {"source": "urlscan", "error": "No API key"}

    headers = {
        "API-Key": URLSCAN_KEY,
        "Content-Type": "application/json",
    }

    payload = {
        "url": url,
        "visibility": "public",
        "tags": ["phishing-detector"],
    }

    try:
        # Submit scan
        resp = requests.post(
            "https://urlscan.io/api/v1/scan/",
            headers=headers,
            json=payload,
            timeout=15
        )
        resp.raise_for_status()
        data = resp.json()

        scan_id = data.get("uuid", "")
        result_url = data.get("result", "")
        screenshot_url = f"https://urlscan.io/screenshots/{scan_id}.png" if scan_id else ""
        api_result_url = f"https://urlscan.io/api/v1/result/{scan_id}/" if scan_id else ""

        return {
            "source": "urlscan",
            "scan_id": scan_id,
            "result_url": result_url,
            "screenshot_url": screenshot_url,
            "api_result_url": api_result_url,
            "status": "submitted",
        }
    except Exception as e:
        logger.warning(f"URLScan.io submit error for {url}: {e}")
        return {"source": "urlscan", "error": str(e)}


def get_urlscan_result(scan_id: str) -> dict:
    """
    Poll URLScan.io result after submission.
    Returns verdict + screenshot URL.
    """
    if not scan_id:
        return {"source": "urlscan", "error": "No scan_id"}

    try:
        resp = requests.get(
            f"https://urlscan.io/api/v1/result/{scan_id}/",
            timeout=15
        )
        if resp.status_code == 404:
            return {"source": "urlscan", "status": "pending"}

        resp.raise_for_status()
        data = resp.json()

        verdicts = data.get("verdicts", {})
        overall  = verdicts.get("overall", {})
        malicious = overall.get("malicious", False)
        score     = overall.get("score", 0)
        categories = overall.get("categories", [])

        screenshot_url = f"https://urlscan.io/screenshots/{scan_id}.png"

        return {
            "source": "urlscan",
            "status": "complete",
            "malicious": malicious,
            "score": score,
            "categories": categories,
            "screenshot_url": screenshot_url,
            "result_url": f"https://urlscan.io/result/{scan_id}/",
            "scan_id": scan_id,
        }
    except Exception as e:
        logger.warning(f"URLScan.io result error for {scan_id}: {e}")
        return {"source": "urlscan", "status": "error", "error": str(e)}


# ============================================================
# Layer 3 — VirusTotal (Manual trigger)
# ============================================================

def check_virustotal(url: str) -> dict:
    """
    Check URL against VirusTotal (70+ engines).
    Returns: {malicious, suspicious, harmless, total, permalink, source: 'virustotal'}
    Rate limit: 4 requests/minute on free plan.
    """
    if not VIRUSTOTAL_KEY:
        return {"source": "virustotal", "error": "No API key"}

    headers = {
        "x-apikey": VIRUSTOTAL_KEY,
        "Accept": "application/json",
    }

    # Encode URL to base64 (VT requirement)
    import base64
    url_id = base64.urlsafe_b64encode(url.encode()).decode().strip("=")

    try:
        # First try to get existing report
        resp = requests.get(
            f"https://www.virustotal.com/api/v3/urls/{url_id}",
            headers=headers,
            timeout=15
        )

        if resp.status_code == 404:
            # URL not in VT database — submit it
            submit_resp = requests.post(
                "https://www.virustotal.com/api/v3/urls",
                headers=headers,
                data={"url": url},
                timeout=15
            )
            submit_resp.raise_for_status()
            submit_data = submit_resp.json()
            analysis_id = submit_data.get("data", {}).get("id", "")

            return {
                "source": "virustotal",
                "status": "submitted",
                "analysis_id": analysis_id,
                "message": "URL submitted to VirusTotal. Results may take ~30 seconds.",
            }

        resp.raise_for_status()
        data = resp.json()

        stats = data.get("data", {}).get("attributes", {}).get("last_analysis_stats", {})
        malicious  = stats.get("malicious", 0)
        suspicious = stats.get("suspicious", 0)
        harmless   = stats.get("harmless", 0)
        undetected = stats.get("undetected", 0)
        total      = malicious + suspicious + harmless + undetected

        permalink = f"https://www.virustotal.com/gui/url/{url_id}"

        return {
            "source": "virustotal",
            "status": "complete",
            "malicious": malicious,
            "suspicious": suspicious,
            "harmless": harmless,
            "total": total,
            "permalink": permalink,
            "verdict": "dangerous" if malicious >= 3 else "suspicious" if malicious >= 1 or suspicious >= 3 else "safe",
        }

    except Exception as e:
        logger.warning(f"VirusTotal error for {url}: {e}")
        return {"source": "virustotal", "error": str(e)}


def get_virustotal_analysis(analysis_id: str) -> dict:
    """Poll VirusTotal analysis result after submission."""
    if not VIRUSTOTAL_KEY or not analysis_id:
        return {"source": "virustotal", "error": "Missing key or analysis_id"}

    headers = {"x-apikey": VIRUSTOTAL_KEY}

    try:
        resp = requests.get(
            f"https://www.virustotal.com/api/v3/analyses/{analysis_id}",
            headers=headers,
            timeout=15
        )
        resp.raise_for_status()
        data = resp.json()

        status = data.get("data", {}).get("attributes", {}).get("status", "")
        if status != "completed":
            return {"source": "virustotal", "status": "pending"}

        stats = data.get("data", {}).get("attributes", {}).get("stats", {})
        malicious  = stats.get("malicious", 0)
        suspicious = stats.get("suspicious", 0)
        harmless   = stats.get("harmless", 0)
        undetected = stats.get("undetected", 0)
        total      = malicious + suspicious + harmless + undetected

        return {
            "source": "virustotal",
            "status": "complete",
            "malicious": malicious,
            "suspicious": suspicious,
            "harmless": harmless,
            "total": total,
            "verdict": "dangerous" if malicious >= 3 else "suspicious" if malicious >= 1 or suspicious >= 3 else "safe",
        }
    except Exception as e:
        return {"source": "virustotal", "status": "error", "error": str(e)}


# ============================================================
# Combined Check — Layers 1 + 2 (auto)
# ============================================================

def auto_check_url(url: str) -> dict:
    """
    Run automatic layers (Safe Browsing + URLScan).
    Called when model verdict is Suspicious or Dangerous.
    Returns combined result.
    """
    result = {
        "url": url,
        "safe_browsing": None,
        "urlscan": None,
        "final_verdict": "unknown",
    }

    # Layer 1 — Safe Browsing (fast)
    sb = check_safe_browsing(url)
    result["safe_browsing"] = sb

    # Determine verdict from Safe Browsing
    if sb.get("safe") is False:
        result["final_verdict"] = "dangerous"
    elif sb.get("safe") is True:
        result["final_verdict"] = "safe"

    # Layer 2 — URLScan (submit only, result comes via polling)
    us = submit_urlscan(url)
    result["urlscan"] = us

    return result
