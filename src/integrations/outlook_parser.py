"""
src/integrations/outlook_parser.py
Parse Microsoft Graph API message into unified email object
Same structure as gmail_parser.py for pipeline compatibility
"""

import re
import logging
from typing import Optional
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def get_header_value(headers: list, name: str) -> str:
    """Get header value from internetMessageHeaders list."""
    name_lower = name.lower()
    for h in headers:
        if h.get("name", "").lower() == name_lower:
            return h.get("value", "").strip()
    return ""


def parse_auth_results(headers: list) -> dict:
    """Parse SPF, DKIM, DMARC from internet message headers."""
    auth = {
        "spf":   "unknown",
        "dkim":  "unknown",
        "dmarc": "unknown",
        "headers_available": False,
        "authentication_results_found": False,
    }

    auth_results = get_header_value(headers, "Authentication-Results")
    arc_auth     = get_header_value(headers, "ARC-Authentication-Results")
    received_spf = get_header_value(headers, "Received-SPF")

    combined = " ".join([auth_results, arc_auth, received_spf]).lower()

    if combined.strip():
        auth["headers_available"] = True
    if auth_results or arc_auth:
        auth["authentication_results_found"] = True

    if "spf=pass" in combined:       auth["spf"] = "pass"
    elif "spf=fail" in combined:     auth["spf"] = "fail"
    elif "spf=softfail" in combined: auth["spf"] = "softfail"
    elif received_spf and "pass" in received_spf.lower(): auth["spf"] = "pass"
    elif received_spf and "fail" in received_spf.lower(): auth["spf"] = "fail"

    if "dkim=pass" in combined:   auth["dkim"] = "pass"
    elif "dkim=fail" in combined: auth["dkim"] = "fail"

    if "dmarc=pass" in combined or "dmarc=bestguesspass" in combined:
        auth["dmarc"] = "pass"
    elif "dmarc=fail" in combined:
        auth["dmarc"] = "fail"

    return auth


def build_trust_features(auth: dict, from_addr: str, reply_to: str,
                          return_path: str, links: list) -> dict:
    """Build normalized trust features for Fusion Layer."""
    spf   = auth.get("spf", "unknown")
    dkim  = auth.get("dkim", "unknown")
    dmarc = auth.get("dmarc", "unknown")

    from_domain = from_addr.split("@")[-1].lower() if "@" in from_addr else ""
    rp_domain   = return_path.split("@")[-1].lower() if "@" in return_path else ""
    rt_domain   = reply_to.split("@")[-1].lower() if "@" in reply_to else ""

    from_return_match = int(from_domain == rp_domain) if (from_domain and rp_domain) else 0
    from_reply_match  = int(from_domain == rt_domain) if (from_domain and rt_domain) else 0

    hidden_count   = sum(1 for l in links if l.get("is_hidden_url"))
    mismatch_count = sum(1 for l in links if l.get("anchor_url_mismatch"))

    return {
        "spf_pass":    int(spf == "pass"),
        "spf_fail":    int(spf in ("fail", "softfail")),
        "spf_unknown": int(spf == "unknown"),
        "dkim_pass":   int(dkim == "pass"),
        "dkim_fail":   int(dkim == "fail"),
        "dkim_unknown":int(dkim == "unknown"),
        "dmarc_pass":  int(dmarc == "pass"),
        "dmarc_fail":  int(dmarc == "fail"),
        "dmarc_unknown":int(dmarc == "unknown"),
        "headers_available":            int(auth.get("headers_available", False)),
        "authentication_results_found": int(auth.get("authentication_results_found", False)),
        "deep_scan_enabled":            1,
        "from_return_path_match":       from_return_match,
        "from_reply_to_match":          from_reply_match,
        "hidden_url_count":             hidden_count,
        "anchor_url_mismatch":          mismatch_count,
    }


def extract_links_from_html(html: str) -> list:
    """Extract all links from HTML body, detect hidden URLs."""
    links = []
    seen  = set()

    try:
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup.find_all("a", href=True):
            actual_url  = tag["href"].strip()
            anchor_text = tag.get_text(strip=True)

            if actual_url.startswith(("mailto:", "javascript:", "#", "tel:")):
                continue
            if not actual_url.startswith("http"):
                continue

            key = actual_url + "|" + anchor_text
            if key in seen:
                continue
            seen.add(key)

            domain = ""
            try:
                from urllib.parse import urlparse
                domain = urlparse(actual_url).netloc.lower()
            except Exception:
                domain = actual_url

            text_looks_like_url = bool(
                re.match(r"^https?://", anchor_text) or
                re.match(r"^www\.", anchor_text)
            )

            is_hidden          = False
            anchor_url_mismatch = False

            if text_looks_like_url:
                try:
                    from urllib.parse import urlparse
                    text_domain = urlparse(
                        anchor_text if anchor_text.startswith("http") else "http://" + anchor_text
                    ).netloc.lower()
                    if text_domain and text_domain != domain:
                        anchor_url_mismatch = True
                        is_hidden = True
                except Exception:
                    pass
            elif anchor_text and domain:
                is_hidden = domain not in anchor_text.lower()

            links.append({
                "anchor_text":         anchor_text[:200],
                "actual_url":          actual_url[:500],
                "displayed_text":      anchor_text[:200],
                "domain":              domain,
                "is_hidden_url":       is_hidden,
                "anchor_url_mismatch": anchor_url_mismatch,
            })

    except Exception as e:
        logger.warning(f"Link extraction error: {e}")

    return links


def extract_links_from_text(text: str) -> list:
    """Extract URLs from plain text."""
    links   = []
    seen    = set()
    pattern = re.compile(r"https?://[^\s<>\"'\)\]]+")

    for match in pattern.finditer(text):
        url = match.group(0).rstrip(".,;:!?)")
        if url in seen:
            continue
        seen.add(url)

        domain = ""
        try:
            from urllib.parse import urlparse
            domain = urlparse(url).netloc.lower()
        except Exception:
            domain = url

        links.append({
            "anchor_text":         url,
            "actual_url":          url,
            "displayed_text":      url,
            "domain":              domain,
            "is_hidden_url":       False,
            "anchor_url_mismatch": False,
        })

    return links


def parse_outlook_message(message: dict) -> dict:
    """
    Parse a Microsoft Graph API message object into unified email object.
    Compatible with gmail_parser output structure.
    """
    # Extract from
    from_obj  = message.get("from", {}).get("emailAddress", {})
    from_addr = from_obj.get("address", "").lower().strip()
    from_name = from_obj.get("name", "").strip()
    from_full = f"{from_name} <{from_addr}>" if from_name else from_addr

    # Extract to
    to_list  = message.get("toRecipients", [])
    to_addr  = ", ".join(r.get("emailAddress", {}).get("address", "") for r in to_list)

    # Extract reply-to
    reply_list = message.get("replyTo", [])
    reply_to   = reply_list[0].get("emailAddress", {}).get("address", "") if reply_list else ""

    subject = message.get("subject") or "(No Subject)"
    date    = message.get("receivedDateTime", "")

    # Internet message headers
    raw_headers  = message.get("internetMessageHeaders", [])
    return_path  = get_header_value(raw_headers, "Return-Path")
    message_id_h = get_header_value(raw_headers, "Message-ID")

    # Body
    body_obj  = message.get("body", {})
    body_html = body_obj.get("content", "") if body_obj.get("contentType", "").lower() == "html" else ""
    body_text = body_obj.get("content", "") if body_obj.get("contentType", "").lower() == "text" else ""

    if not body_text and body_html:
        try:
            soup      = BeautifulSoup(body_html, "html.parser")
            body_text = soup.get_text(separator="\n", strip=True)
        except Exception:
            body_text = ""

    # Extract links
    links = []
    if body_html:
        links = extract_links_from_html(body_html)
    if not links and body_text:
        links = extract_links_from_text(body_text)

    # Auth results
    auth = parse_auth_results(raw_headers)

    # Trust features
    trust_features = build_trust_features(auth, from_addr, reply_to, return_path, links)

    # Unified body for analysis
    body_for_analysis = "\n".join(filter(None, [
        f"From: {from_full}",
        f"Subject: {subject}",
        f"Reply-To: {reply_to}" if reply_to else "",
        "",
        body_text or body_html[:3000],
    ]))

    return {
        "source":      "outlook_api",
        "provider":    "outlook",
        "mode":        "deep_scan",
        "message_id":  message.get("id", ""),
        "subject":     subject,
        "from_addr":   from_addr,
        "from_name":   from_name,
        "to_addr":     to_addr,
        "reply_to":    reply_to,
        "return_path": return_path,
        "date":        date,
        "body":        body_for_analysis[:8000],
        "body_text":   body_text[:5000],
        "html":        body_html[:10000],
        "links":       links,
        "attachments": [],
        "snippet":     message.get("bodyPreview", "")[:200],
        "auth":        auth,
        "trust_features": trust_features,
    }
