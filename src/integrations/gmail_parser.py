"""
src/integrations/gmail_parser.py
Parse Gmail API message into unified email object
"""

import base64
import re
import logging
from typing import Optional
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def decode_body(data: str) -> str:
    """Decode base64url encoded email body."""
    try:
        padding = 4 - len(data) % 4
        if padding != 4:
            data += "=" * padding
        decoded = base64.urlsafe_b64decode(data)
        return decoded.decode("utf-8", errors="replace")
    except Exception as e:
        logger.warning(f"Body decode error: {e}")
        return ""


def get_header(headers: list, name: str) -> str:
    """Get a specific header value by name."""
    name_lower = name.lower()
    for h in headers:
        if h.get("name", "").lower() == name_lower:
            return h.get("value", "").strip()
    return ""


def extract_all_headers(headers: list) -> dict:
    """Extract all headers as a dict."""
    result = {}
    for h in headers:
        name = h.get("name", "")
        value = h.get("value", "")
        if name:
            result[name] = value
    return result


def parse_auth_results(headers: list) -> dict:
    """
    Parse SPF, DKIM, DMARC from email headers.
    Returns dict with spf, dkim, dmarc status.
    """
    auth = {
        "spf":   "unknown",
        "dkim":  "unknown",
        "dmarc": "unknown",
        "headers_available": False,
        "authentication_results_found": False,
    }

    # Check Authentication-Results header
    auth_results = get_header(headers, "Authentication-Results")
    arc_auth = get_header(headers, "ARC-Authentication-Results")
    received_spf = get_header(headers, "Received-SPF")

    combined = " ".join([auth_results, arc_auth, received_spf]).lower()

    if combined.strip():
        auth["headers_available"] = True

    if auth_results or arc_auth:
        auth["authentication_results_found"] = True

    # Parse SPF
    if "spf=pass" in combined:
        auth["spf"] = "pass"
    elif "spf=fail" in combined:
        auth["spf"] = "fail"
    elif "spf=softfail" in combined:
        auth["spf"] = "softfail"
    elif "spf=neutral" in combined:
        auth["spf"] = "neutral"
    elif received_spf:
        if "pass" in received_spf.lower():
            auth["spf"] = "pass"
        elif "fail" in received_spf.lower():
            auth["spf"] = "fail"

    # Parse DKIM
    if "dkim=pass" in combined:
        auth["dkim"] = "pass"
    elif "dkim=fail" in combined:
        auth["dkim"] = "fail"
    elif "dkim=neutral" in combined:
        auth["dkim"] = "neutral"

    # Parse DMARC
    if "dmarc=pass" in combined or "dmarc=bestguesspass" in combined:
        auth["dmarc"] = "pass"
    elif "dmarc=fail" in combined:
        auth["dmarc"] = "fail"

    return auth


def build_trust_features(auth: dict, from_addr: str, reply_to: str,
                          return_path: str, links: list) -> dict:
    """Build normalized trust features for Fusion Layer."""

    spf    = auth.get("spf", "unknown")
    dkim   = auth.get("dkim", "unknown")
    dmarc  = auth.get("dmarc", "unknown")

    # Domain alignment
    from_domain = from_addr.split("@")[-1].lower() if "@" in from_addr else ""
    rp_domain   = return_path.split("@")[-1].lower() if "@" in return_path else ""
    rt_domain   = reply_to.split("@")[-1].lower() if "@" in reply_to else ""

    from_return_match = int(from_domain == rp_domain) if (from_domain and rp_domain) else 0
    from_reply_match  = int(from_domain == rt_domain) if (from_domain and rt_domain) else 0

    # Hidden URL analysis
    hidden_count = sum(1 for l in links if l.get("is_hidden_url"))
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
    """
    Extract all links from HTML body.
    Detects hidden URLs where anchor text != actual URL.
    """
    links = []
    seen = set()

    try:
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup.find_all("a", href=True):
            actual_url = tag["href"].strip()
            anchor_text = tag.get_text(strip=True)
            displayed_text = anchor_text

            # Skip mailto, javascript, anchors
            if actual_url.startswith(("mailto:", "javascript:", "#", "tel:")):
                continue
            if not actual_url.startswith("http"):
                continue

            key = actual_url + "|" + anchor_text
            if key in seen:
                continue
            seen.add(key)

            # Extract domain
            domain = ""
            try:
                from urllib.parse import urlparse
                domain = urlparse(actual_url).netloc.lower()
            except Exception:
                domain = actual_url

            # Detect hidden URLs
            text_looks_like_url = bool(
                re.match(r"^https?://", anchor_text) or
                re.match(r"^www\.", anchor_text)
            )

            is_hidden = False
            anchor_url_mismatch = False

            if text_looks_like_url:
                # Visible text is a URL — check if it matches actual href
                try:
                    from urllib.parse import urlparse
                    text_domain = urlparse(anchor_text if anchor_text.startswith("http") else "http://"+anchor_text).netloc.lower()
                    if text_domain and text_domain != domain:
                        anchor_url_mismatch = True
                        is_hidden = True
                except Exception:
                    pass
            elif anchor_text and domain:
                # Anchor text is not a URL — check if domain is mentioned
                is_hidden = domain not in anchor_text.lower()

            links.append({
                "anchor_text":         anchor_text[:200],
                "actual_url":          actual_url[:500],
                "displayed_text":      displayed_text[:200],
                "domain":              domain,
                "is_hidden_url":       is_hidden,
                "anchor_url_mismatch": anchor_url_mismatch,
            })

    except Exception as e:
        logger.warning(f"Link extraction error: {e}")

    return links


def extract_links_from_text(text: str) -> list:
    """Extract URLs from plain text body."""
    links = []
    seen = set()
    url_pattern = re.compile(r"https?://[^\s<>\"'\)\]]+")

    for match in url_pattern.finditer(text):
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


def get_body_parts(payload: dict, html_parts: list, text_parts: list, depth: int = 0):
    """Recursively extract body parts from Gmail message payload."""
    if depth > 10:
        return

    mime_type = payload.get("mimeType", "")
    body = payload.get("body", {})
    data = body.get("data", "")

    if mime_type == "text/html" and data:
        html_parts.append(decode_body(data))
    elif mime_type == "text/plain" and data:
        text_parts.append(decode_body(data))

    for part in payload.get("parts", []):
        get_body_parts(part, html_parts, text_parts, depth + 1)


def get_attachments(payload: dict, attachments: list, depth: int = 0):
    """Recursively extract attachment metadata."""
    if depth > 10:
        return

    mime_type = payload.get("mimeType", "")
    filename = payload.get("filename", "")
    body = payload.get("body", {})

    if filename and mime_type not in ("text/plain", "text/html", "multipart/mixed",
                                       "multipart/alternative", "multipart/related"):
        attachments.append({
            "filename":  filename,
            "mime_type": mime_type,
            "size":      body.get("size", 0),
        })

    for part in payload.get("parts", []):
        get_attachments(part, attachments, depth + 1)


def parse_gmail_message(message: dict) -> dict:
    """
    Parse a Gmail API message object into a unified email object.

    Args:
        message: Raw Gmail API message (format=full)

    Returns:
        Unified email dict ready for analysis pipeline
    """
    payload  = message.get("payload", {})
    headers  = payload.get("headers", [])

    # Extract headers
    subject     = get_header(headers, "Subject")
    from_full   = get_header(headers, "From")
    to_addr     = get_header(headers, "To")
    reply_to    = get_header(headers, "Reply-To")
    return_path = get_header(headers, "Return-Path")
    date        = get_header(headers, "Date")
    message_id  = get_header(headers, "Message-ID")
    all_headers = extract_all_headers(headers)

    # Parse from_addr and from_name
    from_name = ""
    from_addr = from_full
    name_email_match = re.match(r'^(.+?)\s*<([^>]+)>', from_full)
    if name_email_match:
        from_name = name_email_match.group(1).strip().strip('"')
        from_addr = name_email_match.group(2).strip().lower()
    elif "@" in from_full:
        from_addr = from_full.strip().lower()

    # Clean reply_to and return_path
    rt_match = re.search(r'<([^>]+)>', reply_to)
    if rt_match:
        reply_to = rt_match.group(1).strip()

    rp_match = re.search(r'<([^>]+)>', return_path)
    if rp_match:
        return_path = rp_match.group(1).strip()

    # Extract body
    html_parts, text_parts = [], []
    get_body_parts(payload, html_parts, text_parts)

    body_html = "\n".join(html_parts)
    body_text = "\n".join(text_parts)

    # If no plain text, extract from HTML
    if not body_text and body_html:
        try:
            soup = BeautifulSoup(body_html, "html.parser")
            body_text = soup.get_text(separator="\n", strip=True)
        except Exception:
            body_text = ""

    # Extract links
    links = []
    if body_html:
        links = extract_links_from_html(body_html)
    if not links and body_text:
        links = extract_links_from_text(body_text)

    # Extract attachments
    attachments = []
    get_attachments(payload, attachments)

    # Parse auth results
    auth = parse_auth_results(headers)

    # Build trust features
    trust_features = build_trust_features(
        auth, from_addr, reply_to, return_path, links
    )

    # Build unified body for text analysis
    body_for_analysis = "\n".join(filter(None, [
        f"From: {from_full}" if from_full else "",
        f"Subject: {subject}" if subject else "",
        f"Reply-To: {reply_to}" if reply_to else "",
        "",
        body_text or body_html[:3000],
    ]))

    return {
        "source":     "gmail_api",
        "provider":   "gmail",
        "mode":       "deep_scan",
        "message_id": message.get("id", ""),
        "thread_id":  message.get("threadId", ""),
        "subject":    subject,
        "from_addr":  from_addr,
        "from_name":  from_name,
        "to_addr":    to_addr,
        "reply_to":   reply_to,
        "return_path":return_path,
        "date":       date,
        "body":       body_for_analysis[:8000],
        "body_text":  body_text[:5000],
        "html":       body_html[:10000],
        "headers":    json_safe_headers(all_headers),
        "links":      links,
        "attachments":attachments,
        "snippet":    message.get("snippet", ""),
        "auth":       auth,
        "trust_features": trust_features,
    }


def json_safe_headers(headers: dict) -> str:
    """Convert headers dict to safe string."""
    try:
        import json
        return json.dumps(headers, ensure_ascii=False)[:3000]
    except Exception:
        return str(headers)[:3000]
