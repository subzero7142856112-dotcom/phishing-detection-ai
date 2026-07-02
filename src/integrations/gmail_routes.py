"""
src/integrations/gmail_routes.py
FastAPI routes for Gmail Deep Scan
Add these to api.py with: app.include_router(gmail_router)
"""

import logging
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import RedirectResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional

logger = logging.getLogger(__name__)

gmail_router = APIRouter(prefix="", tags=["Gmail Deep Scan"])


# ============================================================
# Models
# ============================================================

class DeepScanRequest(BaseModel):
    message_id: str


# ============================================================
# Auth Endpoints
# ============================================================

@gmail_router.get("/auth/google/start")
async def gmail_auth_start():
    """Start Google OAuth flow — redirect user to Google login."""
    from src.integrations.gmail_oauth import get_auth_url, is_configured

    if not is_configured():
        raise HTTPException(
            status_code=503,
            detail="Gmail Deep Scan not configured. Place google_client_secret.json in credentials/ folder."
        )

    auth_url, state = get_auth_url()
    return RedirectResponse(url=auth_url)


@gmail_router.get("/auth/google/callback")
async def gmail_auth_callback(code: str = Query(...), state: str = Query("")):
    """Handle Google OAuth callback — exchange code for token, then close popup."""
    from fastapi.responses import HTMLResponse
    from src.integrations.gmail_oauth import exchange_code_for_token

    try:
        exchange_code_for_token(code, state)
        # Return HTML that notifies the opener and closes the popup
        return HTMLResponse(content="""<!DOCTYPE html>
<html><head><title>Gmail Connected</title></head>
<body style="background:#0A0E1A;color:#4BA875;font-family:sans-serif;
             display:flex;align-items:center;justify-content:center;
             height:100vh;margin:0;text-align:center">
  <div>
    <div style="font-size:48px;margin-bottom:16px">✅</div>
    <div style="font-size:18px;font-weight:600">Gmail Connected!</div>
    <div style="font-size:13px;color:#8A9BBF;margin-top:8px">This window will close automatically...</div>
  </div>
  <script>
    // Notify the opener window (the web app)
    if (window.opener) {
      window.opener.postMessage({ type: 'GMAIL_CONNECTED', success: true }, '*');
      setTimeout(() => window.close(), 1500);
    } else {
      // Fallback: redirect to web app
      setTimeout(() => { window.location.replace('/'); }, 1500);
    }
  </script>
</body></html>""")
    except Exception as e:
        logger.error(f"OAuth callback error: {e}")
        return HTMLResponse(content=f"""<!DOCTYPE html>
<html><head><title>Gmail Error</title></head>
<body style="background:#0A0E1A;color:#E05555;font-family:sans-serif;
             display:flex;align-items:center;justify-content:center;
             height:100vh;margin:0;text-align:center">
  <div>
    <div style="font-size:48px;margin-bottom:16px">❌</div>
    <div style="font-size:16px;font-weight:600">Connection Failed</div>
    <div style="font-size:12px;color:#8A9BBF;margin-top:8px">{str(e)[:200]}</div>
  </div>
  <script>
    if (window.opener) {{
      window.opener.postMessage({{ type: 'GMAIL_ERROR', error: '{str(e)[:100]}' }}, '*');
      setTimeout(() => window.close(), 3000);
    }} else {{
      setTimeout(() => {{ window.location.replace('/'); }}, 3000);
    }}
  </script>
</body></html>""")


@gmail_router.post("/gmail/logout")
async def gmail_logout():
    """Clear Gmail OAuth token from memory."""
    from src.integrations.gmail_oauth import logout
    logout()
    return {"status": "logged_out", "message": "Gmail disconnected successfully"}


@gmail_router.get("/gmail/status")
async def gmail_status():
    """Check Gmail connection status."""
    from src.integrations.gmail_oauth import is_authenticated, is_configured

    configured = is_configured()
    authenticated = is_authenticated()

    result = {
        "configured":    configured,
        "authenticated": authenticated,
        "ready":         configured and authenticated,
    }

    if authenticated:
        try:
            from src.integrations.gmail_oauth import get_stored_credentials
            from src.integrations.gmail_client import get_user_profile
            creds = get_stored_credentials()
            if creds:
                profile = get_user_profile(creds)
                result["email"] = profile.get("email", "unknown")
        except Exception:
            pass

    return result


# ============================================================
# Gmail Messages
# ============================================================

@gmail_router.get("/gmail/messages")
async def list_gmail_messages(
    max_results: int = Query(20, ge=1, le=50),
    query: str = Query("", description="Gmail search query")
):
    """List recent Gmail messages."""
    from src.integrations.gmail_oauth import get_stored_credentials, is_authenticated
    from src.integrations.gmail_client import list_messages

    if not is_authenticated():
        raise HTTPException(
            status_code=401,
            detail="Not authenticated. Visit /auth/google/start to connect Gmail."
        )

    creds = get_stored_credentials()
    if not creds:
        raise HTTPException(status_code=401, detail="Invalid credentials. Please re-authenticate.")

    try:
        messages = list_messages(creds, max_results=max_results, query=query)
        return {"messages": messages, "count": len(messages)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gmail API error: {str(e)}")


# ============================================================
# Single Message Reader
# ============================================================

@gmail_router.get("/gmail/messages/{message_id}")
async def get_gmail_message(message_id: str):
    """Get full content of a single Gmail message for reading."""
    from src.integrations.gmail_oauth import get_stored_credentials, is_authenticated
    from src.integrations.gmail_client import get_message
    from src.integrations.gmail_parser import parse_gmail_message

    if not is_authenticated():
        raise HTTPException(status_code=401, detail="Not authenticated")

    creds = get_stored_credentials()
    if not creds:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    try:
        raw_message = get_message(creds, message_id, format="full")
        parsed = parse_gmail_message(raw_message)
        return {
            "message_id": message_id,
            "subject":    parsed.get("subject", ""),
            "from_addr":  parsed.get("from_addr", ""),
            "from_name":  parsed.get("from_name", ""),
            "to_addr":    parsed.get("to_addr", ""),
            "date":       parsed.get("date", ""),
            "body_text":  parsed.get("body_text", "")[:5000],
            "body":       parsed.get("body", "")[:5000],
            "snippet":    raw_message.get("snippet", ""),
            "links":      parsed.get("links", []),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Deep Scan
# ============================================================

@gmail_router.post("/gmail/deep_scan")
async def gmail_deep_scan(req: DeepScanRequest):
    """
    Deep scan a Gmail message using full headers + auth results.
    Sends parsed email through the existing analysis pipeline.
    """
    from src.integrations.gmail_oauth import get_stored_credentials, is_authenticated
    from src.integrations.gmail_client import get_message
    from src.integrations.gmail_parser import parse_gmail_message

    if not is_authenticated():
        raise HTTPException(
            status_code=401,
            detail="Not authenticated. Visit /auth/google/start to connect Gmail."
        )

    creds = get_stored_credentials()
    if not creds:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    # Fetch message from Gmail API
    try:
        raw_message = get_message(creds, req.message_id, format="full")
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Message not found: {str(e)}")

    # Parse into unified object
    try:
        email_obj = parse_gmail_message(raw_message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Parse error: {str(e)}")

    # Send through existing analysis pipeline
    try:
        result = await _run_analysis_pipeline(email_obj)
        # Add auth summary to result
        result["auth_summary"] = email_obj.get("auth", {})
        result["trust_features"] = email_obj.get("trust_features", {})
        result["deep_scan"] = True
        result["links_extracted"] = len(email_obj.get("links", []))
        result["links_analysis"] = email_obj.get("links", [])
        return result
    except Exception as e:
        logger.error(f"Analysis pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")


async def _run_analysis_pipeline(email_obj: dict) -> dict:
    """
    Run the existing analysis pipeline on a parsed email object.
    This mirrors the logic in /analyze endpoint.
    """
    import sys
    from pathlib import Path

    # Import existing pipeline
    from src.analyzers.analyzer_pipeline import run_analyzers
    from src.inference.single_email_predict import _rule_based_fusion, _format_expert_outputs
    from src.inference.explain import generate_evidence

    # Import globals from api.py
    import api as api_module

    text = email_obj.get("body", "")
    subject = email_obj.get("subject", "")
    from_addr = email_obj.get("from_addr", "")
    reply_to = email_obj.get("reply_to", "")
    return_path = email_obj.get("return_path", "")
    links = email_obj.get("links", [])
    trust = email_obj.get("trust_features", {})
    auth = email_obj.get("auth", {})

    # Build URLs string from extracted links
    urls_str = "\n".join(l["actual_url"] for l in links if l.get("actual_url"))

    # Run analyzers
    import os as _os
    _gsb_key = _os.getenv("GOOGLE_SAFE_BROWSING_KEY", "")
    analyzer_scores = run_analyzers(
        body=text,
        subject=subject,
        from_addr=from_addr,
        reply_to=reply_to,
        return_path=return_path,
        spf_result=auth.get("spf", "unknown"),
        dkim_result=auth.get("dkim", "unknown"),
        dmarc_result=auth.get("dmarc", "unknown"),
        urls=urls_str,
        use_blacklist_apis=bool(_gsb_key),
        gsb_key=_gsb_key or None,
    )

    optional_fields = {
        "url_score":     max(
            analyzer_scores.get("url_score", 0.0),
            analyzer_scores.get("typosquat_score", 0.0)
        ),
        "sender_score":  max(
            analyzer_scores.get("sender_score", 0.0),
            analyzer_scores.get("header_score", 0.0)
        ),
        "blacklist_hit": analyzer_scores.get("blacklist_hit", 0.0),
        "rule_score":    0.0,
    }

    # Run 3 expert models
    eo = api_module._runner.predict(text, optional_fields=optional_fields)

    # Fusion
    result = api_module._fusion.predict(eo) if api_module._fusion else _rule_based_fusion(eo)
    fmt = _format_expert_outputs(eo)
    evidence = generate_evidence(eo, result["final_verdict"], result["final_risk_score"])

    # Trusted domain override — sender only, no free email providers
    import json as _json, re as _re, os as _os
    from pathlib import Path as _Path
    _FREE_PROVIDERS = {
        "gmail.com","yahoo.com","hotmail.com","outlook.com",
        "protonmail.com","icloud.com","aol.com","mail.com",
        "proton.me","yandex.com","zoho.com","fastmail.com",
    }
    _trusted_path = _Path("data/trusted_domains.json")
    if _trusted_path.exists() and from_addr:
        _trusted = set(_json.load(open(_trusted_path, encoding="utf-8")))
        _email_match = _re.search(r'@([\w.\-]+\.\w{2,})', from_addr)
        if _email_match:
            _sender_domain = _email_match.group(1).lower()
            _root = ".".join(_sender_domain.split(".")[-2:])
            _has_subdomain = _sender_domain.count(".") >= 2
            _is_trusted = _sender_domain in _trusted or _root in _trusted
            _is_free = _sender_domain in _FREE_PROVIDERS or _root in _FREE_PROVIDERS
            if _is_trusted and not _is_free:
                _score = result["final_risk_score"]
                if _has_subdomain:
                    if _score > 0.60:
                        result["final_risk_score"] = round(_score * 0.50, 4)
                        result["final_verdict"] = "suspicious" if result["final_risk_score"] > 0.20 else "legitimate"
                        result["confidence"] = 0.65
                else:
                    if _score > 0.40:
                        result["final_risk_score"] = round(_score * 0.25, 4)
                        result["final_verdict"] = "suspicious" if result["final_risk_score"] > 0.20 else "legitimate"
                        result["confidence"] = 0.70

    # SPF/DKIM/DMARC override — if all pass, boost legitimacy
    if (trust.get("spf_pass") and trust.get("dkim_pass") and
            trust.get("dmarc_pass") and result["final_risk_score"] > 0.50):
        result["final_risk_score"] = round(result["final_risk_score"] * 0.30, 4)
        result["final_verdict"] = "suspicious" if result["final_risk_score"] > 0.20 else "legitimate"
        result["confidence"] = 0.75
        evidence.insert(0, "SPF, DKIM, and DMARC all passed — strong authentication signals")

    verdict    = result["final_verdict"]
    risk_score = result["final_risk_score"]
    risk_pct   = int(risk_score * 100)

    rec_map = {
        "phishing":   "Do not click any links or provide personal information. Delete and report immediately.",
        "suspicious": "Verify the sender identity before responding. Do not click unknown links.",
        "legitimate": "This email appears safe. Always stay vigilant with unexpected requests.",
    }

    return {
        "verdict":      verdict,
        "risk_score":   round(risk_score, 4),
        "confidence":   round(result.get("confidence", 0.0), 4),
        "risk_pct":     risk_pct,
        "binary_score": round(fmt["binary"]["phishing_score"], 4),
        "cyber_score":  round(fmt["cyber_context"]["cyber_context_score"], 4),
        "intent_label": fmt["intent_context"]["intent_context_label"],
        "fusion_score": round(risk_score, 4),
        "evidence":     evidence[:6],
        "recommendation": rec_map.get(verdict, ""),
    }
