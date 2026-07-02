"""
src/integrations/gmail_oauth.py
Google OAuth 2.0 — No PKCE, simple flow
"""

import os
import json
import logging
import secrets
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
_token_store: dict = {}


def get_client_secrets_file() -> Optional[str]:
    cred_dir = Path("credentials")
    if cred_dir.exists():
        for f in cred_dir.glob("client_secret_*.json"):
            return str(f)
    for p in [Path("credentials/google_client_secret.json"),
              Path("credentials/client_secret.json")]:
        if p.exists():
            return str(p)
    return None


def get_client_config() -> dict:
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except ImportError:
        pass

    redirect_uri = os.getenv(
        "GOOGLE_REDIRECT_URI",
        "http://localhost:8000/auth/google/callback"
    )

    # Priority 1: JSON file
    secrets_file = get_client_secrets_file()
    if secrets_file:
        data = json.load(open(secrets_file, encoding="utf-8"))
        web  = data.get("web", data.get("installed", {}))
        cid  = web.get("client_id", "")
        csec = web.get("client_secret", "")
        if cid and csec:
            logger.info(f"OAuth credentials from file: {secrets_file}")
            logger.info(f"client_id[:20]  = {cid[:20]}")
            logger.info(f"secret[:4]      = {csec[:4]}")
            return {"client_id": cid, "client_secret": csec, "redirect_uri": redirect_uri}

    # Priority 2: env vars
    cid  = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    csec = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    if cid and csec:
        logger.info(f"OAuth credentials from env vars")
        logger.info(f"client_id[:20]  = {cid[:20]}")
        logger.info(f"secret[:4]      = {csec[:4]}")
        return {"client_id": cid, "client_secret": csec, "redirect_uri": redirect_uri}

    raise ValueError(
        "Google OAuth not configured. "
        "Place client_secret_*.json in credentials/ folder."
       
    )


def get_auth_url() -> tuple:
    """Build authorization URL manually — no PKCE at all."""
    import urllib.parse

    config = get_client_config()
    state  = secrets.token_urlsafe(16)
    _token_store["oauth_state"] = state

    params = {
        "client_id":     config["client_id"],
        "redirect_uri":  config["redirect_uri"],
        "response_type": "code",
        "scope":         " ".join(SCOPES),
        "access_type":   "offline",
        "prompt":        "consent",
        "state":         state,
        # NO code_challenge, NO code_challenge_method, NO code_verifier
    }

    auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params)
    logger.info(f"Auth URL built (no PKCE): {auth_url[:80]}...")
    return auth_url, state


def exchange_code_for_token(code: str, state: str) -> dict:
    """Exchange code for token — manual request, no PKCE."""
    import urllib.request
    import urllib.parse

    config = get_client_config()

    # Simple POST — no code_verifier
    data = urllib.parse.urlencode({
        "code":          code,
        "client_id":     config["client_id"],
        "client_secret": config["client_secret"],
        "redirect_uri":  config["redirect_uri"],
        "grant_type":    "authorization_code",
        # NO code_verifier
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://oauth2.googleapis.com/token",
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            token_response = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8")
        logger.error(f"Token exchange failed: {e.code} {error_body}")
        raise ValueError(f"Token exchange failed: {error_body}")

    access_token  = token_response.get("access_token", "")
    refresh_token = token_response.get("refresh_token", "")

    if not access_token:
        raise ValueError(f"No access token in response: {token_response}")

    token_data = {
        "token":         access_token,
        "refresh_token": refresh_token,
        "token_uri":     "https://oauth2.googleapis.com/token",
        "client_id":     config["client_id"],
        "client_secret": config["client_secret"],
        "scopes":        SCOPES,
        "expiry":        None,
    }

    _token_store["credentials"] = token_data
    _token_store.pop("oauth_state", None)
    logger.info("Gmail OAuth token obtained successfully ✅")
    return token_data


def get_stored_credentials():
    from google.oauth2.credentials import Credentials
    token_data = _token_store.get("credentials")
    if not token_data:
        return None
    try:
        return Credentials(
            token=token_data["token"],
            refresh_token=token_data.get("refresh_token"),
            token_uri=token_data.get("token_uri", "https://oauth2.googleapis.com/token"),
            client_id=token_data.get("client_id"),
            client_secret=token_data.get("client_secret"),
            scopes=token_data.get("scopes", SCOPES),
        )
    except Exception as e:
        logger.error(f"Credentials build error: {e}")
        return None


def is_authenticated() -> bool:
    return "credentials" in _token_store


def logout():
    _token_store.clear()
    logger.info("Gmail token cleared")


def is_configured() -> bool:
    try:
        get_client_config()
        return True
    except ValueError:
        return False
    





  
