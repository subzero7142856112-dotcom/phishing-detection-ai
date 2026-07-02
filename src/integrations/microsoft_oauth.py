"""
src/integrations/microsoft_oauth.py
Microsoft OAuth 2.0 for Outlook — simple flow, no PKCE
"""

import os
import json
import logging
import secrets
import urllib.parse
import urllib.request
from typing import Optional

logger = logging.getLogger(__name__)

SCOPES = [
    "https://graph.microsoft.com/Mail.Read",
    "https://graph.microsoft.com/User.Read",
    "offline_access",
]

_token_store: dict = {}


def get_client_config() -> dict:
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except ImportError:
        pass

    client_id     = os.getenv("MICROSOFT_CLIENT_ID", "").strip()
    client_secret = os.getenv("MICROSOFT_CLIENT_SECRET", "").strip()
    tenant_id     = os.getenv("MICROSOFT_TENANT_ID", "common").strip()
    redirect_uri  = os.getenv("MICROSOFT_REDIRECT_URI", "http://localhost:8000/auth/microsoft/callback").strip()

    if not client_id or not client_secret:
        raise ValueError("Microsoft OAuth not configured. Set MICROSOFT_CLIENT_ID and MICROSOFT_CLIENT_SECRET in .env")

    logger.info(f"Microsoft OAuth config: client_id[:8]={client_id[:8]}, tenant={tenant_id}")
    return {
        "client_id":     client_id,
        "client_secret": client_secret,
        "tenant_id":     tenant_id,
        "redirect_uri":  redirect_uri,
    }


def get_auth_url() -> tuple:
    """Build Microsoft OAuth authorization URL."""
    config = get_client_config()
    state  = secrets.token_urlsafe(16)
    _token_store["oauth_state"] = state

    params = {
        "client_id":     config["client_id"],
        "redirect_uri":  config["redirect_uri"],
        "response_type": "code",
        "scope":         " ".join(SCOPES),
        "state":         state,
        "response_mode": "query",
    }

    tenant = config["tenant_id"]
    auth_url = f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize?" + urllib.parse.urlencode(params)
    logger.info(f"Microsoft auth URL built: {auth_url[:80]}...")
    return auth_url, state


def exchange_code_for_token(code: str, state: str) -> dict:
    """Exchange authorization code for access token."""
    config = get_client_config()
    tenant = config["tenant_id"]

    data = urllib.parse.urlencode({
        "code":          code,
        "client_id":     config["client_id"],
        "client_secret": config["client_secret"],
        "redirect_uri":  config["redirect_uri"],
        "grant_type":    "authorization_code",
        "scope":         " ".join(SCOPES),
    }).encode("utf-8")

    token_url = f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
    req = urllib.request.Request(
        token_url,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            token_response = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8")
        logger.error(f"Microsoft token exchange failed: {e.code} {error_body}")
        raise ValueError(f"Token exchange failed: {error_body}")

    access_token  = token_response.get("access_token", "")
    refresh_token = token_response.get("refresh_token", "")

    if not access_token:
        raise ValueError(f"No access token in response: {token_response}")

    _token_store["credentials"] = {
        "access_token":  access_token,
        "refresh_token": refresh_token,
        "client_id":     config["client_id"],
        "client_secret": config["client_secret"],
        "tenant_id":     config["tenant_id"],
        "redirect_uri":  config["redirect_uri"],
    }
    _token_store.pop("oauth_state", None)
    logger.info("Microsoft OAuth token obtained successfully ✅")
    return _token_store["credentials"]


def refresh_access_token() -> Optional[str]:
    """Refresh the access token using refresh_token."""
    creds = _token_store.get("credentials", {})
    refresh_token = creds.get("refresh_token", "")
    if not refresh_token:
        return None

    tenant = creds.get("tenant_id", "common")
    data = urllib.parse.urlencode({
        "client_id":     creds["client_id"],
        "client_secret": creds["client_secret"],
        "refresh_token": refresh_token,
        "grant_type":    "refresh_token",
        "scope":         " ".join(SCOPES),
    }).encode("utf-8")

    token_url = f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
    req = urllib.request.Request(
        token_url,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            token_response = json.loads(resp.read().decode("utf-8"))
        new_token = token_response.get("access_token", "")
        if new_token:
            _token_store["credentials"]["access_token"] = new_token
            logger.info("Microsoft token refreshed ✅")
            return new_token
    except Exception as e:
        logger.error(f"Token refresh failed: {e}")
    return None


def get_access_token() -> Optional[str]:
    """Get current access token, refresh if needed."""
    creds = _token_store.get("credentials", {})
    return creds.get("access_token", "") or None


def is_authenticated() -> bool:
    return bool(_token_store.get("credentials", {}).get("access_token"))


def logout():
    _token_store.clear()
    logger.info("Microsoft token cleared")


def is_configured() -> bool:
    try:
        get_client_config()
        return True
    except ValueError:
        return False
