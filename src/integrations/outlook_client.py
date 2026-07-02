"""
src/integrations/outlook_client.py
Microsoft Graph API client for Outlook messages
"""

import logging
import requests
from typing import Optional

logger = logging.getLogger(__name__)

GRAPH_BASE = "https://graph.microsoft.com/v1.0"


def _headers(access_token: str) -> dict:
    return {
        "Authorization": f"Bearer {access_token}",
        "Content-Type":  "application/json",
    }


def get_user_profile(access_token: str) -> dict:
    """Get user profile from Microsoft Graph."""
    try:
        resp = requests.get(
            f"{GRAPH_BASE}/me",
            headers=_headers(access_token),
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        return {
            "email":        data.get("mail") or data.get("userPrincipalName", ""),
            "display_name": data.get("displayName", ""),
        }
    except Exception as e:
        logger.error(f"Outlook get_profile error: {e}")
        return {"email": "unknown", "display_name": ""}


def list_messages(access_token: str, max_results: int = 20, query: str = "") -> list:
    """
    List recent Outlook messages via Microsoft Graph.
    Returns list of {message_id, subject, from, date, snippet}
    """
    try:
        params = {
            "$top":     min(max_results, 50),
            "$orderby": "receivedDateTime desc",
            "$select":  "id,subject,from,receivedDateTime,bodyPreview,isRead",
        }
        if query:
            params["$search"] = f'"{query}"'

        resp = requests.get(
            f"{GRAPH_BASE}/me/messages",
            headers=_headers(access_token),
            params=params,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

        results = []
        for msg in data.get("value", []):
            from_obj  = msg.get("from", {}).get("emailAddress", {})
            from_addr = from_obj.get("address", "")
            from_name = from_obj.get("name", "")
            from_full = f"{from_name} <{from_addr}>" if from_name else from_addr

            results.append({
                "message_id": msg.get("id", ""),
                "subject":    (msg.get("subject") or "(No Subject)")[:100],
                "from":       from_full[:100],
                "date":       msg.get("receivedDateTime", "")[:50],
                "snippet":    (msg.get("bodyPreview") or "")[:200],
                "is_read":    msg.get("isRead", True),
            })

        return results

    except Exception as e:
        logger.error(f"Outlook list_messages error: {e}")
        raise


def get_message(access_token: str, message_id: str) -> dict:
    """Fetch a single Outlook message with full body and headers."""
    try:
        resp = requests.get(
            f"{GRAPH_BASE}/me/messages/{message_id}",
            headers={
                **_headers(access_token),
                "Prefer": 'outlook.body-content-type="html"',
            },
            params={
                "$select": "id,subject,from,toRecipients,replyTo,receivedDateTime,"
                           "body,internetMessageHeaders,bodyPreview,isRead"
            },
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()

    except Exception as e:
        logger.error(f"Outlook get_message error: {e}")
        raise
