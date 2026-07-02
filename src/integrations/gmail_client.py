"""
src/integrations/gmail_client.py
Gmail API client — fetch messages using OAuth credentials
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def build_gmail_service(credentials):
    """Build Gmail API service from credentials."""
    from googleapiclient.discovery import build
    return build("gmail", "v1", credentials=credentials)


def list_messages(credentials, max_results: int = 20, query: str = "") -> list:
    """
    List recent Gmail messages.
    Returns list of {message_id, subject, from, date, snippet}
    """
    service = build_gmail_service(credentials)
    results = []

    try:
        params = {
            "userId": "me",
            "maxResults": max_results,
        }
        if query:
            params["q"] = query

        response = service.users().messages().list(**params).execute()
        messages = response.get("messages", [])

        for msg in messages:
            msg_id = msg["id"]
            # Get metadata only (faster)
            detail = service.users().messages().get(
                userId="me",
                id=msg_id,
                format="metadata",
                metadataHeaders=["Subject", "From", "Date"]
            ).execute()

            headers = detail.get("payload", {}).get("headers", [])
            subject = next((h["value"] for h in headers if h["name"] == "Subject"), "(No Subject)")
            from_   = next((h["value"] for h in headers if h["name"] == "From"), "Unknown")
            date_   = next((h["value"] for h in headers if h["name"] == "Date"), "")

            results.append({
                "message_id": msg_id,
                "thread_id":  detail.get("threadId", ""),
                "subject":    subject[:100],
                "from":       from_[:100],
                "date":       date_[:50],
                "snippet":    detail.get("snippet", "")[:200],
            })

    except Exception as e:
        logger.error(f"Gmail list_messages error: {e}")
        raise

    return results


def get_message(credentials, message_id: str, format: str = "full") -> dict:
    """
    Fetch a single Gmail message by ID.
    format: "full" | "raw" | "metadata"
    """
    service = build_gmail_service(credentials)

    try:
        message = service.users().messages().get(
            userId="me",
            id=message_id,
            format=format,
        ).execute()
        return message
    except Exception as e:
        logger.error(f"Gmail get_message error: {e}")
        raise


def get_user_profile(credentials) -> dict:
    """Get Gmail user profile."""
    service = build_gmail_service(credentials)
    try:
        profile = service.users().getProfile(userId="me").execute()
        return {
            "email":          profile.get("emailAddress", ""),
            "messages_total": profile.get("messagesTotal", 0),
            "threads_total":  profile.get("threadsTotal", 0),
        }
    except Exception as e:
        logger.error(f"Gmail get_profile error: {e}")
        return {"email": "unknown", "messages_total": 0, "threads_total": 0}
