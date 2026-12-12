"""WhatsApp Cloud API webhook helpers: signature verification, parsing, replies.

Implements Meta's documented webhook contract:
- GET verification: ``hub.mode=subscribe`` + ``hub.verify_token`` -> echo ``hub.challenge``.
- POST: ``X-Hub-Signature-256: sha256=<hmac-sha256(body, app_secret)>``.
- Payload shape: entry[].changes[].value.messages[].
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

import httpx

GRAPH_API_URL = "https://graph.facebook.com/v21.0"


def verify_signature(payload: bytes, signature_header: str | None, app_secret: str) -> bool:
    """True when the HMAC-SHA256 signature matches. No secret configured -> False
    for signed checks is wrong: verification is skipped only when no secret is set
    (demo mode); callers must pass the header through in production."""
    if not app_secret:
        return True  # demo mode: nothing to verify against
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(f"sha256={expected}", signature_header)


def verify_webhook_token(
    mode: str | None, token: str | None, expected_token: str, challenge: str | None
) -> str | None:
    if mode == "subscribe" and token == expected_token and challenge:
        return challenge
    return None


@dataclass
class WhatsAppMessage:
    message_id: str
    sender_id: str
    text: str
    timestamp: str = ""


def parse_incoming(payload: dict) -> WhatsAppMessage | None:
    """Extract the first text message, or None for non-text / status payloads."""
    try:
        for entry in payload.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                for msg in value.get("messages", []):
                    if msg.get("type") != "text":
                        continue
                    body = msg.get("text", {}).get("body", "")
                    if not body:
                        continue
                    return WhatsAppMessage(
                        message_id=msg.get("id", ""),
                        sender_id=msg.get("from", ""),
                        text=body,
                        timestamp=msg.get("timestamp", ""),
                    )
    except (AttributeError, TypeError):
        return None
    return None


def build_reply_payload(to: str, text: str) -> dict:
    return {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "text",
        "text": {"preview_url": False, "body": text},
    }


def send_message(
    phone_number_id: str, access_token: str, to: str, text: str, timeout: float = 10.0
) -> bool:
    """Send via the Graph API. Returns False (no exception) on any failure —
    the webhook handler must never 500 because a send failed; it logs and
    relies on Meta's retry instead."""
    if not phone_number_id or not access_token:
        return False
    try:
        resp = httpx.post(
            f"{GRAPH_API_URL}/{phone_number_id}/messages",
            json=build_reply_payload(to, text),
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=timeout,
        )
        return resp.status_code < 300
    except httpx.HTTPError:
        return False
