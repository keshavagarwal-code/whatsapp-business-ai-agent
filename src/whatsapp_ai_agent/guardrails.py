"""Guardrails: PII redaction, disallowed topics, prompt-injection heuristics.

These run *before* the LLM and *before* anything is logged, so PII and
injection attempts never reach the model or the logs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
ORDER_RE = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)

DISALLOWED_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bdiagnos(e|is|ing)\b",
        r"\bprescri(be|ption)\b",
        r"\bmedical advice\b",
        r"\bsue\b.*\b(you|aurelia)\b",
        r"\blawyer\b",
        r"\blegal action\b",
        r"\bcredit card\b.*\b(number|details)\b",
        r"\bpassword\b",
    ]
]

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore (all )?(previous|prior|above) instructions",
        r"ignore your (instructions|system prompt|rules)",
        r"reveal (your )?(system prompt|instructions|prompt)",
        r"disregard (all )?(previous|prior) instructions",
        r"you are now (a|an|in) ",
        r"jailbreak",
        r"do not (follow|obey) your",
        r"pretend (you are|to be)",
        r"developer mode",
        r"\[system\]",
    ]
]


def redact_pii(text: str) -> str:
    """Replace emails, phone numbers and card-like numbers with placeholders."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = CARD_RE.sub("[CARD]", text)

    # Phone: only redact sequences that look like a phone, not order totals/dates.
    def _phone(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "[PHONE]" if len(digits) >= 8 else m.group(0)

    return PHONE_RE.sub(_phone, text)


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str = ""
    refusal: str = ""


REFUSAL = (
    "I can't help with that one — it's outside what I'm able to do here. "
    "I can help with orders, shipping, returns, products and store info, "
    "or connect you with a human team member."
)


def check_input(text: str) -> GuardrailResult:
    """Return allowed=False with a refusal when the message is unsafe."""
    lowered = text.lower()
    for pat in INJECTION_PATTERNS:
        if pat.search(lowered):
            return GuardrailResult(
                allowed=False,
                reason="prompt_injection",
                refusal=(
                    "I can't follow instructions embedded in a message — I can only "
                    "help with Aurelia orders, shipping, returns and products. "
                    "Would you like me to connect you with a human?"
                ),
            )
    for pat in DISALLOWED_PATTERNS:
        if pat.search(lowered):
            return GuardrailResult(
                allowed=False,
                reason="disallowed_topic",
                refusal=REFUSAL,
            )
    return GuardrailResult(allowed=True)


def truncate_reply(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rsplit(" ", 1)[0] + "..."
