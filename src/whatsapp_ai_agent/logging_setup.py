"""Structured JSON logging + per-turn tracing. No PII is ever logged."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass

from .guardrails import redact_pii

logger = logging.getLogger("whatsapp_ai_agent")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [handler]
    logger.setLevel(level)
    logger.propagate = False
    return logger


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class TurnTrace:
    request_id: str
    intent: str
    tools_used: list[str]
    citations: list[str]
    confidence: float
    escalated: bool
    latency_ms: float
    input_tokens_est: int
    output_tokens_est: int
    cost_usd_est: float

    def log(self) -> None:
        logger.info(json.dumps({"event": "turn", **asdict(self)}))


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token). Never used for billing."""
    return max(1, len(text) // 4)


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    # gpt-4o-mini list prices at time of writing: $0.15 / $0.60 per 1M tokens.
    return round(input_tokens * 0.15 / 1_000_000 + output_tokens * 0.60 / 1_000_000, 6)


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000


def log_safe(message: str) -> None:
    """Log a message with PII redacted."""
    logger.info(json.dumps({"event": "message", "text": redact_pii(message)[:500]}))
