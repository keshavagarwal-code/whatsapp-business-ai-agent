"""FastAPI app: WhatsApp webhook, health check, and a /chat demo endpoint.

Run:  uvicorn whatsapp_ai_agent.app:app --reload
The webhook is idempotent on ``message_id`` (in-memory set): Meta retries
deliveries, so a retried webhook must not double-answer or double-return.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .agent import Agent
from .config import settings
from .llm import MockLLM, OpenAICompatibleLLM
from .logging_setup import log_safe, setup_logging
from .whatsapp import parse_incoming, send_message, verify_signature, verify_webhook_token

setup_logging()
app = FastAPI(title="WhatsApp Business AI Agent", version="0.1.0")
_seen_message_ids: set[str] = set()


@lru_cache(maxsize=1)
def get_agent() -> Agent:
    if settings.use_mock_llm or not settings.openai_api_key:
        llm = MockLLM()
    else:
        llm = OpenAICompatibleLLM(
            settings.openai_api_key, settings.openai_base_url, settings.model_name
        )
    return Agent(settings, llm=llm)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    sender_id: str = "demo"


class ChatResponse(BaseModel):
    reply: str
    intent: str
    citations: list[str]
    tools_used: list[str]
    confidence: float
    escalated: bool
    escalate_reason: str
    request_id: str
    latency_ms: float


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": settings.model_name,
        "mock_llm": settings.use_mock_llm or not settings.openai_api_key,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    result = get_agent().handle(req.message, sender_id=req.sender_id)
    return ChatResponse(
        reply=result.reply,
        intent=result.intent,
        citations=result.citations,
        tools_used=result.tools_used,
        confidence=round(result.confidence, 3),
        escalated=result.escalated,
        escalate_reason=result.escalate_reason,
        request_id=result.request_id,
        latency_ms=result.latency_ms,
    )


@app.get("/webhook")
def webhook_verify(request: Request) -> Response:
    params = request.query_params
    challenge = verify_webhook_token(
        params.get("hub.mode"),
        params.get("hub.verify_token"),
        settings.whatsapp_verify_token,
        params.get("hub.challenge"),
    )
    if challenge is None:
        return JSONResponse({"error": "verification failed"}, status_code=403)
    return Response(content=challenge, media_type="text/plain")


@app.post("/webhook")
async def webhook_receive(request: Request) -> JSONResponse:
    body = await request.body()
    if not verify_signature(
        body, request.headers.get("X-Hub-Signature-256"), settings.whatsapp_app_secret
    ):
        return JSONResponse({"error": "invalid signature"}, status_code=403)
    payload = await request.json()
    msg = parse_incoming(payload)
    if msg is None:
        return JSONResponse({"status": "ignored"})  # status updates, non-text, etc.
    if msg.message_id in _seen_message_ids:
        return JSONResponse({"status": "duplicate"})
    _seen_message_ids.add(msg.message_id)
    log_safe(f"incoming from {msg.sender_id}: {msg.text}")
    result = get_agent().handle(msg.text, sender_id=msg.sender_id)
    sent = send_message(
        settings.whatsapp_phone_number_id,
        settings.whatsapp_access_token,
        msg.sender_id,
        result.reply,
    )
    return JSONResponse({"status": "ok", "escalated": result.escalated, "sent": sent})
