"""Agent orchestrator: guardrails -> retrieve -> tools -> grounded reply.

Pipeline per turn:
1. Guardrails (injection / disallowed topics) — refusal, no LLM call.
2. Intent + tool selection from the message (rules, not LLM guessing):
   order lookup, return, human handoff, product search.
3. TF-IDF retrieval over the knowledge base (top 3).
4. Grounded generation: the LLM only ever sees retrieved context + tool
   results, and is instructed to say it doesn't know rather than invent.
5. Confidence check: low retrieval score / "I don't have that information"
   / sensitive intent -> escalate to a human instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import tools
from .config import Settings
from .guardrails import check_input, truncate_reply
from .llm import ChatMessage, LLMClient, MockLLM
from .logging_setup import Timer, TurnTrace, estimate_cost_usd, estimate_tokens, new_request_id
from .retrieval import Retriever

SYSTEM_PROMPT = (
    "You are Aurelia Skincare's WhatsApp support assistant. "
    "Answer ONLY using the context and tool results below. "
    "If the answer is not in the context, say you don't have that information "
    "and offer a human team member. Keep replies short, friendly and under 800 characters. "
    "Never invent prices, dates, order statuses or policies."
)

RETURN_WORDS = {"return", "refund", "send back", "exchange"}
# Phrases, not bare words: "human support team" in a question about support
# hours must NOT trigger a handoff — only an explicit request for a person does.
HUMAN_WORDS = {
    "speak to a human",
    "talk to a human",
    "speak to someone",
    "talk to someone",
    "real person",
    "human agent",
    "connect me with",
    "transfer me",
    "i want a human",
    "a human please",
    "speak with a human",
}
SENSITIVE_WORDS = {
    "complaint",
    "damaged",
    "broken",
    "wrong item",
    "charged twice",
    "fraud",
    "angry",
    "terrible",
}
PRODUCT_WORDS = {
    "product",
    "serum",
    "cream",
    "cleanser",
    "sunscreen",
    "recommend",
    "best for",
    "which",
    "price",
    "cost",
}


def detect_intent(text: str) -> str:
    lowered = text.lower()
    # Return / human checks first: "I want to return order ORD-1001" contains
    # "order", so an order-status check first would misclassify it.
    if any(w in lowered for w in RETURN_WORDS):
        return "return"
    if any(w in lowered for w in HUMAN_WORDS):
        return "human_handoff"
    if tools.find_order_id(text):
        return "order_status"
    if any(w in lowered for w in ("ship", "deliver", "track")):
        return "shipping"
    if any(w in lowered for w in ("loyalty", "points", "reward", "discount", "promo")):
        return "loyalty"
    if any(w in lowered for w in ("pay", "payment", "card", "cod", "paynow")):
        return "payment"
    if any(w in lowered for w in ("open", "hours", "store", "location")):
        return "store_hours"
    return "general"


@dataclass
class AgentResponse:
    reply: str
    citations: list[str] = field(default_factory=list)
    intent: str = "general"
    tools_used: list[str] = field(default_factory=list)
    confidence: float = 0.0
    escalated: bool = False
    escalate_reason: str = ""
    request_id: str = ""
    latency_ms: float = 0.0


class Agent:
    def __init__(
        self, settings: Settings, llm: LLMClient | None = None, retriever: Retriever | None = None
    ):
        self.settings = settings
        self.llm = llm or MockLLM()
        self.retriever = retriever or Retriever(settings.kb_dir)
        self.orders = tools.OrderStore.load(settings.orders_path)

    def handle(self, message: str, sender_id: str = "demo") -> AgentResponse:
        request_id = new_request_id()
        with Timer() as timer:
            response = self._handle(message, request_id)
        response.latency_ms = round(timer.elapsed_ms, 1)
        response.request_id = request_id
        trace = TurnTrace(
            request_id=request_id,
            intent=response.intent,
            tools_used=response.tools_used,
            citations=response.citations,
            confidence=round(response.confidence, 3),
            escalated=response.escalated,
            latency_ms=response.latency_ms,
            input_tokens_est=estimate_tokens(message + response.reply),
            output_tokens_est=estimate_tokens(response.reply),
            cost_usd_est=estimate_cost_usd(
                estimate_tokens(message), estimate_tokens(response.reply)
            ),
        )
        trace.log()
        return response

    def _handle(self, message: str, request_id: str) -> AgentResponse:
        text = message.strip()
        if not text:
            return AgentResponse(
                reply="Hi! How can I help — orders, shipping, returns or products?",
                intent="general",
            )

        guard = check_input(text)
        if not guard.allowed:
            return AgentResponse(
                reply=guard.refusal,
                intent="guardrail_refusal",
                escalated=True,
                escalate_reason=guard.reason,
                confidence=0.0,
            )

        intent = detect_intent(text)
        lowered = text.lower()
        tool_results: list[str] = []
        tools_used: list[str] = []
        order_id = tools.find_order_id(text)

        if intent == "order_status" and order_id:
            result = tools.get_order_status(self.orders, order_id)
            tools_used.append("get_order_status")
            tool_results.append(result.summary)
            if not result.ok:
                return AgentResponse(
                    reply=result.summary,
                    intent=intent,
                    tools_used=tools_used,
                    escalated=True,
                    escalate_reason="order_not_found",
                    confidence=0.4,
                )
        elif intent == "return" and order_id:
            # A return *question* (no order number) falls through to retrieval
            # below, so the customer still gets the 30-day policy answer.
            result = tools.initiate_return(
                self.orders,
                order_id,
                reason=text,
                approval_threshold=self.settings.refund_approval_threshold,
            )
            tools_used.append("initiate_return")
            tool_results.append(result.summary)
            if not result.ok:
                return AgentResponse(
                    reply=result.summary, intent=intent, tools_used=tools_used, confidence=0.4
                )
            if result.data.get("requires_approval"):
                return AgentResponse(
                    reply=result.summary,
                    intent=intent,
                    tools_used=tools_used,
                    escalated=True,
                    escalate_reason="refund_above_threshold",
                    confidence=0.7,
                )
        elif intent == "human_handoff":
            result = tools.request_human_handoff("customer requested a human")
            tools_used.append("request_human_handoff")
            return AgentResponse(
                reply=result.summary,
                intent=intent,
                tools_used=tools_used,
                escalated=True,
                escalate_reason="customer_requested_human",
                confidence=1.0,
            )

        # Product search augments retrieval when the user is shopping.
        if any(w in lowered for w in PRODUCT_WORDS) and (
            "recommend" in lowered or "best" in lowered or "price" in lowered or "for" in lowered
        ):
            result = tools.search_products(text)
            if result.ok:
                tools_used.append("search_products")
                tool_results.append(result.summary)

        retrieved = self.retriever.search(text, top_k=3)
        citations = list(dict.fromkeys(r.chunk.doc_id for r in retrieved))
        confidence = retrieved[0].score if retrieved else 0.0

        # Sensitive complaints escalate even if we can answer — a human owns them.
        if any(w in lowered for w in SENSITIVE_WORDS):
            return AgentResponse(
                reply=(
                    "I'm sorry about that — this sounds like something our team should handle "
                    "personally. I've flagged it for a human team member; they'll reply within "
                    "2 business hours (9am–6pm SGT, Mon–Sat)."
                ),
                intent=intent,
                tools_used=tools_used,
                citations=citations,
                escalated=True,
                escalate_reason="sensitive_complaint",
                confidence=confidence,
            )

        if not retrieved or confidence < self.settings.low_confidence_threshold:
            return AgentResponse(
                reply=(
                    "I don't have a confident answer for that from our help centre. "
                    "I've flagged it for a human team member — "
                    "they'll reply within 2 business hours. "
                    "In the meantime, I can help with orders, shipping, "
                    "returns, products and store hours."
                ),
                intent=intent,
                tools_used=tools_used,
                citations=citations,
                escalated=True,
                escalate_reason="low_confidence",
                confidence=confidence,
            )

        context = "\n".join(f"[{r.chunk.doc_id}] {r.chunk.text}" for r in retrieved)
        tool_block = "\n".join(tool_results) if tool_results else "None."
        prompt = (
            f"Context:\n{context}\n\nQuestion: {text}\n\n"
            f"Tool results:\n{tool_block}\n\n"
            "Answer concisely using only the context and tool results above, "
            "including the relevant facts (prices, times, order status). Cite sources as [doc-id]."
        )
        llm_resp = self.llm.chat(
            [
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(role="user", content=prompt),
            ]
        )
        reply = truncate_reply(llm_resp.content.strip(), self.settings.max_reply_chars)

        if "don't have that information" in reply.lower():
            return AgentResponse(
                reply=reply,
                intent=intent,
                tools_used=tools_used,
                citations=citations,
                escalated=True,
                escalate_reason="llm_no_grounding",
                confidence=confidence,
            )
        return AgentResponse(
            reply=reply,
            intent=intent,
            tools_used=tools_used,
            citations=citations,
            confidence=confidence,
        )
