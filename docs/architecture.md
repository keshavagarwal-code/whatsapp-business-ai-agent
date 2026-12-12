# Architecture

```
WhatsApp Cloud API
        │  POST /webhook  (HMAC-SHA256 verified)
        ▼
FastAPI app (src/whatsapp_ai_agent/app.py)
  ├─ GET  /webhook  — Meta verification (hub.challenge)
  ├─ POST /webhook  — parse → agent → send reply (idempotent on message_id)
  ├─ POST /chat     — demo / testing endpoint, same agent path
  └─ GET  /health
        │
        ▼
Agent (agent.py) — the orchestrator, no LLM calls except step 4
  1. Guardrails (guardrails.py)  — injection / disallowed topics, PII redaction
  2. Intent + tools (tools.py)   — order lookup, returns, product search, handoff
  3. Retrieval (retrieval.py)    — TF-IDF over data/knowledge_base/*.md, top 3
  4. Generation (llm.py)         — OpenAI-compatible client, or deterministic MockLLM
  5. Confidence check            — low score / no grounding → human escalation
        │
        ▼
Structured JSON logs + per-turn trace (logging_setup.py / tracing.py):
request_id, intent, tools, citations, confidence, latency, token/cost estimate.
PII is redacted before anything is logged.
```

## Design decisions

- **Rules for tool selection, LLM for wording.** Tool choice (order / return /
  handoff) is deterministic regex + intent rules, not LLM function-calling
  guesswork. That makes tool-selection accuracy measurable (see `evals/`) and
  avoids the agent inventing an order status.
- **TF-IDF retrieval, no vector DB.** The knowledge base is 7 small Markdown
  files. TF-IDF is deterministic, free, starts instantly, and is easy to
  evaluate. The `Retriever.search` interface is one method, so an embedding
  retriever can replace it without touching the agent.
- **MockLLM answers only from context.** The mock picks the retrieved sentences
  most relevant to the question. That is the grounding behaviour the evals
  measure — if the mock had to hallucinate to pass, the evals would be meaningless.
- **Escalate rather than guess.** Low retrieval confidence, no grounding, a
  sensitive complaint, a refund above $150, or a customer asking for a human
  all escalate. A wrong confident answer on WhatsApp costs more than a handoff.
- **Idempotent webhooks.** Meta retries deliveries; `message_id` is deduped in
  memory so a retry never double-answers (and never double-starts a return).
  In production this set belongs in Redis/a DB, not process memory.
- **No PII in logs.** Emails, phones and card numbers are redacted before
  logging, and the LLM prompt contains only the message + retrieved context.

## What I would change at real scale

- Replace TF-IDF with embeddings + a vector store once the KB passes ~1,000 docs.
- Move the dedupe set and the order store to a DB; add a queue (e.g. SQS) between
  the webhook and the agent so a slow LLM call never blocks Meta's 20s webhook window.
- Add a real LLM judge + human-labelled eval set alongside the keyword graders.
