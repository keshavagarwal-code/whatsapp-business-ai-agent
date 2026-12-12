# WhatsApp Business AI Agent

A FastAPI service that answers customer questions on WhatsApp with RAG over a
business knowledge base, calls tools (order lookup, product search, returns,
human handoff), and escalates to a human instead of guessing.

Built as a portfolio project for Forward Deployed / Applied AI Engineer roles.
The business is **Aurelia Skincare**, a fictional DTC retailer — all data is
sample data, no real customers, no secrets committed.

## What it does

- Receives WhatsApp Cloud API webhooks (`POST /webhook`), verifies the
  HMAC-SHA256 signature, parses the message, replies via the Graph API.
- **RAG:** TF-IDF retrieval over 7 Markdown knowledge-base docs (shipping,
  returns, products, store hours, payments, loyalty, routine) — no vector DB,
  no API calls, fully deterministic.
- **Tools:** order status, product search, return initiation (auto-approve
  ≤ $150, human review above), human handoff — typed, with error handling.
- **Guardrails:** PII redaction before logging, prompt-injection heuristics,
  disallowed topics (medical diagnosis, legal), confidence-based escalation.
- **Tracing:** structured JSON logs per turn — request_id, intent, tools,
  citations, confidence, latency, token/cost estimate. No PII in logs.
- **Evals:** 26-case dataset with deterministic graders, run in CI.

## 30-second demo

No WhatsApp, no API key needed — the MockLLM answers only from retrieved
context, so the demo is free and reproducible:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/demo.py
```

```
You: How long does shipping to Singapore take?
Aurelia: Orders in Singapore are delivered in 1-2 business days. [shipping]
  Shipping is free for orders over $60, otherwise a flat $4.90 delivery fee
  applies. [shipping]

You: Where is my order ORD-1002?
Aurelia: Order ORD-1002: status shipped, ETA 9 Dec 2026.
  Items: Hyaluronic Hydra Serum x1. Total $54.00.

You: I want to return order ORD-1004, please refund me.
Aurelia: Return request RMA-1004 for order ORD-1004 ($208.00) needs a human
  review because it is above our $150 auto-approval limit…

You: Do you sell dog food?
Aurelia: I don't have a confident answer for that from our help centre.
  I've flagged it for a human team member…
```

## Run the API

```bash
uvicorn whatsapp_ai_agent.app:app --reload   # PYTHONPATH=src, or pip install -e .
curl localhost:8000/health
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message": "How much is the Vitamin C serum?"}'
# → {"reply": "…costs $68.00… [products]", "citations": ["products"], …}

docker compose up --build   # same service on :8000
```

To use a real model instead of the mock: copy `.env.example` to `.env`,
set `OPENAI_API_KEY` and `USE_MOCK_LLM=false`. Any OpenAI-compatible
endpoint works via `OPENAI_BASE_URL`.

## Architecture

```mermaid
flowchart LR
    WA[WhatsApp Cloud API] -->|POST /webhook, HMAC verified| API[FastAPI app]
    API --> Agent[Agent orchestrator]
    Agent --> G[Guardrails]
    Agent --> T[Tools: orders, products, returns, handoff]
    Agent --> R[TF-IDF retrieval over KB *.md]
    Agent --> L[LLM: OpenAI-compatible or MockLLM]
    Agent --> Log[Structured JSON logs + traces]
```

Full version with design decisions: [docs/architecture.md](docs/architecture.md).
WhatsApp setup + production notes: [docs/deployment.md](docs/deployment.md).

## Eval results

`python evals/run_evals.py` — 26 cases, deterministic MockLLM, no API calls.
Full per-case table: [evals/results.md](evals/results.md).

| Metric | Score |
|---|---|
| Cases | 26 |
| Retrieval recall@3 | 100% |
| Grounded-answer rate | 100% |
| Tool-selection accuracy | 100% |
| Escalation accuracy | 100% |
| Avg latency (MockLLM, local) | 1.0 ms |

Read these honestly: they measure the **retrieval + tool + guardrail plumbing**
with a deterministic mock that answers only from context — not generation
quality with a real LLM. Re-run the same dataset with `USE_MOCK_LLM=false`
before claiming the numbers transfer; see [docs/evals.md](docs/evals.md).

## Tests

```bash
python -m pytest -q        # 24 tests
ruff check src tests evals scripts && ruff format --check src tests evals scripts
```

Tests cover webhook verification, HMAC signature, retrieval, order/return
flows, PII redaction, injection + medical refusal, escalation, and the
`/health` and `/chat` endpoints.

## Design decisions

- **Rules for tool selection, LLM for wording.** Order/return/handoff is
  deterministic intent logic, not LLM function-calling guesswork — so tool
  accuracy is measurable and the agent can't invent an order status.
- **TF-IDF, no vector DB.** The KB is 7 small docs; TF-IDF is free,
  instant and reproducible. `Retriever.search` is one method, so an
  embedding retriever can swap in without touching the agent.
- **Escalate rather than guess.** Low confidence, no grounding, sensitive
  complaints, refunds above $150, or a customer asking for a human all
  escalate. A wrong confident answer on WhatsApp costs more than a handoff.
- **Idempotent webhooks.** Meta retries deliveries; `message_id` is deduped
  so a retry never double-answers. (In production that set belongs in Redis,
  not process memory.)

## Limitations

- MockLLM is extractive: replies quote retrieved sentences, so they can be
  wordier than a real LLM's. The real-LLM path is wired in but not eval'd here.
- TF-IDF misses paraphrases an embedding retriever would catch (e.g. "refund"
  vs "refunds" is handled only where the KB wording matches).
- Order store is a JSON file; the webhook dedupe set is in-memory; no
  WhatsApp template messages for the 24-hour window yet.
- No real WhatsApp credentials are included — see `docs/deployment.md` to
  connect your own Meta app.
