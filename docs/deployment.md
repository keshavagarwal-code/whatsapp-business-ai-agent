# Deployment — WhatsApp Cloud API

## 1. Create the Meta app

1. Go to [developers.facebook.com](https://developers.facebook.com) → My Apps → Create App → **Other** → **Business**.
2. Add the **WhatsApp** product, then create a test phone number (Meta gives you
   one) or register your own business number.
3. In WhatsApp → API Setup, note the **Phone Number ID** and generate a
   **temporary access token** (replace with a permanent system-user token in production).

## 2. Configure this service

```bash
cp .env.example .env
# fill in:
#   WHATSAPP_VERIFY_TOKEN  — any random string you choose; must match step 3
#   WHATSAPP_APP_SECRET    — App Secret from App Settings → Basic
#   WHATSAPP_ACCESS_TOKEN  — token from step 1
#   WHATSAPP_PHONE_NUMBER_ID
#   OPENAI_API_KEY         — optional; leave blank for MockLLM demo mode
```

## 3. Expose the webhook and subscribe

The webhook must be publicly reachable over HTTPS (ngrok for local dev,
or deploy the Docker image behind any HTTPS reverse proxy):

```bash
docker compose up --build
# or: uvicorn whatsapp_ai_agent.app:app --host 0.0.0.0 --port 8000
```

In WhatsApp → Configuration → Webhook:

- **Callback URL:** `https://<your-host>/webhook`
- **Verify token:** the same `WHATSAPP_VERIFY_TOKEN`
- Subscribe to the **`messages`** webhook field.

Meta will GET `/webhook?hub.mode=subscribe&hub.verify_token=...&hub.challenge=...`
and expects the challenge echoed back — that is what `GET /webhook` does.

## 4. Test end to end

Send a WhatsApp message to the test number, e.g. *"Where is my order ORD-1002?"*.
Check the logs for the structured turn trace (`request_id`, `intent`, `tools_used`,
`confidence`, `latency_ms`). Then try `POST /chat` locally for the same path
without WhatsApp (see README).

## Production notes

- **Retries & idempotency:** Meta retries a webhook if you don't answer within
  20 seconds. This service dedupes on `message_id` and always returns 200 for
  parsed messages, even if sending the reply fails — the send is best-effort and
  never makes the webhook 500. Move the dedupe set to Redis/a DB when you run
  more than one replica.
- **Rate limits:** Meta caps outbound messages per phone number (tiered by
  quality rating). The agent sends at most one reply per incoming message;
  add a queue + backoff before raising volume.
- **Timeouts:** keep the LLM call under ~15s; if it times out, reply with a
  holding message and escalate rather than letting Meta retry.
- **Secrets:** all credentials come from the environment. `.env` is gitignored;
  in production use your platform's secret store, not a file.
- **24-hour window:** WhatsApp only allows free-form replies within 24 hours
  of the customer's last message; outside that window you must use a template
  message. This service does not yet implement templates — that is a known gap.
- **Monitoring:** alert on escalation rate (a spike usually means a retrieval
  or LLM regression) and on webhook 403s (a rotated app secret).
