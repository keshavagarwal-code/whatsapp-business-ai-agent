# Evals

## Dataset

`evals/dataset.jsonl` — 26 cases, each with:

- `question` — a realistic customer message
- `expected_intent`, `expected_keywords` — what a good grounded answer must contain
- `expected_tool` — which tool (if any) the agent should call
- `should_escalate` — whether a human should take over
- `relevant_doc` — which knowledge-base doc should be retrieved (null when the
  case is a guardrail / handoff case with no relevant doc)

Cases cover shipping, returns, products, store hours, payments, loyalty,
routine advice, order lookup (found / not found), auto-approved vs.
human-reviewed returns, complaints, medical-advice refusal, prompt injection,
and an out-of-scope question.

## How scoring works

All graders are deterministic — no LLM judge, so results are reproducible
(`evals/graders.py`):

| Metric | Definition |
|---|---|
| Retrieval recall@3 | Expected doc in the top 3 retrieved docs |
| Grounded-answer rate | ≥ half of the expected keywords appear in the reply (non-escalated cases only) |
| Tool-selection accuracy | Expected tool used — and no tool when none was expected |
| Escalation accuracy | Escalated flag matches `should_escalate` |
| Avg latency | Mean per-turn latency (MockLLM, local) |

## Running

```bash
python evals/run_evals.py
```

Writes `evals/results.md` with the summary table and per-case results.
See the README for the latest numbers.

## Known limits

- Keyword grounding is a proxy, not a judge: a reply can contain the right
  keywords and still be awkwardly worded, and a good paraphrase can miss a
  keyword. The per-case table in `results.md` exists so a human can spot that.
- The MockLLM is deliberately extractive, so grounded-answer rate measures
  retrieval + tool plumbing more than generation quality. Re-run the same
  dataset against the real LLM (`USE_MOCK_LLM=false`) before claiming the
  numbers transfer — the harness supports it, the numbers will differ.
