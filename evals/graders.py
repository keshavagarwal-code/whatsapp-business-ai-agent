"""Graders for the eval harness — all deterministic, no LLM judge.

- ``keyword_grounding``: fraction of expected keywords present in the reply
  (case-insensitive). A case passes when at least half its keywords appear.
- ``retrieval_recall``: whether the expected doc is in the top-k retrieved docs.
- ``tool_accuracy`` / ``escalation_accuracy``: exact match against the dataset.
"""

from __future__ import annotations


def keyword_grounding(reply: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lowered = reply.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lowered)
    return hits / len(keywords)


def keyword_pass(reply: str, keywords: list[str], threshold: float = 0.5) -> bool:
    if not keywords:
        return True
    return keyword_grounding(reply, keywords) >= threshold
