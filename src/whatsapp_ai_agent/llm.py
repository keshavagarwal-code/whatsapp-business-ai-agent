"""LLM client abstraction.

``LLMClient`` is the only interface the agent depends on. Two implementations:
- ``OpenAICompatibleLLM`` — real calls over httpx to any OpenAI-compatible
  ``/chat/completions`` endpoint (OpenAI, Azure, local servers).
- ``MockLLM`` — deterministic, no network, no cost. It answers *only* from
  the retrieved context supplied in the prompt, which is exactly the
  grounding behaviour the evals measure. Used for tests, demo and evals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from .retrieval import tokenize


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class LLMResponse:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    def chat(self, messages: list[ChatMessage]) -> LLMResponse: ...


class OpenAICompatibleLLM:
    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 30.0):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the real LLM client")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[ChatMessage]) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0.2,
        }
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            content=choice,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
        )


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class MockLLM:
    """Grounded mock: picks the context sentences most relevant to the question.

    The agent prompt is always shaped as:
        Context:\n[doc] sentence...\n\nQuestion: ...\n\nTool results:\n...
    The mock parses that shape, scores sentences by token overlap with the
    question (tool-result sentences get a boost), and returns the top four
    with their citations. If nothing in the context matches, it says so
    explicitly — the agent treats that as low confidence and escalates.
    """

    def chat(self, messages: list[ChatMessage]) -> LLMResponse:
        prompt = messages[-1].content if messages else ""
        context, question, tool_text = "", "", ""
        m_ctx = re.search(r"Context:\n(.*?)\n\nQuestion:", prompt, re.DOTALL)
        m_q = re.search(r"Question:\s*(.*?)(?:\n\nTool results:|\Z)", prompt, re.DOTALL)
        # Tool block ends at the trailing instruction — that instruction is
        # not a tool result and must never be quoted back as an answer.
        m_tool = re.search(r"Tool results:\n(.*?)(?:\n\nAnswer|\Z)", prompt, re.DOTALL)
        if m_ctx:
            context = m_ctx.group(1).strip()
        if m_q:
            question = m_q.group(1).strip()
        if m_tool:
            tool_text = m_tool.group(1).strip()

        q_tokens = set(tokenize(question))
        tool_tokens = set(tokenize(tool_text))
        scored: list[tuple[float, str]] = []
        # Tool results are candidates too — and authoritative: an order-status
        # or return-confirmation sentence must be able to win over KB text.
        # (Previously only context sentences were candidates, so tool results
        # could only boost a KB sentence and never appear in the reply.)
        # (context_line, is_tool) pairs. Tool sentences get a flat authority
        # boost — NOT a per-token self-boost, which would rank long tool
        # sentences above the short confirmation sentence that matters.
        lines: list[tuple[str, bool]] = [(line, False) for line in context.splitlines()]
        if tool_text and tool_text != "None.":
            lines += [(line, True) for line in tool_text.splitlines()]
        for line, is_tool in lines:
            line = line.strip()
            if not line:
                continue
            # A context line is "[doc-id] sentence. sentence."
            tag = ""
            m_tag = re.match(r"\[([^\]]+)\]\s*(.*)", line)
            body = line
            if m_tag:
                tag, body = m_tag.group(1), m_tag.group(2)
            for sent in _SENTENCE_RE.split(body):
                sent = sent.strip()
                if len(sent) < 10:
                    continue
                toks = set(tokenize(sent))
                overlap = len(q_tokens & toks)
                if is_tool:
                    score = overlap + 5
                else:
                    score = overlap + len(tool_tokens & toks)
                if score > 0:
                    scored.append((float(score), f"{sent} [{tag}]" if tag else sent))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            content = (
                "I don't have that information in our help centre — "
                "let me connect you with a human team member who can help."
            )
        else:
            top = [s for _, s in scored[:4]]
            content = " ".join(top)
        return LLMResponse(
            content=content,
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(content) // 4),
        )
