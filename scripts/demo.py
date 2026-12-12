"""CLI demo conversation — no WhatsApp, no API key, MockLLM only.

Usage:
    python scripts/demo.py
    python scripts/demo.py "Where is my order ORD-1002?"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whatsapp_ai_agent.agent import Agent  # noqa: E402
from whatsapp_ai_agent.config import Settings  # noqa: E402
from whatsapp_ai_agent.llm import MockLLM  # noqa: E402

QUESTIONS = [
    "How long does shipping to Singapore take?",
    "What product do you recommend for dry skin?",
    "Where is my order ORD-1002?",
    "I want to return order ORD-1001.",
    "Do you sell dog food?",
]


def main() -> None:
    agent = Agent(Settings(), llm=MockLLM())
    questions = sys.argv[1:] or QUESTIONS
    for q in questions:
        result = agent.handle(q)
        print(f"\nYou: {q}")
        print(f"Aurelia: {result.reply}")
        print(
            f"  [intent={result.intent} tools={result.tools_used} "
            f"citations={result.citations} confidence={result.confidence:.2f} "
            f"escalated={result.escalated} latency={result.latency_ms:.0f}ms]"
        )


if __name__ == "__main__":
    main()
