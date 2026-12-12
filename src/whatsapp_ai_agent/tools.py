"""Business tools: order lookup, product search, returns, human handoff.

Each tool has typed inputs/outputs and explicit error handling — the agent
never has to parse free text to know whether a tool succeeded. The order
store is a JSON file (``data/orders.json``) loaded into memory; in production
this is the seam where a real order-management API plugs in.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .retrieval import tokenize

PRODUCTS = [
    {
        "id": "SKU-VC15",
        "name": "Vitamin C Brightening Serum 15%",
        "price": 68.0,
        "category": "serum",
        "skin_types": ["dull", "uneven tone"],
        "description": "15% stabilised vitamin C serum for brightness and dark spots.",
    },
    {
        "id": "SKU-HA30",
        "name": "Hyaluronic Hydra Serum",
        "price": 54.0,
        "category": "serum",
        "skin_types": ["dry", "dehydrated"],
        "description": "Triple-weight hyaluronic acid serum for deep hydration.",
    },
    {
        "id": "SKU-RT02",
        "name": "Gentle Retinol Night Cream 0.2%",
        "price": 72.0,
        "category": "moisturiser",
        "skin_types": ["ageing", "fine lines"],
        "description": "0.2% encapsulated retinol night cream, fragrance-free.",
    },
    {
        "id": "SKU-SP50",
        "name": "Invisible Sunscreen SPF 50",
        "price": 38.0,
        "category": "sunscreen",
        "skin_types": ["all"],
        "description": "Lightweight SPF 50 sunscreen, no white cast, water resistant.",
    },
    {
        "id": "SKU-GC01",
        "name": "Gentle Gel Cleanser",
        "price": 28.0,
        "category": "cleanser",
        "skin_types": ["sensitive", "all"],
        "description": "pH 5.5 gel cleanser for sensitive skin, fragrance-free.",
    },
    {
        "id": "SKU-NC10",
        "name": "Niacinamide 10% + Zinc Serum",
        "price": 42.0,
        "category": "serum",
        "skin_types": ["oily", "acne-prone"],
        "description": "10% niacinamide serum to refine pores and calm breakouts.",
    },
]


@dataclass
class ToolResult:
    ok: bool
    summary: str
    data: dict = field(default_factory=dict)


@dataclass
class OrderStore:
    orders: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "OrderStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        orders = {o["order_id"]: o for o in data["orders"]}
        return cls(orders=orders)

    def get(self, order_id: str) -> dict | None:
        return self.orders.get(order_id.upper())


ORDER_ID_RE = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)


def find_order_id(text: str) -> str | None:
    m = ORDER_ID_RE.search(text)
    return m.group(0).upper() if m else None


def get_order_status(store: OrderStore, order_id: str) -> ToolResult:
    order = store.get(order_id)
    if order is None:
        return ToolResult(
            ok=False,
            summary=(
                f"I couldn't find order {order_id.upper()} in our system. "
                "Please check the order number — it looks like ORD-1001."
            ),
        )
    items = ", ".join(f"{i['name']} x{i['qty']}" for i in order["items"])
    summary = (
        f"Order {order['order_id']}: status {order['status']}, "
        f"ETA {order.get('eta', 'not available')}. "
        f"Items: {items}. Total ${order['total']:.2f}."
    )
    return ToolResult(ok=True, summary=summary, data={"order": order})


def search_products(query: str, limit: int = 3) -> ToolResult:
    q_tokens = set(tokenize(query))
    scored = []
    for p in PRODUCTS:
        text = f"{p['name']} {p['description']} {p['category']} {' '.join(p['skin_types'])}"
        overlap = len(q_tokens & set(tokenize(text)))
        if overlap:
            scored.append((overlap, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return ToolResult(ok=False, summary="No products matched that search.")
    lines = [
        f"{p['name']} — ${p['price']:.2f} ({p['id']}). {p['description']}"
        for _, p in scored[:limit]
    ]
    return ToolResult(
        ok=True, summary=" ".join(lines), data={"products": [p for _, p in scored[:limit]]}
    )


def initiate_return(
    store: OrderStore, order_id: str, reason: str, approval_threshold: float = 150.0
) -> ToolResult:
    order = store.get(order_id)
    if order is None:
        return ToolResult(
            ok=False,
            summary=(
                f"I couldn't find order {order_id.upper()} — "
                "I can't start a return without a valid order number."
            ),
        )
    if order["status"] not in {"delivered", "shipped"}:
        return ToolResult(
            ok=False,
            summary=(
                f"Order {order_id.upper()} is {order['status']}, "
                "so it can't be returned yet. "
                "Returns open once an order has shipped."
            ),
        )
    rma = f"RMA-{order_id[-4:]}"
    if order["total"] > approval_threshold:
        return ToolResult(
            ok=True,
            summary=(
                f"Return request {rma} for order {order_id.upper()} "
                f"(${order['total']:.2f}) needs a human review "
                "because it is above our $150 auto-approval limit. "
                "I've flagged it for the team — they'll confirm within 1 business day."
            ),
            data={"rma": rma, "requires_approval": True, "order": order},
        )
    return ToolResult(
        ok=True,
        summary=(
            f"Return {rma} for order {order_id.upper()} is approved. "
            "You'll get a prepaid label by email within 24 hours; "
            "refunds land 3–5 business days after we receive the item."
        ),
        data={"rma": rma, "requires_approval": False, "order": order, "reason": reason},
    )


def request_human_handoff(reason: str) -> ToolResult:
    return ToolResult(
        ok=True,
        summary=(
            f"Connecting you with a human team member ({reason}). "
            "Our team replies within 2 business hours, 9am–6pm SGT, Mon–Sat."
        ),
        data={"reason": reason},
    )
