"""Context-object design and XML-tagged context rendering based on Module 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ContextObject:
    """Module 2 Context-Object schema (Slide 38-39)."""

    name: str
    scope: str
    source: str
    owner: str
    freshness: str
    sensitivity: str  # public | internal | personal
    retention: str
    retrieval_rule: str
    influence: str


# Canonical Module 2 Context Objects for ShopCo refund support
CUSTOMER_ORDER_RECORD = ContextObject(
    name="customer_order_record",
    scope="this customer's order(s) only",
    source="orders_db via get_order()",
    owner="order-service team",
    freshness="live, max 5 min old",
    sensitivity="personal, address masked",
    retention="dropped when chat ends",
    retrieval_rule="when an order ID or product refund is mentioned",
    influence="beats customer claims",
)

REFUND_POLICY = ContextObject(
    name="refund_policy",
    scope="all customers, current version",
    source="policy CMS",
    owner="customer ops + legal",
    freshness="reload on new version",
    sensitivity="public",
    retention="shared reference",
    retrieval_rule="when refunds come up",
    influence="beats FAQ and forum posts",
)


def render_tag(tag_name: str, content: str, **attrs: Any) -> str:
    """Render a provenance-tagged XML block for prompt context."""
    attr_parts = [f'{k}="{v}"' for k, v in attrs.items() if v is not None and v != ""]
    attr_str = (" " + " ".join(attr_parts)) if attr_parts else ""
    return f"<{tag_name}{attr_str}>\n{content.strip()}\n</{tag_name}>"


def build_context_blocks(context_bundle: list[dict[str, Any]]) -> str:
    """Render a ticket's context_bundle into provenance-tagged XML blocks."""
    blocks: list[str] = []
    for item in context_bundle:
        tag = item["tag"]
        content = item["content"]
        attrs = item.get("attributes", {})
        blocks.append(render_tag(tag, content, **attrs))
    return "\n\n".join(blocks)
