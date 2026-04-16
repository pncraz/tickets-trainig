from __future__ import annotations

import random
from dataclasses import dataclass

from src.preprocess import add_style_noise


@dataclass(frozen=True)
class Template:
    pattern: str
    department: str
    sentiment: str
    lead_intent: str
    churn_risk: str
    intent: str


SLOTS = {
    "product": ["order", "subscription", "account", "shipment", "plan", "package"],
    "time_window": ["today", "tomorrow", "this week", "right now", "since yesterday"],
    "issue": ["not working", "broken", "stuck", "failing", "showing error"],
    "emotion": ["upset", "frustrated", "angry", "annoyed"],
    "sales_object": ["demo", "pricing", "enterprise plan", "annual subscription", "bulk order"],
}

BASE_TEMPLATES = [
    Template(
        "I want a refund for my {product}",
        "billing",
        "negative",
        "low",
        "high",
        "refund",
    ),
    Template(
        "Refund nahi mila for my {product}",
        "billing",
        "negative",
        "low",
        "high",
        "refund",
    ),
    Template(
        "Please cancel my {product} immediately",
        "billing",
        "negative",
        "low",
        "high",
        "cancellation",
    ),
    Template(
        "Cancel karo my {product}, I am very {emotion}",
        "billing",
        "negative",
        "low",
        "high",
        "cancellation",
    ),
    Template(
        "Where is my {product}, I need tracking details {time_window}",
        "logistics",
        "neutral",
        "low",
        "low",
        "order_tracking",
    ),
    Template(
        "My {product} is delayed {time_window}",
        "logistics",
        "negative",
        "low",
        "low",
        "delivery_issue",
    ),
    Template(
        "Delivery late hai and nobody updated me",
        "logistics",
        "negative",
        "low",
        "high",
        "delivery_issue",
    ),
    Template(
        "Payment failed but money got deducted for my {product}",
        "billing",
        "negative",
        "low",
        "high",
        "billing_issue",
    ),
    Template(
        "Invoice amount looks wrong for my {product}",
        "billing",
        "negative",
        "low",
        "high",
        "billing_issue",
    ),
    Template(
        "I cannot log in to my account",
        "technical",
        "negative",
        "low",
        "low",
        "account_access",
    ),
    Template(
        "Password reset link is not working",
        "technical",
        "negative",
        "low",
        "low",
        "account_access",
    ),
    Template(
        "App is {issue} on checkout",
        "technical",
        "negative",
        "low",
        "low",
        "technical_issue",
    ),
    Template(
        "Your service is terrible and the product is {issue}",
        "general",
        "negative",
        "low",
        "high",
        "complaint",
    ),
    Template(
        "Support is not helping, I am {emotion}",
        "general",
        "negative",
        "low",
        "high",
        "complaint",
    ),
    Template(
        "Can I get a {sales_object} for my team?",
        "sales",
        "neutral",
        "high",
        "low",
        "demo_request",
    ),
    Template(
        "Need pricing details for enterprise rollout",
        "sales",
        "neutral",
        "high",
        "low",
        "pricing_inquiry",
    ),
    Template(
        "We want to buy seats in bulk, please share a quote",
        "sales",
        "positive",
        "high",
        "low",
        "pricing_inquiry",
    ),
    Template(
        "Can you add an API integration feature?",
        "technical",
        "neutral",
        "medium",
        "low",
        "feature_request",
    ),
    Template(
        "How do I change the address for my {product}?",
        "logistics",
        "neutral",
        "low",
        "low",
        "order_change",
    ),
    Template(
        "Please update the items in my {product}",
        "logistics",
        "neutral",
        "low",
        "low",
        "order_change",
    ),
    Template(
        "Thanks, the issue is resolved now",
        "general",
        "positive",
        "low",
        "low",
        "praise",
    ),
    Template(
        "Love the support, everything works great",
        "general",
        "positive",
        "medium",
        "low",
        "praise",
    ),
    Template(
        "Need help understanding my plan benefits",
        "general",
        "neutral",
        "medium",
        "low",
        "general_query",
    ),
    Template(
        "Can someone explain the difference between plans?",
        "sales",
        "neutral",
        "medium",
        "low",
        "general_query",
    ),
]


def _render(template: Template, rng: random.Random) -> dict[str, str]:
    text = template.pattern.format(
        product=rng.choice(SLOTS["product"]),
        time_window=rng.choice(SLOTS["time_window"]),
        issue=rng.choice(SLOTS["issue"]),
        emotion=rng.choice(SLOTS["emotion"]),
        sales_object=rng.choice(SLOTS["sales_object"]),
    )
    return {
        "text": add_style_noise(text, rng),
        "department": template.department,
        "sentiment": template.sentiment,
        "lead_intent": template.lead_intent,
        "churn_risk": template.churn_risk,
        "intent": template.intent,
    }


def generate_synthetic_examples(count: int, seed: int = 42) -> list[dict[str, str]]:
    rng = random.Random(seed)
    examples: list[dict[str, str]] = []
    for _ in range(count):
        template = rng.choice(BASE_TEMPLATES)
        examples.append(_render(template, rng))
    return examples
