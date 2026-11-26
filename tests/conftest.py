"""
conftest.py — Pytest fixtures for Enterprise Research Agent test suite
"""
import os
import sys
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, Coroutine
import pytest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def run_async_test(coro: Coroutine) -> Any:
    """
    Executes an asynchronous test coroutine in a dedicated thread with a clean event loop.
    Prevents event loop conflicts between pytest-asyncio and pytest-playwright.
    """
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


@pytest.fixture
def sample_plan_data() -> Dict[str, Any]:
    return {
        "company_name": "Stripe",
        "user_goal": "Sell enterprise fraud detection API",
        "company_overview": "Stripe is a financial infrastructure platform for businesses.",
        "financial_snapshot": "Revenue: $14B (2023) | Valuation: $65B | YoY Growth: 25%",
        "market_revenue": "$2.5T Global Digital Payments TAM",
        "competitors": [
            "Adyen — unified global omnichannel processor with strong European footprint",
            "Checkout.com — flexible cloud payment API targeting enterprise merchants",
        ],
        "key_executives": [
            "Patrick Collison — CEO, leads product engineering and infrastructure",
            "John Collison — President, drives global expansion and enterprise partnerships",
        ],
        "strategic_priorities": [
            "Expanding into accelerated commerce and embedded finance",
            "Scaling Stripe Connect for enterprise platforms",
        ],
        "pain_points": [
            "Increased fraud vectors across international cross-border transactions",
            "Dispute rate pressure on SMB merchant onboarding",
        ],
        "value_proposition": "Our API cuts cross-border chargebacks by 35% without checkout friction.",
        "action_plan": [
            "Schedule meeting with VP of Risk and Payment Operations ahead of Q3 rollout",
            "Offer a 14-day shadow POC comparing dispute detection accuracy",
        ],
        "data_confidence": {
            "company_overview": "HIGH",
            "financial_snapshot": "HIGH",
            "competitors": "MEDIUM",
            "key_executives": "HIGH",
            "pain_points": "MEDIUM",
        },
        "data_warnings": [],
        "source_references": ["https://stripe.com", "https://reuters.com/stripe-results"],
    }
