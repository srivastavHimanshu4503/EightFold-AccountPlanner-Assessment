"""
test_format_sources.py — Tests for source formatting and LLM context indexing
"""
import pytest
from app import _format_source_link
from research_agent import ResearchTool


def test_format_source_link_indexed():
    raw_indexed = "[1] https://stripe.com — Official Website"
    formatted = _format_source_link(raw_indexed)
    assert formatted == "[1] [Official Website](https://stripe.com)"

    raw_plain = "https://stripe.com — Official Website"
    assert _format_source_link(raw_plain) == "[Official Website](https://stripe.com)"

    bare_url = "https://bloomberg.com/news/article"
    assert _format_source_link(bare_url) == "[bloomberg.com](https://bloomberg.com/news/article)"


def test_format_for_llm_with_sources_and_finance():
    results = [
        {"title": "Stripe Expands", "snippet": "Stripe announced new features.", "source": "https://stripe.com/news"},
        {"title": "Payments Market", "snippet": "Global TAM reaches $2T.", "source": "https://reuters.com/fin"},
    ]
    deep_articles = {
        "https://stripe.com/news": "Stripe released deep payments infrastructure for enterprise clients in Q1."
    }
    fin_summary = "Revenue: $14B (TTM) | Market Cap: N/A (Private)"

    formatted_str, sources = ResearchTool.format_for_llm(
        results,
        deep_articles=deep_articles,
        financial_summary=fin_summary,
        return_sources=True,
    )

    assert "VERIFIED FINANCIAL MARKET DATA" in formatted_str
    assert "Revenue: $14B" in formatted_str
    assert "[Source 1]" in formatted_str
    assert "Full Article Excerpt:" in formatted_str
    assert len(sources) == 2
    assert "[1] https://stripe.com/news" in sources[0]
